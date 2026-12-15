"""Server-side thinking_budget stop-and-continue and cancellation tests."""
import asyncio
from types import SimpleNamespace

import pytest
from test_generation_error_reporting import Socket, load_app, load_server_functions


def _make_item(text, token_ids, finish_reason=None, stop_reason=None):
    return SimpleNamespace(
        text=text,
        token_ids=tuple(token_ids),
        finish_reason=finish_reason,
        stop_reason=stop_reason,
    )


class ScriptedEngine:
    def __init__(self, attempts):
        self.attempts = list(attempts)
        self.calls = []
        self.aborted = []

    async def abort(self, request_id):
        self.aborted.append(request_id)

    async def generate(self, inputs, sampling_params, request_id):
        idx = len(self.calls)
        self.calls.append((dict(inputs), dict(sampling_params), request_id))
        steps = self.attempts[idx]
        if callable(steps):
            async for item in steps(inputs, sampling_params, request_id):
                yield item
            return
        for text, token_ids, finished, finish_reason in steps:
            yield SimpleNamespace(
                outputs=[_make_item(text, token_ids, finish_reason=finish_reason)],
                finished=finished,
            )


def _run_stream(ns, model, params, request_id='req-1', instruct=False, max_tokens=20):
    ns['_MODEL_IS_INSTRUCT'] = instruct
    prefix = (params.get('thinking_prefix', '') or '') if params.get('thinking_mode', True) else ''
    ns['_prepare_inputs'] = lambda *args: (
        {'prompt': '<|im_start|>assistant\n' + prefix},
        {'max_tokens': max_tokens},
        [],
        [],
    )
    socket = Socket()
    asyncio.run(
        ns['_stream_generate'](
            socket,
            'sid',
            model,
            None,
            {'request_id': request_id, 'params': params},
        )
    )
    return socket


def test_thinking_budget_aborts_sanitizes_to_sentence_and_injects_statement():
    ns = load_server_functions()
    model = ScriptedEngine([
        [
            ('<think>\nStep 1. Checking', [1, 2, 3], False, None),
            ('<think>\nStep 1. Checking knowledge ba', [1, 2, 3, 4, 5], False, None),
            ('<think>\nStep 1. Checking knowledge base should not run', [1, 2, 3, 4, 5, 6], True, 'stop'),
        ],
        [
            ('Hello ', [10], False, None),
            ('Hello there!', [10, 11], True, 'stop'),
        ],
    ])
    socket = _run_stream(
        ns,
        model,
        {
            'thinking_mode': True,
            'thinking_budget': 5,
            'force_response_statement': 'Ok, time to decide the final actions.',
        },
        max_tokens=20,
    )
    assert model.aborted == ['req-1']
    assert len(model.calls) == 2
    assert model.calls[0][2] == 'req-1'
    assert model.calls[1][2] == 'req-1:thinking-continuation'
    expected_prefix = '<think>\nStep 1.\nOk, time to decide the final actions.\n</think>\n'
    assert model.calls[1][0]['prompt'] == '<|im_start|>assistant\n' + expected_prefix
    assert model.calls[1][1]['max_tokens'] == 15

    token_deltas = ''.join(data['delta'] for name, data in socket.events if name == 'token')
    assert token_deltas == expected_prefix + 'Hello there!'
    assert socket.events[-1][0] == 'generation_complete'
    assert socket.events[-1][1]['full_text'] == expected_prefix + 'Hello there!'
    assert socket.events[-1][1]['num_tokens'] == 7
    assert getattr(socket, '_qwen_engine_requests', {}) == {}


def test_thinking_sanitization_supports_chinese_punctuation_and_no_sentence_fallback():
    ns = load_server_functions()
    # Chinese sentence boundary (。！？)
    model_zh = ScriptedEngine([
        [('<think>\n先看看病史。接下來準備', [1, 2, 3, 4], False, None)],
        [('你好！', [10], True, 'stop')],
    ])
    socket_zh = _run_stream(
        ns,
        model_zh,
        {
            'thinking_mode': True,
            'thinking_budget': 4,
            'force_response_statement': 'Ok, time to decide the final actions.',
        },
        max_tokens=20,
    )
    assert socket_zh.events[-1][1]['full_text'] == (
        '<think>\n先看看病史。\nOk, time to decide the final actions.\n</think>\n你好！'
    )

    # No sentence ending at all before cap -> keeps <think> tag intact
    model_empty = ScriptedEngine([
        [('<think>\nstill thinking without punctuation', [1, 2, 3], False, None)],
        [('Done.', [10], True, 'stop')],
    ])
    socket_empty = _run_stream(
        ns,
        model_empty,
        {
            'thinking_mode': True,
            'thinking_budget': 3,
            'force_response_statement': 'Ok, time to decide the final actions.',
        },
        max_tokens=20,
    )
    assert socket_empty.events[-1][1]['full_text'] == (
        '<think>\nOk, time to decide the final actions.\n</think>\nDone.'
    )


def test_partial_close_tag_at_budget_boundary_is_completed_without_duplication():
    ns = load_server_functions()
    model = ScriptedEngine([
        [('<think>\nAlmost done.</thi', [1, 2, 3, 4], False, None)],
        [('Answer.', [10], True, 'stop')],
    ])
    socket = _run_stream(
        ns,
        model,
        {'thinking_mode': True, 'thinking_budget': 4},
        max_tokens=20,
    )
    assert model.aborted == ['req-1']
    assert model.calls[1][0]['prompt'].endswith('<think>\nAlmost done.</think>\n')
    assert socket.events[-1][1]['full_text'] == '<think>\nAlmost done.</think>\nAnswer.'


def test_thinking_closed_under_budget_runs_single_attempt():
    ns = load_server_functions()
    model = ScriptedEngine([
        [
            ('<think>\nQuick thought</think>\n', [1, 2, 3], False, None),
            ('<think>\nQuick thought</think>\nSure!', [1, 2, 3, 4, 5, 6], True, 'stop'),
        ],
    ])
    socket = _run_stream(
        ns,
        model,
        {'thinking_mode': True, 'thinking_budget': 5},
        max_tokens=20,
    )
    assert model.aborted == []
    assert len(model.calls) == 1
    assert socket.events[-1][0] == 'generation_complete'
    assert socket.events[-1][1]['full_text'] == '<think>\nQuick thought</think>\nSure!'


def test_omitted_think_tag_or_instruct_checkpoint_never_triggers_budget():
    ns = load_server_functions()
    for instruct in (False, True):
        model = ScriptedEngine([
            [('Direct response without think tag', [1, 2, 3, 4, 5, 6], True, 'stop')],
        ])
        socket = _run_stream(
            ns,
            model,
            {'thinking_mode': True, 'thinking_budget': 3},
            instruct=instruct,
            max_tokens=20,
        )
        assert model.aborted == []
        assert len(model.calls) == 1
        assert socket.events[-1][0] == 'generation_complete'


@pytest.mark.parametrize('bad_budget', [0, -10, True, '256', 20, 50])
def test_invalid_thinking_budget_reports_generation_error(bad_budget):
    ns = load_server_functions()
    model = ScriptedEngine([])
    socket = _run_stream(
        ns,
        model,
        {'thinking_mode': True, 'thinking_budget': bad_budget},
        max_tokens=20,
    )
    assert len(model.calls) == 0
    assert [name for name, _ in socket.events] == ['generation_error']
    assert 'thinking_budget' in socket.events[0][1]['error']


def test_stop_during_continuation_aborts_continuation_engine_id():
    async def run():
        ns = load_server_functions()
        ns['_prepare_inputs'] = lambda *args: (
            {'prompt': '<|im_start|>assistant\n'},
            {'max_tokens': 20},
            [],
            [],
        )
        continuation_started = asyncio.Event()

        async def attempt_1(inputs, params, rid):
            continuation_started.set()
            yield SimpleNamespace(outputs=[_make_item('Partial', [10])], finished=False)
            await asyncio.Event().wait()

        model = ScriptedEngine([
            [('<think>\nToo long', [1, 2, 3], False, None)],
            attempt_1,
        ])

        async def stream(sio, sid, mdl, processor, payload, session_cache=None):
            await ns['_stream_generate'](sio, sid, mdl, processor, payload, session_cache)

        socket = load_app(model, stream)
        h = socket.handlers
        await h['connect']('sid', {})
        await h['generate']('sid', {
            'request_id': 'req-cancel',
            'params': {'thinking_mode': True, 'thinking_budget': 3},
        })
        await asyncio.wait_for(continuation_started.wait(), 3)
        ack = await h['stop']('sid', {'request_id': 'req-cancel'})
        assert ack == {'ok': True, 'request_id': 'req-cancel', 'status': 'stopped'}
        assert model.aborted == ['req-cancel', 'req-cancel:thinking-continuation']
        await h['disconnect']('sid')

    asyncio.run(run())


def test_thinking_prefix_echoes_and_interacts_cleanly_with_thinking_budget():
    ns = load_server_functions()
    prefix = "<think>\nOk, let's think about the action(s) to take next. I need to keep my reasoning concise.\n"
    # Case 1: Attempt 0 completes a sentence then hits budget mid-second-sentence.
    model = ScriptedEngine([
        [
            ('Check user state.', [1, 2], False, None),
            ('Check user state. Then maybe call', [1, 2, 3, 4], False, None),
        ],
        [
            ('Hello!', [10, 11], True, 'stop'),
        ],
    ])
    socket = _run_stream(
        ns,
        model,
        {
            'thinking_mode': True,
            'thinking_budget': 4,
            'thinking_prefix': prefix,
            'force_response_statement': 'Ok, time to decide the final actions.',
        },
        max_tokens=20,
    )
    expected = prefix + 'Check user state.\nOk, time to decide the final actions.\n</think>\nHello!'
    assert model.calls[1][0]['prompt'] == (
        '<|im_start|>assistant\n' + prefix + 'Check user state.\nOk, time to decide the final actions.\n</think>\n'
    )
    token_deltas = ''.join(data['delta'] for name, data in socket.events if name == 'token')
    assert token_deltas == expected
    assert socket.events[-1][1]['full_text'] == expected

    # Case 2: Attempt 0 hits budget before finishing any generated sentence -> keeps prefix intact.
    model_short = ScriptedEngine([
        [('still mid sentence without punctuation', [1, 2, 3], False, None)],
        [('Done.', [10], True, 'stop')],
    ])
    socket_short = _run_stream(
        ns,
        model_short,
        {
            'thinking_mode': True,
            'thinking_budget': 3,
            'thinking_prefix': prefix,
            'force_response_statement': 'Ok, time to decide the final actions.',
        },
        max_tokens=20,
    )
    expected_short = prefix + '\nOk, time to decide the final actions.\n</think>\nDone.'
    token_deltas_short = ''.join(data['delta'] for name, data in socket_short.events if name == 'token')
    assert token_deltas_short == expected_short
    assert socket_short.events[-1][1]['full_text'] == expected_short
