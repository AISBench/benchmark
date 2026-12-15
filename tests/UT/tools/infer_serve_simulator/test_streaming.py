"""Offline characterization of the simulator, not of real model backends.

Set AISBENCH_SIMULATOR_ROOT to run this same suite against an older checkout.
No server, model, network request or real sleep is required.
"""

import copy
import importlib
import json
import os
from pathlib import Path
import sys
import string
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip('flask', reason='The optional simulator requires Flask')


SIMULATOR_ROOT = Path(os.environ.get(
    'AISBENCH_SIMULATOR_ROOT',
    Path(__file__).resolve().parents[4] / 'tools' / 'infer_serve_simulator',
)).resolve()
PROTOCOLS = [
    ('openai', 'OpenAIAPI', '/v1/completions'),
    ('chat', 'OpenAIChatAPI', '/v1/chat/completions'),
    ('tgi', 'TGIAPI', '/generate_stream'),
    ('triton', 'TritonAPI', '/v2/models/qwen/generate_stream'),
    ('mindie', 'MindIEOriginAPI', '/infer'),
    ('mindie_token', 'MindIEOriginTokenAPI', '/infer_token'),
]


@pytest.fixture
def simulator(monkeypatch):
    # The standalone tool uses absolute `api` imports. Do not leak this generic
    # package name into other repository tests, or reuse another tool's package.
    def belongs(name):
        return name == 'api' or name.startswith('api.') or name == 'flask_service'

    saved = {name: module for name, module in sys.modules.items() if belongs(name)}
    for name in saved:
        del sys.modules[name]
    monkeypatch.syspath_prepend(str(SIMULATOR_ROOT))
    try:
        api = importlib.import_module('api')
        base = importlib.import_module('api.base_api')
        assert Path(base.__file__).resolve().parent.parent == SIMULATOR_ROOT
        config = {
            'general': {'enable_mtp': False},
            'stream_latency': {'ttft': 0.125, 'tpot': 0.025},
            'text_latency': {'e2el': 0.75},
            'random_dataset': {
                'min_tokens': 3, 'tokens_per_chunk': 2, 'random_content': False,
            },
        }
        monkeypatch.setattr(base, 'load_yaml_config', lambda: copy.deepcopy(config))
        sleeps = []
        monkeypatch.setattr(time, 'sleep', sleeps.append)
        yield SimpleNamespace(api=api, base=base, config=config, sleeps=sleeps)
    finally:
        for name in list(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(saved)


def _expected_frames(protocol, chunks, output_length):
    """Build protocol-specific expectations independently of simulator helpers."""
    frames = []
    cumulative_chars = 0
    for index, text in enumerate(chunks):
        last = index == len(chunks) - 1
        cumulative_chars += len(text)
        if protocol in ('openai', 'chat'):
            choice = {'text': text} if protocol == 'openai' else {'delta': {'content': text}}
            payload = {'choices': [choice]}
            if last:
                payload['usage'] = {'completion_tokens': output_length}
        elif protocol == 'triton':
            payload = {'text_output': text, 'details': {
                'generated_tokens': cumulative_chars, 'batch_size': 2, 'queue_wait_time': 2,
            }}
        elif protocol == 'mindie_token':
            payload = {'token': {'text': text}}
            if last:
                payload['details'] = {'generated_tokens': output_length}
        else:
            payload = {'generated_text': ''.join(chunks) if last else '',
                       'token': {'text': text}}
            if protocol == 'tgi' and last:
                payload['details'] = {'generated_tokens': output_length}
        frames.append('data: ' + json.dumps(payload, ensure_ascii=False) + '\n\n')
    if protocol in ('openai', 'chat'):
        frames.append('data: [DONE]')
    return frames


def _stream(api, protocol, chunks, output_length=17):
    if protocol in ('triton', 'mindie'):
        return api.stream_request_body(chunks)
    return api.stream_request_body(chunks, output_length)


@pytest.mark.parametrize('protocol,class_name,_', PROTOCOLS)
@pytest.mark.parametrize('chunks', [[], ['A'], ['A', 'BC', 'DDD'], ['', 'Z'], ['A ', 'B C ', 'D ']])
def test_stream_frames_and_character_based_delays(simulator, protocol, class_name, _, chunks):
    api = getattr(simulator.api, class_name)()
    stream = _stream(api, protocol, chunks)
    assert simulator.sleeps == []  # Creating a generator must not start waiting.
    assert list(stream) == _expected_frames(protocol, chunks, 17)
    expected = [api.ttft] + [api.tpot * len(text) for text in chunks[1:]] if chunks else []
    assert simulator.sleeps == expected


@pytest.mark.parametrize('protocol,class_name,_', PROTOCOLS)
def test_stream_is_lazy_and_can_be_closed_early(simulator, protocol, class_name, _):
    api = getattr(simulator.api, class_name)()
    chunks = ['A ', 'BC ', 'D ']
    stream = _stream(api, protocol, chunks)
    assert next(stream) == _expected_frames(protocol, chunks, 17)[0]
    assert simulator.sleeps == [api.ttft]
    stream.close()
    assert simulator.sleeps == [api.ttft]


@pytest.mark.parametrize('protocol,class_name,_', PROTOCOLS)
@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('method', ['generate_stream', 'generate_text'])
def test_request_mapping(simulator, monkeypatch, protocol, class_name, _, explicit, method):
    from flask import Flask

    api = getattr(simulator.api, class_name)()
    output = Mock(return_value=(['A ', 'BC '], 7))
    monkeypatch.setattr(api, 'gen_output_list', output)
    params = {'max_tokens' if protocol in ('openai', 'chat') else 'max_new_tokens': 11,
              'ignore_eos': True}
    request = params if protocol in ('openai', 'chat') else {'parameters': params}
    with Flask(__name__).app_context():
        response = getattr(api, method)(request if explicit else {})
    output.assert_called_once_with(11 if explicit else 1, explicit)
    if method == 'generate_stream':
        assert response.mimetype == 'text/event-stream'
        assert simulator.sleeps == []
        assert response.get_data(as_text=True) == ''.join(_expected_frames(protocol, ['A ', 'BC '], 7))
        assert simulator.sleeps == [api.ttft, api.tpot * 3]
    else:
        assert response.is_json
        assert simulator.sleeps == [api.e2el]


@pytest.mark.parametrize('protocol,class_name,_', PROTOCOLS)
@pytest.mark.parametrize('method', ['generate_stream', 'generate_text'])
def test_request_parameter_location_is_not_broadcast(simulator, monkeypatch, protocol, class_name, _, method):
    from flask import Flask

    api = getattr(simulator.api, class_name)()
    output = Mock(return_value=(['A '], 1))
    monkeypatch.setattr(api, 'gen_output_list', output)
    request = {
        'max_tokens': 11, 'max_new_tokens': 13, 'ignore_eos': True,
        'parameters': {'max_tokens': 23, 'max_new_tokens': 29, 'ignore_eos': False},
    }
    with Flask(__name__).app_context():
        getattr(api, method)(request)
    expected = (11, True) if protocol in ('openai', 'chat') else (29, False)
    output.assert_called_once_with(*expected)


@pytest.mark.parametrize('mtp', [False, True])
@pytest.mark.parametrize('random_content', [False, True])
@pytest.mark.parametrize('ignore_eos', [False, True])
@pytest.mark.parametrize('max_tokens', [0, 1, 5])
def test_synthetic_output_partition_and_random_calls(simulator, monkeypatch, mtp, random_content,
                                                    ignore_eos, max_tokens):
    simulator.config['general']['enable_mtp'] = mtp
    simulator.config['random_dataset']['random_content'] = random_content
    randint = Mock(side_effect=lambda low, high: high)
    choices = Mock(side_effect=lambda chars, k: ['Q'] * k)
    monkeypatch.setattr(simulator.base.random, 'randint', randint)
    monkeypatch.setattr(simulator.base.random, 'choices', choices)
    api = simulator.api.OpenAIAPI()
    chunks, length = api.gen_output_list(max_tokens, ignore_eos)
    lower = max_tokens if ignore_eos else min(3, max_tokens)
    randint.assert_called_once_with(lower, max_tokens)
    lengths = [2] * (max_tokens // 2) + ([1] if max_tokens % 2 else []) if mtp else [1] * max_tokens
    assert length == max_tokens
    assert chunks == [('Q ' if random_content else 'A ') * size for size in lengths]
    assert [call.kwargs['k'] for call in choices.call_args_list] == (lengths if random_content else [])


@pytest.mark.parametrize('mtp', [False, True])
def test_random_sampling_precedes_content_rendering(simulator, monkeypatch, mtp):
    simulator.config['general']['enable_mtp'] = mtp
    simulator.config['random_dataset']['random_content'] = True
    events = []

    def randint(low, high):
        events.append(('length', low, high))
        return high

    def choices(chars, k):
        events.append(('content', k))
        assert chars == string.ascii_letters + string.digits
        return ['Q'] * k

    monkeypatch.setattr(simulator.base.random, 'randint', randint)
    monkeypatch.setattr(simulator.base.random, 'choices', choices)
    simulator.api.OpenAIAPI().gen_output_list(5)
    lengths = [2, 2, 1] if mtp else [1] * 5
    assert events == [('length', 3, 5)] + [('content', size) for size in lengths]


def test_historical_non_json_sse_representation_is_preserved(simulator):
    api = simulator.api.OpenAIAPI()
    frames = list(api.stream_request_body(["a'b"], 1))
    assert frames == [
        'data: {"choices": [{"text": "a"b"}], "usage": {"completion_tokens": 1}}\n\n',
        'data: [DONE]',
    ]


@pytest.mark.parametrize('protocol,class_name,_', PROTOCOLS)
def test_each_chunk_waits_before_it_is_yielded(simulator, protocol, class_name, _):
    api = getattr(simulator.api, class_name)()
    chunks = ['A ', 'BC ', 'D ']
    stream = _stream(api, protocol, chunks)
    frames = _expected_frames(protocol, chunks, 17)
    expected_sleeps = []
    for index, text in enumerate(chunks):
        expected_sleeps.append(api.ttft if index == 0 else api.tpot * len(text))
        assert next(stream) == frames[index]
        assert simulator.sleeps == expected_sleeps
    assert list(stream) == frames[len(chunks):]
    assert simulator.sleeps == expected_sleeps


def test_triton_counts_characters_before_waiting(simulator, monkeypatch):
    events = []

    class Text(str):
        def __len__(self):
            events.append(('length', str(self)))
            return super().__len__()

    monkeypatch.setattr(time, 'sleep', lambda delay: events.append(('sleep', delay)))
    api = simulator.api.TritonAPI()
    list(api.stream_request_body([Text('A'), Text('BC')]))
    assert events == [
        ('length', 'A'), ('sleep', api.ttft),
        ('length', 'BC'), ('length', 'BC'), ('sleep', api.tpot * 2),
    ]


@pytest.mark.parametrize('protocol,class_name,_', PROTOCOLS)
def test_non_streaming_response_is_unchanged(simulator, monkeypatch, protocol, class_name, _):
    from flask import Flask

    api = getattr(simulator.api, class_name)()
    monkeypatch.setattr(api, 'gen_output_list', Mock(return_value=(['A ', 'BC '], 3)))
    content = 'A BC '
    if protocol == 'openai':
        expected = {'choices': [{'text': content}]}
    elif protocol == 'chat':
        expected = {'choices': [{'message': {'content': content}}],
                    'prefill_time': 0.25, 'decode_time_arr': [0.25, 0.25],
                    'usage': {'completion_tokens': 3}}
    elif protocol == 'triton':
        expected = {'text_output': content, 'details': {
            'generated_tokens': 3, 'perf_stat': [['A ', 0.25]] * 3,
        }}
    else:
        expected = {'generated_text': content}
        if protocol != 'mindie':
            expected['details'] = {'generated_tokens': 3}
    with Flask(__name__).app_context():
        assert api.generate_text({}).get_json() == expected
    assert simulator.sleeps == [api.e2el]


@pytest.mark.parametrize('protocol,class_name,route', PROTOCOLS)
def test_flask_stream_routes_without_a_server(simulator, monkeypatch, protocol, class_name, route):
    monkeypatch.setattr(simulator.base.BaseAPI, 'gen_output_list',
                        lambda *args, **kwargs: (['A ', 'BC '], 7))
    service = importlib.import_module('flask_service')
    response = service.app.test_client().post(route, json={'stream': True}, buffered=True)
    assert response.status_code == 200
    assert response.mimetype == 'text/event-stream'
    assert response.get_data(as_text=True) == ''.join(_expected_frames(protocol, ['A ', 'BC '], 7))
    assert simulator.sleeps == [0.125, 0.025 * 3]
    assert service.active_connections == 0


def test_chat_function_call_non_streaming_is_unchanged(simulator):
    from flask import Flask

    api = simulator.api.OpenAIChatAPI()
    with Flask(__name__).app_context():
        payload = api.generate_text({'tools': [], 'max_tokens': 1}).get_json()
    function = payload['choices'][0]['message']['tool_calls'][0]
    assert function == {'id': 'func_id', 'function': {'name': 'func', 'arguments': 'A '}}
    assert simulator.sleeps == [api.e2el]
