import json
from asyncio import run
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from ais_bench.benchmark.models import VLLMResponsesAPI
from ais_bench.benchmark.models.output import RequestOutput
from ais_bench.benchmark.utils.logging.exceptions import AISBenchValueError


def model(**kwargs):
    defaults = dict(path="test-model", model="test-model-name", retry=1, max_out_len=100)
    return VLLMResponsesAPI(**(defaults | kwargs))


def message(text):
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


def text_response(text, status="completed", **fields):
    return {"status": status, "output": [message(text)], **fields}


def delta(text):
    return {"type": "response.output_text.delta", "delta": text}


def terminal(status="completed", **fields):
    return {"type": f"response.{status}", "response": {"status": status, **fields}}


def sse(payload, event=None):
    header = f"event: {event}\n" if event else ""
    return f"{header}data: {json.dumps(payload)}\n\n".encode()


def response(body="", *, frames=(), status=200, reason=""):
    """Stand-in for the aiohttp POST context manager and its response."""
    reply = MagicMock(status=status, reason=reason)
    reply.__aenter__.return_value = reply
    reply.text = AsyncMock(return_value=body if isinstance(body, str) else json.dumps(body))
    reply.content.__aiter__.return_value = frames
    return reply


def infer(reply, *, stream=False, out=None):
    backend = model(stream=stream)
    backend.session = MagicMock()
    backend.session.post.return_value = reply
    out = out if out is not None else RequestOutput(perf_mode=True)
    request = backend.stream_infer if stream else backend.text_infer
    run(request({"input": "x"}, out))
    return out


def generate(replies, *, stream=False, **kwargs):
    backend = model(stream=stream, **kwargs)
    session = MagicMock()
    session.post.side_effect = replies
    out = RequestOutput(perf_mode=True)
    assert run(backend.generate("hi", 30, out, session=session)) is out
    return out, session.post


def test_initialization():
    backend = model()
    assert backend.is_api and backend.is_chat_api
    assert not backend.stream
    assert (backend.max_out_len, backend.retry) == (100, 1)
    assert backend.url == "http://localhost:8080/v1/responses"
    assert backend.headers == {"Content-Type": "application/json"}

    template = {"round": [{"role": "HUMAN", "api_role": "HUMAN"}]}
    with patch.object(VLLMResponsesAPI, "_get_service_model_path", return_value="detected"):
        configured = model(model="", meta_template=template, api_key="sk-test")
    assert configured.model == "detected"
    assert configured.meta_template is template
    assert configured.headers["Authorization"] == "Bearer sk-test"


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/", "http://127.0.0.1:8000/api/v1/"])
def test_configured_endpoint(url):
    assert model(url=url).url == url + "v1/responses"


@pytest.mark.parametrize("stream", [False, True])
def test_request_body(stream):
    backend = model(stream=stream, generation_kwargs={"temperature": 0.3, "top_p": 0.9})
    out = RequestOutput()
    body = run(backend.get_request_body("hello", 50, out))
    assert out.input == [{"role": "user", "content": "hello"}]
    assert body == dict(
        input=out.input, model="test-model-name", stream=stream, max_output_tokens=50, temperature=0.3, top_p=0.9
    )
    assert run(backend.get_request_body("hello", 0, out)) == ""


def test_multiturn_messages():
    prompt = [
        {"role": "SYSTEM", "prompt": "be brief"},
        {"role": "HUMAN", "prompt": "hi", "custom": 1},
        {"role": "BOT", "prompt": "hello"},
        {"role": "HUMAN", "prompt": "bye"},
        {"role": "developer", "prompt": "x"},
    ]
    body = run(model().get_request_body(prompt, 20, RequestOutput()))
    assert body["input"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi", "custom": 1},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
        {"role": "developer", "content": "x"},
    ]


@pytest.mark.parametrize("role", ["TOOL", "tool"])
def test_rejects_tool_messages(role):
    prompt = [{"role": "HUMAN", "prompt": "hi"}, {"role": role, "prompt": "42"}]
    with pytest.raises(AISBenchValueError, match="tool"):
        run(model().get_request_body(prompt, 20, RequestOutput()))


@pytest.mark.parametrize(
    "output,text",
    [
        (None, ""),
        ([{"type": "message", "content": None}, {"type": "message", "content": "plain"}], ""),
        (
            [
                "noise",
                message("a"),
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "ignored"}]},
                {"type": "function_call", "name": "f", "arguments": "{}"},
                message("b"),
            ],
            "ab",
        ),
        (
            [
                {
                    "type": "message",
                    "content": [{"type": "refusal", "refusal": "no"}, {"type": "output_text", "text": "yes"}],
                }
            ],
            "yes",
        ),
    ],
)
def test_text_output_parts(output, text):
    out = infer(response({"status": "completed", "output": output}))
    assert out.success and out.content == text
    assert (out.input_tokens, out.output_tokens) == (None, None)


@pytest.mark.parametrize(
    "fields,counts",
    [
        ({}, (None, None)),
        ({"usage": None}, (None, None)),
        ({"usage": {}}, (None, None)),
        ({"usage": {"input_tokens": 5}}, (5, None)),
        ({"usage": {"output_tokens": 3}}, (None, 3)),
        ({"usage": {"input_tokens": 0, "output_tokens": 0}}, (0, 0)),
        ({"usage": {"input_tokens": 7, "output_tokens": 2}}, (7, 2)),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_server_token_counts(stream, fields, counts):
    if stream:
        reply = response(frames=[sse(delta("hi")), sse(terminal(**fields))])
    else:
        reply = response(text_response("hi", **fields))
    out = infer(reply, stream=stream)
    assert out.success and out.content == "hi"
    assert (out.input_tokens, out.output_tokens) == counts


@pytest.mark.parametrize("status", ["completed", "incomplete"])
@pytest.mark.parametrize("stream", [False, True])
def test_normal_terminal_states_reset_previous_attempt(stream, status):
    fields = {"usage": {"input_tokens": 1, "output_tokens": 100}}
    if status == "incomplete":
        fields["incomplete_details"] = {"reason": "max_output_tokens"}
    reply = response(
        text_response("fresh", status, **fields), frames=[sse(delta("fresh")), sse(terminal(status, **fields))]
    )
    out = RequestOutput(perf_mode=True)
    out.error_info, out.content = "stale error", "stale content"
    out.input_tokens = out.output_tokens = 7
    infer(reply, stream=stream, out=out)
    assert out.success and (out.content, out.error_info) == ("fresh", "")
    assert (out.input_tokens, out.output_tokens) == (1, 100)
    assert len(out.time_points) == 2


@pytest.mark.parametrize(
    "body,status,error",
    [
        (
            {"status": "failed", "output": None, "error": {"code": "server_error", "message": "boom"}},
            "failed",
            "code=server_error, message=boom",
        ),
        (text_response("ignore", error={"message": "boom"}), "completed", "message=boom"),
        *[({"status": state}, state, "no error details") for state in ("cancelled", "in_progress", "unknown")],
        ({}, None, "no error details"),
    ],
)
def test_text_error_status(body, status, error):
    out = infer(response(body))
    assert not out.success
    assert f"status '{status}'" in out.error_info and error in out.error_info


def test_parse_sse_frame():
    parse = VLLMResponsesAPI._parse_sse_frame
    frame = b'id: 1\nevent: response.created\ndata: {"type":\ndata: "response.created"}'
    assert parse(frame) == ("response.created", '{"type":\n"response.created"}')
    assert parse(b"event: response.created") == ("response.created", None)


@pytest.mark.parametrize(
    "event,is_text",
    [
        (delta("Hel"), True),
        (delta(""), False),
        ({"type": "response.created", "response": {"id": "r1"}}, False),
        ({"type": "response.in_progress"}, False),
        ({"type": "response.output_item.added", "item": {"type": "message"}}, False),
        ({"type": "response.content_part.added", "part": {"type": "output_text", "text": ""}}, False),
        ({"type": "response.output_text.done", "text": "Hello"}, False),
        ({"type": "response.content_part.done"}, False),
        ({"type": "response.output_item.done"}, False),
    ],
)
def test_only_nonempty_deltas_contribute_text(event, is_text):
    out = RequestOutput()
    assert run(model(stream=True).parse_stream_response(event, out)) is is_text
    assert out.content == ("Hel" if is_text else "")


@pytest.mark.parametrize("nested_response", [None, ["malformed"]])
def test_null_or_malformed_terminal_response(nested_response):
    out = RequestOutput()
    event = {"type": "response.completed", "response": nested_response}
    assert run(model(stream=True).parse_stream_response(event, out)) is False
    assert (out.input_tokens, out.output_tokens) == (None, None)


@pytest.mark.parametrize("layout", ["event-and-data", "separate-event", "event-name-only", "split-chunks", "multiline"])
def test_stream_layouts(layout):
    events = [
        {"type": "response.created"},
        delta("Hel"),
        delta("lo"),
        terminal(usage={"input_tokens": 5, "output_tokens": 2}),
    ]
    counts = (5, 2)
    if layout == "event-and-data":
        frames = [sse(event, event["type"]) for event in events]
    elif layout == "separate-event":
        events[-1] = terminal()
        frames = []
        for event in events:
            frames.extend([sse(event), f"event: {event['type']}\n\n".encode()])
        counts = (None, None)
    elif layout == "event-name-only":
        frames = [sse({k: v for k, v in event.items() if k != "type"}, event["type"]) for event in events]
    elif layout == "split-chunks":
        stream = b"".join(map(sse, events))
        frames = [stream[:12], stream[12:30], stream[30:]]
    else:
        frames = [
            b'data: {"type": "response.output_text.delta",\ndata: "delta": "Hel"}\n\n',
            sse(delta("lo")),
            sse(events[-1]),
        ]
    out = infer(response(frames=frames), stream=True)
    assert out.success and out.content == "Hello"
    assert (out.input_tokens, out.output_tokens) == counts


def test_payload_type_takes_priority_over_event_name():
    out = infer(response(frames=[sse(terminal(), "error")]), stream=True)
    assert out.success


def test_reused_output_in_accuracy_mode():
    out = RequestOutput(perf_mode=False)
    for text, input_tokens in [("first", 3), ("retry", 2)]:
        usage = {"input_tokens": input_tokens, "output_tokens": 1}
        infer(response(frames=[sse(delta(text)), sse(terminal(usage=usage))]), stream=True, out=out)
        assert out.success and out.content == text
        assert (out.input_tokens, out.output_tokens) == (input_tokens, 1)
        assert out.time_points == [] and "stream_end_time" not in out.extra_perf_data


@pytest.mark.parametrize("pieces", [[], ["x"], ["a", "b"]])
def test_stream_reports_text_timestamps_and_terminal_time(pieces):
    events = [
        {"type": "response.created"},
        {"type": "response.in_progress"},
        {"type": "response.output_item.added"},
        delta(""),
        {"type": "response.output_text.done", "text": "ignored"},
    ]
    events.extend(map(delta, pieces))
    events.append(terminal(usage={"input_tokens": 5, "output_tokens": len(pieces)}))
    times = [0.0] + [0.2 * (i + 1) for i in range(len(pieces))]
    with patch("time.perf_counter", side_effect=times + [0.7]):
        out = infer(response(frames=list(map(sse, events))), stream=True)
    metrics = out.get_metrics()
    assert metrics["success"] and metrics["prediction"] == "".join(pieces)
    assert metrics["output_tokens"] == len(pieces)
    assert metrics["time_points"].tolist() == times
    assert metrics["extra_perf_data"]["stream_end_time"] == 0.7


@pytest.mark.parametrize(
    "event,detail",
    [
        (
            terminal("failed", error={"code": "server_error", "message": "boom"}),
            "Responses API stream ended with 'response.failed': code=server_error, message=boom",
        ),
        (
            {"type": "error", "error": {"code": "rate_limit", "message": "slow down"}},
            "Responses API error event: code=rate_limit, message=slow down",
        ),
        (
            {"type": "error", "code": "rate_limit", "message": "slow down", "param": None},
            "Responses API error event: code=rate_limit, message=slow down",
        ),
    ],
)
def test_explicit_stream_error_preserves_detail_and_stops(event, detail):
    frames = [sse(delta("partial")), sse(event), sse(delta("ignored"))]
    out, post = generate([response(frames=frames)], stream=True, retry=2)
    assert post.call_count == 1 and not out.success
    assert (out.content, out.error_info) == ("partial", detail)


@pytest.mark.parametrize("error,detail", [("bad", "bad"), (None, "no error details")])
def test_describe_error(error, detail):
    assert VLLMResponsesAPI._describe_error("x", {"status": "failed", "error": error}) == f"Responses API x: {detail}"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "status,reason,body,detail",
    [
        (
            400,
            "",
            {"error": {"code": "invalid_value", "message": "invalid limit", "param": "max_output_tokens"}},
            "Responses API HTTP 400: code=invalid_value, message=invalid limit, param=max_output_tokens",
        ),
        (503, "Service Unavailable", "x" * 1000, "HTTP 503 Service Unavailable: " + "x" * 512 + "..."),
        (500, "Internal Server Error", "", "HTTP 500 Internal Server Error"),
        (502, "", "upstream error", "HTTP 502: upstream error"),
    ],
)
def test_http_errors_are_reported_once(stream, status, reason, body, detail):
    out, post = generate([response(body, status=status, reason=reason)], stream=stream, retry=2)
    assert post.call_count == 1 and not out.success
    assert out.error_info == detail


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("raw", ["not json", "[]"])
def test_invalid_payload(stream, raw):
    out = RequestOutput()
    reply = response(raw, frames=[f"data: {raw}\n\n".encode()])
    with pytest.raises(AISBenchValueError):
        infer(reply, stream=stream, out=out)
    assert not out.success and "Unexpected response format" in out.error_info


@pytest.mark.parametrize(
    "frames,partial",
    [
        ([], ""),
        ([sse(delta("a")), sse(delta("b"))], "ab"),
        ([b": keep-alive\n\n", b"id: 42\n\n", sse(delta("x")), b"data: [DONE]\n\n", sse(delta("ignored"))], "x"),
    ],
)
def test_stream_without_terminal_is_retryable(frames, partial):
    out = RequestOutput()
    with pytest.raises(ConnectionError, match="closed before a terminal event"):
        infer(response(frames=frames), stream=True, out=out)
    assert not out.success and out.content == partial


def test_retry_discards_partial_output_and_anomaly_data():
    abandoned = dict(delta("abandoned"), token_ids=[99], topk_logprobs=[{}])
    replies = [
        response(frames=[sse(abandoned)]),
        response(frames=[sse(delta("final")), sse(terminal(usage={"input_tokens": 2, "output_tokens": 1}))]),
    ]
    out, post = generate(replies, stream=True, retry=2, generation_kwargs={"response_anomaly_enabled": True})
    assert post.call_count == 2 and out.success
    assert (out.content, out.error_info) == ("final", "")
    assert (out.input_tokens, out.output_tokens) == (2, 1)
    assert len(out.time_points) == 2 and "response_anomaly_payload" not in out.extra_details_data


@pytest.mark.parametrize("transport", [False, True])
def test_generate_exhausts_retry_budget(transport):
    attempts = 3 if transport else 2
    failure = aiohttp.ClientConnectionError("connection reset") if transport else response(frames=[])
    out, post = generate([failure] * attempts, stream=not transport, retry=attempts)
    assert not out.success and post.call_count == attempts
    assert ("ClientConnectionError" if transport else "closed before a terminal event") in out.error_info


@pytest.mark.parametrize("stream", [False, True])
def test_generate_posts_request_and_reports_metrics(stream):
    usage = {"input_tokens": 3, "output_tokens": 2}
    frames = [sse(delta("fi")), sse(delta("nal")), sse(terminal(usage=usage))]
    reply = response(text_response("final", usage=usage), frames=frames)
    out, post = generate([reply], stream=stream, api_key="sk-test")
    post.assert_called_once_with(
        url="http://localhost:8080/v1/responses",
        json={
            "input": [{"role": "user", "content": "hi"}],
            "max_output_tokens": 30,
            "model": "test-model-name",
            "stream": stream,
        },
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-test"},
    )
    metrics = out.get_metrics()
    assert metrics["success"] and metrics["prediction"] == "final"
    assert metrics["output_tokens"] == 2
    assert len(metrics["time_points"]) == (3 if stream else 2)
