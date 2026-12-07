import json
import unittest
from unittest.mock import MagicMock, patch

import aiohttp

from ais_bench.benchmark.models import VLLMResponsesAPI
from ais_bench.benchmark.models.api_models import base_api
from ais_bench.benchmark.models.output import RequestOutput
from ais_bench.benchmark.utils.logging.exceptions import AISBenchValueError


def sse(obj, event=False):
    """Encode one SSE frame; ``event=True`` prepends the ``event:`` line OpenAI sends."""
    frame = b"event: " + obj["type"].encode("utf-8") + b"\n" if event else b""
    return frame + b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n"


def delta(text):
    return {"type": "response.output_text.delta", "delta": text}


def completed(input_tokens=10, output_tokens=3):
    return {
        "type": "response.completed",
        "response": {
            "status": "completed",
            "error": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    }


def incomplete(output_tokens=100):
    return {
        "type": "response.incomplete",
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 10, "output_tokens": output_tokens},
        },
    }


def non_stream_response(text="Hello", status="completed", usage=None, extra_output=None):
    body = {
        "id": "resp_1",
        "status": status,
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
    }
    if extra_output:
        body["output"].extend(extra_output)
    if usage is not None:
        body["usage"] = usage
    return body


def make_model(**overrides):
    kwargs = {
        "path": "test-model",
        "model": "test-model-name",
        "stream": False,
        "max_out_len": 100,
        "retry": 1,
        "host_ip": "localhost",
        "host_port": 8080,
        "enable_ssl": False,
        "verbose": False,
        "generation_kwargs": {},
    }
    kwargs.update(overrides)
    model_path_patch = patch.object(base_api.BaseAPIModel, "_get_service_model_path", return_value="mocked-model-path")
    url_patch = patch.object(VLLMResponsesAPI, "_get_url", return_value="http://localhost:8080/v1/responses")
    with model_path_patch, url_patch:
        return VLLMResponsesAPI(**kwargs)


class FakeContent:
    """Minimal async-iterable standing in for ``aiohttp.StreamReader``."""

    def __init__(self, frames):
        self._frames = list(frames)

    def __aiter__(self):
        async def gen():
            for frame in self._frames:
                yield frame

        return gen()


class FakeResponse:
    """Minimal async-context-manager standing in for ``aiohttp.ClientResponse``."""

    def __init__(self, frames=None, text=None, status=200, reason=""):
        self.status = status
        self.reason = reason
        self.content = FakeContent(frames or [])
        self._text = text

    async def text(self, *, errors="strict"):
        return self._text or ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    """Stands in for ``aiohttp.ClientSession``; records ``post`` calls."""

    def __init__(self, response):
        self._response = response
        self.calls = []

    def post(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def stream_session(frames, status=200, reason=""):
    """FakeSession whose next POST answers with ``frames`` as the SSE stream."""
    return FakeSession(FakeResponse(frames=frames, status=status, reason=reason))


class TestVLLMResponsesAPIInit(unittest.TestCase):
    def test_init_defaults_and_url(self):
        model = make_model()
        self.assertTrue(model.is_api)
        self.assertTrue(model.is_chat_api)
        self.assertFalse(model.stream)
        self.assertEqual(model.max_out_len, 100)
        self.assertEqual(model.retry, 1)
        self.assertEqual(model.url, "http://localhost:8080/v1/responses")
        self.assertEqual(model.headers, {"Content-Type": "application/json"})

    def test_get_url_joins_base_url(self):
        model = make_model()
        with patch.object(model, "base_url", "http://127.0.0.1:8000/"):
            self.assertEqual(model._get_url(), "http://127.0.0.1:8000/v1/responses")
        with patch.object(model, "base_url", "http://127.0.0.1:8000/api/v1/"):
            self.assertEqual(model._get_url(), "http://127.0.0.1:8000/api/v1/v1/responses")

    def test_model_autodetected_when_empty(self):
        self.assertEqual(make_model(model="").model, "mocked-model-path")

    def test_api_key_sets_authorization_header(self):
        self.assertEqual(make_model(api_key="sk-test").headers["Authorization"], "Bearer sk-test")

    def test_custom_meta_template_is_kept(self):
        tpl = {"round": [{"role": "HUMAN", "api_role": "HUMAN"}]}
        self.assertIs(make_model(meta_template=tpl).meta_template, tpl)


class TestVLLMResponsesAPIRequestBody(unittest.IsolatedAsyncioTestCase):
    async def test_plain_string_input(self):
        model = make_model()
        out = RequestOutput()
        body = await model.get_request_body("hello", 50, out)
        self.assertEqual(body["input"], [{"role": "user", "content": "hello"}])
        self.assertEqual(body["model"], "test-model-name")
        self.assertEqual(body["max_output_tokens"], 50)
        self.assertFalse(body["stream"])
        self.assertEqual(out.input, body["input"])

    async def test_stream_request_body(self):
        body = await make_model(stream=True).get_request_body("hi", 20, RequestOutput())
        self.assertTrue(body["stream"])
        # ``usage`` always comes with the terminal event, so the Chat-Completions-only
        # ``stream_options`` (rejected by OpenAI as an unknown parameter) is not sent.
        self.assertNotIn("stream_options", body)

    async def test_zero_max_out_len_returns_empty(self):
        body = await make_model().get_request_body("hello", 0, RequestOutput())
        self.assertEqual(body, "")

    async def test_multi_turn_list_input_with_role_mapping(self):
        prompt = [
            {"role": "SYSTEM", "prompt": "be brief"},
            {"role": "HUMAN", "prompt": "hi"},
            {"role": "BOT", "prompt": "hello"},
            {"role": "HUMAN", "prompt": "bye"},
        ]
        body = await make_model().get_request_body(prompt, 20, RequestOutput())
        self.assertEqual(
            body["input"],
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "bye"},
            ],
        )

    async def test_extra_keys_preserved_on_input_items(self):
        prompt = [{"role": "HUMAN", "prompt": "hi", "custom": 1}]
        body = await make_model().get_request_body(prompt, 20, RequestOutput())
        self.assertEqual(body["input"], [{"role": "user", "content": "hi", "custom": 1}])

    async def test_unknown_role_passed_through(self):
        body = await make_model().get_request_body([{"role": "developer", "prompt": "x"}], 20, RequestOutput())
        self.assertEqual(body["input"][0]["role"], "developer")

    async def test_tool_role_raises_value_error(self):
        """Chat-Completions ``role="tool"`` is invalid in Responses API ``input``."""
        prompt = [{"role": "HUMAN", "prompt": "hi"}, {"role": "TOOL", "prompt": "42"}]
        with self.assertRaises(AISBenchValueError):
            await make_model().get_request_body(prompt, 20, RequestOutput())

    async def test_generation_kwargs_merged(self):
        model = make_model(generation_kwargs={"temperature": 0.3, "top_p": 0.9})
        body = await model.get_request_body("hi", 20, RequestOutput())
        self.assertEqual(body["temperature"], 0.3)
        self.assertEqual(body["top_p"], 0.9)


class TestVLLMResponsesAPITextResponse(unittest.IsolatedAsyncioTestCase):
    async def test_parse_text_response_basic(self):
        model = make_model()
        out = RequestOutput()
        usage = {"input_tokens": 7, "output_tokens": 2}
        await model.parse_text_response(non_stream_response("Hi there", usage=usage), out)
        self.assertEqual(out.content, "Hi there")
        self.assertEqual((out.input_tokens, out.output_tokens), (7, 2))

    async def test_parse_text_response_skips_non_message_items(self):
        model = make_model()
        out = RequestOutput()
        extra_output = [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking..."}]},
            {"type": "function_call", "name": "f", "arguments": "{}"},
        ]
        await model.parse_text_response(non_stream_response("answer", extra_output=extra_output), out)
        self.assertEqual(out.content, "answer")

    async def test_parse_text_response_skips_non_text_parts(self):
        model = make_model()
        out = RequestOutput()
        body = {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "refusal", "refusal": "no"},
                        {"type": "output_text", "text": "yes"},
                    ],
                }
            ],
        }
        await model.parse_text_response(body, out)
        self.assertEqual(out.content, "yes")

    async def test_parse_text_response_concatenates_multiple_messages(self):
        model = make_model()
        out = RequestOutput()
        extra_output = [{"type": "message", "content": [{"type": "output_text", "text": "b"}]}]
        await model.parse_text_response(non_stream_response("a", extra_output=extra_output), out)
        self.assertEqual(out.content, "ab")
        # No ``usage`` in the response: token counts are None so the summarizer
        # falls back to tokenising the prediction.
        self.assertEqual((out.input_tokens, out.output_tokens), (None, None))

    def text_model(self, body_text, status=200, reason=""):
        """Model whose next POST returns ``body_text`` as a non-stream response."""
        model = make_model()
        model.session = FakeSession(FakeResponse(text=body_text, status=status, reason=reason))
        return model

    async def test_text_infer_success(self):
        usage = {"input_tokens": 1, "output_tokens": 1}
        model = self.text_model(json.dumps(non_stream_response("ok", usage=usage)))
        out = RequestOutput(perf_mode=True)
        await model.text_infer({"input": "x"}, out)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "ok")
        self.assertEqual(len(out.time_points), 2)

    async def test_text_infer_http_error(self):
        body = {"error": {"code": "invalid_value", "message": "invalid limit", "param": "max_output_tokens"}}
        out = RequestOutput()
        await self.text_model(json.dumps(body), status=400).text_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertEqual(
            out.error_info,
            "Responses API HTTP 400: code=invalid_value, message=invalid limit, param=max_output_tokens",
        )

    async def test_text_infer_invalid_json(self):
        out = RequestOutput()
        with self.assertRaises(AISBenchValueError):
            await self.text_model("not json").text_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertIn("Unexpected response format", out.error_info)

    async def test_text_infer_incomplete_is_success(self):
        """``max_output_tokens`` reached is a normal end, like ``finish_reason=length``."""
        usage = {"input_tokens": 1, "output_tokens": 100}
        body = non_stream_response("partial", status="incomplete", usage=usage)
        body["incomplete_details"] = {"reason": "max_output_tokens"}
        out = RequestOutput()
        await self.text_model(json.dumps(body)).text_infer({"input": "x"}, out)
        self.assertTrue(out.success)
        self.assertEqual((out.content, out.output_tokens), ("partial", 100))

    async def test_text_infer_status_failed_is_failure(self):
        body = non_stream_response(status="failed")
        body["error"] = {"code": "server_error", "message": "boom"}
        out = RequestOutput()
        await self.text_model(json.dumps(body)).text_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertIn("status 'failed'", out.error_info)
        self.assertIn("code=server_error, message=boom", out.error_info)

    async def test_text_infer_error_object_is_failure(self):
        """A 200 response that carries an ``error`` object is not a success either."""
        body = non_stream_response()
        body["error"] = {"message": "boom"}
        out = RequestOutput()
        await self.text_model(json.dumps(body)).text_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertIn("message=boom", out.error_info)

    async def test_text_infer_rejects_unsuccessful_or_missing_status(self):
        for status in ("cancelled", "in_progress", "unknown", None):
            with self.subTest(status=status):
                body = non_stream_response(status=status)
                if status is None:
                    del body["status"]
                out = RequestOutput()
                await self.text_model(json.dumps(body)).text_infer({"input": "x"}, out)
                self.assertFalse(out.success)
                self.assertIn(f"status '{status}'", out.error_info)

    async def test_parse_usage_missing_sets_none(self):
        """Missing / empty ``usage`` reports None so the summarizer tokenises the prediction."""
        model = make_model()
        for usage in [None, {}]:
            with self.subTest(usage=usage):
                out = RequestOutput()
                body = non_stream_response("hi", status="completed", usage=usage)
                if usage is not None:
                    body["usage"] = usage
                await model.parse_text_response(body, out)
                self.assertEqual((out.input_tokens, out.output_tokens), (None, None))

    async def test_parse_usage_partial_dict_defaults_missing_keys(self):
        out = RequestOutput()
        await make_model().parse_text_response(
            non_stream_response("hi", status="completed", usage={"input_tokens": 5}), out
        )
        self.assertEqual((out.input_tokens, out.output_tokens), (5, 0))

    async def test_parse_text_response_null_output(self):
        """``"output": null`` must not raise; content simply stays empty."""
        body = {"status": "completed", "output": None}
        out = RequestOutput()
        await make_model().parse_text_response(body, out)
        self.assertEqual(out.content, "")
        self.assertEqual((out.input_tokens, out.output_tokens), (None, None))

    async def test_parse_text_response_null_content(self):
        """``"content": null`` on a message item must not raise."""
        body = {"status": "completed", "output": [{"type": "message", "content": None}]}
        out = RequestOutput()
        await make_model().parse_text_response(body, out)
        self.assertEqual(out.content, "")

    async def test_parse_text_response_non_dict_output_items(self):
        """Non-dict items in ``output`` (e.g. raw strings) are skipped, not indexed."""
        body = non_stream_response("x")
        body["output"].insert(0, "noise")
        out = RequestOutput()
        await make_model().parse_text_response(body, out)
        self.assertEqual(out.content, "x")

    async def test_parse_text_response_content_non_list(self):
        """``content`` that is not a list is skipped instead of being iterated."""
        body = {"status": "completed", "output": [{"type": "message", "content": "plain"}]}
        out = RequestOutput()
        await make_model().parse_text_response(body, out)
        self.assertEqual(out.content, "")

    async def test_text_infer_failed_with_null_output_is_failure(self):
        """A failed response with ``"output": null`` reports the server error, no TypeError."""
        body = non_stream_response(status="failed")
        body["output"] = None
        body["error"] = {"code": "server_error", "message": "boom"}
        out = RequestOutput()
        await self.text_model(json.dumps(body)).text_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertIn("code=server_error, message=boom", out.error_info)

    async def test_text_infer_resets_pre_populated_output(self):
        """Re-entry must drop text/error/tokens of a partial previous attempt."""
        usage = {"input_tokens": 1, "output_tokens": 1}
        model = self.text_model(json.dumps(non_stream_response("fresh", usage=usage)))
        out = RequestOutput()
        out.content = "stale"
        out.error_info = "stale error"
        out.input_tokens = 7
        out.output_tokens = 7
        await model.text_infer({"input": "x"}, out)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "fresh")
        self.assertEqual(out.error_info, "")
        self.assertEqual((out.input_tokens, out.output_tokens), (1, 1))


class TestVLLMResponsesAPIStreamResponse(unittest.IsolatedAsyncioTestCase):
    async def test_parse_stream_response_text_delta(self):
        out = RequestOutput()
        self.assertTrue(await make_model(stream=True).parse_stream_response(delta("Hel"), out))
        self.assertEqual(out.content, "Hel")

    async def test_parse_stream_response_null_response(self):
        """``response: null`` on a terminal event must not raise; tokens stay None."""
        out = RequestOutput()
        model = make_model(stream=True)
        self.assertFalse(await model.parse_stream_response({"type": "response.completed", "response": None}, out))
        self.assertEqual((out.input_tokens, out.output_tokens), (None, None))

    async def test_parse_stream_response_empty_delta_not_text(self):
        out = RequestOutput()
        self.assertFalse(await make_model(stream=True).parse_stream_response(delta(""), out))
        self.assertEqual(out.content, "")

    async def test_parse_stream_response_ignores_lifecycle_events(self):
        model = make_model(stream=True)
        out = RequestOutput()
        for event in [
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.in_progress"},
            {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message"}},
            {"type": "response.content_part.added", "part": {"type": "output_text", "text": ""}},
            {"type": "response.output_text.done", "text": "Hello"},
            {"type": "response.content_part.done"},
            {"type": "response.output_item.done"},
        ]:
            self.assertFalse(await model.parse_stream_response(event, out))
        self.assertEqual(out.content, "")

    async def test_parse_stream_response_completed_parses_usage(self):
        out = RequestOutput()
        model = make_model(stream=True)
        self.assertFalse(await model.parse_stream_response(completed(11, 4), out))
        self.assertEqual((out.input_tokens, out.output_tokens), (11, 4))

    async def test_parse_stream_response_incomplete_parses_usage(self):
        out = RequestOutput()
        model = make_model(stream=True)
        self.assertFalse(await model.parse_stream_response(incomplete(100), out))
        self.assertEqual((out.input_tokens, out.output_tokens), (10, 100))
        self.assertEqual(out.error_info, "")

    async def test_parse_stream_response_failed_sets_error(self):
        response = {"status": "failed", "error": {"code": "server_error", "message": "boom"}}
        out = RequestOutput()
        await make_model(stream=True).parse_stream_response({"type": "response.failed", "response": response}, out)
        self.assertIn("stream ended with 'response.failed'", out.error_info)
        self.assertIn("code=server_error, message=boom", out.error_info)

    async def test_parse_stream_response_error_event_nested(self):
        event = {"type": "error", "error": {"code": "rate_limit", "message": "slow down"}}
        out = RequestOutput()
        await make_model(stream=True).parse_stream_response(event, out)
        self.assertEqual(out.error_info, "Responses API error event: code=rate_limit, message=slow down")

    async def test_parse_stream_response_error_event_official_layout(self):
        """OpenAI puts ``code`` / ``message`` at the top level of the ``error`` event."""
        event = {"type": "error", "code": "rate_limit_exceeded", "message": "slow down", "param": None}
        out = RequestOutput()
        await make_model(stream=True).parse_stream_response(event, out)
        self.assertEqual(out.error_info, "Responses API error event: code=rate_limit_exceeded, message=slow down")

    async def test_describe_error_variants(self):
        describe = VLLMResponsesAPI._describe_error
        self.assertEqual(describe("x", {"error": "bad"}), "Responses API x: bad")
        # ``error`` is null: no error code is fabricated.
        self.assertEqual(describe("x", {"status": "failed", "error": None}), "Responses API x: no error details")

    async def test_parse_sse_frame_extracts_event_and_joins_data_lines(self):
        frame = b'id: 1\nevent: response.created\ndata: {"type":\ndata: "response.created"}'
        parse = VLLMResponsesAPI._parse_sse_frame
        self.assertEqual(parse(frame), ("response.created", '{"type":\n"response.created"}'))
        self.assertEqual(parse(b"event: response.created"), ("response.created", None))


class TestVLLMResponsesAPIStreamInfer(unittest.IsolatedAsyncioTestCase):
    async def run_stream(self, frames, status=200, reason="", perf_mode=False):
        model = make_model(stream=True)
        model.session = stream_session(frames, status=status, reason=reason)
        out = RequestOutput(perf_mode=perf_mode)
        await model.stream_infer({"input": "x"}, out)
        return model, out

    async def test_stream_infer_success(self):
        """OpenAI layout: every frame carries an ``event:`` line before ``data:``."""
        events = [{"type": "response.created"}, delta("Hel"), delta("lo"), completed(5, 2)]
        _, out = await self.run_stream([sse(event, event=True) for event in events])
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Hello")
        self.assertEqual((out.input_tokens, out.output_tokens), (5, 2))

    async def test_stream_infer_uses_event_name_when_type_is_absent(self):
        frames = [
            b'event: response.output_text.delta\ndata: {"delta": "Hi"}\n\n',
            b'event: response.completed\ndata: {"response": {"usage": {"input_tokens": 5, "output_tokens": 1}}}\n\n',
        ]
        _, out = await self.run_stream(frames)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Hi")
        self.assertEqual((out.input_tokens, out.output_tokens), (5, 1))

    async def test_stream_infer_prefers_payload_type(self):
        frame = b'event: error\ndata: {"type": "response.completed"}\n\n'
        _, out = await self.run_stream([frame])
        self.assertTrue(out.success)

    async def test_stream_infer_event_only_frames(self):
        """vLLM layout: the ``event:`` line is sent as a frame of its own after ``data:``."""
        frames = []
        for event in [{"type": "response.created"}, delta("Hel"), delta("lo"), completed()]:
            frames += [sse(event), b"event: " + event["type"].encode("utf-8") + b"\n\n"]
        frames[-2] = sse({"type": "response.completed", "response": {"status": "completed"}})
        _, out = await self.run_stream(frames)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Hello")
        # No ``usage`` on completion -> tokens are None so the summarizer
        # falls back to the tokenizer.
        self.assertEqual((out.input_tokens, out.output_tokens), (None, None))

    async def test_stream_infer_multiline_data(self):
        """SSE allows the payload to span several ``data:`` lines."""
        frames = [
            b'data: {"type": "response.output_text.delta",\ndata: "delta": "Hel"}\n\n',
            sse(completed(1, 1)),
        ]
        _, out = await self.run_stream(frames)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Hel")

    async def test_time_points_on_text_events(self):
        """TTFT is the first *text* event, not the first SSE event; empty deltas do not count."""
        events = [
            {"type": "response.created"},
            {"type": "response.in_progress"},
            {"type": "response.output_item.added"},
            delta(""),
            delta("a"),
            {"type": "response.output_text.done", "text": "a"},
            delta("b"),
            completed(1, 2),
        ]
        _, out = await self.run_stream([sse(event) for event in events], perf_mode=True)
        # [0]=request start, one per non-empty text delta. The terminal event
        # adds no point when text points exist, so the text-less tail between
        # the last delta and the control frame is never turned into an ITL
        # sample. Lifecycle events add nothing.
        self.assertEqual(len(out.time_points), 3)
        self.assertTrue(out.success)

    async def test_time_points_single_token_has_no_itl_tail(self):
        """A one-token stream keeps exactly [start, first-token]: no extra ITL sample."""
        with patch("time.perf_counter", side_effect=[0.0, 0.2, 0.7]):
            _, out = await self.run_stream([sse(delta("x")), sse(completed(1, 1))], perf_mode=True)
        self.assertTrue(out.success)
        self.assertEqual(out.time_points, [0.0, 0.2])
        self.assertEqual(out.extra_perf_data["stream_end_time"], 0.7)

    async def test_time_points_textless_completion(self):
        with patch("time.perf_counter", side_effect=[0.0, 0.7]):
            _, out = await self.run_stream([sse(completed(5, 0))], perf_mode=True)
        metrics = out.get_metrics()
        self.assertTrue(metrics["success"])
        self.assertEqual(metrics["prediction"], "")
        self.assertEqual(metrics["time_points"].tolist(), [0.0])
        self.assertEqual(metrics["extra_perf_data"]["stream_end_time"], 0.7)

    async def test_output_state_reset_on_stream_infer(self):
        """A retry re-enters the same ``output``: a fresh attempt starts from empty state."""
        model = make_model(stream=True)
        # First attempt succeeds partially and leaves state behind.
        model.session = stream_session([sse(delta("first")), sse(completed(3, 1))])
        out = RequestOutput()
        await model.stream_infer({"input": "x"}, out)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "first")
        self.assertEqual((out.input_tokens, out.output_tokens), (3, 1))
        # Retry on the same ``output`` must not append to the stale text/tokens.
        model.session = stream_session([sse(delta("retry")), sse(completed(2, 1))])
        await model.stream_infer({"input": "x"}, out)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "retry")
        self.assertEqual((out.input_tokens, out.output_tokens), (2, 1))

    async def test_stream_infer_resets_pre_populated_output(self):
        model = make_model(stream=True)
        model.session = stream_session([sse(delta("good")), sse(completed(2, 1))])
        out = RequestOutput()
        out.content = "stale"
        out.error_info = "stale error"
        out.input_tokens = 7
        out.output_tokens = 7
        await model.stream_infer({"input": "x"}, out)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "good")
        self.assertEqual(out.error_info, "")
        self.assertEqual((out.input_tokens, out.output_tokens), (2, 1))

    async def test_stream_infer_incomplete_is_success(self):
        _, out = await self.run_stream([sse(delta("trunc")), sse(incomplete(100))])
        self.assertTrue(out.success)
        self.assertEqual((out.content, out.output_tokens), ("trunc", 100))

    async def test_stream_infer_failed_event(self):
        frames = [
            sse(delta("partial")),
            sse({"type": "response.failed", "response": {"status": "failed", "error": {"code": "server_error"}}}),
            sse(delta("never reached")),
        ]
        _, out = await self.run_stream(frames)
        self.assertFalse(out.success)
        self.assertIn("response.failed", out.error_info)
        self.assertEqual(out.content, "partial")

    async def test_stream_infer_error_event(self):
        frames = [
            sse({"type": "error", "code": "rate_limit", "message": "slow down"}),
            sse(delta("never reached")),
        ]
        _, out = await self.run_stream(frames)
        self.assertFalse(out.success)
        self.assertIn("code=rate_limit, message=slow down", out.error_info)

    async def test_stream_infer_closes_without_terminal_event(self):
        for frames in [[], [sse(delta("a")), sse(delta("b"))]]:
            with self.subTest(frames=frames):
                with self.assertRaisesRegex(ConnectionError, "closed before a terminal event"):
                    await self.run_stream(frames)

    async def test_stream_infer_http_error(self):
        body = "upstream unavailable " + "x" * 1000
        model = make_model(stream=True)
        model.session = FakeSession(FakeResponse(text=body, status=503, reason="Service Unavailable"))
        out = RequestOutput()
        await model.stream_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertEqual(out.error_info, "HTTP 503 Service Unavailable: " + body[:512] + "...")

    async def test_stream_infer_invalid_json(self):
        model = make_model(stream=True)
        model.session = stream_session([b"data: {not json\n\n"])
        out = RequestOutput()
        with self.assertRaises(AISBenchValueError):
            await model.stream_infer({"input": "x"}, out)
        self.assertFalse(out.success)
        self.assertIn("Unexpected response format", out.error_info)

    async def test_stream_infer_skips_comments_ids_and_done(self):
        frames = [
            b": keep-alive\n\n",
            b"id: 42\n\n",
            sse(delta("x")),
            b"data: [DONE]\n\n",
            sse(delta("ignored")),
        ]
        model = make_model(stream=True)
        model.session = stream_session(frames)
        out = RequestOutput()
        with self.assertRaisesRegex(ConnectionError, "closed before a terminal event"):
            await model.stream_infer({"input": "x"}, out)
        self.assertEqual(out.content, "x")

    async def test_stream_infer_split_frames_across_chunks(self):
        """iter_lines must reassemble an SSE frame split across TCP chunks."""
        full = sse(delta("Hello")) + sse(completed(1, 1))
        _, out = await self.run_stream([full[:12], full[12:30], full[30:]])
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Hello")

    async def test_stream_infer_uses_request_url_and_headers(self):
        model = make_model(stream=True, api_key="sk-test")
        session = stream_session([sse(delta("x")), sse(completed(1, 1))])
        model.session = session
        await model.stream_infer({"input": "x"}, RequestOutput())
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(session.calls[0]["url"], "http://localhost:8080/v1/responses")
        self.assertEqual(session.calls[0]["json"], {"input": "x"})
        self.assertEqual(
            session.calls[0]["headers"],
            {"Content-Type": "application/json", "Authorization": "Bearer sk-test"},
        )


class TestVLLMResponsesAPIGenerate(unittest.IsolatedAsyncioTestCase):
    async def test_generate_retries_truncated_stream(self):
        abandoned = dict(delta("abandoned"), token_ids=[99], topk_logprobs=[{}])
        session = MagicMock()
        session.post.side_effect = [
            FakeResponse(frames=[sse(abandoned)]),
            FakeResponse(frames=[sse(delta("final")), sse(completed(2, 1))]),
        ]
        out = RequestOutput(perf_mode=True)
        model = make_model(stream=True, retry=2, generation_kwargs={"response_anomaly_enabled": True})
        await model.generate("hi", 30, out, session=session)
        self.assertEqual(session.post.call_count, 2)
        self.assertTrue(out.success)
        self.assertEqual((out.content, out.error_info), ("final", ""))
        self.assertEqual((out.input_tokens, out.output_tokens), (2, 1))
        self.assertEqual(len(out.time_points), 2)
        self.assertNotIn("response_anomaly_payload", out.extra_details_data)

    async def test_generate_reports_truncation_after_last_attempt(self):
        session = stream_session([])
        out = RequestOutput()
        await make_model(stream=True, retry=2).generate("hi", 30, out, session=session)
        self.assertEqual(len(session.calls), 2)
        self.assertFalse(out.success)
        self.assertIn("closed before a terminal event", out.error_info)

    async def test_generate_does_not_retry_explicit_stream_errors(self):
        for event_type in ("response.failed", "error"):
            with self.subTest(event_type=event_type):
                session = stream_session([sse({"type": event_type})])
                out = RequestOutput()
                await make_model(stream=True, retry=2).generate("hi", 30, out, session=session)
                self.assertEqual(len(session.calls), 1)
                self.assertFalse(out.success)
                self.assertIn(event_type, out.error_info)

    async def test_generate_text_end_to_end_with_session(self):
        usage = {"input_tokens": 3, "output_tokens": 2}
        body = json.dumps(non_stream_response("final", usage=usage))
        session = FakeSession(FakeResponse(text=body))
        out = RequestOutput()
        result = await make_model().generate("hi", 30, out, session=session)
        self.assertIs(result, out)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "final")
        request = session.calls[0]["json"]
        self.assertEqual(request["input"], [{"role": "user", "content": "hi"}])
        self.assertEqual(request["max_output_tokens"], 30)

    async def test_generate_stream_end_to_end(self):
        session = stream_session([sse(delta("Hi")), sse(completed(2, 1))])
        out = RequestOutput()
        await make_model(stream=True).generate("hi", 30, out, session=session)
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Hi")
        self.assertTrue(session.calls[0]["json"]["stream"])

    async def test_generate_http_error_is_not_retried(self):
        """HTTP-level failures are recorded (not raised), so the base retry loop stops after one attempt."""
        session = FakeSession(FakeResponse(text=None, status=500, reason="Internal Server Error"))
        out = RequestOutput()
        await make_model(retry=2).generate("hi", 30, out, session=session)
        self.assertFalse(out.success)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(out.error_info, "HTTP 500 Internal Server Error")

    async def test_generate_retries_on_transport_error(self):
        """Exceptions (unlike HTTP status failures) propagate to the base class and are retried."""
        session = MagicMock()
        session.post.side_effect = aiohttp.ClientConnectionError("connection reset")
        out = RequestOutput()
        await make_model(retry=3).generate("hi", 30, out, session=session)
        self.assertFalse(out.success)
        self.assertEqual(session.post.call_count, 3)
        self.assertIn("ClientConnectionError", out.error_info)

    async def test_get_metrics_through_pipeline(self):
        """Output.get_metrics keeps time_points for the summarizer."""
        session = stream_session([sse(delta("a")), sse(delta("b")), sse(completed(1, 2))])
        out = RequestOutput(perf_mode=True)
        await make_model(stream=True).generate("hi", 30, out, session=session)
        metrics = out.get_metrics()
        self.assertTrue(metrics["success"])
        self.assertEqual(metrics["output_tokens"], 2)
        self.assertGreaterEqual(len(metrics["time_points"]), 3)


if __name__ == "__main__":
    unittest.main()
