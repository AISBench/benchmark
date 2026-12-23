import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import aiohttp

from ais_bench.benchmark.configs.models.vllm_api.vllm_api_mmmu_pro_kvv import models
from ais_bench.benchmark.datasets.mmmu_pro_kvv import MMMUProKVVEvaluator, _KVVOutputHandler
from ais_bench.benchmark.models.output import RequestOutput


def event(text, **delta):
    return "data: " + json.dumps({"choices": [{"delta": dict(content=text, **delta)}]})


DONE = "data: [DONE]"


@asynccontextmanager
async def response(*events, status=200, body=None, raw_text=None):
    async def stream():
        for item in events:
            if isinstance(item, BaseException):
                raise item
            yield (item + "\r\n\r\n").encode()

    text = json.dumps(body) if raw_text is None else raw_text
    yield Mock(status=status, content=stream(), text=AsyncMock(return_value=text))


class TestMMMUProKVVChat(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        cfg = models[0]
        self.client = cfg["type"](model="offline", stream=cfg["stream"], retry=cfg["retry"])
        self.session = Mock()
        self.output = RequestOutput(False)
        self.output.uuid = "sample-uuid"
        self.output.data_id = 12
        sleep = patch("asyncio.sleep", new_callable=AsyncMock)
        self.delay = sleep.start()
        self.addCleanup(sleep.stop)

    async def run_request(self, *replies):
        self.session.post.side_effect = replies
        await self.client.generate("question", 128, self.output, session=self.session)
        return self.output

    async def test_interrupted_attempt_does_not_change_answer(self):
        first = response(
            event("(A) ", reasoning_content="wrong draft"),
            'data: {"choices":[],"usage":{"prompt_tokens":17,"completion_tokens":23}}',
            aiohttp.ClientPayloadError("truncated"),
        )
        out = await self.run_request(first, response(event("J ", reasoning_content="new draft"), DONE))
        self.assertTrue(out.success)
        self.assertEqual((out.content, out.reasoning_content), ("J ", "new draft"))
        self.assertEqual((out.input_tokens, out.output_tokens), (0, 0))
        self.assertEqual((out.uuid, out.data_id, out.error_info), ("sample-uuid", 12, ""))
        row = _KVVOutputHandler().get_prediction_result(out)
        self.assertEqual(row["kvv_request"]["attempts"], 2)
        ref = {"id": "test", "options": list(range(10)), "answer": "J"}
        score = MMMUProKVVEvaluator().score([row["prediction"]], [ref], content=[row["content"]])
        self.assertEqual(score["kvv_accuracy"], 1.0)

    async def test_clean_eof_without_finish_markers_preserves_answer(self):
        out = await self.run_request(
            response(event("Answer: B"), 'data: {"choices":[],"usage":{"completion_tokens":3}}'),
            response(event("Answer: A"), DONE),
        )
        self.assertTrue(out.success)
        self.assertEqual((out.content, out.output_tokens), ("Answer: B", 3))
        self.session.post.assert_called_once()
        self.delay.assert_not_awaited()
        ref = {"id": "test", "options": ["red", "green"], "answer": "B"}
        result = MMMUProKVVEvaluator().score([out.content], [ref], success=[out.success])
        self.assertEqual((result["scored"], result["kvv_accuracy"]), (1, 1.0))

    async def test_malformed_frame_and_stream_error_are_retried(self):
        out = await self.run_request(
            response(event("(B)"), "data: {bad json"),
            response('data: {"error":{"message":"server error"}}', DONE),
            response(event("(C)"), aiohttp.ClientPayloadError("truncated")),
            response("event: message\r\n" + event("D "), DONE),
        )
        self.assertTrue(out.success)
        self.assertEqual(out.content, "D ")
        self.assertEqual(self.session.post.call_count, 4)

    async def test_rate_limit_and_server_error_recover(self):
        out = await self.run_request(response(status=429), response(status=500), response(event("Answer: C"), DONE))
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Answer: C")
        self.assertEqual(self.session.post.call_count, 3)
        self.assertEqual(self.delay.await_count, 2)
        self.assertEqual(out.extra_details_data["kvv_request"]["retry_errors"], ["HTTP 429", "HTTP 500"])

    async def test_exhausted_http_error_is_not_an_empty_answer(self):
        errors = [response(status=400, body={"error": {"code": "bad_request"}}) for _ in range(4)]
        out = await self.run_request(*errors)
        self.assertFalse(out.success)
        self.assertIn("400", out.error_info)
        self.assertEqual(self.session.post.call_count, 4)
        self.assertEqual(self.delay.await_count, 3)

    async def test_zero_retry_still_sends_one_request(self):
        self.client.retry = 0
        out = await self.run_request(response(status=503))
        self.assertFalse(out.success)
        self.assertIn("503", out.error_info)
        self.assertEqual(self.session.post.call_count, 1)
        self.delay.assert_not_awaited()

    async def test_cancellation_does_not_retry(self):
        with self.assertRaises(asyncio.CancelledError):
            await self.run_request(response(event("(C)"), asyncio.CancelledError()))
        self.assertEqual(self.output.content, "")
        self.assertFalse(self.output.success)
        self.assertEqual(self.session.post.call_count, 1)

    async def test_invalid_chunk_does_not_abort_worker(self):
        out = await self.run_request(
            response('data: {"choices":[{"delta":{"content":["bad"]}}]}'),
            response('data: {"choices":[],"usage":"bad"}'),
            response(event("A"), 'data: {"usage":{"completion_tokens":1}}', DONE),
        )
        self.assertTrue(out.success)
        self.assertEqual((out.content, out.output_tokens), ("A", 1))

    async def test_no_partial_output_after_exhaustion(self):
        self.client.retry = 2
        out = await self.run_request(
            response(event("Answer: A"), aiohttp.ClientPayloadError("short read")),
            response(event("Answer: B"), "event: error\r\ndata: {}"),
        )
        self.assertFalse(out.success)
        self.assertEqual(out.content, "")
        self.assertEqual(self.session.post.call_count, 2)

    async def test_http_400_input_length_preserves_inspect_error_text(self):
        message = "input length exceeds maximum"
        body = {"error": {"message": message, "code": "bad_request"}}
        simple_body = {"error": message}
        for raw, expected, code in (
            (message, message, "input_length"),
            (json.dumps(body), f"Error code: 400 - {body}", "bad_request"),
            (json.dumps(simple_body), f"Error code: 400 - {simple_body}", "input_length"),
        ):
            with self.subTest(raw=raw):
                self.session.post.reset_mock()
                self.delay.reset_mock()
                self.output = RequestOutput(False)
                out = await self.run_request(response(status=400, raw_text=raw), response(event("Answer: A"), DONE))
                self.assertTrue(out.success)
                self.assertEqual(out.content, expected)
                meta = _KVVOutputHandler().get_prediction_result(out)["kvv_request"]
                self.assertEqual((meta["http_status"], meta["error_code"]), (400, code))
                self.session.post.assert_called_once()
                self.delay.assert_not_awaited()

    async def test_other_plain_http_errors_still_retry(self):
        out = await self.run_request(
            response(status=400, raw_text="bad request"),
            response(status=403, raw_text="input length exceeds maximum"),
            response(event("Answer: B"), DONE),
        )
        self.assertEqual(out.content, "Answer: B")
        self.assertEqual(out.extra_details_data["kvv_request"]["retry_errors"], ["HTTP 400", "HTTP 403"])

    async def test_inspect_soft_errors_keep_the_message_and_status(self):
        for status, code in (
            (400, "context_length_exceeded"),
            (400, "content_policy_violation"),
            (422, "invalid_prompt"),
            (403, "content_filter"),
        ):
            with self.subTest(status=status, code=code):
                self.session.post.reset_mock()
                self.output = RequestOutput(False)
                body = {"error": {"code": code, "message": "blocked"}}
                out = await self.run_request(response(status=status, body=body))
                self.assertTrue(out.success)
                self.assertEqual(out.content, "blocked")
                self.assertEqual(self.session.post.call_count, 1)
                meta = _KVVOutputHandler().get_prediction_result(out)["kvv_request"]
                self.assertEqual((meta["http_status"], meta["error_code"]), (status, code))

    async def test_first_choice_and_usage_only_frame(self):
        out = await self.run_request(
            response(
                'data: {"choices":[{"delta":{"content":"Answer: H"}},{"delta":{"content":"Answer: A"}}]}',
                'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}}',
                DONE,
            )
        )
        self.assertEqual((out.content, out.input_tokens, out.output_tokens), ("Answer: H", 2, 3))

    async def test_finished_empty_content_is_valid(self):
        out = await self.run_request(
            response(
                'data: {"choices":[{"delta":{"reasoning_content":"Answer: A"},"finish_reason":"length"}]}',
            )
        )
        self.assertTrue(out.success)
        self.assertEqual(out.content, "")
        self.assertEqual(self.session.post.call_count, 1)

    async def test_timeout_retries_without_carrying_over_partial_text(self):
        out = await self.run_request(
            response(event("Answer: A"), asyncio.TimeoutError()),
            response(event("Answer: B"), DONE),
        )
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Answer: B")
        self.assertEqual(self.session.post.call_count, 2)
        self.delay.assert_awaited_once()

    async def test_nonstreaming_empty_or_malformed_choices_retry(self):
        self.client.stream = False
        out = await self.run_request(
            response(body={"choices": []}),
            response(body={"choices": "invalid"}),
            response(body={"choices": [{"message": {"content": "Answer: C"}}]}),
        )
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Answer: C")
        self.assertEqual(self.session.post.call_count, 3)

    async def test_nonstreaming_error_retries_then_scores(self):
        self.client.stream = False
        out = await self.run_request(
            response(body={"error": {"message": "server error"}}),
            response(body={"choices": [{"message": {"content": "Answer: B"}}]}),
        )
        self.assertTrue(out.success)
        self.assertEqual(out.content, "Answer: B")
        self.assertEqual(self.session.post.call_count, 2)
