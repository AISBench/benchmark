"""Request handling for the MMMU-Pro Kimi Vendor Verifier preset only."""

import asyncio
import json
import random
from contextlib import nullcontext

import aiohttp

from ais_bench.benchmark.models.api_models.base_api import AIOHTTP_TIMEOUT
from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import VLLMCustomAPIChat
from ais_bench.benchmark.models.output import RequestOutput
from ais_bench.benchmark.registry import MODELS

# Inspect AI 0.3.158 converts these API errors to gradeable ModelOutput objects.
_SOFT_ERRORS = ("context_length_exceeded", "invalid_prompt", "content_policy_violation", "content_filter")
_JITTER = random.SystemRandom()


def _first_choice(data, field):
    """Keep the same first candidate as KVV, including frames with only usage."""
    if not isinstance(data, dict) or data.get("error") is not None:
        raise ValueError("Invalid chat response or in-band API error")
    if data.get("usage") is not None and not isinstance(data["usage"], dict):
        raise ValueError("Invalid usage in chat response")
    choices = data.get("choices", [] if data.get("usage") else None)
    if not isinstance(choices, list) or (field == "message" and not choices):
        raise ValueError("Missing choices in chat response")
    if choices:
        if not isinstance(choices[0], dict) or not isinstance(choices[0].get(field), dict):
            raise ValueError(f"Invalid chat {field}")
        message = choices[0][field]
        for key in ("content", "reasoning_content", "reasoning"):
            if message.get(key) is not None and not isinstance(message[key], str):
                raise ValueError(f"Invalid {key} in chat {field}")
        data["choices"] = choices[:1]
    return data


async def _http_error(response, output, meta):
    """Handle the soft errors from Inspect's OpenAI-compatible provider."""
    if response.status in (400, 403, 422):
        # Inspect matches "input length" against the OpenAI SDK's exception text.
        content = (await response.text()).strip()
        try:
            body = json.loads(content)
        except json.JSONDecodeError:
            body = {}
        else:
            content = f"Error code: {response.status} - {body}"
        error = body.get("error", body) if isinstance(body, dict) else {}
        if not isinstance(error, dict):
            error = {}
        code = error.get("code")
        if response.status == 400 and "input length" in content:
            output.content = content
            meta["error_code"] = code or "input_length"
            return
        if code in _SOFT_ERRORS and isinstance(error.get("message"), str):
            output.content = error["message"]
            meta["error_code"] = code
            return
    raise ValueError(f"HTTP {response.status}")


@MODELS.register_module()
class MMMUProKVVChat(VLLMCustomAPIChat):
    """Retry a logical sample without mixing tokens from different attempts."""

    async def _read_stream(self, response, output):
        # KVV accepts a clean EOF without finish markers. Read errors propagate to generate().
        async for event in self.iter_lines(response.content):
            lines = event.splitlines()
            if any(line.startswith(b"event:") and line[6:].strip() == b"error" for line in lines):
                raise ValueError("SSE error event")
            # Comments, id, retry and event fields are not JSON payloads.
            fields = [line[5:].lstrip() for line in lines if line.startswith(b"data:")]
            if not fields:
                continue
            payload = b"\n".join(fields).strip()
            if not payload:
                continue
            if payload == b"[DONE]":
                return
            data = _first_choice(json.loads(payload), "delta")
            await output.record_time_point()
            await self.parse_stream_response(data, output)
            self._accumulate_response_anomaly_payload(data, output)

    async def _request(self, client, body, output, meta):
        await output.record_time_point()
        async with client.post(self.url, json=body, headers=self.headers) as response:
            meta["http_status"] = response.status
            if response.status != 200:
                await _http_error(response, output, meta)
            elif self.stream:
                await self._read_stream(response, output)
            else:
                data = _first_choice(json.loads(await response.text()), "message")
                await output.record_time_point()
                await self.parse_text_response(data, output)
                self._record_response_anomaly_payload(data, output)

    async def generate(self, input_data, max_out_len, output, session=None, **args):
        body = await self.get_request_body(input_data, max_out_len, output, **args)
        # The service inferencer owns its shared session. Direct callers may omit it.
        context = (
            nullcontext(session)
            if session is not None
            else aiohttp.ClientSession(trust_env=True, timeout=AIOHTTP_TIMEOUT)
        )
        attempts = max(1, self.retry)
        retry_errors = []
        async with context as client:
            for attempt in range(1, attempts + 1):
                current = RequestOutput(output.perf_mode)
                meta = {"attempts": attempt}
                try:
                    await self._request(client, body, current, meta)
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
                    if attempt == attempts:
                        output.success = False
                        output.error_info = f"Failed after {attempt} attempts: {type(exc).__name__}: {exc}"
                        break
                    status = meta.get("http_status")
                    retry_errors.append(f"HTTP {status}" if status and status != 200 else type(exc).__name__)
                    # Bound backoff without consuming the scorer's random choices.
                    delay = 2 ** min(attempt - 1, 6) + _JITTER.uniform(0, 2)
                    await asyncio.sleep(min(delay, 60))
                    continue

                # The caller retains the original output object, UUID, data ID and input.
                output.content = current.content
                output.reasoning_content = current.reasoning_content
                output.input_tokens = current.input_tokens
                output.output_tokens = current.output_tokens
                output.time_points = current.time_points
                output.origin_logprobs = current.origin_logprobs
                output.extra_details_data.update(current.extra_details_data)
                if retry_errors:
                    meta["retry_errors"] = retry_errors
                output.extra_details_data["kvv_request"] = meta
                output.error_info = ""
                output.success = True
                break
        return output
