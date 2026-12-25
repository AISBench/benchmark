import json
import time
from urllib.parse import urljoin

from ais_bench.benchmark.models.api_models.base_api import BaseAPIModel, PromptType
from ais_bench.benchmark.models.output import Output, RequestOutput
from ais_bench.benchmark.registry import MODELS
from ais_bench.benchmark.utils.logging.error_codes import MODEL_CODES
from ais_bench.benchmark.utils.logging.exceptions import AISBenchValueError

ROLE_MAP = {"HUMAN": "user", "BOT": "assistant", "SYSTEM": "system"}
SUCCESS_EVENTS = ("response.completed", "response.incomplete")
TERMINAL_EVENTS = (*SUCCESS_EVENTS, "response.failed", "error")


@MODELS.register_module()
class VLLMResponsesAPI(BaseAPIModel):
    """Generate text via the OpenAI Responses API, optionally using SSE."""

    is_chat_api = True

    def __init__(
        self,
        path: str = "",
        model: str = "",
        stream: bool = False,
        max_out_len: int = 4096,
        retry: int = 2,
        api_key: str = "",
        host_ip: str = "localhost",
        host_port: int = 8080,
        url: str = "",
        trust_remote_code: bool = False,
        generation_kwargs: dict | None = None,
        meta_template: dict | None = None,
        enable_ssl: bool = False,
        verbose: bool = False,
    ):
        meta_template = meta_template or dict(
            round=[dict(role="HUMAN", api_role="HUMAN"), dict(role="BOT", api_role="BOT", generate=True)],
            reserved_roles=[dict(role="SYSTEM", api_role="SYSTEM")],
        )
        super().__init__(
            path=path,
            stream=stream,
            max_out_len=max_out_len,
            retry=retry,
            api_key=api_key,
            host_ip=host_ip,
            host_port=host_port,
            url=url,
            generation_kwargs=generation_kwargs,
            meta_template=meta_template,
            enable_ssl=enable_ssl,
            verbose=verbose,
        )
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
            self.logger.info("API key is set")
        self.model = model or self._get_service_model_path()
        self.url = self._get_url()
        self.logger.debug(f"Request url: {self.url}")

    def _get_url(self) -> str:
        return urljoin(self.base_url, "v1/responses")

    @staticmethod
    def _build_input(input: PromptType) -> list:
        if isinstance(input, str):
            return [{"role": "user", "content": input}]
        messages = []
        for item in input:
            role = item.get("role", "")
            if role in ("TOOL", "tool"):
                raise AISBenchValueError(
                    MODEL_CODES.INVALID_ROLE_IN_PROMPT_TEMPLATE,
                    "Responses API tool results require a function_call_output item with a call_id. "
                    "Tool-calling inputs are not supported by this backend.",
                )
            message = {"role": ROLE_MAP.get(role, role), "content": item["prompt"]}
            message.update({k: v for k, v in item.items() if k not in ("role", "prompt")})
            messages.append(message)
        return messages

    async def get_request_body(self, input: PromptType, max_out_len: int, output: RequestOutput, **args):
        if max_out_len <= 0:
            return ""
        output.input = self._build_input(input)
        return {
            "stream": self.stream,
            "input": output.input,
            **self.generation_kwargs,
            "max_output_tokens": max_out_len,
            "model": self.model,
        }

    @staticmethod
    def _parse_usage(response: dict, output: Output):
        usage = response.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        # None lets the summarizer tokenize just the missing side; zero is a reported count.
        output.input_tokens = usage.get("input_tokens")
        output.output_tokens = usage.get("output_tokens")

    async def parse_text_response(self, json_content, output):
        for item in json_content.get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text" and part.get("text"):
                    output.content += part["text"]
        self._parse_usage(json_content, output)
        output.update_extra_details_data_from_text_response(json_content)
        self.logger.debug(f"Output content: {output.content}")

    async def parse_stream_response(self, json_content, output):
        """Return True for non-empty text deltas, which alone yield text timing samples."""
        event = json_content.get("type")
        if event == "response.output_text.delta":
            delta = json_content.get("delta")
            if delta:
                output.content += delta
                return True
        elif event == "error":
            output.error_info = self._describe_error("error event", json_content)
        elif event in TERMINAL_EVENTS:
            response = json_content.get("response")
            if not isinstance(response, dict):
                response = {}
            self._parse_usage(response, output)
            if event == "response.failed":
                output.error_info = self._describe_error(f"stream ended with '{event}'", response)
        return False

    @staticmethod
    def _parse_sse_frame(frame: bytes) -> tuple[str, str | None]:
        """Read the event name and concatenate data lines within one SSE frame."""
        event_name = ""
        data = []
        for line in frame.decode("utf-8").splitlines():
            line = line.strip()
            if line.startswith("data:"):
                data.append(line.removeprefix("data:").strip())
            elif line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
        return event_name, "\n".join(data) if data else None

    @staticmethod
    def _describe_error(where: str, payload: dict) -> str:
        error = payload.get("error") or payload
        if isinstance(error, dict):
            fields = [f"{key}={error[key]}" for key in ("code", "message", "param") if error.get(key) is not None]
            error = ", ".join(fields) or "no error details"
        return f"Responses API {where}: {error}"

    async def _http_error_info(self, response) -> str:
        status = f"HTTP {response.status}"
        if response.reason:
            status += f" {response.reason}"
        body = (await response.text(errors="replace")).strip()
        if not body:
            return status
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and payload.get("error"):
            return self._describe_error(status, payload)
        excerpt = body[:512] + "..." if len(body) > 512 else body
        return f"{status}: {excerpt}"

    @staticmethod
    def _load_payload(raw: str, output: Output) -> dict:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        output.error_info = f"Unexpected response format: {raw}"
        raise AISBenchValueError(MODEL_CODES.PARSE_TEXT_RSP_INVALID_FORMAT, "Unexpected Responses API payload format.")

    async def stream_infer(self, request_body: dict, output: Output):
        await self._infer(request_body, output, self._read_stream)

    async def text_infer(self, request_body: dict, output: Output):
        await self._infer(request_body, output, self._read_text)

    async def _infer(self, request_body, output, read_response):
        # BaseAPIModel retries with the same Output instance.
        output.success = False
        output.content = ""
        output.error_info = ""
        output.input_tokens = 0
        output.output_tokens = 0
        output.extra_details_data.pop("response_anomaly_payload", None)
        await output.clear_time_points()
        await output.record_time_point()
        async with self.session.post(url=self.url, json=request_body, headers=self.headers) as response:
            if response.status != 200:
                output.error_info = await self._http_error_info(response)
                return
            await read_response(response, output)

    async def _read_stream(self, response, output):
        async for frame in self.iter_lines(response.content):
            event_name, payload = self._parse_sse_frame(frame)
            if not payload:
                continue
            if payload == "[DONE]":
                break
            data = self._load_payload(payload, output)
            event = data.setdefault("type", event_name)
            if await self.parse_stream_response(data, output):
                await output.record_time_point()
            self._accumulate_response_anomaly_payload(data, output)
            if event in TERMINAL_EVENTS:
                if output.perf_mode:
                    output.extra_perf_data["stream_end_time"] = time.perf_counter()
                output.success = event in SUCCESS_EVENTS
                return
        # EOF without a Responses terminal event is retryable.
        raise ConnectionError("Responses API stream closed before a terminal event.")

    async def _read_text(self, response, output):
        raw = await response.text()
        await output.record_time_point()
        data = self._load_payload(raw, output)
        status = data.get("status")
        if data.get("error") is not None or status not in ("completed", "incomplete"):
            output.error_info = self._describe_error(f"returned status '{status}'", data)
        else:
            await self.parse_text_response(data, output)
            output.success = True
        self._record_response_anomaly_payload(data, output)
