import json
import urllib
from typing import Dict, Optional, Union

from ais_bench.benchmark.models import APITemplateParser, BaseAPIModel
from ais_bench.benchmark.models.output import Output, RequestOutput
from ais_bench.benchmark.registry import MODELS
from ais_bench.benchmark.utils.logging.error_codes import MODEL_CODES
from ais_bench.benchmark.utils.logging.exceptions import AISBenchValueError
from ais_bench.benchmark.utils.prompt import PromptList

PromptType = Union[PromptList, str]

# Role mapping for converting internal role names to Responses API role names.
# The Responses API ``input`` schema accepts only ``user`` / ``assistant`` /
# ``system`` / ``developer``. ``TOOL`` is deliberately not mapped: a Chat
# Completions style ``role="tool"`` item is rejected by Responses-API-compliant
# servers (400/422), so tool results would have to be sent as
# ``{"type": "function_call_output", ...}`` items. Tool-calling inputs are not
# supported by this backend yet and raise an explicit error (see
# ``_build_input``).
ROLE_MAP = {
    "HUMAN": "user",
    "BOT": "assistant",
    "SYSTEM": "system",
}

# The only SSE event that carries generated text. TTFT / ITL are measured on it.
EVENT_TEXT_DELTA = "response.output_text.delta"
# Terminal events of a stream. ``completed`` and ``incomplete`` (e.g. ``max_output_tokens`` or
# ``content_filter`` reached, same as ``finish_reason`` of Chat Completions) are normal ends
# of a request, while ``failed`` and ``error`` mark it as failed.
EVENT_COMPLETED = "response.completed"
EVENT_INCOMPLETE = "response.incomplete"
EVENT_FAILED = "response.failed"
EVENT_ERROR = "error"
TERMINAL_EVENTS = (EVENT_COMPLETED, EVENT_INCOMPLETE, EVENT_FAILED, EVENT_ERROR)


@MODELS.register_module()
class VLLMResponsesAPI(BaseAPIModel):
    """Model wrapper around the OpenAI Responses API (``/v1/responses``).

    The request body, the non-streaming response schema and the SSE event
    protocol all differ from Chat Completions, so this class implements its own
    (de)serialisation while reusing the base class for retry, session and
    concurrency handling.

    Args:
        path (str, optional): Model path or identifier for the specific API model. Defaults to empty string.
        model (str, optional): Name of the model to use for inference. If not provided, will be auto-detected from service. Defaults to empty string.
        stream (bool, optional): Whether to enable streaming output. Defaults to False.
        max_out_len (int, optional): Maximum output length, controlling the maximum number of tokens for generated text. Defaults to 4096.
        retry (int, optional): Number of retry attempts when request fails. Defaults to 2.
        api_key (str, optional): API key for the API service. Defaults to empty string.
        host_ip (str, optional): Host IP address of the API service. Defaults to "localhost".
        host_port (int, optional): Port number of the API service. Defaults to 8080.
        url (str, optional): Complete URL address of the API service. Defaults to empty string.
        trust_remote_code (bool, optional): Whether to trust remote code when loading tokenizer. Defaults to False.
        generation_kwargs (Dict, optional): Generation parameters configuration, additional parameters passed to the API service. Defaults to None.
        meta_template (Dict, optional): Meta template configuration for the model, used to define conversation format and roles. Defaults to None.
        enable_ssl (bool, optional): Whether to enable SSL connection. Defaults to False.
        verbose (bool, optional): Whether to enable verbose logging output. Defaults to False.
    """

    is_api: bool = True
    is_chat_api: bool = True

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
        generation_kwargs: Optional[Dict] = None,
        meta_template: Optional[Dict] = None,
        enable_ssl: bool = False,
        verbose: bool = False,
    ):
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
        self.meta_template = (
            dict(
                round=[
                    dict(role="HUMAN", api_role="HUMAN"),
                    dict(role="BOT", api_role="BOT", generate=True),
                ],
                reserved_roles=[dict(role="SYSTEM", api_role="SYSTEM")],
            )
            if not meta_template
            else meta_template
        )
        self.model = model if model else self._get_service_model_path()
        self.url = self._get_url()
        self.template_parser = APITemplateParser(self.meta_template)
        self.session = None

    def _get_url(self) -> str:
        endpoint = "v1/responses"
        url = urllib.parse.urljoin(self.base_url, endpoint)
        self.logger.debug(f"Request url: {url}")
        return url

    @staticmethod
    def _build_input(input: PromptType) -> list:
        """Convert a prompt into the Responses API ``input`` list.

        A plain string becomes a single user message. A ``PromptList`` keeps
        its roles (mapped via ``ROLE_MAP``); extra keys on each item are
        preserved so callers can pass Responses-specific fields.

        The Responses API message schema uses ``content`` for the text and
        accepts ``role`` values ``user`` / ``assistant`` / ``system`` / ``developer``.
        """
        if isinstance(input, str):
            return [{"role": "user", "content": input}]
        messages = []
        for item in input:
            role = item.get("role", "")
            if role == "TOOL":
                raise AISBenchValueError(
                    MODEL_CODES.INVALID_ROLE_IN_PROMPT_TEMPLATE,
                    "The Responses API (POST /v1/responses) does not accept "
                    "role='tool' items in its ``input`` schema; tool results "
                    "must be passed as {'type': 'function_call_output', "
                    "'call_id': ..., 'output': ...} items instead. Tool-calling "
                    "inputs are not supported by this backend yet.",
                )
            role = ROLE_MAP.get(role, role)
            msg = {"role": role, "content": item["prompt"]}
            for key, value in item.items():
                if key not in ["role", "prompt"]:
                    msg[key] = value
            messages.append(msg)
        return messages

    async def get_request_body(self, input: PromptType, max_out_len: int, output: RequestOutput, **args):
        if max_out_len <= 0:
            return ""
        messages = self._build_input(input)
        output.input = messages
        generation_kwargs = self.generation_kwargs.copy()
        generation_kwargs.update({"max_output_tokens": max_out_len})
        generation_kwargs.update({"model": self.model})
        # ``usage`` is always carried by the terminal event, so unlike Chat
        # Completions no ``stream_options`` has to be sent.
        return dict(stream=self.stream, input=messages) | generation_kwargs

    async def _parse_usage(self, json_content: dict, output: Output):
        usage = json_content.get("usage")
        if isinstance(usage, dict) and usage:
            output.input_tokens = usage.get("input_tokens", 0)
            output.output_tokens = usage.get("output_tokens", 0)
        else:
            # ``usage`` is missing (or empty): report None so the perf
            # summarizer falls back to tokenising the prediction instead of
            # logging a 0-token throughput / TPOT (see ``default_perf``).
            output.input_tokens = None
            output.output_tokens = None

    async def _parse_output_text(self, json_content: dict, output: Output):
        """Extract generated text from a non-streaming ``output`` array.

        Only ``output_text`` content parts of ``message`` items contribute, so
        reasoning items and function-call items are never mistaken for text.
        """
        for item in json_content.get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text" and part.get("text"):
                    output.content += part["text"]

    async def parse_text_response(self, json_content, output):
        await self._parse_output_text(json_content, output)
        await self._parse_usage(json_content, output)
        output.update_extra_details_data_from_text_response(json_content)
        self.logger.debug(f"Output content: {output.content}")

    async def parse_stream_response(self, json_content, output):
        """Parse one SSE ``data:`` payload of the Responses API.

        Returns True only for ``response.output_text.delta`` events carrying
        text. ``stream_infer`` records a time point for those events, so TTFT is
        measured on real text rather than on the first SSE event, which is
        always ``response.created``; a terminal event without any text delta
        gets a time point of its own so latency stays derivable.
        """
        event_type = json_content.get("type", "")
        response = json_content.get("response") or {}
        if not isinstance(response, dict):
            response = {}
        if event_type == EVENT_TEXT_DELTA:
            delta = json_content.get("delta", "")
            if delta:
                output.content += delta
                return True
        elif event_type in (EVENT_COMPLETED, EVENT_INCOMPLETE):
            await self._parse_usage(response, output)
        elif event_type == EVENT_FAILED:
            await self._parse_usage(response, output)
            output.error_info = self._describe_error(f"stream ended with '{EVENT_FAILED}'", response)
        elif event_type == EVENT_ERROR:
            output.error_info = self._describe_error("error event", json_content)
        return False

    @staticmethod
    def _parse_sse_frame(frame: bytes) -> tuple[str, Optional[str]]:
        """Return the SSE event name and joined data (None for frames without data).

        ``iter_lines`` yields blank-line-delimited frames. Besides ``data:`` the
        Responses API sends ``event:`` lines, either in the same frame as the
        payload (OpenAI) or as a frame of their own (vLLM), so ``data:`` cannot
        simply be stripped from the whole frame.
        """
        event_name = ""
        data = []
        for line in frame.decode("utf-8").splitlines():
            line = line.strip()
            if line.startswith("data:"):
                data.append(line[len("data:") :].strip())
            elif line.startswith("event:"):
                event_name = line[len("event:") :].strip()
        return event_name, "\n".join(data) if data else None

    @staticmethod
    def _describe_error(where: str, payload: dict) -> str:
        """Build ``error_info`` for a failed response or an ``error`` event.

        ``payload`` is either the ``response`` object of ``response.failed``
        (error nested under ``error``) or the ``error`` event itself (``code`` /
        ``message`` are top level fields).
        """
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
        # Gateways may send an entire HTML error page.
        excerpt = body[:512] + "..." if len(body) > 512 else body
        return f"{status}: {excerpt}"

    async def stream_infer(self, request_body: dict, output: Output):
        """Streaming request against ``/v1/responses``.

        Differences from ``BaseAPIModel.stream_infer`` (Chat Completions):

        1. Time points are recorded on ``response.output_text.delta`` events
           and, only when no text delta arrives, on the terminal event, so TTFT
           reflects the first *text* token rather than the first SSE event
           (always ``response.created``) and latency ends at the last text delta
           rather than including the text-less control tail up to the terminal
           event.
        2. The stream ends on a terminal event (see ``TERMINAL_EVENTS``)
           instead of ``data: [DONE]``, and it must be received for the request
           to succeed; ``response.failed`` / ``error`` are failures.
        """
        # Re-enter after a retry: the base class reuses the same ``output`` and
        # only clears ``time_points``, so drop the state of a partial previous
        # attempt to avoid text/error/token pollution across attempts.
        output.content = ""
        output.error_info = ""
        output.input_tokens = 0
        output.output_tokens = 0
        output.extra_details_data.pop("response_anomaly_payload", None)
        await output.record_time_point()
        terminal_event = None
        recorded_text_point = False
        async with self.session.post(url=self.url, json=request_body, headers=self.headers) as response:
            if response.status != 200:
                output.error_info = await self._http_error_info(response)
                output.success = False
                return
            async for frame in self.iter_lines(response.content):
                event_name, payload = self._parse_sse_frame(frame)
                if not payload:
                    continue
                if payload == "[DONE]":
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    output.success = False
                    output.error_info = (
                        f"Unexpected response format: {frame}. Please check if server is working correctly."
                    )
                    raise AISBenchValueError(
                        MODEL_CODES.PARSE_TEXT_RSP_INVALID_FORMAT,
                        "Unexpected response format. Please check 'error_info' in ***_failed.jsonl for more information.",
                    )
                if event_name:
                    data.setdefault("type", event_name)
                is_text = await self.parse_stream_response(data, output)
                self._accumulate_response_anomaly_payload(data, output)
                event_type = data.get("type")
                if is_text:
                    await output.record_time_point()
                    recorded_text_point = True
                if event_type in TERMINAL_EVENTS:
                    if not recorded_text_point:
                        # A terminal event without any text delta (e.g. an
                        # empty completion) still needs a second time point so
                        # latency stays derivable and ``time_points.size <= 1``
                        # is avoided. When text points exist, adding the
                        # terminal control frame here would otherwise pollute
                        # the ITL samples with the text-less tail.
                        await output.record_time_point()
                    terminal_event = event_type
                    break
        if terminal_event is None:
            output.success = False
            # generate() retries exceptions. Explicit server failures above
            # already carry a final result and should not be replayed.
            raise ConnectionError("Responses API stream closed before a terminal event.")
        output.success = terminal_event in (EVENT_COMPLETED, EVENT_INCOMPLETE)

    async def text_infer(self, request_body, output: Output):
        """Non-streaming request against ``/v1/responses``.

        A successful response has HTTP status 200, no error and a terminal
        status of ``completed`` or ``incomplete`` (e.g. the token limit was reached).
        """
        # Re-enter after a retry: the base class reuses the same ``output`` and
        # only clears ``time_points``, so drop the state of a partial previous
        # attempt to avoid text/error/token pollution across attempts.
        output.content = ""
        output.error_info = ""
        output.input_tokens = 0
        output.output_tokens = 0
        await output.record_time_point()
        async with self.session.post(url=self.url, json=request_body, headers=self.headers) as response:
            if response.status != 200:
                output.error_info = await self._http_error_info(response)
                output.success = False
                return
            raw_data = await response.text()
            await output.record_time_point()
            try:
                data = json.loads(raw_data)
            except json.JSONDecodeError:
                output.success = False
                output.error_info = (
                    f"Unexpected response format: {raw_data}. Please check if server is working correctly."
                )
                raise AISBenchValueError(
                    MODEL_CODES.PARSE_TEXT_RSP_INVALID_FORMAT,
                    "Unexpected response format. Please check ***_details.jsonl for more information.",
                )
            status = data.get("status")
            # Handle the failure payload first so that malformed output (e.g.
            # ``"output": null``) on a failed response can never mask the real
            # server error with a spurious TypeError.
            if data.get("error") is not None or status not in ("completed", "incomplete"):
                output.success = False
                output.error_info = self._describe_error(f"returned status '{status}'", data)
                self._record_response_anomaly_payload(data, output)
                return
            await self.parse_text_response(data, output)
            self._record_response_anomaly_payload(data, output)
            output.success = True
