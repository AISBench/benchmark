import json
import time
from api.base_api import BaseAPI
from flask import Flask, jsonify, request, Response

# Pure ASCII letter token IDs ('A'-'Z', 'a'-'z') in Qwen2.5 / cl100k BPE vocabularies.
# Avoids punctuation, control, and special/EOS token IDs across standard tokenizers.
_LATIN_TOKEN_MAP = {
    **{32 + i: chr(ord("A") + i) for i in range(26)},
    **{64 + i: chr(ord("a") + i) for i in range(26)},
}
_LATIN_TOKEN_IDS = tuple(_LATIN_TOKEN_MAP)
_REPETITION_CYCLE_LOGPROBS = (-0.01, -0.06, -0.11, -0.16)
_ANOMALY_NO_LOGPROBS_MODEL = "aisbench-smoke-anomaly/no-logprobs"
_ANOMALY_GARBLED_MODEL = "aisbench-smoke-anomaly/garbled"
_ANOMALY_REPETITION_MODEL = "aisbench-smoke-anomaly/repetition"
_ANOMALY_MIXED_MODEL = "aisbench-smoke-anomaly/mixed"
_GARBLED_PROMPT_MARKER = "[SMOKE_ANOMALY_GARBLED]"
_REPETITION_PROMPT_MARKER = "[SMOKE_ANOMALY_REPETITION]"


def _extract_prompt_text(messages):
    if not isinstance(messages, list):
        return ""
    parts = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    return "\n".join(parts)


class OpenAIChatAPI(BaseAPI):
    def __init__(self, request_model=None):
        super().__init__(request_model=request_model)
        self.request_model = request_model

    def _resolve_logprobs_profile(self, req_data):
        if not req_data.get("logprobs"):
            return None
        if self.request_model == _ANOMALY_NO_LOGPROBS_MODEL:
            return None
        if self.request_model == _ANOMALY_GARBLED_MODEL:
            return "garbled"
        if self.request_model == _ANOMALY_REPETITION_MODEL:
            return "repetition"
        if self.request_model == _ANOMALY_MIXED_MODEL:
            prompt_text = _extract_prompt_text(req_data.get("messages"))
            if _GARBLED_PROMPT_MARKER in prompt_text:
                return "garbled"
            if _REPETITION_PROMPT_MARKER in prompt_text:
                return "repetition"
            return "normal"
        return "normal"

    def _build_logprobs_payload(self, req_data, output_length):
        profile = self._resolve_logprobs_profile(req_data)
        if profile is None:
            return None

        raw_top_k = req_data.get("top_logprobs", 1)
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
            raw_top_k = 1
        top_k = max(1, min(raw_top_k, len(_LATIN_TOKEN_IDS) - 4))
        as_token_ids = bool(req_data.get("return_tokens_as_token_ids", False))
        return_token_ids = bool(req_data.get("return_token_ids", False))

        def format_token(token_id):
            return f"token_id:{token_id}" if as_token_ids else _LATIN_TOKEN_MAP[token_id]

        token_ids, content_items = [], []
        pool_size = len(_LATIN_TOKEN_IDS)
        for i in range(output_length):
            if profile == "repetition":
                tid = _LATIN_TOKEN_IDS[i % 4]
                top1_lp, base_other = _REPETITION_CYCLE_LOGPROBS[i % 4], -6.0
                cands = (_LATIN_TOKEN_IDS[4 + k] for k in range(1, top_k))
            else:
                idx = (i * 7 + (i // 7) * 3 + (i // 49) * 11) % pool_size
                tid = _LATIN_TOKEN_IDS[idx]
                top1_lp, base_other = (-8.0, -8.1) if profile == "garbled" else (-0.05, -5.0)
                cands = (_LATIN_TOKEN_IDS[(idx + k) % pool_size] for k in range(1, top_k))
            top_items = [{"token": format_token(tid), "logprob": top1_lp}]
            top_items.extend(
                {"token": format_token(ctid), "logprob": round(base_other - 0.1 * k, 4)}
                for k, ctid in enumerate(cands, 1)
            )
            token_ids.append(tid)
            content_items.append({"token": format_token(tid), "logprob": top1_lp, "top_logprobs": top_items})
        return {"token_ids": token_ids, "content": content_items, "return_token_ids": return_token_ids}

    def generate_text(self, req_data):
        # 非流式场景的处理
        is_function_call = "tools" in req_data
        max_tokens = req_data.get("max_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, req_data.get("ignore_eos", False))
        if is_function_call:
            return self.function_call_text_request_body("".join(output_list))
        logprobs_payload = self._build_logprobs_payload(req_data, output_length)
        return self.text_request_body("".join(output_list), output_length, logprobs_payload=logprobs_payload)

    def generate_stream(self, req_data):
        # 流式场景的处理
        max_tokens = req_data.get("max_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, req_data.get("ignore_eos", False))
        logprobs_payload = self._build_logprobs_payload(req_data, output_length)
        return Response(
            self.stream_request_body(output_list, output_length, logprobs_payload=logprobs_payload),
            mimetype='text/event-stream',
        )

    def text_request_body(self, content, output_length=1, logprobs_payload=None):

        time.sleep(self.e2el)
        choice = {"message": {"content": content}}
        if logprobs_payload is not None:
            choice["logprobs"] = {"content": logprobs_payload["content"]}
            if logprobs_payload["return_token_ids"]:
                choice["token_ids"] = logprobs_payload["token_ids"]
        return jsonify({
            "choices": [choice],
            "prefill_time": self.e2el / output_length,
            "decode_time_arr": [self.e2el / output_length] * (output_length - 1),
            "usage": {
                "completion_tokens": output_length
            }
        })

    def function_call_text_request_body(self, content):
        time.sleep(self.e2el)
        return jsonify({
            "choices": [
                {
                "message": {
                    "tool_calls": [
                            {
                                "id": "func_id",
                                "function":{
                                    "name": "func",
                                    "arguments": content
                                }
                            }
                        ]
                    }
                }
            ]
        })

    def stream_request_body(self, output_list, output_length=1, logprobs_payload=None):
        offset = 0
        chunk_sizes = None
        if logprobs_payload is not None:
            inferred = [max(1, len(chunk.split())) for chunk in output_list]
            if sum(inferred) == output_length:
                chunk_sizes = inferred
            else:
                chunk_sizes = [1] * len(output_list)
        for i, tokens in enumerate(output_list):
            if i == 0:
                time.sleep(self.ttft)
            else:
                time.sleep(self.tpot * len(tokens))

            choice = {"delta": {"content": tokens}}
            if logprobs_payload is not None:
                step = chunk_sizes[i]
                end = min(offset + step, output_length)
                # Use incremental 1-token chunks by default (matching vLLM), and
                # cumulative slices when MTP packs multiple tokens per chunk.
                start = offset if step == 1 else 0
                choice["logprobs"] = {"content": logprobs_payload["content"][start:end]}
                if logprobs_payload["return_token_ids"]:
                    choice["token_ids"] = logprobs_payload["token_ids"][start:end]
                offset = end

            response = {"choices": [choice]}
            if i == len(output_list) - 1:
                response["usage"] = {}
                response["usage"]["completion_tokens"] = output_length
            # 以SSE 格式发送响应
            if logprobs_payload is not None:
                yield f"data: {json.dumps(response)}\n\n"
            else:
                s = f"data: {response}\n\n"
                s = s.replace("\'", "\"")
                yield s
        yield "data: [DONE]"