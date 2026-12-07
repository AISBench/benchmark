import time
from api.base_api import BaseAPI
from flask import Flask, jsonify, request, Response

class OpenAIChatAPI(BaseAPI):
    def __init__(self):
        super().__init__()

    def generate_text(self, req_data):
        # 非流式场景的处理
        is_function_call = "tools" in req_data
        max_tokens = req_data.get("max_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, req_data.get("ignore_eos", False))
        if is_function_call:
            return self.function_call_text_request_body("".join(output_list))
        return self.text_request_body("".join(output_list), output_length)

    def generate_stream(self, req_data):
        # 流式场景的处理
        max_tokens = req_data.get("max_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, req_data.get("ignore_eos", False))
        return Response(self.stream_request_body(output_list, output_length), mimetype='text/event-stream')

    def text_request_body(self, content, output_length=1):

        time.sleep(self.e2el)
        return jsonify({
            "choices": [
                {
                    "message": {"content": content}
                }
            ],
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

    def stream_request_body(self, output_list, output_length=1):
        yield from self._stream_events(
            output_list,
            lambda chunk: self._stream_payload(chunk, output_length),
            time.sleep,
            done=True,
        )

    def _stream_payload(self, chunk, output_length):
        response = {
            "choices": [
                {
                    "delta": {"content": chunk.text}
                }
            ]
        }
        if chunk.is_last:
            response["usage"] = {"completion_tokens": output_length}
        return response