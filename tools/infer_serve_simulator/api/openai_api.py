import time
from api.base_api import BaseAPI
from flask import Flask, jsonify, request, Response

class OpenAIAPI(BaseAPI):
    def __init__(self):
        super().__init__()

    def generate_text(self, req_data):
        # 非流式场景的处理
        max_tokens = req_data.get("max_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, req_data.get("ignore_eos", False))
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
                    "text": content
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
                    "text": chunk.text
                }
            ]
        }
        if chunk.is_last:
            response["usage"] = {"completion_tokens": output_length}
        return response
