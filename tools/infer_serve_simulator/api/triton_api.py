import time
from api.base_api import BaseAPI
from flask import Flask, jsonify, request, Response

class TritonAPI(BaseAPI):
    def __init__(self):
        super().__init__()

    def generate_text(self, req_data):
        # 非流式场景的处理
        output_list, output_length = self._request_output(req_data, nested=True)
        return self.text_request_body("".join(output_list), output_length)

    def generate_stream(self, req_data):
        # 流式场景的处理
        output_list, output_length = self._request_output(req_data, nested=True)
        return Response(self.stream_request_body(output_list), mimetype='text/event-stream')

    def text_request_body(self, content, output_length=1):
        time.sleep(self.e2el)
        return jsonify({
            "text_output": content,
            "details":{
                "generated_tokens": output_length,
                "perf_stat": [["A ", float(self.e2el) / output_length]] * output_length
            }
        })

    def stream_request_body(self, output_list):
        yield from self._stream_events(
            output_list,
            self._stream_payload,
            time.sleep,
            count_characters=True,
        )

    def _stream_payload(self, chunk):
        return {
            "text_output": chunk.text,
            "details": {
                "generated_tokens": chunk.generated_characters,
                "batch_size": 2,
                "queue_wait_time": 2
            }
        }