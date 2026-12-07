import time
from api.base_api import BaseAPI
from flask import Flask, jsonify, request, Response

class MindIEOriginAPI(BaseAPI):
    def __init__(self):
        super().__init__()

    def generate_text(self, req_data):
        # 非流式场景的处理
        parameters = req_data.get("parameters", {})
        max_tokens = parameters.get("max_new_tokens", 1)
        output_list, _ = self.gen_output_list(max_tokens, parameters.get("ignore_eos", False))
        return self.text_request_body("".join(output_list))


    def generate_stream(self, req_data):
        # 流式场景的处理
        parameters = req_data.get("parameters", {})
        max_tokens = parameters.get("max_new_tokens", 1)
        output_list, _ = self.gen_output_list(max_tokens, parameters.get("ignore_eos", False))
        return Response(self.stream_request_body(output_list), mimetype='text/event-stream')


    def text_request_body(self, content):

        time.sleep(self.e2el)
        return jsonify({
            "generated_text": content
        })

    def stream_request_body(self, output_list):
        yield from self._stream_events(
            output_list,
            self._stream_payload,
            time.sleep,
        )

    def _stream_payload(self, chunk):
        return {
            "generated_text": chunk.generated_text,
            "token": {
                "text": chunk.text,
            }
        }


class MindIEOriginTokenAPI(MindIEOriginAPI):
    def __init__(self):
        super().__init__()

    def generate_text(self, req_data):
        # 非流式场景的处理
        parameters = req_data.get("parameters", {})
        max_tokens = parameters.get("max_new_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, parameters.get("ignore_eos", False))
        return self.text_request_body("".join(output_list), output_length)


    def generate_stream(self, req_data):
        # 流式场景的处理
        parameters = req_data.get("parameters", {})
        max_tokens = parameters.get("max_new_tokens", 1)
        output_list, output_length = self.gen_output_list(max_tokens, parameters.get("ignore_eos", False))
        return Response(self.stream_request_body(output_list, output_length), mimetype='text/event-stream')

    def text_request_body(self, content, output_length=1):
        time.sleep(self.e2el)
        return jsonify({
            "generated_text": content,
            "details":{
                "generated_tokens": output_length
            }
        })

    def stream_request_body(self, output_list, output_length=1):
        yield from self._stream_events(
            output_list,
            lambda chunk: self._stream_token_payload(chunk, output_length),
            time.sleep,
        )

    def _stream_token_payload(self, chunk, output_length):
        response = {
            "token": {
                "text": chunk.text,
            }
        }
        if chunk.is_last:
            response["details"] = {"generated_tokens": output_length}
        return response