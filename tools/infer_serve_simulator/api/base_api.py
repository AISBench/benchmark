import os
import yaml
import random
from abc import ABC, abstractmethod
import random
import string

from api._streaming import StreamChunk, encode_sse

# 生成指定长度的随机字母数字字符串
def random_string(length=8):
    chars = string.ascii_letters + string.digits  # 包含大小写字母和数字
    return " ".join(random.choices(chars, k=length)) + " "

def load_yaml_config():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(cur_dir, 'api_config.yaml')
    if not os.path.exists(config_path):
        raise FileExistsError(f"Can't find api_config.yaml in {cur_dir}")
    with open(config_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

class BaseAPI(ABC):
    def __init__(self, request_model=None):
        self.config = load_yaml_config()
        self.ttft = self.config['stream_latency']['ttft']
        self.tpot = self.config['stream_latency']['tpot']
        self.e2el = self.config['text_latency']['e2el']
        self.random_conf = self.config['random_dataset']
        # Only OpenAI handlers pass the request model. Keep YAML and all
        # unmarked requests unchanged, even when fast smoke is enabled.
        if (os.environ.get('AISBENCH_SMOKE_FAST') == '1'
                and request_model == 'aisbench-smoke-functional/qwen'):
            self.ttft, self.tpot, self.e2el = 0.005, 0.001, 0.005

    @abstractmethod
    def generate_text(self):
        pass

    @abstractmethod
    def generate_stream(self):
        pass

    @abstractmethod
    def text_request_body(self, content):
        pass

    @abstractmethod
    def stream_request_body(self, output_list):
        pass

    def _request_output(self, req_data, *, nested=False):
        """Read the protocol's parameter location without merging other fields."""
        parameters = req_data.get("parameters", {}) if nested else req_data
        length_key = "max_new_tokens" if nested else "max_tokens"
        max_tokens = parameters.get(length_key, 1)
        return self.gen_output_list(max_tokens, parameters.get("ignore_eos", False))

    def gen_output_list(self, max_tokens, ignore_eos=False):
        if ignore_eos:
            min_tokens = max_tokens
        else:
            min_tokens = self.random_conf["min_tokens"] if self.random_conf["min_tokens"] < max_tokens else max_tokens
        output_length = random.randint(min_tokens, max_tokens)

        if self.config["general"]["enable_mtp"]:
            tokens_per_chunk = self.random_conf["tokens_per_chunk"]
            token_length_list = [tokens_per_chunk for _ in range(output_length // tokens_per_chunk)]
            if output_length % tokens_per_chunk != 0:
                token_length_list.append(output_length % tokens_per_chunk)
        else:
            token_length_list = [1 for _ in range(output_length)]

        if self.random_conf["random_content"]: # 随机生成token, 后续再拓展不同分布的随机方式
            return [random_string(token_len) for token_len in token_length_list], output_length
        else:
            return ['A ' * token_len for token_len in token_length_list], output_length

    def _stream_chunks(self, output_list, sleeper, count_characters=False):
        generated_characters = 0
        for index, tokens in enumerate(output_list):
            # Triton accounts for characters before waiting, including chunk one.
            if count_characters:
                generated_characters += len(tokens)
            if index == 0:
                sleeper(self.ttft)
            else:
                sleeper(self.tpot * len(tokens))
            yield StreamChunk(index, tokens, output_list, generated_characters)

    def _stream_events(self, output_list, make_response, sleeper,
                       done=False, count_characters=False):
        chunks = self._stream_chunks(output_list, sleeper, count_characters)
        for chunk in chunks:
            response = make_response(chunk)
            yield encode_sse(response)
        if done:
            # Unlike ordinary SSE records, this marker has no trailing newline.
            yield "data: [DONE]"







