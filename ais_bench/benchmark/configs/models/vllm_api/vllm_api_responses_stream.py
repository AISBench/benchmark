from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .vllm_api_responses import models

models = deepcopy(models)
models[0].update(abbr="vllm-api-responses-stream", stream=True)
