"""KVV MMMU-Pro preset for K3 open-source deployments at maximum effort."""

from ais_bench.benchmark.models.api_models.mmmu_pro_kvv_api import MMMUProKVVChat

models = [
    {
        "attr": "service",
        "type": MMMUProKVVChat,
        "abbr": "vllm-api-mmmu-pro-kvv",
        "path": "",
        "model": "",
        "stream": True,
        "request_rate": 0,
        "use_timestamp": False,
        "retry": 4,
        "api_key": "",
        "host_ip": "localhost",
        "host_port": 8080,
        "url": "",
        "max_out_len": 98304,
        "batch_size": 50,
        "trust_remote_code": False,
        "generation_kwargs": {"temperature": 1.0, "top_p": 0.95, "reasoning_effort": "max"},
    },
]
