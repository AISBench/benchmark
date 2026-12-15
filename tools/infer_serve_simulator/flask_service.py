
import json
import os
import time
from flask import Flask, jsonify, request, Response
from api import OpenAIChatAPI, OpenAIAPI, TGIAPI, TritonAPI, MindIEOriginAPI, MindIEOriginTokenAPI
from api.base_api import load_yaml_config
from api.metrics_api import MetricsAPI
from prefix_cache_state import configure_tracker, get_tracker
import threading

app = Flask(__name__)


def _tracker_config():
    """合并 api_config.yaml 与 AISBENCH_SIM_PREFIX_CACHE_CONFIG 的 JSON 覆盖。"""
    config = load_yaml_config().get("prefix_cache", {})
    override = os.environ.get("AISBENCH_SIM_PREFIX_CACHE_CONFIG")
    if override:
        try:
            parsed = json.loads(override)
        except ValueError as exc:
            raise ValueError(
                f"invalid AISBENCH_SIM_PREFIX_CACHE_CONFIG: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                "invalid AISBENCH_SIM_PREFIX_CACHE_CONFIG: expected a JSON object"
            )
        config = {**config, **parsed}
    return config


# Prefix Cache 统计状态随服务进程存活；需以 PROCESS_NUM=1 启动才能得到全局一致的指标。
configure_tracker(_tracker_config())

active_connections = 0

lock = threading.Lock()

@app.before_request
def before_request(): # 添加连接数
    global active_connections
    with lock:
        active_connections += 1


@app.after_request
def after_request(response): # 释放连接数
    global active_connections
    with lock:
        active_connections -= 1
    return response


@app.route('/active_connections', methods=['GET'])
def get_active_connections(): # 获取当前服务进程下的连接数
    global active_connections
    return jsonify({"active_connections": f"{os.getpid()}: {active_connections}"})


@app.route('/v1/chat/completions', methods=['POST'])
def openai_chat_api_general(): # 处理服务的主函数
    req_data = request.get_json()
    _record_prefix_cache_chat(req_data)
    api = OpenAIChatAPI(request_model=req_data.get('model')) # 每个请求独立选择延迟配置
    if not req_data.get("stream", False): # 非流式场景的处理
        return api.generate_text(req_data)
    return api.generate_stream(req_data)


def _request_rank():
    raw_rank = request.headers.get("X-data-parallel-rank")
    return int(raw_rank) if raw_rank and raw_rank.isdigit() else 0


def _record_prompt(prompt):
    """把一段 prompt 记入 X-data-parallel-rank 指定的引擎账本。"""
    tracker = get_tracker()
    if not tracker.enabled or not isinstance(prompt, str) or not prompt:
        return
    tracker.record(prompt, _request_rank())


def _record_prefix_cache(req_data):
    """记录 completions 请求的 prompt；仅该路由按 prompt 字段记账。"""
    _record_prompt(req_data.get("prompt"))


def _record_prefix_cache_chat(req_data):
    """记录 chat 请求：按消息顺序拼接文本，保留多轮对话的共享前缀。

    模拟器不做 chat template 渲染，vLLM 实际以渲染后的整段 prompt 作为前缀；
    这里用“角色内容顺序拼接”近似，足以验证多轮共享前缀的命中趋势。
    """
    parts = []
    for message in req_data.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    _record_prompt("\n".join(parts))


@app.route('/v1/completions', methods=['POST'])
def openai_api_general(): # 处理服务的主函数
    req_data = request.get_json()
    _record_prefix_cache(req_data)
    api = OpenAIAPI(request_model=req_data.get('model')) # 每个请求独立选择延迟配置
    if not req_data.get("stream", False): # 非流式场景的处理
        return api.generate_text(req_data)
    return api.generate_stream(req_data)


@app.route('/generate', methods=['POST'])
def tgi_text_api(): # 处理服务的主函数
    req_data = request.get_json()
    api = TGIAPI() # 实例化OpenAIAPI 类
    return api.generate_text(req_data)


@app.route('/generate_stream', methods=['POST'])
def tgi_stream_api(): # 处理服务的主函数
    req_data = request.get_json()
    api = TGIAPI() # 实例化OpenAIAPI 类
    return api.generate_stream(req_data)


MODEL_NAME = "qwen"
@app.route(f'/v2/models/{MODEL_NAME}/generate', methods=['POST'])
def triton_text_api(): # 处理服务的主函数
    req_data = request.get_json()
    api = TritonAPI() # 实例化OpenAIAPI 类
    return api.generate_text(req_data)


@app.route(f'/v2/models/{MODEL_NAME}/generate_stream', methods=['POST'])
def triton_stream_api(): # 处理服务的主函数
    req_data = request.get_json()
    api = TritonAPI() # 实例化OpenAIAPI 类
    return api.generate_stream(req_data)


@app.route('/infer', methods=['POST'])
def mindie_origin_api(): # 处理服务的主函数
    req_data = request.get_json()
    api = MindIEOriginAPI() # 实例化OpenAIAPI 类
    if not req_data.get("stream", False): # 非流式场景的处理
        return api.generate_text(req_data)
    return api.generate_stream(req_data)


@app.route('/infer_token', methods=['POST'])
def mindie_origin_token_api(): # 处理服务的主函数
    req_data = request.get_json()
    api = MindIEOriginTokenAPI() # 实例化OpenAIAPI 类
    if not req_data.get("stream", False): # 非流式场景的处理
        return api.generate_text(req_data)
    return api.generate_stream(req_data)


@app.route('/metrics', methods=['GET'])
def metrics_api():
    """Prometheus /metrics 端点，用于 spec-decode 异常场景测试。

    行为由 api_config.yaml 的 metrics.mode 配置项控制：
      - error_http:      返回指定 HTTP 错误码
      - no_spec:         返回 200 但不含 spec_decode 计数器
      - static_counters: 返回 200 + 固定 spec_decode 计数器
    """
    api = MetricsAPI()
    return api.handle_metrics()


@app.route('/reset_prefix_cache', methods=['POST'])
def reset_prefix_cache():
    """清空所有引擎的前缀缓存块并重置 queries/hits 计数器。"""
    get_tracker().reset()
    return jsonify({"status": "ok"})


if __name__ == '__main__': # 单进程用python3 直接执行
    app.run(host='xx.xx.xx.xx', port=5101, threaded=True) # host为IP，port为端口号