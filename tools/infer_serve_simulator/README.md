# 推理服务模拟器
## 简介
模拟大模型推理服务，当前支持openai的api（流式&非流式 + chat&非chat），tgi的api（流式&非流式），triton的api（流式&非流式）以及mindie的原生api（流式&非流式）。
## 环境准备
安装相关python依赖：
```shell
pip install -r requirements.txt
```
## 安装工具
clone代码源码使用。
## 配置文件准备
通用配置文件位于`config.sh`，具体配置项如下：
```shell
PROCESS_NUM=4 # 服务进程数，对于高并发场景需要提高进程数才能承载
IP=0.0.0.0 # IP地址
PORT=8080 # 端口号
```

api相关配置文件位于`api/api_config.yaml`，具体配置项如下：
```yaml
general:
  enable_mtp: False # 是否启用mtp场景

stream_latency:
  ttft: 2.0 # seconds
  tpot: 0.01 # seconds

text_latency:
  e2el: 3 # seconds

random_dataset:
  random_content: False # 字符是否随机，不随机默认用'A'构造
  min_tokens: 10 # 最小长度
  tokens_per_chunk: 2 # mtp场景下的chunk大小

# /metrics 端点配置（用于 spec-decode 异常场景测试）
metrics:
  mode: static_counters  # error_http | no_spec | static_counters
  error_code: 503        # mode=error_http 时返回的 HTTP 状态码
  counters:              # mode=static_counters 时返回的固定计数器值
    num_drafts: 100
    num_draft_tokens: 500
    num_accepted_tokens: 450
    accepted_per_pos:    # 每个 draft position 的采纳 token 数
      0: 450
      1: 400
      2: 350
      3: 300
      4: 250

# Prefix Cache 模拟配置（配合 plugins/prefix_cache 冒烟用例）
prefix_cache:
  enabled: False         # 默认关闭；前缀缓存用例通过 AISBENCH_SIM_PREFIX_CACHE_CONFIG 显式开启
  block_size: 16         # 缓存块大小（词/字符），应与场景 tokenizer.block_size 一致
  num_blocks: 1024       # 每个引擎的缓存块上限，超出后按 LRU 淘汰
  engine_labels:         # 按 DP rank 顺序给出 engine 标签，需覆盖场景 service.dp_size
    - engine-0
  token_mode: char       # token 近似策略：whitespace 按空白切分，char 按固定字符数切分
  chars_per_token: 4     # token_mode=char 时每个 token 近似的字符数
```

### /metrics 端点说明

模拟器额外提供 `/metrics` 端点（Prometheus 格式），用于配合 AISBench 的 `--spec-decode` 功能测试 spec-decode 指标采集的异常场景。通过 `metrics.mode` 配置项控制端点行为：

| mode | 行为 | 触发的 spec-decode 异常分支 |
|------|------|---------------------------|
| `error_http` | 返回指定 HTTP 错误码（默认503） | fetcher: `Metrics endpoint returned HTTP {code}` |
| `no_spec` | 返回200但不含 spec_decode 计数器 | snapshot: `No spec decode metrics found on server` |
| `static_counters` | 返回200 + 固定 spec_decode 计数器（before==after → delta=0） | calculator: `No spec decode activity detected during benchmark window` |

切换模式时修改 `api_config.yaml` 后重启服务即可。

### Prefix Cache 指标与重置

当 `prefix_cache.enabled=True` 时，模拟器按 `block_size` 把请求 prompt 切块，按父块哈希链维护每个
engine 的缓存块集合，并在 `/metrics` 中追加以下指标（`engine` 维度由 `engine_labels` 决定）：

- `vllm:prefix_cache_queries_total`
- `vllm:prefix_cache_hits_total`
- `vllm:kv_cache_usage_perc`

`POST /reset_prefix_cache` 会清空全部缓存块并重置计数器，对应 vLLM 的同名端点语义。
`/v1/completions` 与 `/v1/chat/completions` 都会记账；chat 请求按 `messages` 顺序拼接文本，
近似 vLLM 渲染后的整段 prompt 前缀，以覆盖 `plugins/prefix_cache --mode mm` 的统计链路。
前缀缓存统计保存在服务进程内，多 worker 之间无法共享，因此断言这些指标时须以
`PROCESS_NUM=1` 启动模拟器；`smoke_tests/test-case/run_server_performance/prefix_cache/`
下的用例会自行为每个用例启动一个单 worker 实例。

## 启动服务
```shell
bash launch_service.sh
```

> 断言 Prefix Cache 指标前，请先把 `config.sh` 的 `PROCESS_NUM` 改为 `1`（或直接使用
> 单 worker 启动命令）。`run_steps.sh` 默认写入 `PROCESS_NUM=4`，其启动的共享服务只用于
> 其他冒烟用例；prefix cache 用例会自建单 worker 实例。

|api类型|endpoint子服务|备注|
|----|-----|----|
|openai chat text|v1/chat/completions||
|openai chat stream|v1/chat/completions||
|openai text|v1/completions||
|openai stream|v1/completions||
|tgi text|generate||
|tgi stream|generate_stream||
|triton text|v2/models/qwen/generate|模型名称为`qwen`|
|triton stream|v2/models/qwen/generate_stream|模型名称为`qwen`|
|mindie origin text|infer||
|mindie origin stream|infer||
|prometheus metrics|metrics|用于 spec-decode 异常场景测试，行为由 `metrics.mode` 配置控制|
|prefix cache reset|reset_prefix_cache|清空前缀缓存块并重置计数，供 `plugins/prefix_cache` 使用|

## 启动服务
```shell
bash launch_service.sh
```