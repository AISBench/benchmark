# 运行模式说明
## 精度评测场景
### all 模式
在 all 模式下，评测工具会执行完整的推理 → 评估 → 汇总流程：
```mermaid
graph LR;
  A[基于给定数据集执行推理] --> B((推理结果))
  B --> C[基于推理结果进行评估]
  C --> D((精度数据))
  D --> E[基于精度数据生成汇总报告]
  E --> F((呈现结果))
```
命令示例：
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode all
```
生成目录结构示例：
```bash
outputs/default/
├── 20250220_120000/        # 每个实验对应一个时间戳文件夹
├── 20250220_183030/
│   ├── configs/            # 已转储的配置文件（可包含多次实验的配置）
│   ├── logs/
│   │   ├── eval/           # 评估阶段日志
│   │   └── infer/          # 推理阶段日志
│   ├── predictions/        # 推理结果数据
│   ├── results/            # 每个任务的评估结果
│   └── summary/            # 单次实验的汇总报告
└── ...

```

### infer模式
在 `infer` 模式下，仅执行推理阶段并保存输出结果：
```mermaid
graph LR;
  A[基于给定数据集执行推理] --> B((推理结果))
```
命令示例：
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode infer
```
生成目录结构示例：
```bash
outputs/default/
├── 20250220_120000/
├── 20250220_183030/
│   ├── configs/
│   ├── logs/
│   │   └── infer/
│   └── predictions/        # 仅包含推理结果
└── ...
```

### eval模式
在 `eval` 模式下，基于已有的推理结果执行评估与报告生成，需要使用 `--reuse` 参数：
```mermaid
graph LR;
  B((推理结果)) --> C[基于推理结果进行评估]
  C --> D((精度数据))
  D --> E[基于精度数据生成汇总报告]
  E --> F((呈现结果))
```
命令示例：
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode eval --reuse
```
生成目录结构示例：
```bash
outputs/default/
├── 20250220_120000/
├── 20250220_183030/
│   ├── configs/
│   ├── logs/
│   │   ├── eval/           # 新增 eval 日志
│   │   └── infer/
│   ├── predictions/
│   └── results/            # 新增评估结果文件
└── ...
```
### viz模式
在 `viz` 模式下，仅基于已有的精度数据生成并展示汇总报告，同样需使用 `--reuse` 参数：
```mermaid
graph LR;
  D((精度数据)) --> E[基于精度数据生成汇总报告]
  E --> F((呈现结果))
```
命令示例：
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode viz --reuse
```

生成目录结构示例：
```bash
outputs/default/
├── 20250220_120000/
├── 20250220_183030/
│   ├── configs/
│   ├── logs/
│   │   ├── eval/
│   │   └── infer/
│   ├── predictions/
│   ├── results/
│   └── summary/            # 新增汇总报告（viz 输出）
└── ...
```

### 响应异常检测模式支持（可选）

推理响应异常检测（`--response-anomaly`）仅支持 `all`、`infer`、`infer_judge` 普通生成链路：检测在推理阶段结束后启动，并**串行绑定在推理阶段内**——工作流会等待检测完成（专属状态面板打印最终结果后）才进入后续 Judge / Eval / 汇总流程，保证推理阶段退出时检测结果与 payload 归档均已落盘。`perf` 与 `perf_viz` 性能评测模式以及 Agent / 函数调用等自定义链路**不支持**该功能，启用时会在配置初始化阶段显式报错。使用该功能要求服务化模型返回 token id 与 top-k logprobs，详细用法请参考 [推理响应异常检测](../../advanced_tutorials/response_anomaly_detection.md)。

## 性能评测场景
### perf模式

在 `perf` 模式下，评测工具会执行完整的性能采样 → 计算 → 汇总流程，并生成[可视化报告](../results_intro/performance_visualization.md)：
```mermaid
graph LR;
  A[基于给定数据集执行推理] --> B((性能打点数据))
  B --> C[基于打点数据进行指标计算]
  C --> D((性能数据))
  D --> E[基于性能数据生成汇总报告]
  E --> F((呈现结果))
```
> ⚠️ 注意： 性能评测场景下，`--models` 仅支持流式服务化推理 API（参考 [服务化推理API后端](./models.md#服务化推理后端)），例如 [`vllm_api_general_stream`](https://github.com/AISBench/benchmark/tree/master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_stream.py)。

命令示例：
```shell
ais_bench --models vllm_api_general_stream --datasets synthetic_gen --mode perf
```

生成目录结构示例：
```bash
outputs/default/
├── 20200220_120000/
├── 20230220_183030/
│   ├── configs/
│   ├── logs/
│   │   └── performance/          # 性能测评日志
│   └── performance/              # 性能测评结果
│       └── vllm-api-general-stream/
│           ├── syntheticdataset.csv        # 单次推理请求性能数据
│           ├── syntheticdataset.json       # 端到端性能数据
│           ├── syntheticdataset_details.h5  # 完整打点中的ITL数据
│           ├── syntheticdataset_details.json  # 完整打点明细
│           └── syntheticdataset_plot.html     # 实时并发与请求可视化页面
└── ...

```
- 性能打点基于 `syntheticdataset.csv` 和 `syntheticdataset.json`。

### perf_viz 模式
在 `perf_viz` 模式下，仅基于已有的性能数据生成并展示汇总报告，需要使用 `--reuse` 参数：
```mermaid
graph LR;
  D((性能数据)) --> E[基于性能数据生成汇总报告]
  E --> F((呈现结果))
```
命令示例：
```shell
ais_bench --models vllm_api_general_stream --datasets synthetic_gen --mode perf_viz --reuse
```
> **说明**：`perf_viz` 将读取最近一次实验文件夹内的 `syntheticdataset.csv` 与 `syntheticdataset.json`，并根据 性能指标介绍 生成可视化结果。

性能测评结果参考：[性能指标介绍](../results_intro/performance_metric.md#性能测评结果说明)

## AgentX 性能评测场景

AgentX 场景用于回放 AgentX Weka Trace 真实 Agent 负载，仅执行性能评测（生成执行计划 → 调用 AgentX Harness 执行 profiling → 解析并汇总结果），不涉及精度评估。完整说明见 [AgentX Weka Trace数据集性能测评](../../extended_benchmark/agentx/agentx.md)。

### agentx 模式

在 `agentx` 模式下，由 AISBench 校验参数并组装完整的 AgentX Harness 命令，支持多个并发档串行执行：
```shell
ais_bench --mode agentx \
  --url http://127.0.0.1:8000 \
  --model-name qwen3.8 \
  --path /mnt/weight/Qwen3.8-27B-w8a8 \
  --batch-size 1 4 \
  --agentx-dataset-variant 256k \
  --agentx-run-mode benchmark \
  --agentx-duration 900 \
  --agentx-python /opt/venvs/agentx113/bin/python \
  --work-dir outputs/agentx
```
- 必需参数：`--url`、`--model-name`、`--path`、`--agentx-dataset-variant`；`--agentx-python` 指定独立安装 `agentx-harness` 的环境；
- 生成目录结构示例（实际产物位于 `--work-dir` 下带时间戳的子目录 `<timestamp>` 中，`<run_id>` 形如 `agentx_256k_batchsize_4`）：
```bash
outputs/agentx/<timestamp>/
├── configs/
├── logs/
│   └── <run_id>/
│       ├── agentx_stdout.log
│       ├── agentx_adapter.log
│       └── agentx_summary.log
└── performances/
    └── <run_id>/
        ├── agentx_raw/
        ├── agentx_summary.json
        ├── agentx_summary.csv
        ├── execution_plan.redacted.json
        └── manifest.json
```

### agentx_raw 模式

在 `agentx_raw` 模式下，完整 AgentX 命令由 `--agentx-extra-arg` 描述（只需填写 `profile` 之后的选项，`agentx profile` 由 AISBench 自动拼接），AISBench 负责子进程执行与运行控制：
```shell
ais_bench --mode agentx_raw \
  --work-dir ./agentx_raw_run \
  --agentx-python /opt/venvs/agentx113/bin/python \
  --agentx-extra-arg '{ --scenario agentx --url http://127.0.0.1:8000 --endpoint /v1/chat/completions --model qwen3.8 --concurrency 8 --public-dataset semianalysis_cc_traces_weka_062126_256k --benchmark-duration 900 }'
```
- `agentx_raw` 仅接受 `--agentx-python`、`--agentx-bin`、`--agentx-env`、`--agentx-extra-arg` 四个子进程参数，以及 `--work-dir`、`--reuse`、`--dry-run` 等运行控制参数。