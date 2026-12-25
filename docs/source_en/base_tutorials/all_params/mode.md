# Explanation of Running Modes
## Accuracy Evaluation Scenarios
### All Mode
In **All Mode**, the evaluation tool executes the complete workflow of **Inference → Evaluation → Summary**:
```mermaid
graph LR;
  A[Execute inference based on the given dataset] --> B((Inference Results))
  B --> C[Perform evaluation based on inference results]
  C --> D((Accuracy Data))
  D --> E[Generate a summary report based on accuracy data]
  E --> F((Display Results))
```
Command Example:
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode all
```
Generated Directory Structure:
```bash
outputs/default/
├── 20250220_120000/        # Each experiment corresponds to a timestamp folder
├── 20250220_183030/
│   ├── configs/            # Dumped configuration files (may include configs for multiple experiments)
│   ├── logs/
│   │   ├── eval/           # Logs of the evaluation phase
│   │   └── infer/          # Logs of the inference phase
│   ├── predictions/        # Inference result data
│   ├── results/            # Evaluation results for each task
│   └── summary/            # Summary report of a single experiment
└── ...

```

### Infer Mode
In **Infer Mode**, only the inference phase is executed, and the output results are saved:
```mermaid
graph LR;
  A[Execute inference based on the given dataset] --> B((Inference Results))
```
Command Example:
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode infer
```
Generated Directory Structure:
```bash
outputs/default/
├── 20250220_120000/
├── 20250220_183030/
│   ├── configs/
│   ├── logs/
│   │   └── infer/
│   └── predictions/        # Contains only inference results
└── ...
```

### Eval Mode
In **Eval Mode**, evaluation and report generation are performed based on existing inference results. The `--reuse` parameter is required:
```mermaid
graph LR;
  B((Inference Results)) --> C[Perform evaluation based on inference results]
  C --> D((Accuracy Data))
  D --> E[Generate a summary report based on accuracy data]
  E --> F((Display Results))
```
Command Example:
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode eval --reuse
```
Generated Directory Structure:
```bash
outputs/default/
├── 20250220_120000/
├── 20250220_183030/
│   ├── configs/
│   ├── logs/
│   │   ├── eval/           # Newly added eval logs
│   │   └── infer/
│   ├── predictions/
│   └── results/            # Newly added evaluation result files
└── ...
```

### Viz Mode
In **Viz Mode**, only a summary report is generated and displayed based on existing accuracy data. The `--reuse` parameter is also required:
```mermaid
graph LR;
  D((Accuracy Data)) --> E[Generate a summary report based on accuracy data]
  E --> F((Display Results))
```
Command Example:
```shell
ais_bench --models vllm_api_general --datasets gsm8k_gen --mode viz --reuse
```

Generated Directory Structure:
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
│   └── summary/            # Newly added summary report (output of viz mode)
└── ...
```

### Response Anomaly Detection Mode Support (Optional)

Response anomaly detection (`--response-anomaly`) is only supported in the `all`, `infer`, and `infer_judge` generation chains: detection starts after the inference stage finishes and is **serially bound to the inference stage** — the workflow waits for detection to complete (the dedicated status board prints the final result) before entering the subsequent Judge / Eval / Summary stages, guaranteeing that detection results and payload archives are on disk when the inference stage exits. The `perf` and `perf_viz` performance modes, as well as Agent / function-call and other custom chains, do **not** support this feature; enabling it raises an explicit error during config initialization. This feature requires the service model to return token ids and top-k logprobs; see [Response Anomaly Detection](../../advanced_tutorials/response_anomaly_detection.md) for details.

## Performance Evaluation Scenarios
### Perf Mode
In **Perf Mode**, the evaluation tool executes the complete workflow of **Performance Sampling → Calculation → Summary** and generates a [visualization report](../results_intro/performance_visualization.md):
```mermaid
graph LR;
  A[Execute inference based on the given dataset] --> B((Performance Sampling Data))
  B --> C[Calculate metrics based on sampling data]
  C --> D((Performance Data))
  D --> E[Generate a summary report based on performance data]
  E --> F((Display Results))
```
> ⚠️ **Note**: In the performance evaluation scenario, `--models` only supports streaming service-oriented inference APIs (refer to [Service-Oriented Inference Backend](./models.md#service-oriented-inference-backend)), such as [`vllm_api_general_stream`](https://github.com/AISBench/benchmark/tree/master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_stream.py).

Command Example:
```shell
ais_bench --models vllm_api_general_stream --datasets synthetic_gen --mode perf
```

Example of Generated Directory Structure:
```bash
outputs/default/
├── 20200220_120000/
├── 20230220_183030/
│   ├── configs/
│   ├── logs/
│   │   └── performance/          # Performance evaluation logs
│   └── performance/              # Performance evaluation results
│       └── vllm-api-general-stream/
│           ├── syntheticdataset.csv        # Performance data of single inference requests
│           ├── syntheticdataset.json       # End-to-end performance data
│           ├── syntheticdataset_details.h5  # Full sampling ITL (Inter-Token Latency) data
│           ├── syntheticdataset_details.json  # Detailed full sampling data
│           └── syntheticdataset_plot.html     # Real-time concurrency and request visualization page
└── ...

```
- Performance sampling is based on `syntheticdataset.csv` and `syntheticdataset.json`.

### Perf_Viz Mode
In **Perf_Viz Mode**, only a summary report is generated and displayed based on existing performance data. The `--reuse` parameter is required:
```mermaid
graph LR;
  D((Performance Data)) --> E[Generate a summary report based on performance data]
  E --> F((Display Results))
```
Command Example:
```shell
ais_bench --models vllm_api_general_stream --datasets synthetic_gen --mode perf_viz --reuse
```
> **Explanation**: `perf_viz` will read `syntheticdataset.csv` and `syntheticdataset.json` from the most recent experiment folder, and generate visualization results based on the introduction of performance metrics.

For reference on performance evaluation results: [Explanation of Performance Evaluation Results](../results_intro/performance_metric.md#explanation-of-performance-evaluation-results)

## AgentX Performance Evaluation Scenarios

The AgentX scenario replays realistic AgentX Weka Trace agent workloads and performs performance evaluation only (generate the execution plan → invoke the AgentX Harness for profiling → parse and summarize results), without accuracy evaluation. For full details, see [AgentX Weka Trace Dataset Performance Benchmarking](../../extended_benchmark/agentx/agentx.md).

### agentx Mode

In `agentx` mode, AISBench validates the arguments and composes the complete AgentX Harness command, supporting multiple concurrency levels executed serially:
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
- Required arguments: `--url`, `--model-name`, `--path`, and `--agentx-dataset-variant`; `--agentx-python` specifies the separate environment with `agentx-harness` installed;
- Example of the generated directory structure (actual artifacts are placed in the timestamped subdirectory `<timestamp>` under `--work-dir`, and `<run_id>` looks like `agentx_256k_batchsize_4`):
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

### agentx_raw Mode

In `agentx_raw` mode, the complete AgentX command is described by `--agentx-extra-arg` (only the options after `profile` are needed; `agentx profile` is prepended by AISBench automatically), and AISBench handles subprocess execution and run control:
```shell
ais_bench --mode agentx_raw \
  --work-dir ./agentx_raw_run \
  --agentx-python /opt/venvs/agentx113/bin/python \
  --agentx-extra-arg '{ --scenario agentx --url http://127.0.0.1:8000 --endpoint /v1/chat/completions --model qwen3.8 --concurrency 8 --public-dataset semianalysis_cc_traces_weka_062126_256k --benchmark-duration 900 }'
```
- `agentx_raw` accepts only the four subprocess arguments `--agentx-python`, `--agentx-bin`, `--agentx-env`, and `--agentx-extra-arg`, plus run-control arguments such as `--work-dir`, `--reuse`, and `--dry-run`.