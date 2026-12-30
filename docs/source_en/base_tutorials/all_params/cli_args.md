# User Configuration Parameters
AISBench Benchmark supports customizing the inference mode and evaluation process through two methods: [**Command Line Interface (CLI) Parameters**](#command-line-parameters) and [**Configuration Constant File**](#configuration-constant-file-parameters).


## Command Line Parameters

The basic calling format for command line parameters `[OPTIONS]` is as follows:
```bash
ais_bench [OPTIONS]
```

### Parameter Description
Based on the execution scenario, command line parameters are divided into six categories:
- Common Parameters
- Accuracy Evaluation Parameters (effective only when `--mode` is set to `all`, `infer`, `eval`, or `viz`)
- Performance Evaluation Parameters (effective only when `--mode` is set to `perf` or `perf_viz`)
- Agent Evaluation Parameters (effective only when `--mode` is set to `agent` or `agent_viz`)
- AgentX Evaluation Parameters (effective only when `--mode` is set to `agentx` or `agentx_raw`)
- Random Synthetic Dataset Parameters (effective only when `--datasets` specifies a random synthetic dataset)

`Accuracy Evaluation Parameters` take effect only when the `--mode` parameter is specified as `"all", "infer", "eval", "viz"`. `Performance Evaluation Parameters` take effect only when the `--mode` parameter is specified as `"perf", "perf_viz"`. `Agent Evaluation Parameters` take effect only when the `--mode` parameter is specified as `"agent", "agent_viz"`. `AgentX Evaluation Parameters` take effect only when the `--mode` parameter is specified as `"agentx", "agentx_raw"`. `Random Synthetic Dataset Parameters` take effect only when `--datasets` specifies a random synthetic dataset (such as `synthetic_gen_tokenid`, `synthetic_gen_string`). `Common Parameters` are not restricted by the task execution mode and can be specified in all modes.

### Common Parameters
Applicable to all modes and can be used in combination with accuracy or performance parameters.

| Parameter               | Description                                                                                                                                                                                                 | Example                          |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| `config` | Specifies the path to a custom configuration file. | `ais_bench /path/to/custom_config.py {other optional arguments}` |
| `--models` | Specifies the name of the model inference backend task (corresponding to a pre-implemented default model configuration file under the path `ais_bench/benchmark/configs/models`). Multiple task names are supported. For details, refer to 📚 [Supported Models](./models.md).<br> ⚠️ **Note**: This parameter is invalid when a custom configuration file path is specified. | `--models vllm_api_general`  |
| `--datasets` | Specifies the name of the dataset task (corresponding to a pre-implemented default dataset configuration file under the path `ais_bench/benchmark/configs/datasets`). Multiple dataset names are supported. For details, refer to 📚 [Supported Dataset Types](../../get_started/datasets.md#supported-dataset-types).<br> ⚠️ **Note**: This parameter is invalid when a custom configuration file path is specified. | `--datasets gsm8k_gen`    |
| `--summarizer` | Specifies the name of the result summary task (corresponding to a pre-implemented default configuration file under the path `ais_bench/benchmark/configs/summarizers`). For details, refer to 📚 [Supported Result Summary Tasks](./summarizer.md).<br> ⚠️ **Note**: This parameter is invalid when a custom configuration file path is specified. | `--summarizer medium`|
| `--mode` or `-m` | Running mode, optional values: `all`, `infer`, `eval`, `viz`, `perf`, `perf_viz`, `agent`, `agent_viz`, `agentx`, `agentx_raw`; default value is `all`.<br>For details, refer to 📚 [Running Mode Description](./mode.md). | `--mode infer`<br>`-m all`|
| `--reuse` or `-r`       | Specifies the timestamp in an existing working directory to continue execution and overwrite original results. Used in conjunction with the `--mode` parameter, it can resume interrupted inference, or perform accuracy calculation/visualization result printing based on existing inference results. If no parameter is added, the latest timestamp in the `--work-dir` is automatically selected. | `--reuse 20250126_144254`<br>`-r 20250126_144254` |
| `--work-dir` or `-w`    | Specifies the evaluation working directory for saving output results. Default path: `outputs/default`.                                                                                                       | `--work-dir /path/to/work`<br>`-w /path/to/work` |
| `--config-dir`          | Path to the folder where configuration files for `models`, `datasets`, and `summarizers` are stored. Default path: `ais_bench/benchmark/configs`.                                                          | `--config-dir /xxx/xxx`          |
| `--debug`               | Enables Debug mode. The mode is enabled if this parameter is configured, and disabled if not; disabled by default. In Debug mode, all logs are printed directly to the terminal. (In Debug mode, the `--max-num-workers` parameter is forced to 1, tasks are executed serially, and only single-core execution is used, which limits concurrency capabilities.)                              | `--debug`                        |
| `--dry-run`             | Enables Dry Run mode (prints logs to the screen without actually running tasks). The mode is enabled if this parameter is configured, and disabled if not; disabled by default.                              | `--dry-run`                      |
| `--max-workers-per-gpu` | Reserved parameter; not currently supported.                                                                                                                                                               | `--max-workers-per-gpu 1`        |
| `--merge-ds`            | Enables merged inference for datasets of the same type (runs multiple datasets for the same task together).                                                                                                 | `--merge-ds`                     |
| `--num-prompts`         | Specifies the number of test cases for the dataset (selected in dataset order). A positive integer must be passed. If the number exceeds the total number of cases in the dataset or no value is specified, the entire dataset is used for testing. Multiple values are supported, separated by spaces (paired one-to-one with `--batch-size`). | `--num-prompts 500`<br>`--num-prompts 4 8 16` |
| `--max-num-workers`     | Number of parallel tasks, range: `[1, number of CPU cores]`; default value: `1`. Invalid when `--debug` is specified; all tasks are executed serially. Note: In performance evaluation scenarios, an excessively high concurrency may cause resource contention among different processes, leading to inaccurate test results. | `--max-num-workers 2`            |
| `--cooldown`            | Seconds to wait between consecutive benchmark tasks. A non-negative finite number; defaults to `5`; set `0` to disable. Takes effect only when tasks run serially (`--max-num-workers 1`), preventing queued requests from the previous task from contaminating the next one; a single task or concurrency level has no between-level wait. | `--cooldown 5`                   |
| `--num-warmups`         | Number of warm-up runs before sending requests. Data is selected in dataset order for testing. When `num-warmups` exceeds the number of dataset entries, data from the dataset will be sent in a loop. Default value: `1`; set to `0` to disable warm-up. If all requests fail during the warmup phase, subsequent inference tasks will not be executed.                                                                                                          | `--num-warmups 10`               |
| `--response-anomaly` | Enables response anomaly detection with zero extra configuration: adding `--response-anomaly` to the command enables detection; omitting it leaves detection off by default. Detection is serially bound to the inference stage: after inference finishes, the workflow starts detection and waits for it to complete (the dedicated status board prints the final result) before entering the subsequent Judge / Eval / Summary stages; requires the service to return token ids and top-k logprobs. Only supported in `all`, `infer`, and `infer_judge` generation chains; performance mode and Agent evaluation modes are unsupported. See 📚 [Response Anomaly Detection](../../advanced_tutorials/response_anomaly_detection.md) for detailed usage. | `--response-anomaly` |
| `--response-anomaly-payload-retention` | Payload retention mode after anomaly detection: `all` keeps everything, `anomalies` keeps anomalous and detection-failed/unavailable Cases, `none` keeps nothing. Defaults to `anomalies`. | `--response-anomaly-payload-retention anomalies` |

### API Model Common Override Parameters

These arguments apply only to service-oriented inference backends whose model configuration has `attr="service"` (API models such as vLLM, Triton, MindIE, and TGI). They directly override common fields in those model configurations without requiring changes to the configuration files. For local models (`attr="local"`), explicitly specified API model arguments are ignored and a warning is logged.

> ⚠️ **Coverage Notes**:
> - For each executed model config with `attr="service"`, an explicitly specified parameter overrides the corresponding field (effective across multiple service-model tasks in the same command).
> - For local model configs (`attr="local"`), all explicitly specified API model arguments are ignored and a warning identifies the ignored arguments.
> - Only fields **already present** in a service model config are overridden; no new keys are added (so model classes that do not support a given field do not receive unexpected keywords, preserving backward compatibility). `--prefill-concurrency` is the exception: its default value is `0`, and it can be added to service model configs that do not explicitly declare it.
> - Parameters not explicitly specified are ignored (default `None`), keeping the original values in the config files.
> - The model-name field is written to `model` or `model_name` depending on the model `type` constructor signature: VLLM classes use `model`, Triton uses `model_name`; when the type accepts neither (e.g. MindIE, TGI), a warning is printed and the value is skipped.

| Parameter | Description (`attr="service"` models only) | Example |
| ---- | ---- | ---- |
| `--path` | Overrides the `path` field (Tokenizer/model vocabulary path) | `--path /weight/Qwen` |
| `--model-name` | Overrides the model name, written to `model` or `model_name` based on the model `type` (VLLM→`model`, Triton→`model_name`; warning+skip for MindIE/TGI) | `--model-name Qwen` |
| `--request-rate` | Overrides `request_rate` (request sending rate) | `--request-rate 10` |
| `--prefill-concurrency` | Sets the global Prefill concurrency limit across all workers; requires `stream=True`; `0` disables it. Timestamp, Prefill, and `request_rate`/`traffic_cfg` scheduling modes are mutually exclusive | `--prefill-concurrency 8` |
| `--retry` | Overrides `retry` (max retries per request) | `--retry 3` |
| `--api-key` | Overrides `api_key` (custom API key) | `--api-key sk-xxx` |
| `--host-ip` | Overrides `host_ip` (inference service IP) | `--host-ip 127.0.0.1` |
| `--host-port` | Overrides `host_port` (inference service port) | `--host-port 8000` |
| `--url` | Overrides `url` (custom URL path for the inference service) | `--url http://x.x.x.x:8000/v1` |
| `--max-out-len` | Overrides `max_out_len` (max output tokens) | `--max-out-len 1024` |
| `--batch-size` | Overrides `batch_size` (max request concurrency); multiple values are supported, separated by spaces | `--batch-size 4`<br>`--batch-size 4 8 16` |
| `--trust-remote-code` | Overrides `trust_remote_code` (whether the tokenizer trusts remote code); supports `--trust-remote-code` / `--no-trust-remote-code` | `--no-trust-remote-code` |
| `--generation-kwargs` | Overrides `generation_kwargs` (generation parameters) as a JSON object, **replacing** the config dict entirely | `--generation-kwargs '{"temperature": 0.5}'` |
| `--model-abbr` | Overrides the model `abbr` (unique identifier of the service task); when `--batch-size` has multiple values, `-bs{N}` is appended to the `--model-abbr` value for distinction | `--model-abbr vllm-api-general-chat` |
| `--stream` / `--no-stream` | Overrides `stream` (whether responses are streamed); supports `--stream` / `--no-stream`. Only streaming runs can measure TTFT/TPOT/ITL; non-streaming combinations print a warning and leave the related metrics empty in the summary | `--no-stream` |
| `--use-timestamp` / `--no-use-timestamp` | Overrides `use_timestamp` (whether to use server-returned timestamps for latency); supports both forms. `request_rate` is ignored when enabled | `--use-timestamp` |


### Accuracy Evaluation Parameters
Valid only when the mode is `all`, `infer`, `eval`, or `viz`.

| Parameter               | Description                                                                 | Example              |
| ----------------------- | --------------------------------------------------------------------------- | -------------------- |
| `--dump-eval-details`   | Toggle to dump details of the evaluation process. Enabled if configured, disabled if not; disabled by default. | `--dump-eval-details`|
| `--dump-extract-rate`   | Toggle to dump evaluation speed data. Enabled if configured, disabled if not; disabled by default.             | `--dump-extract-rate`|


### Performance Evaluation Parameters
Valid only when the mode is `perf` or `perf_viz`.

| Parameter               | Description                                                                                                                                                                                                 | Example              |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| `--pressure` | Switch to enable performance pressure testing mode. Effective only when `--mode perf` is set. Enabled if this parameter is configured, disabled if not; disabled by default. For details on pressure testing, refer to 📚 [Enabling Steady-State Testing with Stress Testing](../../advanced_tutorials/stable_stage.md#enabling-steady-state-testing-with-stress-testing). | `--pressure`|
| `--pressure-time`       | Duration of pressure testing. Only takes effect when `--pressure` mode is specified. Unit: seconds; default value: 15 seconds; value range: `[1, 86400]` (i.e., 1 second to 24 hours).                     | `--pressure-time 30` |
| `--spec-decode`         | Enable speculative decoding metrics collection from the inference server's Prometheus `/metrics` endpoint. Only effective in `--mode perf`. For detailed usage, see 📚 [Speculative Decoding Metrics Collection](../../advanced_tutorials/spec_decode.md). | `--spec-decode` |

### Agent Evaluation Parameters
Effective only when `--mode` is `agent` or `agent_viz`. AISBench runs agent evaluation through [Harbor](https://github.com/harbor-framework/harbor); unified semantic parameters (model service base url / API key / LLM call parameters, etc.) are translated automatically by `AgentParamAdapter` into each agent's private kwargs / environment variables. For detailed usage, see 📚 [Agent Evaluation](../scenes_intro/agent_benchmark.md).

| Parameter | Description | Example |
| ---- | ---- | ---- |
| `-a` / `--agent` | Agent name (a Harbor `AgentName`, e.g. `terminus-2`, `claude-code`) or a custom agent import path `module.path:ClassName` | `-a terminus-2` |
| `--agent-import-path` | Import path of a custom agent (`module.path:ClassName`) | `--agent-import-path my.pkg:MyAgent` |
| `--model` | Model name used by the agent (repeatable, corresponding to config `model_names`) | `--model hosted_vllm/qwen3` |
| `--api-base` | Model service base url (unified semantic, translated by the agent adapter) | `--api-base http://0.0.0.0:8080/v1` |
| `--agent-api-key` | Model service API key (unified semantic, translated by the agent adapter) | `--agent-api-key sk-xxx` |
| `--ak` / `--agent-kwarg` | Additional agent kwargs in `key=value` format (repeatable) | `--ak max_tokens=4096` |
| `--ae` / `--agent-env` | Environment variables passed to the agent in `KEY=VALUE` format (repeatable) | `--ae OPENAI_API_KEY=sk-xxx` |
| `--agent-deps` | Path to an offline agent deps bundle (`<agent>.tar.gz`, or a directory auto-matched by base image) | `--agent-deps /path/to/agent.tar.gz` |
| `-p` / `--agent-dataset-path` | Local dataset path (also supports a single task directory) | `-p /path/to/terminal-bench-2` |
| `-d` / `--dataset` | Remote dataset `name@version` (registry or package `org/name@ref`) | `-d my_dataset@v1` |
| `-n` / `--n-concurrent` | Number of concurrent trials | `-n 5` |
| `-k` / `--n-attempts` | Number of attempts per trial | `-k 1` |
| `-e` / `--environment` | Harbor environment type (`docker`, `daytona`, `e2b`, `modal`, etc.) | `-e docker` |
| `--timeout-multiplier` | Task timeout multiplier | `--timeout-multiplier 1.0` |
| `--max-retries` | Maximum number of retry attempts | `--max-retries 0` |
| `--include-task-name` | Task names to include (supports glob, repeatable) | `--include-task-name '*astropy*'` |
| `--exclude-task-name` | Task names to exclude (supports glob, repeatable) | `--exclude-task-name '*failed*'` |
| `--n-tasks` | Maximum number of tasks to take from the dataset | `--n-tasks 10` |
| `--disable-verification` | Disable the verifier | `--disable-verification` |
| `--force-build` / `--no-force-build` | Whether to force rebuild the environment | `--no-force-build` |
| `--host-network` | Run all task containers sharing the host network (docker-compose network_mode: host) | `--host-network` |
| `--extra-docker-compose` | Additional Docker Compose overlay file (repeatable, one file each) | `--extra-docker-compose /path/to/overlay1.yaml --extra-docker-compose /path/to/overlay2.yaml` |
| `--delete` / `--no-delete` | Whether to delete the environment after completion | `--no-delete` |
| `--purge-exception-cases` | Delete all case directories that ended with an exception before execution to auto-retry them; **effective only when `--reuse` is set** | `--reuse <ts> --purge-exception-cases` |
| `-q` / `--quiet` | Suppress per-trial progress output | `--quiet` |
| `-y` / `--yes` | Automatically confirm environment variable prompts | `--yes` |
| `--env-file` | Path to a `.env` file | `--env-file /path/to/.env` |
| `--monitor-port` | Harbor monitoring HTTP service port (`0` = off, default `0`) | `--monitor-port 8788` |

### Random Synthetic Dataset Parameters

These parameters override configuration fields of **random synthetic datasets**. They take effect only when `--datasets` specifies a random synthetic dataset (`synthetic_gen_tokenid`, `synthetic_gen_string`, etc.), and only one random synthetic dataset may be specified per run. All parameters are single-valued and map 1:1 to existing dataset config fields.

| Parameter | Description | Example |
| ---- | ---- | ---- |
| `--request-count` | Overrides `RequestCount` (total number of generated requests) | `--request-count 32` |
| `--tokenid-config-request-size` | Overrides `TokenIdConfig.RequestSize` (number of tokens per request), takes effect only when `--datasets synthetic_gen_tokenid` | `--tokenid-config-request-size 8192` |
| `--tokenid-config-prefix-len` | Overrides `TokenIdConfig.PrefixLen` (number of common prefix tokens per request), takes effect only when `--datasets synthetic_gen_tokenid` | `--tokenid-config-prefix-len 4096` |
| `--string-config-input` | Overrides `StringConfig.Input` as a JSON object, takes effect only when `--datasets synthetic_gen_string` | `--string-config-input '{"Method": "uniform", "Params": {"MinValue": 100, "MaxValue": 200}}'` |
| `--string-config-output` | Overrides `StringConfig.Output` as a JSON object, takes effect only when `--datasets synthetic_gen_string` | `--string-config-output '{"Method": "uniform", "Params": {"MinValue": 50, "MaxValue": 100}}'` |
| `--dataset-abbr` | Overrides the dataset `abbr` (unique identifier of the dataset in the evaluation task) | `--dataset-abbr my-synth` |

> ⚠️ **Note**: `--tokenid-config-*` can be used only with `--datasets synthetic_gen_tokenid`, and `--string-config-*` only with `--datasets synthetic_gen_string`; a type mismatch fails before startup. Use `--request-count` to adjust the total number of requests of any random synthetic dataset.

### AgentX Evaluation Parameters

These parameters take effect only when `--mode agentx` or `--mode agentx_raw` is set. In `agentx` mode, AISBench composes the complete Harness command; `agentx_raw` only requires `--agentx-extra-arg`, and the complete command is described by that argument. For detailed usage, see 📚 [AgentX Weka Trace Dataset Performance Benchmarking](../../extended_benchmark/agentx/agentx.md).

| Parameter | Description | Example |
| ---- | ---- | ---- |
| `--endpoint` | Chat Completions endpoint path, default `/v1/chat/completions` | `--endpoint /v1/chat/completions` |
| `--agentx-dataset-variant` | Corpus version: `full` or `256k`; required in `agentx` mode, and no longer inferred from the model name | `--agentx-dataset-variant 256k` |
| `--agentx-dataset-path` | Local Weka trace directory (containing `traces.jsonl`); if not specified, the public dataset downloaded by the Harness is used | `--agentx-dataset-path /data/cc-traces-256k` |
| `--agentx-run-mode` | Run scope: `benchmark` keeps the official preset; `smoke` allows short runs whose results are not formal conclusions | `--agentx-run-mode smoke` |
| `--agentx-duration` | Profiling duration in seconds, mapped to `--benchmark-duration`; benchmark requires >=900 (default 3600), smoke defaults to 60 | `--agentx-duration 900` |
| `--agentx-trace-limit` | Limits the number of traces available for sending, mapped to `--num-dataset-entries`; available only in smoke mode, default 4 | `--agentx-trace-limit 8` |
| `--agentx-python` | Path to the interpreter with `agentx-harness` installed | `--agentx-python /opt/venvs/agentx/bin/python` |
| `--agentx-bin` | Path to the agentx executable; by default it is looked up in the same directory as `--agentx-python` | `--agentx-bin /opt/venvs/agentx/bin/agentx` |
| `--agentx-env` | Extra environment variables passed to the Harness subprocess, in `KEY=VALUE` format | `--agentx-env VLLM_LOGGING_LEVEL=WARNING` |
| `--agentx-extra-arg` | Raw arguments appended to the end of `agentx profile`; when they conflict with same-name arguments generated by AISBench, AISBench takes precedence; required in `agentx_raw` mode, where it must describe the complete command | `--agentx-extra-arg '{ --random-seed 0 }'` |

> ⚠️ **Note**:
> - `agentx` mode requires `--url`, `--model-name`, `--path`, and `--agentx-dataset-variant`.
> - `agentx_raw` accepts only the four subprocess parameters `--agentx-python`, `--agentx-bin`, `--agentx-env`, and `--agentx-extra-arg`, plus run-control parameters such as `--work-dir`, `--reuse`, `--dry-run`, and `--debug`; `--batch-size`, `--url`, `--api-key`, `--agentx-duration`, `--agentx-run-mode`, etc. fail immediately.
> - Wrap the whole value of `--agentx-extra-arg` in single quotes; otherwise fragments such as `--api-key=...` inside it are parsed as AISBench's own arguments and leave values missing.

## Configuration Constant File Parameters
Some global constants are not restricted by task type, and it is recommended to keep their default values. If customization is required, edit the constant file: [`global_consts.py`](https://github.com/AISBench/benchmark/tree/master/ais_bench/benchmark/global_consts.py) for configuration.

The currently supported parameter configurations are as follows:

| Parameter Name | Description | Value Range / Requirements |
| ----------- | ----------- | ----------- |
| `WORKERS_NUM` | Number of processes used for sending requests. The default value is 0, which means automatic allocation based on the maximum number of concurrent requests configured by the user. (Invalid when the command-line parameter `--debug` is specified; single-core execution is used for sending requests, which limits concurrency capabilities.) | [0, number of CPU cores] |
| `MAX_CHUNK_SIZE` | Maximum cache size for a single chunk returned by the streaming inference model backend. The default value is 65535 bytes (64KB). | `(0, 16777216]` (Unit: Byte) |
| `REQUEST_TIME_OUT` | Timeout period for the client to wait for a response after sending a request. The default value is None, meaning infinite waiting (always waiting for the model to return results). | `None` or `>0` (Unit: seconds) |
| `LOG_LEVEL` | Log level, optional values: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. Default value: `INFO`. | `[DEBUG, INFO, WARNING, ERROR, CRITICAL]` |
| `PRESSURE_TIME` | Duration of pressure testing; effective only when `--pressure` is specified. Unit: seconds. (This parameter will be deprecated in a future version; use `--pressure-time` instead.) | `[1, 86400]` (i.e., 1 second to 24 hours) |
| `CONNECTION_ADD_RATE` | Concurrency thread creation rate: the number of new concurrent threads per second until the maximum concurrency limit is reached. Effective only when `--pressure` is specified. (This parameter will be deprecated in a future version; modify the `request_rate` parameter in the model config instead.) | `> 0.1` (Unit: threads/second) |
