# 用户配置参数
AISBench Benchmark 支持通过 [**命令行参数（CLI）**](#命令行参数
) 和 [**配置常量文件**](#配置常量文件参数) 两种方式，自定义推理模式和评测流程。

## 命令行参数

命令行参数 `[OPTIONS]` 的基本调用格式：
```bash
ais_bench [OPTIONS]
```
### 参数说明
根据执行场景，命令行参数分为六大类：

- 公共参数
- 精度测评参数（仅在 `--mode` 为 `all、infer、eval` 或 `viz` 时生效）
- 性能测评参数（仅在 `--mode` 为 `perf` 或 `perf_viz` 时生效）
- Agent 测评参数（仅在 `--mode` 为 `agent` 或 `agent_viz` 时生效）
- AgentX 测评参数（仅在 `--mode` 为 `agentx` 或 `agentx_raw` 时生效）
- 随机合成数据集参数（仅在 `--datasets` 指定随机合成数据集时生效）

`精度测评参数`只有在`--mode`参数指定为`"all", "infer", "eval", "viz"`时生效，`性能测评参数`只有在`--mode`参数指定为`"perf", "perf_viz"`时生效，`Agent测评参数`只有在`--mode`参数指定为`"agent", "agent_viz"`时生效，`AgentX测评参数`只有在`--mode`参数指定为`"agentx", "agentx_raw"`时生效，`随机合成数据集参数`仅在 `--datasets` 指定随机合成数据集（如 `synthetic_gen_tokenid`、`synthetic_gen_string`）时生效，`公共参数`则不区分任务执行模式，在所有模式下均可指定。

### 公共参数
适用于所有模式，可同时与精度或性能参数联合使用。
| 参数| 说明| 示例|
| ---- | ---- | ----|
|`config`|指定自定义配置文件路径|`ais_bench /path/to/custom_config.py {other optional arguments}`|
| `--models`| 指定模型推理后端任务名称（对应 `ais_bench/benchmark/configs/models` 路径下一个已经实现的默认模型配置文件），支持传入多个任务名称。详情参考📚 [支持的模型](./models.md)。<br> ⚠️注意：指定了自定义配置文件路径后此参数无效| `--models vllm_api_general`  |
| `--datasets`   | 指定数据集任务名称（对应 `ais_bench/benchmark/configs/datasets` 路径下一个已经实现的默认数据集配置文件），可传入多个。详情参考📚 [支持数据集类型](../../get_started/datasets.md#支持数据集类型)。<br> ⚠️注意：指定了自定义配置文件路径后此参数无效| `--datasets gsm8k_gen`    |
| `--summarizer` | 指定结果总结任务名称（对应 `ais_bench/benchmark/configs/summarizers` 路径下一个已经实现的默认模型配置文件）。详情参考📚 [支持的结果汇总任务](./summarizer.md) 。<br> ⚠️注意：指定了自定义配置文件路径后此参数无效| `--summarizer medium`|
| `--mode` 或 `-m`| 运行模式，可选：`all`、`infer`、`eval`、`viz`、`perf`、`perf_viz`、`agent`、`agent_viz`、`agentx`、`agentx_raw`；默认 `all`。<br>详细请见 📚 [运行模式说明](./mode.md)。 | `--mode infer`<br>`-m all`|
| `--reuse` 或 `-r`| 指定已有工作目录下的时间戳，继续执行并覆盖原有结果。结合`--mode`参数值，可用于推理中断续推，或基于已有推理结果执行精度计算、可视化结果打印。若不加参，则自动选取 `--work-dir` 下最新时间戳。| `--reuse 20250126_144254`<br>`-r 20250126_144254` |
| `--work-dir` 或 `-w`     | 指定评测工作目录，用于保存输出结果。默认 `outputs/default`。| `--work-dir /path/to/work`<br>`-w /path/to/work` |
| `--config-dir` | `models`，`datasets`和`summarizers`配置文件所在的文件夹路径，默认 `ais_bench/benchmark/configs`。    | `--config-dir /xxx/xxx`   |
| `--debug` | 开启 Debug 模式，配置该参数表示开启，未配置表示关闭，默认未配置。debug模式下所有日志将直接打印在终端。(debug模式下`--max-num-workers`参数将强制设置为1，串行执行每个任务，且只会调用单核执行任务，并发能力受限)    | `--debug`   |
| `--dry-run`    | 开启 Dry Run 模式（只打屏不实际跑任务）开关，配置该参数表示开启，未配置表示关闭，默认未配置。  | `--dry-run` |
| `--max-workers-per-gpu` | 预留参数，暂不支持。 | `--max-workers-per-gpu 1` |
| `--merge-ds`   | 开启同类数据集合并推理（同一任务多数据集一起跑）。| `--merge-ds`|
| `--num-prompts` | 指定数据集测评条数（按照数据集顺序选取），需传入正整数，超过数据集条数或默认情况下表示对全量数据集进行测评。支持传入多个值，空格分隔（与 `--batch-size` 一一对应）。 | `--num-prompts 500`<br>`--num-prompts 4 8 16` |
| `--max-num-workers`   | 并行任务数，范围 `[1, CPU 核数]`，默认 `1`。在指定`--debug`时配置无效，所有任务串行执行。注意：性能测评场景下，并发数过高可能会导致不同进程出现资源抢占，导致测试结果失真。  | `--max-num-workers 2` |
| `--cooldown` | 相邻两个测试任务之间的等待秒数，非负有限数，默认 `5`；设为 `0` 表示不等待。仅在 `--max-num-workers 1` 串行执行时生效，避免上一任务的排队请求污染下一任务；单任务/单档运行无档间等待。 | `--cooldown 5` |
|`--num-warmups`|发送请求前预热次数，按照数据集顺序选取数据进行测试，大概num-warmups大于数据集条数时，会循环发送数据集中数据。默认 `1`；若设为0，则不预热。如果warmup阶段所有请求失败，后续推理任务将不会执行。| `--num-warmups 10` |
| `--response-anomaly` | 开启推理响应异常检测，无需额外配置：命令行增加 `--response-anomaly` 即开启，不增加默认不开启。检测串行绑定在推理阶段内：推理结束后启动检测并等待其完成（专属状态面板打印最终结果后）才进入后续 Judge / Eval / 汇总流程；需服务返回 token id 与 top-k logprobs。仅支持 `all`、`infer`、`infer_judge` 普通生成链路，不支持性能模式与 Agent 测评模式。详细用法见 📚 [推理响应异常检测](../../advanced_tutorials/response_anomaly_detection.md)。 | `--response-anomaly` |
| `--response-anomaly-payload-retention` | 异常检测完成后的 payload 保存模式：`all` 保存全部，`anomalies` 保存异常及检测失败/不可用 Case，`none` 不保存。默认 `anomalies`。 | `--response-anomaly-payload-retention anomalies` |

### API 模型通用覆盖参数

这些参数仅适用于模型配置中 `attr="service"` 的服务化推理后端（API 模型，如 vLLM、Triton、MindIE、TGI 等），用于在不修改配置文件的前提下，通过命令行直接覆盖这些模型配置中的常用字段。对于本地模型（`attr="local"`），显式指定的 API 模型参数会被忽略并打印 warning。

> ⚠️ **覆盖范围说明**：
> - 对于每个 `attr="service"` 的模型配置，命令行显式指定的参数会覆盖其中的对应字段（同一命令下多个服务化模型任务均生效）。
> - 对于本地模型配置（`attr="local"`），所有显式指定的 API 模型参数都会被忽略，并通过 warning 提示被忽略的参数。
> - 仅覆盖服务化模型配置中**已存在的字段**，不新增字段（避免向不支持某字段的模型类传入多余参数，保证向后兼容）。`--prefill-concurrency` 除外，该参数默认值为 `0`，可添加到未显式声明它的服务化模型配置中。
> - 未显式指定的参数不生效（默认 `None`），配置文件中保持原值。
> - `model` / `model_name` 字段按模型 `type` 的构造签名自动选择写入目标：VLLM 系列写入 `model`，Triton 写入 `model_name`；模型类型两者都不接收（如 MindIE、TGI）时打印 warning 并跳过。

| 参数 | 说明（仅适用于 `attr="service"` 的模型） | 示例 |
| ---- | ---- | ---- |
| `--path` | 覆盖模型配置的 `path` 字段（Tokenizer/模型序列化词表文件路径） | `--path /weight/Qwen` |
| `--model-name` | 覆盖模型名。按模型 `type` 自动写入 `model` 或 `model_name` 字段（VLLM→`model`，Triton→`model_name`；MindIE/TGI 不接收时 warning 跳过） | `--model-name Qwen` |
| `--request-rate` | 覆盖 `request_rate`（请求发送速率） | `--request-rate 10` |
| `--prefill-concurrency` | 设置全局 Prefill 并发上限，要求模型配置 `stream=True`；`0` 表示关闭。不能与 timestamp 或 request_rate/traffic 调度模式同时启用 | `--prefill-concurrency 8` |
| `--retry` | 覆盖 `retry`（每个请求最大重试次数） | `--retry 3` |
| `--api-key` | 覆盖 `api_key`（自定义 API key） | `--api-key sk-xxx` |
| `--host-ip` | 覆盖 `host_ip`（推理服务 IP） | `--host-ip 127.0.0.1` |
| `--host-port` | 覆盖 `host_port`（推理服务端口） | `--host-port 8000` |
| `--url` | 覆盖 `url`（自定义访问推理服务的 URL 路径） | `--url http://x.x.x.x:8000/v1` |
| `--max-out-len` | 覆盖 `max_out_len`（推理输出最大 token 数） | `--max-out-len 1024` |
| `--batch-size` | 覆盖 `batch_size`（请求最大并发数），支持传入多个值，空格分隔 | `--batch-size 4`<br>`--batch-size 4 8 16` |
| `--trust-remote-code` | 覆盖 `trust_remote_code`（tokenizer 是否信任远程代码），支持 `--trust-remote-code` / `--no-trust-remote-code` 两种形态 | `--no-trust-remote-code` |
| `--generation-kwargs` | 覆盖 `generation_kwargs`（推理生成参数），以 JSON 对象形式传入，**整体替换**配置中的 dict | `--generation-kwargs '{"temperature": 0.5}'` |
| `--model-abbr` | 覆盖模型 `abbr`（服务化任务唯一标识）；当`--batch-size`存在多个值时，`--model-abbr`值后会追加 `-bs{N}`作区分 | `--model-abbr vllm-api-general-chat` |
| `--stream` / `--no-stream` | 覆盖 `stream`（是否流式返回），支持 `--stream` / `--no-stream` 两种形态。仅流式可测得 TTFT/TPOT/ITL；非流式组合会打印 warning，汇总结果中相关指标留空 | `--no-stream` |
| `--use-timestamp` / `--no-use-timestamp` | 覆盖 `use_timestamp`（是否使用服务端返回的时间戳计算时延），支持两种形态；开启后 `request_rate` 不生效 | `--use-timestamp` |

### 精度测评参数
仅在模式为 `all、infer、eval` 或 `viz` 时有效。
| 参数| 说明  | 示例|
| ---- | ---- | ---- |
| `--dump-eval-details` | 是否dump出评测过程细节的开关，配置该参数表示开启，未配置表示关闭，默认未配置。  | `--dump-eval-details` |
| `--dump-extract-rate` | 是否dump出评测速度的开关，配置该参数表示开启，未配置表示关闭，默认未配置。    | `--dump-extract-rate` |

### 性能测评参数
仅在模式为 `perf` 或 `perf_viz` 时有效。
| 参数| 说明| 示例 |
| ---- | ---- | ---- |
| `--pressure`   | 	是否开启性能压测方式的开关，仅当 `--mode perf` 时有效，配置该参数表示开启，未配置表示关闭，默认未配置。压力测试详情可参考:📚 [压力测试使能稳态测试](../../advanced_tutorials/stable_stage.md#压力测试使能稳态测试)。| `--pressure`|
|`--pressure-time`|压测持续时间，仅在指定 `--pressure` 模式时生效。单位为秒，默认15秒，取值范围为 `[1, 86400]`（即 1 秒 至 24 小时）。| `--pressure-time 30`|
|`--spec-decode`|启用投机推理（Speculative Decoding）指标采集，从推理服务的 Prometheus `/metrics` 端点拉取指标。仅在 `--mode perf` 时有效。详细用法见 📚 [投机推理指标采集](../../advanced_tutorials/spec_decode.md)。| `--spec-decode` |

### Agent 测评参数
仅在模式为 `agent` 或 `agent_viz` 时有效。AISBench 通过 [Harbor](https://github.com/harbor-framework/harbor) 执行 Agent 测评，统一语义参数（模型服务 base url / API key / LLM 调用参数等）会由 `AgentParamAdapter` 自动转换为各 Agent 私有的 kwargs / 环境变量传入方式。详细用法见 📚 [Agent 测评](../../base_tutorials/scenes_intro/agent_benchmark.md)。

| 参数 | 说明 | 示例 |
| ---- | ---- | ---- |
| `-a` / `--agent` | Agent 名称（Harbor `AgentName`，如 `terminus-2`、`claude-code`）或自定义 Agent 的导入路径 `module.path:ClassName` | `-a terminus-2` |
| `--agent-import-path` | 自定义 Agent 的导入路径（`module.path:ClassName`） | `--agent-import-path my.pkg:MyAgent` |
| `--model` | Agent 所使用模型的名称（可多次传入，对应配置 `model_names`） | `--model hosted_vllm/qwen3` |
| `--api-base` | 模型服务 base url（统一语义，Agent 适配器自动转换） | `--api-base http://0.0.0.0:8080/v1` |
| `--agent-api-key` | 模型服务 API key（统一语义，Agent 适配器自动转换） | `--agent-api-key sk-xxx` |
| `--ak` / `--agent-kwarg` | 附加的 Agent 入参，`key=value` 格式（可多次传入） | `--ak max_tokens=4096` |
| `--ae` / `--agent-env` | 传递给 Agent 的环境变量，`KEY=VALUE` 格式（可多次传入） | `--ae OPENAI_API_KEY=sk-xxx` |
| `--agent-deps` | 离线 Agent 依赖包路径（`<agent>.tar.gz`，或按基础镜像自动匹配的目录） | `--agent-deps /path/to/agent.tar.gz` |
| `-p` / `--agent-dataset-path` | 本地数据集路径（也支持单一 task 目录） | `-p /path/to/terminal-bench-2` |
| `-d` / `--dataset` | 远程数据集 `name@version`（registry 或 package `org/name@ref`） | `-d my_dataset@v1` |
| `-n` / `--n-concurrent` | 并发运行的 trial 数量 | `-n 5` |
| `-k` / `--n-attempts` | 每个 trial 的尝试次数 | `-k 1` |
| `-e` / `--environment` | Harbor 环境类型（`docker`、`daytona`、`e2b`、`modal` 等） | `-e docker` |
| `--timeout-multiplier` | 任务超时倍数 | `--timeout-multiplier 1.0` |
| `--max-retries` | 任务最大重试次数 | `--max-retries 0` |
| `--include-task-name` | 需要包含的任务名（支持 glob，可多次传入） | `--include-task-name '*astropy*'` |
| `--exclude-task-name` | 需要排除的任务名（支持 glob，可多次传入） | `--exclude-task-name '*failed*'` |
| `--n-tasks` | 从数据集选取的最大任务数量 | `--n-tasks 10` |
| `--disable-verification` | 禁用 verifier | `--disable-verification` |
| `--force-build` / `--no-force-build` | 是否强制重建环境 | `--no-force-build` |
| `--host-network` | 所有任务容器共享宿主网络（docker-compose network_mode: host） | `--host-network` |
| `--extra-docker-compose` | 附加的 Docker Compose overlay 文件（可多次传入，每次一个文件） | `--extra-docker-compose /path/to/overlay1.yaml --extra-docker-compose /path/to/overlay2.yaml` |
| `--delete` / `--no-delete` | 完成后是否删除环境 | `--no-delete` |
| `--purge-exception-cases` | 执行前删除所有因异常结束的 case 目录，实现自动重试；**仅在 `--reuse` 指定时生效** | `--reuse <ts> --purge-exception-cases` |
| `-q` / `--quiet` | 抑制单个 trial 的进度显示 | `--quiet` |
| `-y` / `--yes` | 自动确认环境变量提示 | `--yes` |
| `--env-file` | `.env` 文件路径 | `--env-file /path/to/.env` |
| `--monitor-port` | Harbor 监控 HTTP 服务端口（`0` = 关闭，默认 `0`） | `--monitor-port 8788` |

### 随机合成数据集参数

这些参数用于覆盖**随机合成数据集**的配置字段，仅在 `--datasets` 指定了随机合成数据集（`synthetic_gen_tokenid`、`synthetic_gen_string` 等）时生效，且一次运行只允许指定一个随机合成数据集。参数均为单值，与数据集已存在的配置字段 1:1 对应。

| 参数 | 说明 | 示例 |
| ---- | ---- | ---- |
| `--request-count` | 覆盖 `RequestCount`（生成的请求总数） | `--request-count 32` |
| `--tokenid-config-request-size` | 覆盖 `TokenIdConfig.RequestSize`（请求token数量），仅在 `--datasets synthetic_gen_tokenid`时生效  | `--tokenid-config-request-size 8192` |
| `--tokenid-config-prefix-len` | 覆盖 `TokenIdConfig.PrefixLen`（请求的公共前缀token数量），仅在 `--datasets synthetic_gen_tokenid` 时生效 | `--tokenid-config-prefix-len 4096` |
| `--string-config-input` | 覆盖 `StringConfig.Input`，以 JSON 对象形式传入，仅在 `--datasets synthetic_gen_string` 时生效 | `--string-config-input '{"Method": "uniform", "Params": {"MinValue": 100, "MaxValue": 200}}'` |
| `--string-config-output` | 覆盖 `StringConfig.Output`，以 JSON 对象形式传入，仅在 `--datasets synthetic_gen_string` 时生效 | `--string-config-output '{"Method": "uniform", "Params": {"MinValue": 50, "MaxValue": 100}}'` |
| `--dataset-abbr` | 覆盖数据集 `abbr`（测评任务中数据集的唯一标识） | `--dataset-abbr my-synth` |

> ⚠️ **注意**：`--tokenid-config-*` 只能在 `--datasets synthetic_gen_tokenid` 时生效，`--string-config-*` 只能在 `--datasets synthetic_gen_string` 时生效；类型不匹配时会在启动前报错，可使用 `--request-count` 调整任意随机合成数据集的请求总数。

### AgentX 测评参数

这些参数仅在 `--mode agentx` 或 `--mode agentx_raw` 时生效。`agentx` 由 AISBench 组装完整 Harness 命令；`agentx_raw` 只要求 `--agentx-extra-arg`，完整命令由该参数描述。详细用法见 📚 [AgentX Weka Trace数据集性能测评](../../extended_benchmark/agentx/agentx.md)。

| 参数 | 说明 | 示例 |
| ---- | ---- | ---- |
| `--endpoint` | Chat Completions 端点路径，默认 `/v1/chat/completions` | `--endpoint /v1/chat/completions` |
| `--agentx-dataset-variant` | 语料版本：`full` 或 `256k`；`agentx` 模式必填，不做模型名推断 | `--agentx-dataset-variant 256k` |
| `--agentx-dataset-path` | 本地 Weka trace 目录（含 `traces.jsonl`）；不指定时使用公共数据集（由 Harness 下载） | `--agentx-dataset-path /data/cc-traces-256k` |
| `--agentx-run-mode` | 运行口径：`benchmark` 保留官方 preset，`smoke` 允许短跑且结果不作为正式结论 | `--agentx-run-mode smoke` |
| `--agentx-duration` | profiling 时长（秒），映射为 `--benchmark-duration`；benchmark 需 ≥900（缺省 3600），smoke 缺省 60 | `--agentx-duration 900` |
| `--agentx-trace-limit` | 限制可用于发送的 trace 条数，映射为 `--num-dataset-entries`；仅在 smoke 模式可用，缺省 4 | `--agentx-trace-limit 8` |
| `--agentx-python` | 安装了 `agentx-harness` 的解释器路径 | `--agentx-python /opt/venvs/agentx/bin/python` |
| `--agentx-bin` | agentx 可执行文件路径；缺省按 `--agentx-python` 同目录查找 | `--agentx-bin /opt/venvs/agentx/bin/agentx` |
| `--agentx-env` | 传给 Harness 子进程的额外环境变量，`KEY=VALUE` 格式 | `--agentx-env VLLM_LOGGING_LEVEL=WARNING` |
| `--agentx-extra-arg` | 追加到 `agentx profile` 末尾的原始参数；当参数与 AISBench 生成的同名参数冲突时，AISBench优先；`agentx_raw` 模式必填且需描述完整命令 | `--agentx-extra-arg '{ --random-seed 0 }'` |

> ⚠️ **注意**：
> - `agentx` 模式必须提供 `--url`、`--model-name`、`--path`、`--agentx-dataset-variant`。
> - `agentx_raw` 只接受 `--agentx-python`、`--agentx-bin`、`--agentx-env`、`--agentx-extra-arg` 四个子进程参数，以及 `--work-dir`、`--reuse`、`--dry-run`、`--debug` 等运行控制参数；`--batch-size`、`--url`、`--api-key`、`--agentx-duration`、`--agentx-run-mode` 等会直接报错。
> - `--agentx-extra-arg` 的整段值建议用单引号包住，否则如果其中存在 `--api-key=...` 等类似参数会被解析成 AISBench 自己的参数导致取值缺失。

## 配置常量文件参数

部分全局常量不区分任务类型，推荐保持默认；如需自定义，可编辑常量文件：[`global_consts.py`](https://github.com/AISBench/benchmark/tree/master/ais_bench/benchmark/global_consts.py)配置。
当前支持的参数配置如下：
| 参数名| 说明| 取值范围 / 要求 |
| ----------- | ----------- | ----------- |
|`WORKERS_NUM`|请求发送所用的进程数。 默认为0， 根据用户配置的请求最大并发数自动分配。（在指定命令行参数`--debug`时配置无效，调用单核发送请求，并发能力存在限制）|[0, cpu核数]|
| `MAX_CHUNK_SIZE` | 流式推理模型后端返回的单个 chunk 最大缓存大小。默认值为 65535 字节（64KB）。 | `(0, 16777216]`（单位：Byte） |
| `REQUEST_TIME_OUT` | Client 端请求发送后等待返回的超时时间。默认为 None，即无限等待，始终等待模型返回结果。 | `None` 或 `>0`（单位：秒）|
|`LOG_LEVEL`|日志级别，可选：`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`。默认 `INFO`。|`[DEBUG, INFO, WARNING, ERROR, CRITICAL]`|
| `PRESSURE_TIME`| 压测持续时间，仅在指定 `--pressure` 模式时生效。单位为秒。(该参数将在未来版本中废弃，请使用 `--pressure-time` 参数代替)| `[1, 86400]`（即 1 秒 至 24 小时） |
| `CONNECTION_ADD_RATE`| 并发线程创建速率。表示每秒新增的并发线程数，直至达到最大并发限制。仅在指定 `--pressure` 模式时生效。(该参数将在未来版本中废弃，请在模型配置文件中修改 `request_rate` 参数代替) | `> 0.1`（单位：线程数 / 秒） |
