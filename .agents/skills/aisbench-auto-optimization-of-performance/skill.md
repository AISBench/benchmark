---
name: aisbench-pd-performance
description: 使用 benchmark 仓库原生 AIS-bench 执行纯 Prefill 与纯 Decode 性能测试和自动寻优。用户要求纯P、纯D、max_out_len=1、prefix cache 100%、TTFT或TPOT目标测试时使用；寻优 CASE 默认稳态；不用于精度评测或PD混合负载。
---

# AIS-bench 纯 P / 纯 D 性能寻优

## 1. 执行边界

- 在 `benchmark` 仓库根目录、具备 AIS-bench 运行依赖的 Linux 环境执行。
- 使用仓库原生 `ais_bench` CLI、模型配置和数据集配置。纯 P 和纯 D 均优先使用仓库内 `plugins/prefix_cache` 插件：纯 P 用唯一全长 seed + cold 模式生成精确 token 数据集，纯 D 用 warmup 模式和缓存验证。
- AIS-bench 是压测客户端，不代替用户启动模型服务。先检查服务、模型名、tokenizer、API 路径和测试授权。
- 接口与本文不一致时，以当前仓库源码、`ais_bench --help` 和 `ais-bench-prefix-cache --help` 为准，不混用其他版本参数。
- 每个试验使用独立目录并串行执行；最终按 8 的固定目录覆盖旧结果，不散落时间戳目录。
- 先做小规模连通性测试，再开始寻优。服务配置、模型、输入长度、输出长度、请求数和统计口径在同一 CASE 内保持不变。
- 长度、稳态、端点和并发边界按 §2.1 归一化；历史结果只能作为边界参考，不得直接作为初始 K 或候选序列。

### 依赖安装

首次执行前确认环境联网、Python 3.10+，并在 `benchmark` 仓库根目录执行：

1. 安装 AISBench 及服务化压测依赖：

```bash
pip3 install -e ./ --use-pep517
pip3 install -r requirements/api.txt
pip3 install -r requirements/extra.txt
ais_bench --help
```

2. 安装 prefix_cache 插件（纯 P / 纯 D 正式流程都需要）：

```bash
pip3 install -e ./plugins/prefix_cache
ais-bench-prefix-cache --help
```

插件依赖包括 `ais-bench-benchmark`、`aiohttp`、`datasets>=2.12.0,<=3.6.0`、`Pillow`、`pyarrow<26.0.0`、`transformers`；如果 `run` 提示缺少服务化依赖，回到第 1 步补装 `requirements/api.txt` 和 `requirements/extra.txt`。

内置截图 renderer 需要 matplotlib；镜像未带时执行 `pip3 install matplotlib`。

缺少 `ais_bench` 或 `ais-bench-prefix-cache` 命令时先安装并验证，不要跳过，也不要用 `synthetic_gen_tokenid` 作为正式回退。

## 2. 补齐 CASE 输入

至少确认以下字段；缺少目标值、请求数或搜索边界时先询问，不做无上限扫描。

首轮交互应一次性问齐必填项：`mode`（纯 P 或纯 D）、服务端点与模型名、tokenizer 路径、输入/输出长度、`N`、目标值及单位。其余字段有默认值（统计口径 Average、默认按硬上界验收、重复次数 1、纯 D 缓存目标 100%、寻优 CASE `steady_state=true`；并发搜索边界见 §2.1），未提供时按默认执行并在报告中声明，避免多轮往返询问。

| 字段 | 要求 |
|---|---|
| `case_id`、`mode` | `mode` 为 `pure_p` 或 `pure_d` |
| 服务配置 | 地址、端口或完整 URL、模型名、tokenizer 路径、API 类型、DP rank 数、Prefix Cache block_size（先读启动参数，读不到再向用户确认，用户不确定时默认 128，见 §2.1）、目标实例 `max-num-seqs`。纯 P 用 prefill 实例 URL，纯 D 用 decode 实例 URL；proxy 不作为纯 P/D 正式入口 |
| 输入/输出长度 | `k=1024`；纯 P 输入按用户值（4k→4096）、输出固定为 1；纯 D 输出必须大于 1（1k→1024），严格 100% 缓存模式输入默认 `k×block_size+1`（4k→4097） |
| `N` | 每次试验正式请求总数；未指定时普通 case = 4×K，稳态 case = 10×K；显式 N 优先 |
| 并发搜索 | 初始并发、候选序列或步长、最大并发、最大试验轮数。未提供时按 §2.1：初始 K=1、2 倍增长、最大 K=目标实例 `max-num-seqs`、最大轮数 12 |
| `steady_state` | 寻优 CASE 默认 true：选 `stable_stage`、按 `stable` 阶段统计、`N=10×K`；普通压测必须显式 false（`N=4×K`）。本 skill 不支持 RPS 型 CASE，纯 P 只调并发 K |
| 报告元信息 | `model_key`、`hw_combo`、`npu_num`（单实例卡数，不是整机卡数）、`context_len`（可选，用于固定目录和 20 列结果）、目标实例 `max_num_seqs` |
| 目标 | 纯 P 的 TTFT 目标或纯 D 的 TPOT 目标，以及单位；默认 Average、硬上界。纯 D 先用 `TPOT_floor ≈ 权重字节数 / HBM 带宽` 做可行性预检，再跑 K=1 探底 |
| 统计口径 | 明确使用 Average、P50、P90 或 P99；未指定时使用 Average。目标验收固定用 Average，P99/P90 仅辅助 |
| 容差 | 默认按硬上界验收（TTFT/TPOT ≤ 目标）；只有 CASE 明确要求“目标中心带”时才使用 ±10%，不得用容差把超过目标的点判为通过 |
| 重复次数 | 未指定时单次测量；波动明显时重测并报告中位数及离散情况 |
| 纯 D 缓存 | 目标命中率、Prefix Group、各 DP rank 覆盖要求；严格 CASE 默认 100%。按 5.1 的整 prompt 模式验收：块级 100%（4k 输入默认 4097，实测 token 级约 99.98%，仅剩 1 个不可缓存尾 token） |

### 2.1 输入归一化与默认值

首轮把用户口语化输入归一化为 CASE 字段；用户显式给出的精确值优先，并在报告中记录。

| 用户输入 | 归一化规则 | 必须提示/记录 |
|---|---|---|
| “4k 输入” | 纯 P：`4096`；纯 D 严格 100% 缓存：`4097 = 4×1024+1`，即 `k×block_size+1` | 纯 D 若坚持 `4096`，以 `block_size=128` 为例，token 级命中上限只有 `(4096/128-1)×128/4096=96.875%`，必须显式放宽 100% 目标 |
| “1k 输出” | `1024`（`k=1024`）；用户显式写 `1000` 时才用 `1000` | 纯 P 输出固定为 `1`，不适用“1k 输出” |
| “TTFT ≤ 5s” | TTFT Average ≤ `5000 ms`，硬上界 | P99/P90 仅辅助；不得用容差把超过目标的点判为通过 |
| “TPOT ≤ 20ms” | TPOT Average ≤ `20 ms`，硬上界 | 纯 D 先做 `TPOT_floor ≈ 权重字节数 / HBM 带宽` 可行性预检，再跑 K=1 探底；K=1 已超则报告“边界外/硬件到顶” |
| 未说明稳态/普通 | 寻优类 CASE 默认 `steady_state=true`（`stage=stable`，`N=10×K`）；普通压测必须显式 `steady_state=false`（`N=4×K`） | 报告声明 stage 和 N 来源 |
| 只给 PD proxy URL | 必须追问 prefill / decode 实例 URL；纯 P 用 prefill，纯 D 用 decode | proxy 无 `/metrics`/`/reset_prefix_cache` 时缓存证据为 `UNVERIFIED`，不得作为严格候选 |
| 未给并发搜索边界 | 初始 `K=1`，按 2 倍增长；最大 `K` = 目标实例 vLLM `max-num-seqs`；最大轮数默认 `12` | 历史结果只能作为边界参考，不得直接作为初始 K 或候选序列；不做无上限扫描 |
| “N 卡各一实例” | `npu_num` 取该 CASE 单实例卡数（如 1），不是整机卡数 | 否则 `single_*` 吞吐会被错误均摊 |

`max-num-seqs` 从目标 vLLM 实例的启动参数或 `/proc/<pid>/cmdline` 读取，并写入报告；不要硬编码某个数字；`/metrics` 不保证暴露该值。纯 P 和纯 D 分别读取各自实例的值，不跨实例相加；DP>1 时按 `dp_size × max-num-seqs` 计算总并发上限并在报告中记录。

`tokenizer.block_size` 默认优先从目标实例的启动参数（如 `--block-size`）或 `/proc/<pid>/cmdline` 读取，并显式写入每次试验的 `scenario.json` 与报告；若启动参数中未指定或无法读取，先向用户确认实际数值；若用户也不确定，最后默认使用 `128` 并在报告中注明来源，不得静默沿用插件默认值 `16`。

PD 分离部署：纯 P 正式测试直连 prefill 实例，纯 D 直连 decode 实例；proxy 只做端到端。若只能拿到 proxy URL，先询问内部 P/D URL；proxy 没有 `/metrics` 或 `/reset_prefix_cache` 时，缓存证据记为 `UNVERIFIED`，严格纯 D 候选无效。

纯 D 目标低于硬件估算下限时，不要静默进入全量搜索：按 §5.3 先跑 K=1，若 K=1 已超上界，报告“边界外/硬件到顶”。

`N` 选取须先估算单轮时长：纯 P 约 `N × 输入长度 / 实测 prefill 吞吐`；纯 D 约 `(N/K) × 输出长度 × TPOT + 预热时长`。例如输出 1k、TPOT 30ms、N=50 时单轮约 6 分钟；`N` 过大会拖慢整个并发搜索。

### 2.2 专家经验（搜索加速，可选）

以下为可选加速策略，仅在 CASE/用户允许基于同型号经验设定起始并发时使用；采用后必须在报告中记录 `initial_k`、`max_k`、`max_rounds` 与依据，且不豁免 §4 / §5.3 的包围区间二分、最终候选复核、缓存证据等硬规则。

- **推荐起始并发 `K=8`**：同类机型/模型（27B 级、4k 输入、PD 分离 1P1D）历史边界通常在 K≈16~20。从 K=8 起步按 2 倍爬升（8→16→32…），比从 K=1 起步省 3~4 档（纯 D 约省 20 分钟）。
- **纯 D 必须保留 K=1 探底**：TPOT_floor 可行性预检与"边界外/硬件到顶"判定依赖 K=1（§5.3），不能因加速跳过；推荐路径为 `K=1 探底 → 直接跳到 K=8 爬升`（跳过 2/4 两档）。
- **纯 P 从 8 起爬升时建议补 1~2 个低并发基线点**（K=1 或 K=2），用于展示 TTFT 随并发变化曲线；若 K=8 已超上界，向下按 8→4→2→1 二分收敛，不丢正确性。
- **边界逻辑不变**：命中"低并发 PASS、高并发 FAIL"后仍按 §4 / §5.3 对区间内未测整数做二分；加速只改变起始点，不改变验收口径与停止条件。

## 3. 原生配置和命令

### 3.1 纯 P 配置（prefix_cache 插件）

纯 P 使用 `plugins/prefix_cache` 生成精确 token 数的数据集，不再使用 `synthetic_gen_tokenid`。后者先 decode 随机 token id、再由服务端重新分词，`RequestSize` 4096 实测 4261~4351；插件生成会校验 `encode(decode(ids)) == ids`，`InputTokens` 精确等于配置值。

每个 `K` 一份 Scenario，关键配置：

| 配置 | 纯 P 要求 |
|---|---|
| `tokenizer.block_size` | 按 §2.1 获取的服务端实际值（先读启动参数→向用户确认→用户不确定时默认 `128`），显式写入 `scenario.json` |
| `requests.count` | `N` |
| `requests.input_length` | 固定目标输入长度（如 4096） |
| `requests.output_length` | 固定 `1` |
| `prefix_cache.mode` | `cold` |
| `prefix_cache.target_hit_rate` | `0.0` |
| `prefix_cache.seed_blocks` | `input_length / block_size`（如 `block_size=128` 时 `4096/128=32`） |
| `prefix_cache.minimum_non_shared_length` | `input_length`（4096） |
| `aisbench.model.batch_size` | 当前并发 `K` |
| `aisbench.model.max_out_len` | `1` |
| `aisbench.model.stream` | `true` |
| `aisbench.steady_state` | 寻优 CASE 默认 `true`（生成 `stable_stage`，CSV Stage=`stable`）；普通压测显式 `false` |
| `aisbench.extra_args` | `--num-warmups 0` |

- 稳态 CASE 的 `N` 默认 `10×K`，普通 `4×K`；显式 N 优先。
- 稳态不要通过 `extra_args` 传 `--summarizer`；插件按 `aisbench.steady_state` 生成 `StablePerfMetricCalculator`，普通 case 生成 `DefaultPerfMetricCalculator`。
- `seed_blocks` 覆盖整个输入，`shared_prefix_tokens=0`，每条请求都是唯一的全长 seed；不能沿用默认 `seed_blocks=1`，否则 3968 token 的共享前缀会在 cold 模式下命中缓存，TTFT/QPS 不再是纯 P。
- cold 模式会 reset 缓存；`shared_prefix_tokens=0` 时 inferencer 跳过逐 lane 串行，`batch_size` 才能真正形成并发（修复前平均并发会被压到 1）。
- **若服务端 `/reset_prefix_cache` 不可用**（返回 404 或 openapi 无该端点，且 `assume_empty_cache=true` 容忍 reset 失败），服务端前缀缓存不会被真正清空。此时必须保证**每次 run 使用不同的 `run.random_seed`**（如 `int(time.time())`），使每条请求的唯一全长 seed 跨 run 不重复；否则相同 seed 生成的 seed 前缀会在下一次 run 命中残留缓存，实测命中率 >0，该试验无效。重跑同一 CASE 复核时同样适用。
- 检查 `full.jsonl` 的 `actual_input_tokens` 和性能 CSV 的 `InputTokens` 都等于配置的 `input_length`；实测命中率必须为 0.00%。

示例 Scenario 片段：

```json
"requests": {
  "count": 130,
  "input_length": {"mode": "fixed", "value": 4096},
  "output_length": {"mode": "fixed", "value": 1}
},
"prefix_cache": {
  "mode": "cold",
  "target_hit_rate": 0.0,
  "seed_blocks": 32,
  "minimum_non_shared_length": 4096,
  "groups": {"count": 1, "assignment": {"mode": "uniform"}}
},
"aisbench": {
  "model": {"batch_size": 13, "max_out_len": 1, "stream": true},
  "steady_state": true,
  "extra_args": {"--num-warmups": 0}
}
```

每个 K 执行：

```bash
ais-bench-prefix-cache prepare --mode text --scenario "$SCENARIO" --overwrite
ais-bench-prefix-cache run --scenario "$SCENARIO"
```

- 每个 K 使用独立 Scenario 和输出目录，只改 `aisbench.model.batch_size`、`run.run_id` 和 `run.output_dir`。
- `ais-bench-prefix-cache run` 会 reset 缓存、取 baseline、执行正式请求并输出性能 CSV；纯 P 使用 cold 模式，不产生 warmup 请求。
- 旧 `synthetic_gen_tokenid` 命令仅作为诊断/兼容保留，不用于本 skill 的纯 P 正式结果；它无法保证输入长度。

### 3.2 原生结果读取

原生 AIS-bench 结果通常位于：

```text
<work_dir>/<timestamp>/performances/<model_abbr>/
├── <dataset_abbr>.json
├── <dataset_abbr>.csv
└── <dataset_abbr>_details.jsonl
```

插件结果位于：

```text
<run_dir>/result/<run_id>.analysis.json / .full.jsonl / .requests.jsonl / .manifest.json
<run_dir>/aisbench/<timestamp>/performances/<run_id>-vllm/<run_id>.csv|json
```

插件实际输出拆为**两个目录**，收集结果时必须同时拉取，缺任意一个都会导致缓存证据或性能数据不完整：

```text
<out_dir>/                                  # 脚本 run.output_dir 指定目录
├── aisbench/<timestamp>/performances/<run_id>/<run_id>.csv|json|_details.jsonl   # 性能数据
└── render/                                 # 按需生成的 PNG（自建 renderer）
<out_dir>_<timestamp>/                      # 插件附加时间戳的 run 目录
├── result/<run_id>.analysis.json / .full.jsonl / .requests.jsonl / .manifest.json  # 缓存证据、请求明细
└── log/                                    # prepare/inspect/run 日志
```

- 只拉取 `<out_dir>/` 会漏掉 `analysis.json`（缓存命中率证据），只拉取 `<out_dir>_<timestamp>/` 会漏掉性能 CSV/JSON；应按 `<out_dir>` 的父级整目录（或同时拉取两个目录）收集。

- 纯 P 检查 `full.jsonl` 的 `actual_input_tokens` 和性能 CSV 的 `InputTokens` 都等于配置的 `input_length`；`analysis.json` 的实测命中率必须为 0.00%。

- 从 JSON 的公共指标读取 `Total Requests`、`Successful Requests`、`Failed Requests` 和 `Request Throughput`。
- 实测 QPS 只取 `Request Throughput`，不得把配置的 `request_rate` 当作实测 QPS。
- 从 CSV 读取 TTFT、TPOT、InputTokens、OutputTokens。CSV 第二列是 Stage：普通 case 为 `total`，稳态 case 为 `stable`；按 CASE 选择 stage，不能混用。指标列为 Average/Min/Max/Median/P75/P90/P99，本 skill 用 Average 验收，P99/P90 仅辅助。
- 稳态 stage 的 N 是稳定区间请求数，可能小于配置 N；若 CSV 没有 `stable` 行，说明稳定区间未找到，该试验无效。
- TTFT 和 TPOT 在性能 CSV 中以 ms 表示。比较前统一转换为目标单位，原始文件保留原单位。
- `_details.jsonl` 用于逐请求审计；汇总指标以 JSON/CSV 为准，不用手工均值替代选定统计口径。
- 同时保存命令、配置快照、日志、结果路径和缓存证据。缺失字段保持 `UNVERIFIED`，不填 0。

## 4. 纯 P：满足 TTFT 上界的最大并发寻优

### 扫描并发，找 TTFT 边界

1. 每个 K 使用 3.1 的插件 Scenario；固定 `N`、输入长度和 `max_out_len=1`，设置 `aisbench.model.batch_size=K`，不启用请求速率限制（等价 `R=0`）。稳态 CASE `N=10×K`，普通 `N=4×K`（显式 N 优先）。
2. 按 CASE 候选序列增加整数并发；未给序列时从 `K=1` 开始按 2 倍增长，但不得超过目标实例的 `max-num-seqs`（CASE 给了更小上限则取较小值）。历史结果只能作为边界参考，不得直接作为初始 K 或候选序列。
3. 每个有效结果记录 `K`、实测 QPS、TTFT、TPOT、E2E Latency、总请求数、失败数和结果路径。
4. 同时跟踪两件事：QPS 是否平台化（相邻 K 的 QPS 增幅 <2%），以及 TTFT 是否越过目标上界。QPS 平台化**不是**停止条件：若 TTFT 仍低于目标上界，继续增加 K，直到 TTFT 首次超过上界或达到最大并发/轮次上限。
5. 形成“低并发点 TTFT ≤ 上界、高并发点 TTFT > 上界”的区间后，对区间内未测试整数 K 做二分：
   - TTFT > 上界：更新高并发边界；
   - TTFT ≤ 上界：更新低并发边界并记录候选。
   默认选择“TTFT ≤ 上界中最大的 K”；只有 CASE 明确要求目标中心带时，才改选 TTFT 最接近目标的 K。
6. 若 K=1 时 TTFT 已超过上界，报告“边界外/硬件到顶”（本 skill 不降低 request_rate，也不支持 RPS 型 CASE）；若达到最大并发时 TTFT 仍低于上界，报告“边界内最大 K”，不得外推。
7. 记录最终点定义：
   - `A`：最终 K 的实测 QPS（`Request Throughput`）。
   - `B`：最终并发 K。
   - `C`：该点实际完成的请求总数，本流程应等于 `N`。
8. 对最终候选至少复核一次；记录复核值及波动。

> 纯 P 只用并发 K 作为旋钮；验收用 Average。不要引入 request_rate 型 CASE。

## 5. 纯 D：100% 缓存条件下的 TPOT 并发寻优

### 5.1 严格缓存验证路径

优先使用 `benchmark/plugins/prefix_cache`，参考：

- `plugins/prefix_cache/README.md`
- `plugins/prefix_cache/config_examples/scenario.example.json`

每个并发试验使用独立 Scenario 和输出目录，关键配置为：

| 配置 | 要求 |
|---|---|
| `tokenizer.block_size` | 按 §2.1 获取的服务端实际值（先读启动参数→向用户确认→用户不确定时默认 `128`），显式写入 `scenario.json` |
| `prefix_cache.mode` | `warmup` |
| `prefix_cache.target_hit_rate` | 默认 seed 模式：设为目标；100% 整 prompt 模式：可设 `1.0`，但 token 级理论上限约 99.98%，`target_reachable=false` 属预期；也可直接设为公式上限 |
| `prefix_cache.seed_blocks` / `minimum_non_shared_length` | 默认 `1` / `≥block_size×seed_blocks`（防伪共享 seed）；100% 整 prompt 模式设 `0` / `0`（无 seed、无自然后缀） |
| `prefix_cache.prefix_groups` | 固定 Prefix Group；需要各 rank 一致覆盖时配置 `replicate_per_dp` |
| `prefix_cache.reset_before_run` | 按 CASE 隔离要求设置并记录 |
| `requests.count` | 固定为 `N` |
| `requests.input_length`、`output_length` | 固定；输出长度必须大于 1；100% 整 prompt 模式用 `L = k × block_size + 1` |
| `aisbench.model.stream` | `true` |
| `aisbench.model.batch_size` | 当前整数并发 `K` |
| `aisbench.steady_state` | 寻优 CASE 默认 `true`（`stable_stage`，CSV Stage=`stable`）；普通压测显式 `false`（Stage=`total`） |
| `aisbench.model.generation_kwargs.ignore_eos` | `true` |
| `aisbench.extra_args` | 至少设置 `--num-warmups 0`，由插件负责缓存预热 |

长度归一化：用户说“4k 输入”时，纯 D 严格 100% 模式默认取 `4097 = 4×1024+1`；说“1k 输出”时取 `1024`（`k=1024`）。若用户坚持 4k=4096，token 级命中上限为 96.875%，必须显式放宽 100% 目标。

- 稳态 CASE `N` 默认 `10×K`，普通 `4×K`；插件按 `aisbench.steady_state` 选择 `StablePerfMetricCalculator` 或 `DefaultPerfMetricCalculator`。
- 稳态与普通结果不能混用：稳态从 CSV 的 `stable` 阶段取 Average，普通从 `total` 阶段取。

- 当前任务对缺省 `request_rate` 使用 0。检查生成配置及任务配置，确认没有非零值或时间戳回放；不要向 Scenario 添加未定义字段。
- 插件预热和原生 `--num-warmups` 是两套机制。正式结果使用插件预热后的测量，原生额外预热保持为 0。
- 数据行输出长度会覆盖模型兜底值，因此必须设置 `requests.output_length`，不能只修改模型参数。

依次执行：

```bash
ais-bench-prefix-cache inspect --scenario "$SCENARIO"
ais-bench-prefix-cache prepare --scenario "$SCENARIO" --mode text
ais-bench-prefix-cache validate --scenario "$SCENARIO"
ais-bench-prefix-cache run --scenario "$SCENARIO"
```

每轮均检查：

1. `inspect` 未发现路径、参数或环境错误。
2. `validate` 的预热覆盖满足所有 Prefix Group 和 DP rank 要求。
3. `theoretical_hit_rate` 不超过本 CASE 按 5.1 公式算出的可达上限；若 target 设为该上限，则应等于上限。100% 整 prompt 模式下 `target_reachable=false` 属预期（token 级上限 <1），不得据此判失败。
4. 正式运行后的实测命中率与理论值差值 ≤0.1pp；严格 CASE 要求总体及每个 Prefix Group、DP rank 都达到各自理论值（块级 100%）。
5. 命中率、请求计数和性能结果齐全。理论可达不等于实测达到，配置目标也不等于实测值。

严格 token 级 100% 受 block 粒度限制，但块级 100% 可达：

- vLLM 前缀哈希最多覆盖 `floor((L-1)/B)` 个完整块；最后一块即使刚好满块也不缓存。
- `L` 为 `B` 的整数倍时，最大命中 `(L/B-1)×B/L`（4k 实测 31/32=96.88%）。
- `L = k×B + 1` 时，k 个完整块全部命中，唯一未命中的是 1 个尾 token：命中率 `k×B/(k×B+1)`。4k+1 实测 99.98%；8193 约 99.99%；16385 约 99.994%。不要试图通过“只加 1 个 token”提高命中率（会变成 2 个尾 token，反而降到 99.95%），也不要补满尾块（最后一块会被排除，降到 96.97%）。
- 插件默认 seed 模式另有 ≥1 个 block 的唯一 seed；100% 整 prompt 模式把 `seed_blocks` 和 `minimum_non_shared_length` 都设为 0，只保留上述尾 token 限制。
- 默认 seed 模式的通用上限是 `floor((L-S)/B)×B/L`（`S = seed_blocks×B`，且 `minimum_non_shared_length ≥ S`）；无 seed 整 prompt 模式的上限是 `floor((L-1)/B)×B/L`。
- warmup 必须与正式请求使用相同的总长度（含自然尾块）。若 warmup 以整块结束，最后一个共享块不会被缓存；插件已按“warmup 使用该 group 正式请求的最大总长度”实现。

验收口径改为：实测命中率与 `theoretical_hit_rate` 差值 ≤0.1pp，且块级命中全部完整块。严格 CASE 的“100%”应理解为“100% 的完整块 + 唯一不可缓存的尾 token”，不得把 token 级 99.98% 表述为 token 级 100%。

若 CASE 坚持 token 级严格 100%，先说明 block 粒度限制并请用户确认放宽到“块级 100% / 实测≈理论”；不得静默把 ≥95% 或某个四舍五入值当作 100%。若缺少 `/metrics`、缓存重置、DP 路由或逐 rank 证据，则将缓存状态标为 `UNVERIFIED`，该试验不得作为严格纯 D 的有效候选。

### 5.2 原生 tokenid 数据的作用与限制

原生合成数据可使用 `PrefixLen=RequestSize` 构造完全相同的 prompt，但仍受 vLLM 最后一块规则和实际长度漂移限制：

- vLLM 前缀哈希覆盖 `floor((L-1)/B)` 个完整块。`PrefixLen=RequestSize` 且 L 恰好整块结束时，最后一个完整块不会命中（4k 实测 31/32=96.88%）；把输入改为 `k×B+1`（保留 1 个尾 token）后，所有完整块可命中，token 级约 99.98%。
- 之前观测到的“96%~97%”是累计 counter 口径：包含 1 个冷 warmup 请求和尾部非整块。按 warmup 后 baseline 差值统计，且 warmup 使用与正式请求相同的总长度（含尾 token）时，正式实测可等于理论值。
- 原生 `--num-warmups` 不保证每个 DP rank 都预热到相同前缀；`dp_size=1` 且 `PrefixLen=RequestSize` 时全同 prompt，预热天然覆盖。
- 前缀每次运行随机生成，外部预热无法命中正式请求的前缀；预热必须在同一 ais_bench 进程内完成，使用 `--num-warmups 1`（预热样本与正式样本取自同一 prompt 池），并让预热长度与正式请求一致。
- 只有在另有逐 DP 预热和服务端实测命中率证据时，才可把该数据路径用于严格纯 D 验收。
- 没有上述证据时，该路径只用于诊断或普通共享前缀测试，不输出“100% 纯 D 已通过”的结论。

### 5.3 并发搜索算法

1. 固定 `request_rate=0`、请求数、输入/输出长度、Prefix Group、缓存目标和统计口径，只改变整数并发 `K`；稳态 `N=10×K`，普通 `N=4×K`。
2. 未给候选序列时从 `K=1` 开始按 2 倍增长，最大 K 取目标实例的 `max-num-seqs`（CASE 更小则取较小值）。每轮必须先通过缓存有效性检查，再读取 TPOT。历史结果只能作为边界参考，不得直接作为初始 K 或候选序列。
3. 默认按硬上界：`TPOT Average ≤ 目标` 即通过，`TPOT Average > 目标` 即失败；只有 CASE 明确要求目标中心带时才使用 ±10% 带。
4. `TPOT Average > 上界` 时减小 K；`TPOT Average ≤ 上界` 时增大 K，直到形成“低并发点 ≤ 上界、高并发点 > 上界”的包围区间。
5. 对区间内未测试整数并发取中点二分：`TPOT Average ≤ 上界` 则更新低并发边界并记录候选，`TPOT Average > 上界` 则更新高并发边界。
6. 没有剩余整数点、达到最大并发或达到最大轮次时停止。若边界在初始并发或最大并发之外，报告边界结果，不外推；若 K=1 已超过上界，直接报告“边界外/硬件到顶”，不继续扫描。
7. 在所有执行成功且缓存证据完整的点中，选择满足 `TPOT Average ≤ 上界` 的最大 K；若 CASE 要求中心带，再在候选中选 TPOT 最接近目标者；若仍相同，选择实测 QPS 更高者。
8. 对最终并发复核 TPOT Average 和实际缓存命中率，两者均通过才记录为最终有效结果；稳态必须从 `stable` 阶段读取，没有 `stable` 行则无效。

## 6. 无效结果与停止条件

出现以下任一情况，当前试验不得参与最优点选择：

- 命令失败、进程异常中断、结果文件不完整或配置快照与试验变量不符。
- 正式请求总数与 `N` 不符，或存在未解释的失败请求。
- 选定 TTFT/TPOT 统计值缺失，或单位无法确认。
- 稳态 CASE 的 CSV 没有 `stable` 阶段，或稳定区间请求数不足/区间不存在。
- 纯 D 的实测命中率比理论值低超过 0.1pp（或 <0.9）；纯 P 的实测命中率 >0。
- 服务在试验中崩溃/重启，或稳定阶段 `E2EL_max ≥ stable Duration / 3`（吞吐置信度不足）。
- 纯 D 的理论命中率、实测命中率、Prefix Group 或 DP rank 覆盖不满足 CASE。
- 结果混入其他并发、其他试验或无法区分的预热数据。
- 试验 K 超过目标实例 `max-num-seqs`，或搜索边界未声明、无法按规则复现。

每轮记录：`trial_id`、模式、完整命令、并发、请求数、输入/输出长度、目标值及单位、统计口径、实测 TTFT/TPOT/QPS、执行状态、证据状态、性能有效性、缓存理论值/实测值、结果路径和无效原因。

## 7. 最终报告

分别报告，不相互替代：

- `execution_status`：命令和服务是否正常完成。
- `evidence_status`：结果文件、配置、日志和缓存证据是否完整。
- `performance_validity`：`VALID`、`INVALID` 或 `UNVERIFIED`。
- `target_status`：目标是否达到；指标缺失时为 `UNVERIFIED`。

最终输出：

1. CASE 配置、模型服务、数据集、统计口径、单位、容差、并发搜索边界（初始 K、最大 K、最大轮数）及目标实例 `max-num-seqs`。
2. 全部试验记录及被剔除结果的原因。
3. 纯 P 的 `A/B/C`（最终 K 的实测 QPS、最终并发 K、完成请求数）、TTFT Average、总请求数、stage（`total`/`stable`）及与目标上界的对比；同时报告 `InputTokens` 是否等于配置输入长度（无 decode 漂移）和实际缓存命中率是否为 0.00%。
4. 纯 D 的最终并发、TPOT Average、QPS、总请求数、stage、理论/实测缓存命中率、实际输入 token 数、完整块数与尾 token 数、各 DP rank 证据及目标对比；注明实测命中率是否已扣除 warmup。
5. 最终结果对应的 AIS-bench JSON、CSV、配置快照、日志和插件结果路径。
6. 搜索是否触及边界、测量波动、未验证项和限制。若目标低于硬件估算下限，报告 TPOT 可行性预检结果；若 K=1 已超上界，明确写“边界外/硬件到顶”。不得将边界内最优表述为全局最优；不得将共享前缀配置表述为实测缓存命中率；不得把 token 级 99.98% 表述为 token 级 100%，也不得把块级 100% 表述为 token 级 100%。

## 8. 结果展示与落盘

### 8.0 配套脚本（scripts/，与 skill.md 同目录）

本 skill 自带三个配套脚本，位于 `scripts/` 下（与 skill.md 同目录，即 `.agents/skills/aisbench-auto-optimization-of-performance/scripts/`）。按执行阶段使用，调用时以 skill.md 所在目录为基准的相对路径为 `scripts/<脚本名>.py`：

| 脚本 | 作用 | 使用步骤 / 时机 | 调用示例 |
|---|---|---|---|
| `scripts/test_runner.py` | **主测试执行器**：paramiko 连接设备 → 按并发搜索算法（K=1 或 §2.2 的 initial_k=8 起步、2 倍增长、包围区间二分、断点续跑）逐档执行（写 scenario → prepare → inspect → 纯D 额外 validate → run）→ 容器内渲染 PNG → 拉取结果 → 生成本档 `result.json` / raw / `report.md` / PNG | §4 纯P 寻优、§5 纯D 寻优的**每一档**（每个 K）执行；也用于 §4.8 / §5.3 的**最终候选复核**（`--force-k`）；`state_{mode}.json` 记录进度，中断后可续跑 | `python scripts/test_runner.py --mode purep`（或 `pured`）；`--force-k 16` 复核 K=16 |
| `scripts/finalize.py` | **结果汇总**：扫描各档 `result.json` → 合并为 `rows.json` → 写序列级 `report.md`（元信息 → 全表带★最佳 → 结论 → 数据分析 → 产物清单） | §8.1 / §8.3 的**搜索结束后**汇总落盘；新增或复核档后均可重跑，覆盖旧 report | `python scripts/finalize.py` |
| `scripts/compare_rows.py` | **数据对比**：读取多个 `rows.json` / `result.json`（`--dirs` 或 `--rows`）→ 生成 `compare.md` 对比表（来源/K/TTFT or TPOT/QPS/命中率/状态） | §8.5 交付展示**之前**：多轮、多模型、多配置、多日期横向对比；目录内有 `rows.json` 时自动只取 `rows.json` 避免重复行 | `python scripts/compare_rows.py --dirs <目录1> <目录2> --out compare.md` |

- 三个脚本均在本机（Windows）运行，设备连接使用 paramiko（不用 git ssh）；远端依赖已在容器内按 §1 安装。
- 执行顺序建议：`test_runner.py`（逐档执行）→ `finalize.py`（汇总）→ `compare_rows.py`（跨轮次/配置对比）→ 按 §8.5 投递交付。

### 8.1 固定目录

最终产物不按时间戳散落，统一覆盖到：

```text
{out_root}/{date}/{model_key}/{hw_combo}/{kind}_{in_len}k[_out_len]k/
├── cc{K}_reqs{N}/                 # 每档
│   ├── result.json                # 归一化 20 列
│   ├── raw_common_metric.json
│   ├── raw_performance_parameters.csv
│   ├── raw_analysis.json
│   ├── aisbench_stdout.txt        # 含实际执行的 aisbench 命令
│   ├── aisbench_result.png
│   ├── aisbench_metrics.png
│   └── report.md
└── rows.json                      # 可选：所有档 result.json 的数组
```

- `kind` 为 `pure_prefill` / `pure_decode`；稳态纯 P 在 `pure_prefill_{in}k/{ttft}ms_stable/` 下、稳态纯 D 在 `pure_decode_{in}k_{out}k/{tpot}ms_stable/` 下再放 `cc{K}_reqs{N}/`。
- 重跑同一 case **覆盖**旧目录；原始插件时间戳 work dir 只作为 source，`result.json.source_*` 记录其路径。

### 8.2 result.json（精简 20 列）

| # | 字段 | 来源 |
|---|---|---|
| 1 | `context_len` | 服务 `max_model_len` |
| 2 | `in_len` | CSV `InputTokens` Average |
| 3 | `out_len` | CSV `OutputTokens` Average |
| 4 | `hbm_hit_rate` | `analysis.json` 的 `actual.global_hit_rate` |
| 5 | `external_hit_rate` | 池化场景的 external 命中率（无则为 null） |
| 6 | `total_requests` | 性能 JSON `Total Requests` |
| 7 | `max_cc` | `Max Concurrency` |
| 8 | `actual_cc` | `Concurrency` |
| 9 | `qps` | `Request Throughput` |
| 10 | `TTFT_avg_ms` | CSV `TTFT` Average（验收指标） |
| 11 | `TTFT_p99_ms` | CSV `TTFT` P99（辅助） |
| 12 | `TPOT_avg_ms` | CSV `TPOT` Average（验收指标） |
| 13 | `TPOT_p99_ms` | CSV `TPOT` P99（辅助） |
| 14 | `E2EL_avg_ms` | CSV `E2EL` Average |
| 15 | `input_token_throughput` | `Input Token Throughput` |
| 16 | `single_input_throughput` | 15 ÷ `npu_num` |
| 17 | `out_throughput` | `Output Token Throughput` |
| 18 | `single_out_throughput` | 17 ÷ `npu_num` |
| 19 | `total_throughput` | `Total Token Throughput` |
| 20 | `single_E2E_throughput` | 19 ÷ `npu_num` |

另附元数据：`mode`、`stage`（`total`/`stable`）、`K`、`N`、`npu_num`、`model_key`、`hw_combo`、`target_metric`、`target_ms`、`target_status`、`expected_input_len`、`input_len_status`、`theoretical_hit_rate`、`max_num_seqs`、`initial_k`、`max_k`、`max_rounds`、`source_*`。

### 8.3 结果落盘与 rows.json 合并

- 每档产物包含 `result.json`、`aisbench_result.png`、`aisbench_metrics.png`、`report.md`，并复制 raw JSON/CSV/analysis（`raw_common_metric.json`、`raw_performance_parameters.csv`、`raw_analysis.json`、`raw_details.jsonl`）；`aisbench_stdout.txt` 记录实际执行的命令。
- PNG 渲染不依赖仓库内置 renderer（仓库无该脚本时自行实现，可在容器内用 matplotlib 渲染，参考 §3.2 的双目录结果路径）；渲染失败不得阻断落盘，raw 数据必须完整保留。
- 搜索结束后把各档 `result.json` 合并为 `rows.json`，按 5 节格式写序列级 `report.md`：元信息 → 全表带★最佳 → 结论 → 数据分析 → 产物清单。

### 8.4 截图检查（必做）

- [ ] `aisbench_result.png` 可读；`stage`、`K/N`、`InputTokens`、`TTFT/TPOT` 的 Average 正确，P99 辅助。
- [ ] 纯 D 的 `hbm_hit_rate` 出现在截图中，且 ≈理论值（4k 全 prompt 模式约 99.98%）。
- [ ] 纯 P 的 `InputTokens` 等于配置输入长度，`input_len_status=PASS`。
- [ ] `target_status` 与 Average 目标判断一致；稳态 CASE 的 `stage=stable`。
- [ ] 中文标签乱码时指定中文字体或改用英文标签。

### 8.5 交付展示（必做）

- 最终 `report.md`（序列级）、对比文件（`rows.json` / 对比表 / 各档 `aisbench_result.png`）必须以**可点击链接**形式展示到用户界面，让用户可直接点击观看，不得只给本地磁盘路径文本。
- 平台提供文件投递能力时，用文件投递/附件方式发送 `report.md`、对比表与关键 PNG（如 `send_file_to_user`），并在最终回复中给出对应链接；同一产物不要既内联又发文件。
- 多轮或多配置数据对比时，先由对比脚本（如 `compare_rows.py --dirs <目录...> --out compare.md`）生成对比表，与 `report.md` 一并投递。