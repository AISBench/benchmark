# AISBench Prefix Cache Variable-Length and Target-Hit-Rate Dataset Generation/Benchmarking and Multimodal Dataset Generation

[中文](README.md) | English

This standalone AISBench plugin generates two kinds of datasets and compares theoretical and measured vLLM Prefix Cache hit rates: pure-text datasets support controllable variable-length input/output, shared-prefix ratios, Prefix Group assignment, and request ordering, with a specifiable global theoretical Prefix Cache hit rate; multimodal datasets generate fixed image scenarios from MMMU images. It provides offline `inspect`, `prepare`, and `validate` commands, online `run`, and offline `analyze` from saved Prometheus snapshots.

The plugin adds code only under `plugins/prefix_cache`; AISBench core logic is unchanged.

See the [Scenario example](config_examples/scenario.example.json), [complete field reference](config_examples/scenario.example_en.md).

## 1. Prerequisites

The environment must provide:

- Python 3.10 or newer;
- **JSONL / Parquet corpus**. `corpus.path` accepts `.jsonl` (every non-empty line must be a JSON object) or `.parquet` / `.pq` (the `corpus.field` column is streamed; row indices start at 0). The field defaults to `question` from GSM8K. It may be a string, a list of strings, or a list of OpenAI-style messages (`[{"role": ..., "content": ...}]`); each message is rendered as `role: content`, joined by blank lines before whitespace normalization. A single message object is rendered the same way. If a parquet cell is a JSON-encoded message array/object (as MRCR's `prompt` is), it is decoded automatically.
- For online `run`, a vLLM Completions service with Prefix Cache enabled.

Dependencies are installed in one of two scenarios (see section 2):

- Offline dataset generation only (`inspect` / `prepare` / `validate` / `analyze`): installing the plugin itself is sufficient; `transformers`, `datasets`, `aiohttp`, and other dependencies are installed automatically with the plugin;
- Online load testing (`run`): AISBench and its service-benchmark dependencies must be installed first, following the [AISBench installation guide](../../docs/source_en/get_started/install.md).

The tokenizer used during data generation must be identical to the model tokenizer used by vLLM. Otherwise local token lengths, block boundaries, and theoretical hit rates will not match server behavior.

## 2. Installation (with command explanations)

The commands below assume the current directory is the AISBench repository root containing `setup.py`, `ais_bench/`, and `plugins/`.

### 2.1 Install the plugin only (offline dataset generation)

```bash
conda create --name ais_bench python=3.10 -y
conda activate ais_bench
pip3 install -e ./plugins/prefix_cache
```

When using only the offline commands `inspect`, `prepare`, `validate`, and `analyze`, installing the plugin itself is sufficient. This installs the `ais_bench_prefix_cache` package and its dependencies (including `transformers`, `datasets`, and `aiohttp`), registers the Prefix Cache Dataset, Inferencer, and vLLM API Model entry points, and installs the `ais-bench-prefix-cache` CLI.

### 2.2 Full installation (online load testing with `run`)

`run` starts AISBench in `perf` mode, so first install AISBench and its service-benchmark dependencies following the [AISBench installation guide](../../docs/source_en/get_started/install.md) (a Conda environment is recommended):

```bash
pip3 install -e ./ --use-pep517
pip3 install -r requirements/api.txt
pip3 install -r requirements/extra.txt
ais-bench-prefix-cache --help
```

- `pip3 install -e ./ --use-pep517`: installs the AISBench checkout and its dependencies in editable mode; `-e` points imports at the working tree, so source changes normally do not require reinstalling;
- `pip3 install -r requirements/api.txt` and `pip3 install -r requirements/extra.txt`: AISBench dependencies required for service benchmarking (vLLM and other API services).

### 2.3 Verify the installation

```bash
ais-bench-prefix-cache --help
```

Verifies the CLI entry point and lists `inspect`, `prepare`, `validate`, `run`, and `analyze`.

If the executable is not on `PATH`, use:

```bash
python -m ais_bench_prefix_cache.cli --help
```

## 3. First use

### 3.1 Copy and edit a Scenario

```bash
cp ./plugins/prefix_cache/config_examples/scenario.example.json ./scenario.json
```

Creates an editable Scenario. Check at least:

- `tokenizer.path`: tokenizer matching vLLM;
- `corpus.path`: local GSM8K JSONL or Parquet corpus;
- `tokenizer.block_size`: the server Prefix Cache block size;
- `service.dp_size`: target DP count when simulating cold multi-DP routing or creating a warmup plan;
- `service.inference_url`, `metrics_url`, `reset_url`, and `model`: used by online `run`;
- `aisbench.config`: the AISBench Python configuration used for the load test;
- `aisbench.dataset` and `aisbench.model`: all user-visible AISBench Dataset/Model settings, including the reader contract, prompt, `pred_role`, `attr`, streaming, retry, batch size, and generation kwargs. Users do not need to edit the plugin `config.py`.
- `aisbench.steady_state`: when `true`, selects the AISBench `stable_stage` calculator (CSV Stage=`stable`); when `false`, uses the default calculator (Stage=`total`); defaults to `false`. For steady-state runs, the recommended formal request count is `concurrency × 10`, and the result must contain a `stable` stage or the trial is invalid.

`inspect`, `prepare`, and `validate` do not contact the service. `run` uses the `service` section for probing, reset, per-DP warmup, the formal load test, and metric collection. One HTTP endpoint may front a single-DP or multi-DP service; orchestration of multiple independent vLLM instances is not supported.

Defaults, constraints, and modes are documented in the [Scenario field reference](config_examples/scenario.example_en.md). Omitting a field uses the current value from `scenario.example.json`, including the default run/tokenizer/GSM8K path, 100 fixed 1024-token requests, `output.output_key=null` (no output-length field in `requests.jsonl`), a 60% warmup target, one uniform Prefix Group, and DP size 2. `minimum_non_shared_length` is a safety exception: it is derived dynamically from `seed_blocks × block_size`; it remains 16 with the example values.

### 3.2 Prefix Cache data-construction parameters

The Scenario uses a strict allowlist: unknown fields are rejected, and omitted fields fall back to the example defaults. See the [Scenario complete field reference](config_examples/scenario.example_en.md) for each field.

| Configuration path | Brief description |
|---|---|
| `schema_version` | Scenario configuration format version. |
| `run` | Task identity, randomness, and output controls. |
| `run.run_id` | Task name; a timestamp is appended at execution. |
| `run.random_seed` | Global seed for generation and random selection. |
| `run.output_dir` | Base directory for Prefix Cache artifacts. |
| `run.overwrite` | Whether existing formal artifacts may be overwritten. |
| `tokenizer` | Tokenizer loading and Block configuration. |
| `tokenizer.path` | Tokenizer model or directory path. |
| `tokenizer.block_size` | Prefix Cache Block size in tokens. |
| `tokenizer.revision` | Tokenizer repository revision; `null` uses the default. |
| `tokenizer.trust_remote_code` | Whether to trust custom Tokenizer code. |
| `corpus` | Natural-suffix corpus configuration. |
| `corpus.path` | Path to the JSONL or Parquet corpus; Parquet streams the `field` column and uses 0-based row indices. |
| `corpus.field` | Corpus field name, defaults to `question`; accepts a string, a list of strings, or a `[{role, content}]` message list, with each message rendered as `role: content`. |
| `corpus.suffix_mode` | Natural-suffix source, defaults to `records` (rotate through selected records); `source_tail` uses the ending of the case backing each canonical prefix and requires one case per group that covers prefix+suffix, without the marker fallback. |
| `corpus.selection` | Corpus sample-selection rule. |
| `corpus.selection.mode` | Selection mode: `random` (deterministic shuffle by `run.random_seed`), `indices` (zero-based line numbers), `question_sha256` (SHA-256 of the normalized question), `mixed` (`indices` first, then `question_sha256`). |
| `corpus.selection.values` | Index or hash list for a non-mixed mode; when fewer records are specified than required, the selected sequence is reused cyclically. |
| `corpus.selection.indices` | Zero-based index list for mixed mode. |
| `corpus.selection.question_sha256` | Question SHA-256 list for mixed mode; cannot be empty together with `indices`. |
| `requests` | Formal request count and length distributions. |
| `requests.count` | Total number of formal requests. |
| `requests.input_length` | Input-token length generation rule; all lengths must be positive integers and their count must equal the corresponding request count. |
| `requests.input_length.mode` | Input-length mode: `fixed` (one fixed length), `explicit` (an explicit list of lengths), `range` (sampling from one or more inclusive ranges), `truncated_normal` (a bounded normal distribution accepting only integer samples within `[min,max]`), `csv` (read from a CSV file). |
| `requests.input_length.value` | Fixed length used by `fixed` mode. |
| `requests.input_length.values` | Length list used by `explicit` mode; the number of elements must equal the corresponding request count. |
| `requests.input_length.ranges` | Range list used by `range` mode; the sum of all range `count` values must equal the corresponding request count. |
| `requests.input_length.ranges[].min` | Lower bound of one sampling range (inclusive). |
| `requests.input_length.ranges[].max` | Upper bound of one sampling range (inclusive). |
| `requests.input_length.ranges[].count` | Number of requests generated from one range. |
| `requests.input_length.min` | Lower bound of the truncated normal distribution; `min=max` is equivalent to a fixed length. |
| `requests.input_length.max` | Upper bound of the truncated normal distribution. |
| `requests.input_length.mean` | Mean of the truncated normal distribution; defaults to the midpoint of the range. |
| `requests.input_length.std` | Standard deviation of the truncated normal distribution; derived from the range width by default and must be greater than 0 when set explicitly. |
| `requests.input_length.path` | Length-file path used by `csv` mode; must contain one of the `input_prompt_tokens`, `content_tokens`, or `input_tokens` columns, with a row count equal to the corresponding request count. |
| `requests.output_length` | Maximum output-token length generation rule; all lengths must be positive integers and their count must equal the corresponding request count. |
| `requests.output_length.mode` | Output-length mode: `fixed` (one fixed length), `uniform` (uniform sampling within a range), `truncated_normal` (a bounded normal distribution), `csv` (read from a CSV file). |
| `requests.output_length.value` | Fixed length used by `fixed` mode. |
| `requests.output_length.min` | Lower bound for `uniform` / `truncated_normal` mode. |
| `requests.output_length.max` | Upper bound for `uniform` / `truncated_normal` mode. |
| `requests.output_length.mean` | Mean of the truncated normal distribution; defaults to the midpoint of the range. |
| `requests.output_length.std` | Standard deviation of the truncated normal distribution. |
| `requests.output_length.path` | Length-file path used by `csv` mode; the column must be named `output_tokens`, with a row count equal to the corresponding request count. |
| `output` | Field controls for the compact request file. |
| `output.output_key` | Optional output-length key: `null` (default; each row contains only `question` and `answer`), `"max_tokens"`, or `"output_tokens"` (appends the third field carrying the request's maximum output tokens); `full.jsonl` always retains `max_tokens`, so omitting it does not affect execution. |
| `prefix_cache` | Prefix Cache data and runtime strategy. |
| `prefix_cache.mode` | Cache mode: `cold` (every `(group_id, dp_rank)` lane starts from an empty cache watermark, and requests in a group are routed round-robin to DP ranks in group occurrence order) or `warmup` (one warmup item is generated for every `Prefix Group × DP rank` and written to `warmup.plan` in the Manifest; `run` sends each item to its designated target before the formal baseline; warmup requests are not written to `requests.jsonl` and are excluded from formal statistics). |
| `prefix_cache.target_hit_rate` | Requested global Prefix Cache hit rate. |
| `prefix_cache.seed_blocks` | Number of Blocks used by each unique seed; the seed length is `seed_blocks × block_size`, and the seed token sequence is globally unique, preventing accidental sharing beyond the intended prefix. |
| `prefix_cache.minimum_non_shared_length` | Minimum non-shared tokens retained per request; defaults to the seed length and cannot be smaller; the maximum shared-prefix length is `floor((input_length - minimum_non_shared_length) / block_size) × block_size`. |
| `prefix_cache.groups` | Prefix Group count, assignment, and overrides; each Group has its own canonical prefix and theoretical statistics. |
| `prefix_cache.groups.count` | Total number of Prefix Groups. |
| `prefix_cache.groups.assignment` | Rule assigning requests to Groups. |
| `prefix_cache.groups.assignment.mode` | Group-assignment mode: `uniform` (distribute requests as evenly as possible), `zipf` (use `exponent` to control hotspot concentration), `weights` (provide relative group weights in `weights`). |
| `prefix_cache.groups.assignment.exponent` | Hotspot exponent for Zipf assignment. |
| `prefix_cache.groups.assignment.weights` | Relative group weights for `weights` mode. |
| `prefix_cache.groups.overrides` | Optional per-Group overrides. |
| `prefix_cache.groups.overrides.group-N.input_length` | Input-length rule for one Group; the count must equal the number of requests assigned to that group. |
| `prefix_cache.groups.overrides.group-N.output_length` | Output-length rule for one Group; the count must equal the number of requests assigned to that group. |
| `prefix_cache.groups.overrides.group-N.corpus_selection` | Corpus-selection rule for one Group. |
| `prefix_cache.order` | Formal request ordering rule; the theoretical hit rate is always recomputed using the final reordered request sequence. |
| `prefix_cache.order.strategy` | Ordering strategy: `sequential` (keep the stable generation order), `within_group_shuffle` (deterministic shuffle inside every Group), `interleave` (round-robin across different Groups), `global_shuffle` (deterministic global shuffle), `input_len_asc` (ascending input length within every Group, then round-robin across groups). To model an unwarmed cache growing from short to long requests, use `cold` + `input_len_asc`. |
| `service` | Online inference service and metric collection. |
| `service.inference_url` | vLLM inference endpoint. |
| `service.metrics_url` | Prometheus metrics endpoint. |
| `service.reset_url` | Prefix Cache reset endpoint. |
| `service.model` | Service model name sent in the request body. |
| `service.dp_size` | Number of DP ranks inside one instance. |
| `service.assume_empty_cache` | Assume an empty cache when reset is unavailable. |
| `service.engine_label_map` | Mapping from Prometheus engine label to DP rank. |
| `service.timeout_seconds` | Timeout for probes, warmup, and metrics requests. |
| `service.api_key` | Service credential; never persisted in plaintext. |
| `service.poll_interval_seconds` | KV metric sampling interval during the formal run; set to `0` to disable. |
| `validation` | Result-deviation warning thresholds. |
| `validation.target_warning_pp` | Warning threshold for theory-versus-target deviation. |
| `validation.actual_warning_pp` | Warning threshold for actual-versus-theory deviation. |
| `aisbench` | AISBench formal benchmark launch configuration. |
| `aisbench.config` | Path to the AISBench Python configuration template. |
| `aisbench.work_dir` | Base directory for AISBench results. |
| `aisbench.extra_args` | Key/value object for extra CLI options; values may be scalar, lists, or boolean switches; offline commands ignore this section, while `run` expands the options and starts AISBench perf. |
| `aisbench.steady_state` | Whether to use the `stable_stage` performance calculator; `true` outputs CSV Stage=`stable`, `false` outputs Stage=`total`; defaults to `false`. |
| `aisbench.dataset` | Dataset reader and Prompt mapping configuration; to keep theoretical and actual prompts token-identical, retain the example values for `input_columns`, `output_column`, and `prompt_template`; `abbr` and `pred_role` may be changed. |
| `aisbench.dataset.abbr` | Dataset display name; `null` generates one. |
| `aisbench.dataset.input_columns` | Input columns used by the Dataset reader. |
| `aisbench.dataset.output_column` | Reference-answer column used by the reader. |
| `aisbench.dataset.prompt_template` | Prompt template for formal requests. |
| `aisbench.dataset.pred_role` | Role name assigned to predictions. |
| `aisbench.model` | AISBench API Model configuration; older Scenarios receive the example defaults automatically. |
| `aisbench.model.abbr` | Model display name; `null` generates one. |
| `aisbench.model.attr` | Model attribute; currently must be `"service"` to enable AISBench service performance collection, including TTFT. |
| `aisbench.model.stream` | Whether to use SSE streaming responses. |
| `aisbench.model.max_out_len` | Model-level fallback maximum output length. |
| `aisbench.model.retry` | Number of retries after API failures. |
| `aisbench.model.batch_size` | Base AISBench API concurrency. |
| `aisbench.model.generation_kwargs` | Generation arguments forwarded to vLLM. |

#### Reachability and length statistics

The solver computes global and per-Group `reachable_min`/`reachable_max`, whether `target_reachable`, requested/effective/theoretical hit rates, and signed/absolute theoretical-minus-target differences.

If the target is outside the reachable interval, the boundary hit total is selected. Otherwise the nearest block-granular hit total is used. Hit-token precision is a hard constraint. Warmup balances prefixes by cumulative input. Small cold cases use bounded beam search scored by cumulative rates within each `(Prefix Group, DP rank)` lane. Large cases allocate targets to independent lanes and build increasing cache watermarks without enumerating every prefix candidate. Scalable construction requires non-decreasing Prefix Block capacities within each lane; input lengths may decrease within the same capacity band. It preserves the exact final hit total and aims for smooth rates, but length jumps, capacity constraints, or unsuitable proportional allocations can still cause declines or overshoot.

Let `N` be the request count, `cap_i` the available Prefix Blocks for request `i`, and `T` the total input tokens in generated prompts. The planner selects these paths:

| Mode/condition | Planning path | Complexity and behavior |
| --- | --- | --- |
| warmup | Cumulative-input proportional allocation | `O(N)`; exactly reaches the block-aligned target. |
| cold and `256 × Σ(cap_i + 1) <= 2,000,000` | Bounded beam search | Keeps at most 256 states; tries scalable construction if no exact path survives. |
| cold, above the threshold or after beam failure | Scalable lane construction | `O(N log N)` time and `O(N)` space when lane capacities are non-decreasing and proportional allocation succeeds. |
| cold, incompatible with scalable construction or allocation failure | Exact lane fallback | Preserves the exact final hit total and records the reason in `trajectory.issues`; does not retry beam on large cases. |

`inspect` performs planning only. With the fast planning path, `prepare` additionally performs tokenizer round trips and JSONL writes, for approximately `O(T + N log N)` end-to-end work. Wall time depends on the tokenizer, CPU, storage, and total prompt length and is not a fixed performance guarantee.

Python API compatibility: the injection argument in `inspect_scenario(tokenizer_loader=...)` is deprecated. Explicit use emits a `DeprecationWarning` and still does not load a tokenizer. Pass the loader to `prepare_scenario` for content validation.

Strict monotonicity is not always possible: a long final request is limited by earlier cache watermarks. Cold diagnostics check each `(Prefix Group, DP rank)` lane independently, without treating another lane's compulsory first miss as a global regression. Rounding tolerance is one Block divided by the cumulative input at each position. Rate intervals are compared against historical peak intervals so repeated small declines cannot conceal accumulated drift. Material declines, overshoot, or exact fallback record `trajectory.status="BEST_EFFORT"`, explanatory `issues`, and a warning-only `TRAJECTORY_BEST_EFFORT`; otherwise the status is `PASS`.

Manifest input/output length summaries contain `min`, `max`, `mean`, `p50`, `p90`, `p95`, `p99`, and up to ten bins. `inspect` shows these summaries and Group-level reachability.

#### Validation status and exit codes

`analysis.json` uses `PASS` or `PASS_WITH_WARNING`:

- targets outside the reachable interval record `TARGET_UNREACHABLE`;
- theoretical/target differences above `target_warning_pp` record `TARGET_DEVIATION`.
- an infeasible smooth trajectory records `TRAJECTORY_BEST_EFFORT`.

These are display-only: `warning_only=true` and `affects_exit_code=false`. Actual/theoretical differences above `actual_warning_pp` similarly record `ACTUAL_DEVIATION`; configuration, artifact, service-capability, and AISBench execution failures are fatal.

### 3.3 `inspect`: inspect configuration and theoretical range

```bash
ais-bench-prefix-cache inspect --scenario ./scenario.json
```

This command validates the Scenario and builds only the deterministic length, Group, order, cold-DP route, and theoretical prefix plan. It does not load the tokenizer or GSM8K, construct prompts, or write temporary full/requests/analysis artifacts. It displays requested/effective/theoretical hit rates, reachability, Group distribution, input/output lengths, and cold DP routing without contacting vLLM.

It still creates a `_YYYYMMDD_HHMMSS` timestamp, writes detailed logs to `output_dir_timestamp/log/<run_id_timestamp>.inspect.log`, and writes a lightweight `manifest.json` under `output_dir_timestamp/result/` with `status="inspected"` and the summary in `inspect.summary`. No standalone `<output_dir>.inspect.json` is created. The JSON summary includes `log` and `manifest` paths.

`planning_only=true` identifies configuration-level planning. `content_validation_deferred_to_prepare=true` means corpus selection, canonical-prefix construction, and tokenizer round-trip validation are performed later by `prepare`.

### 3.4 `prepare`: generate formal artifacts

```bash
ais-bench-prefix-cache prepare --mode text --scenario ./scenario.json
```

Deterministically generates and validates:

- `result/<run_id_timestamp>.full.jsonl`;
- `result/<run_id_timestamp>.requests.jsonl`;
- `result/<run_id_timestamp>.manifest.json`;
- `result/<run_id_timestamp>.analysis.json`.

Prompt-generation progress is shown on stderr and advances once per successfully generated prompt:

```text
Generate prompts [###############---------------] 50/100  50%
Generate prompts [##############################] 100/100 100%
{"full":"...","requests":"...","manifest":"...","analysis":"...","log":"..."}
```

The final result JSON is printed on stdout for scripts to parse.

Timestamps use `_YYYYMMDD_HHMMSS`. A standalone `prepare` creates a new timestamp unless it can reuse a matching inspected Manifest. A matching `status="inspected"` Manifest is upgraded in place to `status="prepared"`; `run` can reuse a matching inspected/prepared Manifest so preview, generation, load test, and validation share one timestamp directory.

For example:

```text
run_id:    gsm8k-prefix-cache-60
output_dir: ./outputs/gsm8k-prefix-cache-60
```

May produce:

```text
./outputs/gsm8k-prefix-cache-60_20260825_123456/
├── log/
│   └── gsm8k-prefix-cache-60_20260825_123456.prepare.log
└── result/
    ├── gsm8k-prefix-cache-60_20260825_123456.full.jsonl
    ├── gsm8k-prefix-cache-60_20260825_123456.requests.jsonl
    ├── gsm8k-prefix-cache-60_20260825_123456.manifest.json
    └── gsm8k-prefix-cache-60_20260825_123456.analysis.json
```

Normal workflows do not require manually changing `run_id` or `output_dir`, and no extra `.inspect.json` appears beside the base output directory. The plugin scans `<output_dir>_timestamp/result/<run_id_timestamp>.manifest.json` and validates Manifest version, status, timestamped run/output, and `scenario_sha256`; changing the Scenario automatically invalidates old Manifests and creates a new timestamp.

Files are not overwritten by default. To rebuild explicitly:

```bash
ais-bench-prefix-cache prepare --mode text --scenario ./scenario.json --overwrite
```

`--overwrite` replaces only the four files for this run in the current timestamp directory; it does not clear the entire output directory. An inspected-only matching Manifest is upgraded automatically, while a prepared Manifest is not reused as an inspect placeholder.

### 3.5 `validate`: validate existing artifacts

```bash
ais-bench-prefix-cache validate --manifest ./outputs/gsm8k-prefix-cache-60_<timestamp>/result/gsm8k-prefix-cache-60_<timestamp>.manifest.json
```

Without generating data or contacting vLLM, this checks that Manifest/full/requests row counts agree, `sequence_index` is contiguous, requests contain exactly `question`, `answer`, and the optional field selected by `output.output_key`, rows correspond one-to-one, and full/requests SHA-256 values match the Manifest. It detects manual edits, truncation, reordering, or the wrong artifact version.

Detailed logs are written to `log/<run_id_timestamp>.validate.log`; the terminal prints only the validation result JSON.

### 3.6 `run`: execute a vLLM Prefix Cache load test

```bash
ais-bench-prefix-cache run --scenario ./scenario.json
```

The end-to-end flow reads the Manifest produced by an explicit `prepare`, infers text/mm mode, validates timestamped artifacts, probes each DP, resets Prefix Cache (or records `ASSUME_EMPTY_CACHE`), performs per-Group × DP warmup in warmup mode, captures the formal baseline, runs AISBench `perf`, captures after metrics, calculates per-DP/global actual hit rates plus the measured speculative-decoding acceptance rate/efficiency, and writes runtime data, actual/theoretical differences, and warnings to `result/<run_id>.analysis.json`. Warmup completes before baseline and is excluded from formal throughput, latency, and hit-rate statistics.

Plugin flow logs go only to `output_dir_timestamp/log/<run_id_timestamp>.run.log`; they are not echoed to the CLI. When text mode completes, stdout prints an AISBench-style `[time] [ais_bench_prefix_cache] [INFO] Prefix Cache Results of task [run_id]:` heading, followed by a two-column `Prefix Cache Metric | Value` table containing the overall target, theoretical, and actual hit rates plus the absolute theory-versus-actual and theory-versus-target differences. A following `[INFO] Detailed analysis is available at: <path>` line identifies the complete analysis file under `result/`. In mm mode, stdout prints the AISBench multimodal task result as JSON and performance metrics are available through `report`. AISBench child stdout/stderr remains inherited and visible in the CLI. Logs include execution context, artifact reuse, probes, reset, every Group × DP warmup, baseline/after metrics, rendered AISBench config and command, KV polling, per-DP deltas, global hit rate, and warnings. Only prompt length and SHA-256 are logged; prompt text, API keys, Authorization headers, and raw request bodies are not.

Dataset, Model, and Inferencer code runs inside the formal AISBench child process and uses the AISBench `AISLogger`/handle with debug-level details. With the default `aisbench.work_dir="./outputs/default"`, AISBench writes child output to `./outputs/default/<AISBench timestamp>/logs/infer/*.out`; changing `work_dir` moves these logs. AISBench's global level is INFO by default, so set DEBUG to persist debug messages.

Formal requests use vLLM SSE streaming by default because `aisbench.model.stream=true`. Start time, first chunk, and later chunk timestamps feed `DefaultPerfSummarizer` metrics TTFT, TPOT, ITL, E2EL, and throughput; summaries are under `aisbench.work_dir/performances/<model-abbr>/`. With `stream=false`, Prefix Cache hit rate still works but full TTFT/TPOT/ITL cannot be computed. DP probes and plugin warmup use separate non-streaming requests before the formal baseline and are excluded from these metrics.

Plugin Group × DP warmup and AISBench's `--num-warmups` are independent. The former is controlled by `prefix_cache.mode="warmup"` and runs before baseline; the latter belongs to the AISBench perf child. To ensure only formal requests follow baseline, use `"extra_args": {"--num-warmups": 0}`. `extra_args` is an object mapping CLI option names to values; `run` expands this entry to `--num-warmups 0` before launching AISBench.

Temporarily override the AISBench config:

```bash
ais-bench-prefix-cache run --scenario ./scenario.json --config ./my_prefix_cache_perf.py
```

Multi-DP uses one HTTP endpoint and requires `X-data-parallel-rank` routing plus per-DP Prometheus metrics with an `engine` label. Every DP is warmed independently; multi-instance orchestration is not supported.

### 3.7 `analyze`: recompute from saved metric snapshots

```bash
ais-bench-prefix-cache analyze \
  --manifest ./outputs/gsm8k-prefix-cache-60_<timestamp>/result/gsm8k-prefix-cache-60_<timestamp>.manifest.json \
  --baseline ./baseline.prom \
  --after ./after.prom
```

This command does not connect to vLLM or run AISBench. It parses two Prometheus text snapshots, recomputes formal counter deltas, and writes analysis next to the Manifest. The current CLI writes `analyze` and `validate` plugin logs to the same `log/<run_id>.validate.log`; a later invocation recreates that log.

`baseline.prom` and `after.prom` are not dataset artifacts produced by `prepare`. They are complete Prometheus text snapshots from the same vLLM `/metrics` endpoint immediately before and after the formal measurement window. For manual collection, reset the cache first; in warmup mode also finish plugin warmup, then capture baseline before the first formal request and after immediately after the last one:

```bash
METRICS_URL="http://127.0.0.1:8000/metrics"
curl -fsS "$METRICS_URL" -o baseline.prom
# Run the formal workload here; do not restart vLLM or reset metrics.
curl -fsS "$METRICS_URL" -o after.prom
```

Both files must come from the same service process and include every DP rank. Multi-DP metrics must retain their `engine` labels, and cumulative queries/hits in after must not be lower than baseline. A normal `run` already captures both points and stores the raw text in `<run_id>.analysis.json` at `runtime.metrics_baseline.raw_prometheus` and `runtime.metrics_after.raw_prometheus`; it does not create separate `.prom` files. Export them for later re-analysis with:

```bash
ANALYSIS="./outputs/<timestamped_run_id>/result/<timestamped_run_id>.analysis.json"
jq -r '.runtime.metrics_baseline.raw_prometheus' "$ANALYSIS" > baseline.prom
jq -r '.runtime.metrics_after.raw_prometheus' "$ANALYSIS" > after.prom
```

`analyze` validates the Manifest artifacts, computes per-DP query/hit deltas as `after - baseline`, aggregates the measured hit rate, and compares it with theory. It is useful for historical verification, reprocessing after parser changes, externally driven workloads, and CI checks. A successful `run` has already performed the same online delta analysis, so rerunning `analyze` is normally unnecessary.

## 4. Recommended workflow

```bash
ais-bench-prefix-cache inspect --scenario ./scenario.json
ais-bench-prefix-cache prepare --mode text --scenario ./scenario.json
ais-bench-prefix-cache validate --manifest <manifest-path>
ais-bench-prefix-cache run --scenario ./scenario.json
```

This permits manual review before load testing. `prepare` and `run` reuse matching Manifests; `run` directly reuses a matching formal artifact in the timestamp directory.

## 5. `cold` and `warmup`

### cold

- Every `(group_id, dp_rank)` starts at watermark zero;
- requests in a Group use round-robin targeted DP routing;
- the plugin preserves order within each lane;
- strict per-DP theoretical hit rates can be reported.

### warmup

- Each Prefix Group and each DP rank is warmed independently;
- warmup is excluded from `requests.jsonl`, theoretical denominators, and formal metric deltas;
- the global theoretical rate is valid; per-DP values primarily show measured metrics.

The plan is stored in `warmup.plan` in `result/<run_id_timestamp>.manifest.json`. `prepare` only creates the plan; `run` sends warmup requests and captures baseline after all warmups finish.

## 6. Layered artifacts

Formal data is under the timestamped `result/` directory and detailed logs under its sibling `log/` directory.

### `<run_id>.full.jsonl`

Full audit data contains these fixed fields:

| Field | Meaning |
|---|---|
| `request_id` | Stable request ID. |
| `sequence_index` | Zero-based final send order. |
| `group_id` | Prefix Group. |
| `occurrence_index_within_group` | Occurrence number within the Group. |
| `dp_rank` | Target DP rank in cold mode; `null` for warmup formal requests. |
| `lane_sequence` | Sequence within a cold `(group_id, dp_rank)` lane; `null` for warmup. |
| `target_input_tokens` | Configured input length. |
| `actual_input_tokens` | Tokenizer re-encoded length. |
| `max_tokens` | Maximum output tokens. |
| `shared_prefix_tokens` | Shared-prefix tokens used by this request. |
| `seed_tokens` | Globally unique seed length. |
| `natural_suffix_tokens` | Retained natural-corpus tokens after the seed, excluding boundary-repair padding. |
| `suffix_padding_tokens` | Optional safe-padding count for suffix repair; omitted when zero. |
| `boundary_repairs` | Optional prefix/suffix boundary repairs affecting this request; omitted when empty. |
| `question` | Final complete prompt. |
| `answer` | AISBench-compatible placeholder, currently `"none"`. |
| `gsm_indices` | Zero-based GSM8K rows used for the natural suffix. |
| `gsm_hashes` | SHA-256 values of normalized questions. |
| `canonical_prefix_sha256` | Canonical-prefix fingerprint for the Group. |
| `seed_sha256` | Fingerprint of this request's unique seed. |
| `request_random_seed` | Deterministic seed used to construct the request seed. |
| `watermark_before` | Lane watermark before the request. |
| `theoretical_hit_tokens` | Theoretical hit tokens. |
| `watermark_after` | Lane watermark after completion. |
| `theoretical_hit_rate` | `theoretical_hit_tokens / actual_input_tokens`. |
| `divergence_block_sha256` | Difference-block fingerprint, currently equal to `seed_sha256`. |
| `divergence_unique` | Whether the difference block passed global uniqueness checks. |
| `collision_status` | Collision-check status; successful artifacts use `"pass"`. |

### `<run_id>.requests.jsonl`

Minimal input rows always write `question`, then `answer`, and optionally the third field selected by `output.output_key`:

- `question`: final complete prompt;
- `answer`: currently `"none"`;
- `max_tokens` or `output_tokens`: optional maximum output length.

`full.jsonl` always retains `max_tokens`. Routing and audit fields remain there and do not pollute the generic request format.

Generation retains full token round-trip validation. If a token cut breaks the byte sequence of an emoji, Chinese character, or similar text, bounded repair replaces unstable segment edges with equal-length safe padding. Group canonical prefixes are repaired once at every requested cut, freezing already verified shorter prefixes; requests never repair shared prefixes independently. Suffix repair preserves the prefix, seed, and total input length. Stable prompts retain the original fast path. Each failing boundary permits at most 64 candidates and replacement of at most 32 tokens across both segment edges. Failure raises an error instead of bypassing validation or relaxing lengths.

Each `boundary_repairs` entry contains `region` (`suffix` or `canonical:<group_id>`), zero-based half-open `start_token`/`end_token`, `removed_head_tokens`, `removed_tail_tokens`, `padding_tokens`, `padding_token_id`, and `attempts`. Canonical repairs also appear in Manifest `groups.<group_id>.boundary_repairs`. Corpus indices/hashes identify source samples before repair; artificial padding is not attributed to those samples. Input length equals `shared_prefix_tokens + seed_tokens + natural_suffix_tokens + suffix_padding_tokens`, treating omitted padding as zero. Clear stale service caches and warm up using the new master before measuring repaired data.

### `<run_id>.manifest.json`

The Manifest is the reproducibility and validation entry point.

| Field | Meaning |
|---|---|
| `schema_version`, `plugin_version` | Manifest and plugin contract versions. |
| `run_id` | Timestamped run ID. |
| `scenario_path`, `scenario_sha256` | Absolute Scenario path and source hash. |
| `effective_config`, `effective_config_sha256` | Defaults-filled, path-resolved config and hash. |
| `corpus_sha256` | GSM8K file hash. |
| `tokenizer` | Tokenizer source/class/vocabulary/special tokens/block/fingerprint. |
| `requests` | Count, total input tokens, and length summaries. |
| `prefix_cache` | Mode, target, theoretical values, reachability, adjustments, and validation. |
| `groups` | Per-Group canonical source, maximum prefix, reachability, and theoretical rate. |
| `dp` | DP count and cold routing strategy. |
| `warmup` | Enabled flag and per-Group/per-DP warmup plan. |
| `divergence` | Unique difference-block policy, count, and collision status. |
| `artifacts` | Names, paths, rows, sizes, and hashes for full/requests/analysis. |

Important nested fields include tokenizer metadata; request count and `*_length_summary` (`min`, `max`, `mean`, `p50`, `p90`, `p95`, `p99`, `bins`); prefix-cache target/reachability/validation fields; per-Group canonical and GSM8K fields; DP `size`/`cold_route_strategy`; warmup `enabled`/`plan`; divergence strategy/count/status; and artifact metadata. Each bin has `min`, `max`, and `count`.

`api_key` is never written in plaintext: `effective_config.service` contains only `api_key_configured`.

### `<run_id>.analysis.json`

Fixed fields include `schema_version`, `run_id`, `status`, requested/effective/theoretical hit rates, `trajectory` (`strategy`, `status`, `issues`), target differences (`target_difference_pp` currently equals absolute difference), `validation` (`status`, `target_reachable`, `warning_only`, `affects_exit_code`), `theory` (`input_tokens`, `hit_tokens`, `groups`, `dp`), and a `warnings` array. `TARGET_UNREACHABLE` carries the requested target and reachable bounds; `TARGET_DEVIATION` carries `difference_pp`; `TRAJECTORY_BEST_EFFORT` explains an infeasible smooth trajectory.

Generation finishes with `status="prepared"`; `run` changes it to `"complete"`; offline `analyze` uses `"analyzed"`. Online runs add `runtime.metrics_baseline/metrics_after` (raw Prometheus and per-DP cumulative values), `actual`, theory/actual differences, and `validation.actual_status`. Warnings affect presentation only and not a successful exit code.

`run`/`analyze` also parse vLLM speculative-decoding metrics: `vllm:spec_decode_num_{draft,accepted,emitted}_tokens[_total]`, plus the optional `vllm:spec_decode_draft_acceptance_rate` and `vllm:spec_decode_efficiency` gauges. Raw cumulative values are stored in `runtime.metrics_baseline.spec_decode` and `runtime.metrics_after.spec_decode`. The actual values for the formal window are stored in `actual.spec_decode`:

- `global_draft_tokens` / `global_accepted_tokens` / `global_emitted_tokens` / `global_drafts`: counter deltas between the two snapshots;
- `global_draft_acceptance_rate = accepted_delta / draft_delta`;
- `global_mean_acceptance_length = 1 + accepted_delta / drafts_delta`;
- `global_efficiency = emitted_delta / draft_delta` (derived as `(accepted_delta + drafts_delta) / draft_delta` when `emitted_tokens` is absent);
- `by_dp.<rank>`: `before`, `after`, `deltas`, and the rates above; `covered_ranks` / `missing_ranks` show which ranks contributed.

`drafts` and `emitted_tokens` are optional counters; when missing they are reported in `by_dp.<rank>.missing_optional` and do not downgrade `status` to `partial`. If the metrics are absent, `status` is `"unavailable"` and the benchmark continues. Missing required counters or counter regressions are reported as `partial` / `counter_regressed`.

During formal scoring, `run` polls `metrics_url` every `service.poll_interval_seconds` for KV usage. KV is an instantaneous gauge that may return to zero after scoring, so sampling must happen during the run. Samples are stored in `runtime.kv_cache_polling` with interval, count, per-DP peak/average/sample count, global peak/average, and detailed elapsed samples. These values are also copied to `actual.by_dp.*.kv_cache_usage_peak/avg` and global fields; `kv_cache_usage` remains the instantaneous after-snapshot value. Set the interval to 0 to disable polling; an individual failed sample is skipped without aborting the run.

### `inspect` Manifest and CLI result fields

The `inspect` terminal JSON includes `run_id`, `mode`, requested/effective/theoretical rates, reachability, `trajectory`, `group_reachability`, `groups`, input/output tokens, `dp_route_counts`, `sends_requests` (always `false`), `planning_only`, `content_validation_deferred_to_prepare`, `log`, and `manifest`.

The lightweight inspect Manifest contains `schema_version`, `plugin_version`, `status="inspected"`, `run_id`, Scenario path/hash, `effective_config`, and `inspect` (`timestamp`, `base_run_id`, `base_output_dir`, `sends_requests`, `summary`). `prepare` upgrades it in place to a full `status="prepared"` Manifest with requests, Groups, DP, warmup, and artifacts.

The final CLI JSON contains `full`, `requests`, `manifest`, `analysis`, and `log` for `prepare`; inspect summary plus `log`/`manifest` for `inspect`; and `ok`, `rows`, and `run_id` for `validate`. `run` prints only five overall metrics in a two-column table followed by the complete `analysis.json` path, while `analyze` prints its offline analysis. The complete run analysis remains in `result/<run_id>.analysis.json`. `validate`, `run`, and `analyze` write logs; their returned JSON does not add a separate `log` field.

## 7. Exit codes

- Theory/target difference above `target_warning_pp`: `TARGET_DEVIATION`;
- target outside the reachable interval: `TARGET_UNREACHABLE`;
- actual/theoretical difference above `actual_warning_pp`: `ACTUAL_DEVIATION`;
- all three are warnings only and do not change an otherwise successful exit code;
- configuration errors, damaged artifacts, insufficient service capability, and AISBench failures return non-zero.

## 8. Frequently asked questions

### Why is the target hit rate not exactly equal?

Public prefixes are block-aligned, and cold mode is constrained by order, Groups, DP routing, and watermarks. The plugin selects the nearest reachable result and records requested, effective, theoretical, and the reason for any difference.

If multiple Prefix Groups select the same first GSM8K sample, the plugin rotates Group samples first; only if all rotations collide does it use a deterministic Group marker fallback. Small corpora or duplicate indices therefore do not make `prepare` fail immediately.

### Why is warmup excluded from formal statistics?

Warmup only establishes Cache. Counting it in request totals, throughput, latency, or hit rate would mix setup cost with the formal result.

### Why usually do I not need to change `run_id` after editing a Scenario?

A standalone `prepare` gets a new second-level timestamp. In the recommended `inspect → prepare → run` workflow, later commands reuse the matching Manifest. The timestamp is appended to both `run_id` and `output_dir`, so manual renaming is unnecessary; use `--overwrite` only when explicitly rebuilding the same timestamp directory.

中文说明：[README.md](README.md)  
English
