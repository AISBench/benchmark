# MMMU_Pro
中文 | [English](README_en.md)
## 数据集简介
MMMU-Pro 用图文选择题评估跨学科推理能力。标准版分别提供题干、选项和图片，纯视觉版将题干与选项也放进图片中。

> 🔗 [MMMU-Pro 数据集主页](https://huggingface.co/datasets/MMMU/MMMU_Pro)

## 按 Kimi Vendor Verifier 评测

`mmmu_pro_kvv_gen` 对齐 [KVV 的 mmmu 任务](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/blob/28399351e21dfb5ed94d509c7fb1874b1fea7d20/mmmu_pro_vision.py)。它读取 [Hugging Face 固定快照](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127) 中 `standard (10 options)` 的 `test` 集，共 1,730 题。每题按编号先发送所有 JPEG 图片，再发送保留 `<image N>` 标记的原题、实际选项和 KVV 提示词。选项数量随题目变化。

```bash
ais_bench --models vllm_api_mmmu_pro_kvv --datasets mmmu_pro_kvv_gen \
  --url http://127.0.0.1:8000 --model-name "$MODEL_NAME" --num-warmups 0
```

将 `MODEL_NAME` 设为服务实际提供的模型名。`--url` 只填服务根地址，客户端自动追加 `/v1/chat/completions`。首次运行需要访问 Hugging Face。离线运行时，将[数据集配置](mmmu_pro_kvv_gen.py)中的 `path` 改为快照根目录的绝对路径，保留 `README.md` 和 `standard (10 options)/test-*.parquet` 两个分片。

[模型预设](../../models/vllm_api/vllm_api_mmmu_pro_kvv.py)采用 [KVV 的开源 K3 推理参数](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/blob/28399351e21dfb5ed94d509c7fb1874b1fea7d20/run_eval.sh#L213-L251)，即 `reasoning_effort=max`、`temperature=1.0`、`top_p=0.95`、`max_tokens=98304`、流式输出、并发 50、单轮评测。对比两端时使用相同的模型、部署方式和推理档位。`--generation-kwargs` 会替换整组生成参数。开源 K2 服务可在上述命令后追加下表对应的参数。

| KVV 模式 | 追加参数 |
| --- | --- |
| K2 开启思考 | `--max-out-len 65536 --generation-kwargs '{"temperature":1.0,"top_p":0.95,"chat_template_kwargs":{"thinking":true}}'` |
| K2 关闭思考 | `--max-out-len 65536 --generation-kwargs '{"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"thinking":false}}'` |

使用 Kimi 官方接口时，请根据 [KVV 的 kimi 模式](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/blob/28399351e21dfb5ed94d509c7fb1874b1fea7d20/eval.py#L30-L77)设置 `thinking` 等参数。

### 请求失败和重试

[MMMU-Pro 专用客户端](../../../models/api_models/mmmu_pro_kvv_api.py)遇到断流、无效 JSON、流内错误或普通 HTTP 错误时，会等待后重新请求整题。每次尝试独立保存正文、推理和用量，只提交成功的一次。如果流正常读完，即使没有 `finish_reason` 和 `[DONE]`，也会保留已收到的正文和用量。每题默认最多发送 4 次（含首次），`--retry 0` 或 `--retry 1` 都只发送一次。重试耗尽后，该题写入失败文件并从计分分母中剔除。超时沿用 AISBench 的设置。

与 KVV 使用的 Inspect AI 0.3.158 一样，HTTP 400、403、422 中标明上下文超长或内容过滤的特定错误会把错误消息交给评分器。HTTP 400 的纯文本响应中若含有 `input length`，也会将原文交给评分器。无法解析时也会触发随机选择。请检查预测 JSONL 的 `kvv_request` 字段，其中 `attempts` 和 `http_status` 记录请求次数及最终状态码，`retry_errors` 记录先前失败的类型，`error_code` 标出作为正文计分的 API 错误。

### 评分

评分器只解析最终正文，优先检查最后一次 `Answer:`。若其余匹配规则也无法确定选项，则与 KVV 一样从该题的有效选项随机抽取，重复评分可能有差异。`random_fallbacks` 记录随机抽取次数。`scored` 是参与评分的题数，`failed` 是未计分的失败请求数。比较全量结果前确认 `scored=1730` 且 `failed=0`。

`accuracy` 是百分数。`kvv_accuracy` 和 `kvv_stderr` 分别为正确率和均值标准误，均按 0 到 1 的比例报告。完整精度见 `results/<模型简称>/mmmu_pro_kvv.json`。加 `--dump-eval-details` 后，`details` 中每条记录的 `id` 为原数据集题号，`fallback` 表示是否随机选取了答案。

## options10 和 vision 任务的数据集部署

在下方固定快照中，四个任务使用的两种设置各有 1,730 道测试题。`options10` 任务使用 `standard (10 options)`，每题实际有 2 至 12 个选项，保留原始顺序和答案标签。`vision` 任务使用包含题干和选项的图片。

在 AISBench 的 Python 环境中，从仓库根目录执行以下命令。固定版本可确保题干、图片和答案来自同一批数据。若只测一种设置，在 `allow_patterns` 中仅保留对应条目即可。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="MMMU/MMMU_Pro",
    repo_type="dataset",
    revision="0d7426df4ccb3d8704a992fe6850abee7c262127",
    allow_patterns=["standard (10 options)/test-*.parquet", "vision/test-*.parquet"],
    local_dir="ais_bench/datasets/mmmu_pro",
)
PY
```

四个任务默认使用 `ais_bench/datasets/mmmu_pro`。两种设置全部下载后，应包含以下分片。

```text
mmmu_pro
├── standard (10 options)
│   ├── test-00000-of-00002.parquet
│   └── test-00001-of-00002.parquet
└── vision
    ├── test-00000-of-00004.parquet
    ├── test-00001-of-00004.parquet
    ├── test-00002-of-00004.parquet
    └── test-00003-of-00004.parquet
```

每种设置优先读取对应的 Parquet 子目录。分片缺失或为空时会停止评测。若子目录不存在，则读取数据集根目录下对应的旧版 OpenCompass 文件（`MMMU_Pro_10c.tsv` 或 `MMMU_Pro_V.tsv`）。将 `path` 直接指向 TSV 文件可明确指定旧版数据。多行 TSV 记录可以通过 `index` 引用同一张图片。

标准版和视觉版的普通及 CoT 任务都按每题的实际选项提取最后一个有效选项字母。例如，只有 A 到 J 的题目会忽略答案 B 后面提到的图号 K，12 选项题仍可选择 K 或 L。

**Parquet 图片缓存。** 提取的图片按内容哈希缓存在对应子目录的 `images/` 中，文件后缀与内嵌图片的实际格式（JPEG、PNG、WebP、GIF 或 BMP）一致。兼容 JPEG 的 MPO 图片使用 `.jpg` 后缀并保留原始字节。

加载时，若缓存文件大小与原图不符，加载器会从 Parquet 重建该图片。若缓存路径指向目录、符号链接等非普通文件，加载器会报错并保留原路径。

如果数据集以只读方式挂载，在任务配置中导入数据集后添加以下代码，指定可写的绝对路径。该设置仅用于 `options10` 和 `vision` 四个任务读取 Parquet 的场景。

```python
datasets[0]['image_cache_dir'] = '/path/to/writable/mmmu_pro_images'
```

**分数复现。** 相比旧版 TSV，官方快照修正了部分答案、题干和选项。例如 `validation_Design_15` 和 `validation_Art_Theory_4` 的答案分别为 D 和 H。切换版本后，请在新的输出目录重新推理，并随结果记录版本号和所用分片的 SHA-256。两种设置都已下载时，在 Bash 中执行以下命令。

```bash
cd ais_bench/datasets/mmmu_pro
sha256sum 'standard (10 options)'/test-*.parquet vision/test-*.parquet
```

## 可用数据集任务
#### 基本信息
|任务名称|简介|评估指标|few-shot|prompt格式|配套文件导入方式|对应源码配置文件路径|
| --- | --- | --- | --- | --- | --- | --- |
|mmmu_pro_kvv_gen|KVV 图文选择题评测|accuracy, kvv_accuracy, kvv_stderr|0-shot|图文消息|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_kvv_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_kvv_gen.py](mmmu_pro_kvv_gen.py)|
|mmmu_pro_options10_cot_gen|mmmu_pro options10数据集思维链生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_cot_gen.py](mmmu_pro_options10_cot_gen.py)|
|mmmu_pro_options10_gen|mmmu_pro options10数据集生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_gen.py](mmmu_pro_options10_gen.py)|
|mmmu_pro_vision_cot_gen|mmmu_pro vision数据集思维链生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_cot_gen.py](mmmu_pro_vision_cot_gen.py)|
|mmmu_pro_vision_gen|mmmu_pro vision数据集生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_gen.py](mmmu_pro_vision_gen.py)|
