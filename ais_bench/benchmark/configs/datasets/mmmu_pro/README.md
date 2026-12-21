# MMMU_Pro
中文 | [English](README_en.md)
## 数据集简介

MMMU-Pro 用于评估跨学科多模态推理能力。[官方快照](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127) 中，本页使用的两种设置各有 1,730 道测试题。

- `options10` 使用图文交错的 `standard (10 options)`。每题实际有 2 至 12 个选项，加载时保留原始顺序和答案标签。
- `vision` 将题干和选项呈现在图片中。

## 数据集部署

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

每种设置优先读取对应的 Parquet 子目录，提取的图片缓存在该子目录下的 `images/` 中。若子目录存在但缺少分片，需补全后重试。若子目录不存在，则读取数据集根目录下对应的旧版 OpenCompass 文件（`MMMU_Pro_10c.tsv` 或 `MMMU_Pro_V.tsv`）。也可以将 `path` 直接指向 TSV 文件以指定使用旧版数据。

**分数复现。** 相比旧版 TSV，官方快照修正了部分答案、题干和选项。例如 `validation_Design_15` 和 `validation_Art_Theory_4` 的答案分别为 D 和 H。切换版本后，请在新的输出目录重新推理，并随结果记录版本号和所用分片的 SHA-256。两种设置都已下载时，在 Bash 中执行以下命令。

```bash
cd ais_bench/datasets/mmmu_pro
sha256sum 'standard (10 options)'/test-*.parquet vision/test-*.parquet
```

## 可用数据集任务
#### 基本信息
|任务名称|简介|评估指标|few-shot|prompt格式|配套文件导入方式|对应源码配置文件路径|
| --- | --- | --- | --- | --- | --- | --- |
|mmmu_pro_options10_cot_gen|mmmu_pro options10数据集思维链生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_cot_gen.py](mmmu_pro_options10_cot_gen.py)|
|mmmu_pro_options10_gen|mmmu_pro options10数据集生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_gen.py](mmmu_pro_options10_gen.py)|
|mmmu_pro_vision_cot_gen|mmmu_pro vision数据集思维链生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_cot_gen.py](mmmu_pro_vision_cot_gen.py)|
|mmmu_pro_vision_gen|mmmu_pro vision数据集生成式任务|acc|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_gen.py](mmmu_pro_vision_gen.py)|
