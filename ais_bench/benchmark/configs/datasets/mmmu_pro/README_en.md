# MMMU_Pro
English | [中文](README.md)
## Dataset Introduction

MMMU-Pro tests multimodal reasoning across disciplines. The [official snapshot](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127) provides 1,730 test questions per setting used here.

- `options10` uses `standard (10 options)` with interleaved text and images. The actual number of choices varies from 2 to 12. The loader preserves their order and the original answer label.
- `vision` presents the question and choices in an image.

## Dataset Deployment

Run the following from the repository root in the AISBench Python environment. The revision is pinned so that questions, images and labels come from the same release. To download just one setting, keep only its entry in `allow_patterns`.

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

The four tasks use `ais_bench/datasets/mmmu_pro` by default. With both settings installed, the expected shards are as follows.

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

For each setting, the loader prefers its Parquet subdirectory and caches extracted images under `images/` there. If that subdirectory exists but shards are missing, complete the download before retrying. If it is absent, the loader reads the corresponding legacy OpenCompass file (`MMMU_Pro_10c.tsv` or `MMMU_Pro_V.tsv`) in the root of the dataset. Set `path` directly to the TSV file to explicitly use it.

**Reproducing scores.** The official snapshot corrects labels, questions and choices relative to the legacy TSV. For example, the answers to `validation_Design_15` and `validation_Art_Theory_4` are D and H. When switching versions, rerun inference in a fresh output directory. Record the revision and the SHA-256 hashes of the shards used with your results. For both settings, run the following in Bash.

```bash
cd ais_bench/datasets/mmmu_pro
sha256sum 'standard (10 options)'/test-*.parquet vision/test-*.parquet
```

## Available Dataset Tasks
#### Basic Information
| Task Name | Introduction | Evaluation Metric | Few-Shot | Prompt Format | Import Statement | Corresponding Source Code Configuration File Path |
| --- | --- | --- | --- | --- | --- | --- |
|mmmu_pro_options10_cot_gen|mmmu_pro options10 dataset thinking chain generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_cot_gen.py](mmmu_pro_options10_cot_gen.py)|
|mmmu_pro_options10_gen|mmmu_pro options10 dataset generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_gen.py](mmmu_pro_options10_gen.py)|
|mmmu_pro_vision_cot_gen|mmmu_pro vision dataset thinking chain generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_cot_gen.py](mmmu_pro_vision_cot_gen.py)|
|mmmu_pro_vision_gen|mmmu_pro vision dataset generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_gen.py](mmmu_pro_vision_gen.py)|
