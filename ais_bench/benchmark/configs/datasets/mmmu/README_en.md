# MMMU
English | [中文](README.md)
## Dataset Introduction
MMMU is a cross-disciplinary graphic reasoning evaluation set for university level, obtained from teaching diagrams (charts, musical scores, chemical structures, etc.), covering six major fields including art, business, science and engineering, medicine, humanities, and engineering. It is used to measure the comprehensive understanding and reasoning ability of multimodal models in complex semantics and visual symbols.

> 🔗 Dataset Homepage [https://modelscope.cn/datasets/AI-ModelScope/MMMU/summary](https://modelscope.cn/datasets/AI-ModelScope/MMMU/summary)

## Dataset Deployment
- This implementation is aligned with evalscope. The dataset source is the ModelScope dataset `AI-ModelScope/MMMU`, and the default evaluation split is `validation`.
- [mmmu_gen.py](mmmu_gen.py) reads local parquet data files from `{tool_root_path}/ais_bench/datasets/mmmu` by default.
- The default prompts are exposed as `MULT_CHOICE_PROMPT` and `OPEN_PROMPT` in [mmmu_gen.py](mmmu_gen.py), so users can customize the multiple-choice and open-question prompts directly in the config file.

Run either set of commands from the repository root. We recommend the ModelScope CLI to download the data files directly without Git LFS.

```bash
python -m pip install modelscope
modelscope download AI-ModelScope/MMMU --repo-type dataset --local-dir ais_bench/datasets/mmmu
```

Alternatively, use Git LFS. If cloning leaves only pointer files, run the last command from the repository root to fetch the data.

```bash
git lfs install
git clone https://www.modelscope.cn/datasets/AI-ModelScope/MMMU.git ais_bench/datasets/mmmu
git -C ais_bench/datasets/mmmu lfs pull
```

Run `tree ais_bench/datasets/mmmu` from the repository root to inspect the directory structure. File names alone do not confirm a successful download. The default evaluation requires the actual `validation-*.parquet` files for each subject. Files starting with `version https://git-lfs.github.com/spec/v1` are still pointers.

```text
mmmu
├── Accounting
│   └── validation-*.parquet
├── Agriculture
│   └── validation-*.parquet
└── ...
```

## Available Dataset Tasks
### mmmu_gen
#### Basic Information
| Task Name | Introduction | Evaluation Metric | Few-Shot | Prompt Format | Import Statement | Corresponding Source Code Configuration File Path |
| --- | --- | --- | --- | --- | --- | --- |
|mmmu_gen|Generative MMMU task: multiple-choice questions use the CoT single-answer template, while open questions use the `ANSWER: [ANSWER]` template|acc|0-shot|Multimodal chat format|`from ais_bench.benchmark.configs.datasets.mmmu.mmmu_gen import mmmu_datasets as datasets`|[mmmu_gen.py](mmmu_gen.py)|
