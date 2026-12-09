# CMATH
[中文](README.md) | English
## Dataset Introduction
CMATH is a Chinese elementary-school math word-problem dataset by Tianwen Wei et al. This integration evaluates the 600 public development examples and leaves the training split empty. Each JSONL record contains the problem in `input` and its numeric reference answer in `golden`. The data are licensed under CC BY 4.0 and the adapted scoring code under MIT.

> 🔗 Dataset Homepage: [https://github.com/XiaoMi/cmath](https://github.com/XiaoMi/cmath)

## Dataset Deployment
- Download the JSONL file from the pinned XiaoMi/cmath revision: [cmath_dev.jsonl](https://raw.githubusercontent.com/XiaoMi/cmath/9fa13ef0b2d03f5a18c1ace7001248d3981d65ea/datasets/cmath_dev.jsonl).
- From the tool root on Linux, deploy the file under the default dataset directory, `{tool_root_path}/ais_bench/datasets`.
```bash
cd ais_bench/datasets
mkdir -p cmath
wget -O cmath/cmath_dev.jsonl https://raw.githubusercontent.com/XiaoMi/cmath/9fa13ef0b2d03f5a18c1ace7001248d3981d65ea/datasets/cmath_dev.jsonl
```
- From `{tool_root_path}/ais_bench/datasets`, run `tree cmath/` to check the directory structure.
    ```
    cmath/
    └── cmath_dev.jsonl
    ```

## Available Dataset Tasks
| Task Name | Introduction | Evaluation Metric | Few-Shot | Prompt Format | Import Statement | Corresponding Source Code Configuration File Path |
| --- | --- | --- | --- | --- | --- | --- |
| cmath_gen_0_shot_cot_chat_prompt | Generate step-by-step solutions to CMATH problems | accuracy | 0-shot | Chat format | `from ais_bench.benchmark.configs.datasets.cmath.cmath_gen_0_shot_cot_chat_prompt import cmath_datasets as datasets` | [cmath_gen_0_shot_cot_chat_prompt.py](cmath_gen_0_shot_cot_chat_prompt.py) |
| cmath_gen_0_shot_cot_str | Generate step-by-step solutions to CMATH problems | accuracy | 0-shot | String format | `from ais_bench.benchmark.configs.datasets.cmath.cmath_gen_0_shot_cot_str import cmath_datasets as datasets` | [cmath_gen_0_shot_cot_str.py](cmath_gen_0_shot_cot_str.py) |

Both tasks prompt the model to solve each problem step by step. The evaluator keeps the last two numeric candidates and preserves their signs. Integer answers must match exactly. Other values must have a relative difference below 1%. Chinese fractions written with Arabic digits, such as `3分之1`, are supported. Unparseable responses count as incorrect. Per-example results show the scored candidates in `predictions` and the original response in `origin_prediction`.
