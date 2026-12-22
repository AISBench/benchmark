# SimpleQA Verified
[中文](README.md) | English

## Dataset Introduction

SimpleQA Verified is a short-form factuality benchmark built by Google DeepMind and Google Research on top of OpenAI's SimpleQA. It contains 1,000 closed-book questions that require parametric knowledge. The official evaluation uses an LLM judge (`gpt-4.1-2025-04-14`) that grades each response as `CORRECT`, `INCORRECT`, or `NOT_ATTEMPTED`. It reports the overall accuracy, the accuracy given attempted answers, and their harmonic-mean F1 score. The benchmark is designed to be evaluated without tools or search.

> 🔗 Dataset homepage: [https://huggingface.co/datasets/google/simpleqa-verified](https://huggingface.co/datasets/google/simpleqa-verified)
>
> 🔗 Technical report: [https://arxiv.org/abs/2509.07968](https://arxiv.org/abs/2509.07968)
>
> 🔗 Official evaluation code and leaderboard: [https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified](https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified)

## Dataset Deployment

- Download [simpleqa_verified.csv](https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv) at revision `0dc97e0d28d8233463e005cdc4475cc2a13ba2dc` from Hugging Face.
- Deploy it under `{tool_root_path}/ais_bench/datasets/simpleqa_verified/`. For example, on Linux:

  ```bash
  cd ais_bench/datasets
  mkdir -p simpleqa_verified && cd simpleqa_verified
  wget https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv
  ```

- The directory should look like this after deployment:

  ```text
  {tool_root_path}/ais_bench/datasets/simpleqa_verified/
  └── simpleqa_verified.csv
  ```

- The CSV contains 1,000 samples with the fields `original_index`, `problem`, `answer`, `topic`, `answer_type`, `multi_step`, `requires_reasoning`, and `urls`. The SHA256 of the file used for this validation is `b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5`.
- The loader requires non-empty `problem` and `answer` values and checks for duplicate `original_index` values when present, so malformed or duplicated rows are not silently accepted.

## Available Dataset Tasks

| Task Name | Introduction | Metrics | Few-Shot | Prompt Format | Import Statement | Configuration File |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa_verified_llmjudge | SimpleQA Verified short-form factuality evaluation | accuracy, accuracy_given_attempted, f1, incorrect_rate, not_attempted_rate | 0-shot | Chat format | `from ais_bench.benchmark.configs.datasets.simpleqa_verified.simpleqa_verified_llmjudge import simpleqa_verified_datasets as datasets` | [simpleqa_verified_llmjudge.py](simpleqa_verified_llmjudge.py) |

## Usage Notes

- This task requires an LLM judge. Fill in the `url`, `model`, and `api_key` of `judge_model` in `simpleqa_verified_judge_infer_cfg` inside [simpleqa_verified_llmjudge.py](simpleqa_verified_llmjudge.py).
- To reproduce official results, use the official autorater **`gpt-4.1-2025-04-14`** with the official grading prompt. Results produced with any other judge model, including locally deployed models, are for internal reference only.
- The judge is expected to output `A` (CORRECT), `B` (INCORRECT), or `C` (NOT_ATTEMPTED). Unparsable judge outputs fall back to `NOT_ATTEMPTED` as in the official implementation and are reported separately through `parse_error_rate` to help diagnose judge configuration issues.
- Only `problem` is sent to the model under test as the user input. Do not enable tools or search. Example command:

  ```bash
  ais_bench --models <model-config> --datasets simpleqa_verified_llmjudge
  ```
