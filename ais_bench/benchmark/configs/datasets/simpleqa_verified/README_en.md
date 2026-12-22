# SimpleQA Verified
[中文](README.md) | English
## Dataset Introduction
SimpleQA Verified is Google's English factual question-answering dataset of 1,000 short-answer questions. This task uses the official `eval` split for evaluation and leaves the training split empty. The target model answers the original question directly, and a separate judge grades its response. The dataset card lists the data license as MIT.

> 🔗 Dataset Homepage: [https://huggingface.co/datasets/google/simpleqa-verified](https://huggingface.co/datasets/google/simpleqa-verified)

## Dataset Deployment
- Download the CSV file from the pinned revision of Google's dataset: [simpleqa_verified.csv](https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv).
- From the tool root on Linux, deploy the file under the default dataset directory, `{tool_root_path}/ais_bench/datasets`.
```bash
cd ais_bench/datasets
mkdir -p simpleqa_verified
wget -O simpleqa_verified/simpleqa_verified.csv https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv
```
- From `{tool_root_path}/ais_bench/datasets`, run `tree simpleqa_verified/` to check the directory structure.
    ```
    simpleqa_verified/
    └── simpleqa_verified.csv
    ```
- A local CSV or JSONL path can also be set in the configuration. Each record requires a unique `original_index` and nonempty `problem` and `answer` strings. Additional metadata is preserved.

## Available Dataset Tasks
| Task Name | Introduction | Evaluation Metric | Few-Shot | Prompt Format | Import Statement | Corresponding Source Code File Path |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa_verified_gen_0_shot_chat | Generate short factual answers and grade them with an LLM judge | accuracy, accuracy_given_attempted, f1 | 0-shot | Chat format | `from ais_bench.benchmark.configs.datasets.simpleqa_verified.simpleqa_verified_gen_0_shot_chat import simpleqa_verified_datasets as datasets` | [simpleqa_verified_gen_0_shot_chat.py](simpleqa_verified_gen_0_shot_chat.py) |

Use `--dump-eval-details` to include the original model prediction ID (`model_pred_uuid`), judge label (`predictions`) and correctness (`correct`) for each question in the result JSON. If any judge label is invalid, the file contains only `error` and `diagnostics`, even when detail export is disabled. The summarizer skips this result. Each entry in `diagnostics` reports the `invalid_judge_count` for an affected run and lists only the invalid samples in `details`, with their `model_pred_uuid` and raw `judge_output`.

Before running the task, set the judge model, service endpoint and credentials in `judge_infer_cfg.judge_model`. The default model name is `gpt-4.1`. Replace the placeholder endpoint `localhost:8005` with your service address. The judge uses the [grading template linked from the dataset card (v9)](https://www.kaggle.com/code/nanliao7/simpleqa-verified-benchmark-starter-code) to classify each response as correct (A), incorrect (B) or not attempted (C). `accuracy` is the fraction correct across all questions, `accuracy_given_attempted` is the fraction correct among attempted answers, and `f1` is their harmonic mean. All three use a 0–1 scale. With no attempts, the latter two are zero. Invalid judge labels produce an `invalid_judge_count` and withhold the metrics. Report the judge model when using an alternative to GPT-4.1.
