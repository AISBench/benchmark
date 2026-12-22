# SimpleQA Verified
中文 | [English](README_en.md)

## 数据集简介

SimpleQA Verified 是 Google DeepMind 和 Google Research 基于 OpenAI SimpleQA 构建的短文本事实性基准，包含 1,000 道需要参数化知识作答的闭卷问题。官方用 LLM Judge（GPT-4.1-2025-04-14）将模型回答判为 `CORRECT`、`INCORRECT` 或 `NOT_ATTEMPTED`，并报告准确率、尝试作答时的准确率以及二者的调和平均 F1。该基准要求被测模型不使用搜索或工具。

> 🔗 数据集主页: [https://huggingface.co/datasets/google/simpleqa-verified](https://huggingface.co/datasets/google/simpleqa-verified)
>
> 🔗 技术报告: [https://arxiv.org/abs/2509.07968](https://arxiv.org/abs/2509.07968)
>
> 🔗 官方评测代码与排行榜: [https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified](https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified)

## 数据集部署

- 从 Hugging Face 下载固定 revision `0dc97e0d28d8233463e005cdc4475cc2a13ba2dc` 的 [simpleqa_verified.csv](https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv)。
- 建议部署在 `{tool_root_path}/ais_bench/datasets/simpleqa_verified/` 目录下，例如在 Linux 上执行：

  ```bash
  cd ais_bench/datasets
  mkdir -p simpleqa_verified && cd simpleqa_verified
  wget https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv
  ```

- 部署完成后目录结构如下：

  ```text
  {tool_root_path}/ais_bench/datasets/simpleqa_verified/
  └── simpleqa_verified.csv
  ```

- 数据文件包含 1,000 条样本，字段为 `original_index`、`problem`、`answer`、`topic`、`answer_type`、`multi_step`、`requires_reasoning` 和 `urls`。本文验证文件的 SHA256 为 `b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5`。
- 加载器会校验 `problem`、`answer` 非空，并在 `original_index` 存在时检查重复，避免静默接受残缺或重复样本。

## 可用数据集任务

| 任务名称 | 简介 | 评估指标 | Few-Shot | Prompt 格式 | 配套文件导入方式 | 对应源码配置文件路径 |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa_verified_llmjudge | SimpleQA Verified 短文本事实性评测 | accuracy、accuracy_given_attempted、f1、incorrect_rate、not_attempted_rate | 0-shot | 对话格式 | `from ais_bench.benchmark.configs.datasets.simpleqa_verified.simpleqa_verified_llmjudge import simpleqa_verified_datasets as datasets` | [simpleqa_verified_llmjudge.py](simpleqa_verified_llmjudge.py) |

## 使用说明

- 该任务依赖 LLM Judge。请在 [simpleqa_verified_llmjudge.py](simpleqa_verified_llmjudge.py) 的 `simpleqa_verified_judge_infer_cfg` 中填写 `judge_model` 的 `url`、`model`、`api_key` 等服务配置。
- 为复现官方结果，Judge 模型应使用官方 autorater **`gpt-4.1-2025-04-14`**，并保持官方判分提示词。使用其他 Judge 模型（包括本地部署模型）得到的结果只能作为内部参考。
- Judge 输出应为 `A`（CORRECT）、`B`（INCORRECT）或 `C`（NOT_ATTEMPTED）。无法解析的 Judge 输出按官方实现回退为 `NOT_ATTEMPTED`，并通过 `parse_error_rate` 单独报告，便于排查 Judge 配置问题。
- 推理阶段只将 `problem` 作为用户输入，不添加工具或搜索能力；评测命令示例：

  ```bash
  ais_bench --models <被测模型配置> --datasets simpleqa_verified_llmjudge
  ```
