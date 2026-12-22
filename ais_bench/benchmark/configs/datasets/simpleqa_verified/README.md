# SimpleQA Verified
中文 | [English](README_en.md)
## 数据集简介
SimpleQA Verified 是 Google 发布的英文事实问答数据集，包含 1,000 道短答案题。任务将官方 `eval` 映射为评测集，训练集为空。待测模型直接回答原题，随后由独立的模型裁判评分。数据卡标注的数据许可为 MIT。

> 🔗 数据集主页[https://huggingface.co/datasets/google/simpleqa-verified](https://huggingface.co/datasets/google/simpleqa-verified)

## 数据集部署
- 从 Google 官方数据仓库的固定版本下载 CSV 文件：[simpleqa_verified.csv](https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv)。
- 默认部署目录为 `{工具根路径}/ais_bench/datasets`。在 Linux 上，从工具根目录执行以下命令。
```bash
cd ais_bench/datasets
mkdir -p simpleqa_verified
wget -O simpleqa_verified/simpleqa_verified.csv https://huggingface.co/datasets/google/simpleqa-verified/resolve/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc/simpleqa_verified.csv
```
- 在 `{工具根路径}/ais_bench/datasets` 下执行 `tree simpleqa_verified/`，检查目录结构。
    ```
    simpleqa_verified/
    └── simpleqa_verified.csv
    ```
- 配置文件也支持指定本地 CSV 或 JSONL 路径。每条记录须有唯一的 `original_index`，`problem` 和 `answer` 为非空字符串，其他元数据会保留。

## 可用数据集任务
|任务名称|简介|评估指标|few-shot|prompt格式|配套文件导入方式|对应源码配置文件路径|
| --- | --- | --- | --- | --- | --- | --- |
|simpleqa_verified_gen_0_shot_chat|生成简短事实答案，由模型裁判评分|accuracy, accuracy_given_attempted, f1|0-shot|对话格式|`from ais_bench.benchmark.configs.datasets.simpleqa_verified.simpleqa_verified_gen_0_shot_chat import simpleqa_verified_datasets as datasets`|[simpleqa_verified_gen_0_shot_chat.py](simpleqa_verified_gen_0_shot_chat.py)|

在命令行加入 `--dump-eval-details` 后，可以在结果 JSON 的 `details` 中查看每题的原始模型预测标识 `model_pred_uuid`、裁判标签 `predictions` 和正误 `correct`。若出现无效裁判标签，无论是否启用该选项，结果文件都只保存 `error` 和 `diagnostics`，不参与指标汇总。`diagnostics` 按出现错误的评测轮次列出 `invalid_judge_count` 和 `details`，后者仅包含无效样本的 `model_pred_uuid` 和原始裁判回复 `judge_output`。

运行前，在配置文件的 `judge_infer_cfg.judge_model` 中填写裁判模型名称、服务地址及凭据。默认模型名为 `gpt-4.1`，`localhost:8005` 是待替换的服务地址。裁判使用[数据卡引用的评分模板（v9）](https://www.kaggle.com/code/nanliao7/simpleqa-verified-benchmark-starter-code)，将回复判为正确（A）、错误（B）或未作答（C）。`accuracy` 为正确数除以总题数，`accuracy_given_attempted` 为正确数除以作答数，`f1` 为二者的调和平均值，取值范围均为 0–1。无有效作答时，后两项为 0。裁判返回无效标签时，报告 `invalid_judge_count` 并停止计算指标。使用替代裁判时，请同时报告其模型名称。
