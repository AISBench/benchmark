# CMATH
中文 | [English](README_en.md)
## 数据集简介
CMATH 是中文小学数学应用题数据集。本任务使用 Tianwen Wei 等人发布的 600 道公开开发集题目作为评测集，训练集为空。原始文件采用 JSONL 格式，`input` 为题目，`golden` 为数值参考答案。数据采用 CC BY 4.0 许可，改编的评分代码采用 MIT 许可。

> 🔗 数据集主页[https://github.com/XiaoMi/cmath](https://github.com/XiaoMi/cmath)

## 数据集部署
- 输入文件来自 XiaoMi/cmath 的固定版本：[cmath_dev.jsonl](https://raw.githubusercontent.com/XiaoMi/cmath/9fa13ef0b2d03f5a18c1ace7001248d3981d65ea/datasets/cmath_dev.jsonl)。
- 默认部署目录为 `{工具根路径}/ais_bench/datasets`。在 Linux 上，从工具根目录执行以下命令。
```bash
cd ais_bench/datasets
mkdir -p cmath
wget -O cmath/cmath_dev.jsonl https://raw.githubusercontent.com/XiaoMi/cmath/9fa13ef0b2d03f5a18c1ace7001248d3981d65ea/datasets/cmath_dev.jsonl
```
- 在 `{工具根路径}/ais_bench/datasets` 下执行 `tree cmath/`，检查目录结构。
    ```
    cmath/
    └── cmath_dev.jsonl
    ```

## 可用数据集任务
|任务名称|简介|评估指标|few-shot|prompt格式|配套文件导入方式|对应源码配置文件路径|
| --- | --- | --- | --- | --- | --- | --- |
|cmath_gen_0_shot_cot_chat_prompt|CMATH 生成式任务，逐步解题|accuracy|0-shot|对话格式|`from ais_bench.benchmark.configs.datasets.cmath.cmath_gen_0_shot_cot_chat_prompt import cmath_datasets as datasets`|[cmath_gen_0_shot_cot_chat_prompt.py](cmath_gen_0_shot_cot_chat_prompt.py)|
|cmath_gen_0_shot_cot_str|CMATH 生成式任务，逐步解题|accuracy|0-shot|字符串格式|`from ais_bench.benchmark.configs.datasets.cmath.cmath_gen_0_shot_cot_str import cmath_datasets as datasets`|[cmath_gen_0_shot_cot_str.py](cmath_gen_0_shot_cot_str.py)|

两个任务分别使用对话提示和字符串提示，引导模型分步解题。评分器保留最后两个数值候选及其正负号，整数须相等，其他数值的相对差须小于 1%。支持 `3分之1` 等使用阿拉伯数字的分数。无法解析的回复计为错误，保留在准确率分母中。逐题结果的 `predictions` 给出实际候选，`origin_prediction` 保留原文。
