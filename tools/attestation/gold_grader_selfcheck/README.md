# gold_grader_selfcheck 使用说明（外人复跑版）

## 这是什么

评测基准里最常见的隐性缺陷：**判分器判不过自己的标准答案**。把每题的参考解当作候选答案喂回该题自己的判分器，通过率必须是 100%；不是 100%，先怀疑判分器，不是模型。

这不是假想。独立审计者按 DeepSWE 固定 harness 逐题复跑，发现 113 题中有 4 题的参考解在两次独立隔离复跑中仍不过自己的 verifier：`langchain-request-coalescing`、`narwhals-rolling-window-suite`、`prometheus-transactional-reload-status`、`skrub-duration-encoding`。该作者同时限定结论边界——原因未定（坏题 / 偶发测试 / 镜像漂移），定性属维护方职责。出处：june.kim/auditing-deepswe，2026。

**勘误**：本文早先版本把这条记在 Auto Benchmark Audit 名下，并附了一个 SWE-bench Pro 的题数比例。两者均无来源支撑（该论文摘要报的是 168 个基准、25.7% 任务有严重问题），已删除；上段只保留能逐题核对的部分。

本工具把这件事做成一条命令：把 gold 当作 candidate 交给 grader，**通过率必须是 100%**。不是 100% 就是判分器有问题，不是模型有问题。

## 三分钟复跑

```bash
python selfcheck.py cases.jsonl
python selfcheck.py cases_clean.jsonl
```

期望输出（2026-12-04 实测，Python 3.13 / Windows 11）：

| 命令 | 末行 | 退出码 | 含义 |
|---|---|---|---|
| `cases.jsonl` | `SELFCHECK: FAIL 4/10` | 1 | 抓出 4 处判分器缺陷（数据故意埋的） |
| `cases_clean.jsonl` | `SELFCHECK: PASS 10/10` | 0 | 修正后的判分口径，全部通过 |

一个是负控（必须 FAIL），一个是正控（必须 PASS）。两个都对，说明判据既灵敏又不误报。

## 埋了什么缺陷

| 题号 | 缺陷 | 真实对应 |
|---|---|---|
| q03 | `numeric` 判分强制要求单位，但功率因数是无量纲数 | 判分器对“无量纲题”的错误假设 |
| q05 | `exact` 判分把选项 `C.` 与 `C` 当两个答案 | 选项解析器与判分器口径不一致 |
| q07 | 选项集合写死 A/B/C/D，但该题选项是文字 | 题型混排时判分器崩 |
| q09 | 判分前按 20 字截断，长答案被截掉 | 长文本题的截断保护反噬 |

`cases_clean.jsonl` 用同一批题、换成修正后的判分口径（norm / numeric 带单位表），全部通过，证明缺陷在判分器而不在数据。

## 怎么用到真基准上

1. 导出基准的 `(id, gold, grader 配置)` 三元组，一行一条；
2. 把 gold 当 candidate 跑一遍，任何 FAIL 都要先怀疑判分器；
3. FAIL 清单进 issue，附本题 id 与判分器类型，一条一单。

## 边界

- 只检查"判分器自洽"，不检查题目质量、不检查污染、不检查模型能力。
- 不适用于没有 gold 的开放式生成题；那类题要用抽样人工复核。
- 本工具 3 个文件、零外部依赖，可直接拷进任何仓库。

许可：随上游仓库（AISBench 为 Apache-2.0）一并贡献时遵循上游许可。
