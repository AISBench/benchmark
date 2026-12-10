# gold_grader_selfcheck 使用说明（外人复跑版）

## 这是什么

评测基准里最常见的隐性缺陷：**判分器判不过自己的标准答案**。把每题的参考解当作候选答案喂回该题自己的判分器，通过率必须是 100%；不是 100%，先怀疑判分器，不是模型。

这不是假想。一次逐题审计（June Kim, *How to Audit a Benchmark*, 2026）把每题 gold 当候选答案喂回该题自己的 verifier：**DeepSWE 113 题中 4 题、SWE-bench Pro 731 题中 3 题、Terminal-Bench 2.1 89 题中 6 题**被判错。其中 DeepSWE 的四题为 `langchain-request-coalescing`、`narwhals-rolling-window-suite`、`prometheus-transactional-reload-status`、`skrub-duration-encoding`。该作者同时限定结论边界——原因未定（坏题 / 偶发测试 / 镜像漂移），定性属维护方职责。出处：june.kim/assets/how-to-audit-a-benchmark.pdf。

**勘误（两次）**：本文早先版本把这些数字记在 Auto Benchmark Audit 名下，属挂错出处，已改回 June Kim。2026-12-05 又曾据此把 SWE-bench Pro 的比例判为"查无实据"而删除——**那次删除本身就是错的**，原文逐字为"SWE-bench Pro: 3 of 731"，已恢复。两次错误的共同点是没打开原始 PDF 就直接下判断。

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
