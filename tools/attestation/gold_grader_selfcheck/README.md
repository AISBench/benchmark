# gold_grader_selfcheck 使用说明（外人复跑版）

## 这是什么

评测基准里最常见的隐性缺陷：**判分器判不过自己的标准答案**。Auto Benchmark Audit 的做法是用任务自身的参考解跑自身判分器，约 1 美元/基准就能抓出缺陷（DeepSWE 113 题里 4 题 gold 不过自身 verifier，SWE-bench Pro 731 题里 3 题）。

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
