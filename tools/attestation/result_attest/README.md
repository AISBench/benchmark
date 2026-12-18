# result_attest 使用说明（外人复跑版）

## 这是什么

把“结果有没有被事后改过”变成一条命令。对应建议稿的 J1（包完整性）与 J3（证据件齐备）。

只存指纹，不存样本内容、不存模型权重，因此回执可以公开。

## 三分钟复跑

```bash
python attest.py selftest
```

期望末行：`ATTEST: OK 正常包通过、篡改与删除均被抓`，退出码 0。

自检内部做三件事，一步一个结论：

| 步骤 | 操作 | 期望 |
|---|---|---|
| clean | 封存后立即校验 | PASS |
| tamper | 改结果文件里一个字节 | 必须 FAIL，并报 `changed` |
| delete | 删掉一个结果文件 | 必须 FAIL，并报 `missing` |

## 真实使用

```bash
python attest.py seal   ./runs/20261204 --out receipt.json
python attest.py verify ./runs/20261204 receipt.json
```

回执字段：`created_at`、`file_count`、`total_bytes`、`manifest_root`、逐文件 `sha256`。

清单根 = sha256（按相对路径排序后的 `路径:哈希` 拼接）。改一字节、增一文件、删一文件，根都会变。

## 与同类的关系

MLPerf 的作法是发布后不可编辑、90 天内可被挑战，但核验要由审计员到现场做。NIST Dioptra 也把 reproducible / traceable 列为平台属性，但那是一整套测试平台。本工具只做最小一件：**给任意结果目录出一页可公开回执，任何人 10 秒内能验**。

## 边界

- 只证明“这个包自封存以来没变”，不证明“这个包本身是对的”。
- 时间戳是本地时间，不是外部可信时间戳；要抗抵赖需另接时间戳服务（建议稿 M3 已注明）。
- 不含签名，执行方身份靠回执里的路径与人工登记对应。

许可：随上游仓库一并贡献时遵循上游许可。
