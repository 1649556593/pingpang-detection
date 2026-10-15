# 0° 留出视频固定分折（group 固定，2026-10-15 冻结）

> 目的：C 的前置条件 —— **一批不参与调参的 0° 留出视频**。
> 口径：按 train_<组>_<编号> 的**组号**分折（同组很可能同机位，不能拆到两折）；
> 算法：11 个 group 按点数降序，逐个放进当前点数最小的折（贪心配平）。
> 冻结版本：eb2335e；数据：landing_all/landings_gt.jsonl 的 0° 部分（74 条 / 323 点）。
> **默认留出折 = fold 0**（其余 4 折用于调参；如需换折，从 JSON 里改 holdout_fold）。

| 折 | group | 视频数 | 点数 |
|---|---|---:|---:|
| **fold 0**（留出） | train_23, train_06 | 14 | 79 |
| **fold 1** | train_12, train_18 | 15 | 59 |
| **fold 2** | train_01, train_00, train_19 | 18 | 67 |
| **fold 3** | train_07, train_08 | 13 | 57 |
| **fold 4** | train_14, train_15 | 14 | 61 |

## 逐折视频清单

- **fold 0**（留出）：train_23_001, train_23_002, train_23_003, train_23_004, train_23_005, train_23_006, train_23_007, train_06_001, train_06_002, train_06_003, train_06_004, train_06_005, train_06_006, train_06_007
- **fold 1**：train_12_001, train_12_002, train_12_003, train_12_004, train_12_005, train_12_006, train_12_007, train_12_008, train_18_001, train_18_002, train_18_003, train_18_004, train_18_005, train_18_006, train_18_007
- **fold 2**：train_01_001, train_01_002, train_01_003, train_01_004, train_01_005, train_01_006, train_01_007, train_00_001, train_00_002, train_00_003, train_00_004, train_00_005, train_00_006, train_00_007, train_19_001, train_19_003, train_19_005, train_19_007
- **fold 3**：train_07_001, train_07_002, train_07_003, train_07_004, train_07_005, train_07_006, train_07_007, train_08_001, train_08_002, train_08_003, train_08_004, train_08_006, train_08_007
- **fold 4**：train_14_001, train_14_002, train_14_003, train_14_004, train_14_005, train_14_006, train_14_007, train_15_001, train_15_002, train_15_003, train_15_004, train_15_005, train_15_006, train_15_007
