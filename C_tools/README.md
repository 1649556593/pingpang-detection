# C_tools/ 索引 —— 成员 C 的工具箱（2026-10-13 从 tools/ 改名）

> 全部脚本都是**离线**跑的（吃 `A_tools/cache/` 里的检测缓存，不需要 GPU）。
> 运行前设两个环境变量：
> ```powershell
> $env:PYTHONIOENCODING="utf-8"; $env:PYTHONPATH="C_tools"
> ```
> 换缓存（例如换成云端 TRT 那份）：`$env:C_CACHE_DIR="A_tools\cache\pingpang_val_trt"`

---

## 一、核心：回归与流水线（**改动算法后先跑这几个**）

| 文件 | 用途 | 什么时候用 |
|---|---|---|
| **`c_regression.py`** | **一键回归：10 项检查全过才算没弄坏** | **每次改完算法第一件事** |
| `c_pipeline.py` | 现行流水线：官方规则 → 补丁 → conf → 后视过滤，产出最终预测 | 想拿到"最终版预测"时 |
| `c_replay.py` | **官方规则的离线复现器**（含 `_emit` 时序、`fid-1` 补偿），与官方产物逐条比对 | 怀疑口径不一致时；`verify` 子命令自证 15/15 |
| `c_candidates.py` | 候选判据与统一发射引擎（kink / 峰值 / 增量补丁） | 想试新的候选判据时 |
| `c_eval_patch.py` | **超集规则的精确 F1 计算**（不需要完整 GT 也能算） | 快速看一个改动的分数影响 |
| `c_conf_filter.py` | 真实 GT 上的置信度过滤实验（分视角） | 调 conf 门槛时 |

## 二、视角分析与过滤

| 文件 | 用途 |
|---|---|
| `c_angle_opt.py` | **任意视角的误报特征诊断**（划分 TP/FP，比较各特征区分度） |
| `c_angle_filter_opt.py` | 任意视角的"物理规则过滤"组合实验 + 留一法 |
| `c_angle0_filter.py` | 0° 专用过滤的实验台（被 `c_regression.py` 依赖） |
| `c_angle_list.py` | 把某视角的每个预测逐条列出（含 TP/FP 标记与全部特征） |
| `c_gate.py` | 放松官方 `FALL_AMP`/`RISE_AMP` 的扫描（0° 放松峰就是这么找到的） |
| `c_probe.py` | 特征探测：各候选特征峰值相对 GT 帧的偏移分布（"官方特征只有 19.4% 成立"的出处） |

## 三、误差与漏检分析

| 文件 | 用途 |
|---|---|
| `c_error_report.py` | **逐视角误差报告**：坐标误差中位/p90/最大、帧号偏差分布、与官方基线的对照 |
| `c_fn_breakdown.py` | 剩余漏检的成因拆解（NO_DETECT / 被自己规则删 / 补丁没生成候选） |

## 四、稳健性（换环境前跑）

| 文件 | 用途 |
|---|---|
| `c_robust_tune.py` | **稳健性调参**：给缓存坐标注入噪声，比较各候选阈值在多个噪声水平下的表现，选"平台区中心"而不是最高点（也能量"差多少像素会掉几分"） |

## 五、数据与缓存

| 文件 | 用途 |
|---|---|
| `c_cache_scale.py` | 本机重跑检测、**额外记录球的成像尺寸**（生成 `A_tools/cache/pingpang_val_scale/`） |
| `c_train_check.py` | 用训练集 154 段人工标注做**独立复核**（报点密度 / 球台几何 / 分辨率尺度） |
| `c_scale_test.py` | 球尺寸通道的区分度检验（结论：该通道不可用，见 docs §21） |

## 六、优化边界探针 `probes/`（2026-10-13 第二轮）

`probes/` 回答"**70.20 之后还能不能优化**"这个问题：18 个脚本逐条实测了
7 类 14 种修法，**全部为负收益或打平**。每个脚本对应报告里的一个结论，
索引见 **`probes/README.md`**，结论见 **`docs/C_report_2026-10-13.md`**。

最常用的三个：

| 文件 | 用途 |
|---|---|
| `probes/eval_off.py` | **离线复现整条流水线**（秒级，输出与官方入口逐条一致 83/3/9 = 70.199） |
| `probes/fn_rule_trace.py` | 逐个漏报点名"是哪条规则删的" |
| `probes/gt_vs_extremum.py` | 现行判据（球心 y 极值）与 GT 帧的对齐率 72/92 |

**给其他队员看的**：`docs/C_团队交接报告_2026-10-13.md`（一页版交付说明：
分数与口径 / 7 条机制的依据与强度 / 需要 A、D、队长配合的三件事 / 不要再试的方向）。

## 附：已归档的一次性实验脚本

以下 16 个脚本是一次性实验，结论已写进 `docs/C_findings_2026-10-11.md`。
它们的归档 zip 已移出项目，放在 **`D:\code\_c_archive\deprecated_tools.zip`**（34KB）：

`c_amp_test` `c_amp_filter` `c_angle0_diag` `c_angle0_features` `c_angle0_loo`
`c_continuity` `c_jump_test` `c_fn_trace` `c_pick_conf` `c_plane_test`
`c_scale_band` `c_relaxed_peak` `c_rescue` `c_rescue0` `c_rescue45` `c_rev_rescue`

需要复现某个实验时，从那个 zip 里取出来放回 `tools/` 即可。
