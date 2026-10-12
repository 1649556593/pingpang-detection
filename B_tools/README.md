# B_tools —— 成员 B 的轨迹/落点分析工具包

> 维护：成员 B（轨迹重建、漏检补偿、异常点处理）｜ 2026-10-12
> 配套：`pingpang/participant/tracking.py`（核心模块）+ `TRACKING_INTERFACE.md`（接口文档）

本目录放**团队可复用的开发期工具**：只读公开数据与 A 的检测缓存，不改算法、
不参与评测提交，全部纯标准库、零第三方依赖。

## 文件一览

| 文件 | 作用 | 谁会用到 |
|---|---|---|
| `analyze_bounce_miss.py` | 把"没报出来的 GT 落点"归因（轨迹洞/拐折弱/被 C 门控…） | C（排障）、D（复核） |
| `local_score.py` | 轻量打分器：predictions.jsonl vs 公开 GT | A/B/C 自测 |

核心算法代码在 `pingpang/participant/tracking.py`，本目录不重复放。

## 1. analyze_bounce_miss.py —— 漏检成因分类

回答"这个漏检到底该谁背"：是球没检测到（A）、拐折不够/反号（物理限制）、
还是被 C 的门控（最小间隔 / 速度比 / conf / 去重）误杀。

```powershell
python B_tools/analyze_bounce_miss.py `
  --cache    A_tools/cache/pingpang_val/public `
  --manifest pingpang/public_data/manifest.json `
  --gt       pingpang/public_data/gt_public.jsonl `
  --pred     out/c_final/predictions.jsonl
```

`--pred` 传谁，就分析"谁没报出来的点"：
- 传 C 的定稿预测 → 得到 C 规则下剩的漏检成因（2026-10-12 实测：14 个，其中
  FILTERED 4 / LOST_GAP 10；LOST_GAP 又拆成 HOLE 3 / WEAK_KINK 3 /
  WRONG_SIGN 1 / GATED_MIN_GAP 2 / GATED_SPEED 1）。
- 传官方基线预测 → 得到官方规则下 31 个漏检的成因。

### 2026-10-12 已确认的结论（别重复走）

**"补轨迹洞救回 LOST_GAP"是死路**：10 个里没有一个是插值能救的，线性插值会把
拐折抹成 0。定量实验（D 的口径）：放开 45° conf 0.86→0.75 掉 0.45 分、
速度比 4→8 掉 1.07 分。真正可回收的是 C 侧的门控豁免（见上面分类里的
GATED_* 与 FILTERED），建议 C 拿着分类表查豁免条件。

## 2. local_score.py —— 轻量打分器

官方口径（帧号 ±1、坐标 ≤50px、一对一）的近似实现，纯标准库、不用 numpy/scipy：

```powershell
python B_tools/local_score.py `
  --manifest pingpang/public_data/manifest.json `
  --gt       pingpang/public_data/gt_public.jsonl `
  --pred     out/pingpang/predictions.jsonl
```

与 D 的 `A_tools/eval_detection.py`（Hungarian 版）差异很小，仅用于快速自测，
最终口径以 D 的工具为准。

## 不进仓库的东西（有意的）

- 写死本机路径的几十个诊断脚本（`diag_*.py`、`sweep_*.py`、`cpu_solution_*.py`、
  叠加视频生成器等）留在本地 `D:\pingpang_tools\`，别人 clone 下来跑不了。
- 可视化产物（叠加视频、放大特写，约 100MB）不进 Git。
