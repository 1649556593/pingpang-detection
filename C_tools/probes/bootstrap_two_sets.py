# -*- coding: utf-8 -*-
"""把同一套 bootstrap 统计量同时算在**公开集**与**训练集**上（2026-10-15）。

为什么要有这个
--------------
队长问"这些跑过 154 条验证吗"。诚实回答是：**本机没有训练视频，跑不了 154**；
154 上的数字全部来自 A / 队长的云端运行。凡是需要**重跑流水线**的（参数扫描、分辨率压力测试）
都只能在有缓存的那两台机器上做。

但有一类分析**可以搬过去**：只要 A 给了当前代码在 154 条上的**逐组预测**，
"按视频 bootstrap 的期望分"就能两边都算。本脚本做这件事，用**完全相同的统计量**：

    E[精度分] = 25 × E[F1_0]，bootstrap 按视频有放回重抽 4000 次
    P5        = 最差 5% 情形

输入
----
  * 公开集：15 条 / 官方 GT / `eval_off` 现场跑任意配置
  * 训练集：`.../07_当前代码重跑_20261015/训练集0度/<arm>/predictions.jsonl`（A 侧）
            + `02_给C的消融包/landings_gt.jsonl`（805 点人工 GT）

⚠ 边界：训练集是 **模型见过的数据**、且是 **720p**，而官方 50px 容差直接用在 720p 上
（相对宽 1.5 倍）⇒ **训练集的绝对值偏乐观**，两边**不能直接比绝对值**，只能比"同一改动
在两边各自的方向与幅度"。

用法：
  D:\\python\\python.exe C_tools\\probes\\bootstrap_two_sets.py <A小包解压目录>
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402

ZERO = "0"
ARMS = ["base", "cand16", "env_off", "env_max2", "kink_5", "all_off", "conf086", "fold_off", "vx_off"]


def f1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def counts_from_pairs(pairs):
    """pairs: {vid: (preds, gts)} -> {vid: (tp, fp, fn)}"""
    out = {}
    for vid, (ps, gs) in pairs.items():
        t = eval_off.match_count(ps, gs)
        out[vid] = (t, len(ps) - t, len(gs) - t)
    return out


def boot_curve(counts, rng, n_boot):
    vids = sorted(counts)
    arr = np.array([counts[v] for v in vids], dtype=float)
    idx = rng.integers(0, len(vids), size=(n_boot, len(vids)))
    agg = arr[idx].sum(axis=1)                  # tp, fp, fn
    out = []
    for tp, fp, fn in agg:
        out.append(25.0 * f1(tp, fp, fn))
    return np.array(out), 25.0 * f1(*arr.sum(axis=0))


def public_counts(arm):
    """公开集：用 eval_off 现场跑该 arm 的等价配置（全是 0° 视频）。"""
    import copy

    from bounce_detector import DEFAULT_CFG

    cfg = copy.deepcopy(DEFAULT_CFG)
    if arm == "cand16":
        cfg["kink_threshold_by_angle"]["0"] = 16.0
    elif arm == "env_off":
        cfg["filters"]["by_angle"]["0"]["env_max"] = 0.0
    elif arm == "env_max2":
        cfg["filters"]["by_angle"]["0"]["env_max"] = 2.0
    elif arm == "kink_5":
        cfg["kink_min_by_angle"]["0"] = 5.0
    elif arm == "all_off":
        cfg["filters"]["by_angle"]["0"].update(
            {"env_max": 0.0, "dx_max": 0.0, "fold_gap_after": 0})
    elif arm == "conf086":
        cfg["conf_min_by_angle"]["0"] = 0.86
    elif arm == "fold_off":
        cfg["filters"]["by_angle"]["0"]["fold_gap_after"] = 0
    elif arm == "vx_off":
        cfg["filters"]["reject_vx_reversal"] = False
    preds = eval_off.predict(cfg)
    pairs = {v: (preds.get(v, []), eval_off.GT.get(v, []))
             for v in eval_off.GT if str(eval_off.ANGLE[v]).startswith("0")}
    return counts_from_pairs(pairs)


def training_counts(root, arm):
    """训练集：读 A 侧当前代码的逐组预测 + 805 点人工 GT（只取 0° 有 GT 的视频）。"""
    pred_dir = Path(root) / "07_当前代码重跑_20261015" / "训练集0度" / arm
    pred_file = pred_dir / "predictions.jsonl"
    if not pred_file.exists():
        return None
    preds = collections.defaultdict(list)
    for line in pred_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            preds[e["video_id"]].append(e)
    gt = collections.defaultdict(list)
    gt_file = Path(root) / "02_给C的消融包" / "landings_gt.jsonl"
    for line in gt_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if str(e["angle"]).startswith("0"):
                gt[e["video_id"]].append(e)
    pairs = {v: (preds.get(v, []), gt[v]) for v in gt}
    return counts_from_pairs(pairs)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    rng = np.random.default_rng(20261015)
    n_boot = 4000
    print("同一统计量（按视频 bootstrap，4000 次）在两边各算一次；口径：±1帧 / 50px / 一对一")
    print()
    print("%-10s %-28s %-28s %s" % ("arm", "公开集 0°（15条/5条有GT）", "训练集 0°（A 侧当前代码）", "断点 p"))
    base_pub = base_trn = None
    rows = []
    for arm in ARMS:
        pub = public_counts(arm)
        trn = training_counts(root, arm)
        sp, bp = boot_curve(pub, rng, n_boot)
        st, bt = (None, None) if trn is None else boot_curve(trn, rng, n_boot)
        if arm == "base":
            base_pub, base_trn = bp, bt
        rows.append((arm, sp.mean(), bp, st.mean() if st is not None else None, bt))
    print("%-10s %10s %10s %14s %10s %10s %14s"
          % ("arm", "E[分]", "这15条", "Δ公开", "E[分]", "这154条", "Δ训练"))
    for arm, ep, bp, et, bt in rows:
        print("%-10s %10.3f %10.3f %+14.3f %10s %10s %14s"
              % (arm, ep, bp, bp - base_pub,
                 "%.3f" % et if et is not None else "-",
                 "%.3f" % bt if bt is not None else "-",
                 "%+.3f" % (bt - base_trn) if bt is not None else "-"))
    print()
    print("断点 p（采纳 ⟺ p < Δ训练/(Δ训练−Δ公开)，用**期望分**口径）：")
    for arm, ep, bp, et, bt in rows:
        if arm == "base" or bt is None:
            continue
        dt, dp = bt - base_trn, bp - base_pub
        if dt <= 0:
            print("  %-10s Δ训练 %+.3f ⇒ 训练集也不赚，直接否" % (arm, dt))
        elif dp >= 0:
            print("  %-10s 无条件采纳" % arm)
        else:
            print("  %-10s p < %.1f%%" % (arm, 100.0 * dt / (dt - dp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
