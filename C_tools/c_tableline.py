"""台面直线约束：固定机位下，同一条视频的落点应落在球台的图像投影上。

做法：对该视频的**全部预测**做鲁棒直线拟合 y = a·x + b（迭代剔除离群点），
再把残差过大的预测剔除。**不依赖 GT**，只用该视频自己的预测。

物理依据：球台是一个平面，同一机位下它的图像投影是一条带；
真落点都在带上，球拍击球 / 落地 / 出界这类误报可能跑到带外。

⚠ 这是最后一次优化尝试，必须过留一法才采纳（样本小，容易过拟合）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from c_conf_filter import build, match_count, prf      # noqa: E402
from c_pipeline import final_predictions               # noqa: E402


def robust_line(P, rounds=6, k=2.5):
    """迭代最小二乘 + MAD 剔除，返回 (a, b, 残差数组)。"""
    x = np.array([p["x"] for p in P], float)
    y = np.array([p["y"] for p in P], float)
    w = np.ones(len(x), bool)
    a = b = 0.0
    for _ in range(rounds):
        if w.sum() < 3:
            break
        a, b = np.polyfit(x[w], y[w], 1)
        r = y - (a * x + b)
        med = np.median(r[w])
        mad = np.median(np.abs(r[w] - med)) * 1.4826 + 1e-6
        w = np.abs(r - med) <= k * mad
    return a, b, y - (a * x + b)


def evaluate(preds, gt, angle_of, views, D, videos=None):
    per = {}
    for vid, P in preds.items():
        if videos is not None and vid not in videos:
            continue
        a = re.findall(r"\d+", angle_of[vid])[0]
        keep = list(P)
        if a in views and len(P) >= 5:
            _, _, resid = robust_line(P)
            keep = [p for p, r in zip(P, resid) if abs(r) <= D]
        t = match_count(keep, gt.get(vid, []))
        d = per.setdefault(a, {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t; d["fp"] += len(keep) - t; d["fn"] += len(gt.get(vid, [])) - t
    tp = sum(d["tp"] for d in per.values()); fp = sum(d["fp"] for d in per.values())
    fn = sum(d["fn"] for d in per.values())
    return tp, fp, fn, prf(tp, fp, fn)[2], 25 * sum(
        prf(d["tp"], d["fp"], d["fn"])[2] for d in per.values()), per


def main() -> int:
    _d, gt, angle_of = build()
    preds = final_predictions()
    base = evaluate(preds, gt, angle_of, set(), 0)
    print(f"基准: TP{base[0]} FP{base[1]} FN{base[2]} 分数 {base[4]:.2f}   " +
          "  ".join(f"{a}={prf(d['tp'],d['fp'],d['fn'])[2]:.4f}" for a, d in sorted(base[5].items())))

    print("\n样本内扫描（只改指定视角）：")
    grid_D = [60.0, 80.0, 100.0, 120.0, 150.0]
    for views in ({"45"}, {"90"}, {"45", "90"}):
        for D in grid_D:
            tp, fp, fn, f1, sc, per = evaluate(preds, gt, angle_of, views, D)
            mark = "  <==" if sc > base[4] else ""
            print(f"  视角{sorted(views)} D={D:>5.0f}: TP{tp:>3} FP{fp:>3} FN{fn:>3} "
                  f"分数 {sc:>6.2f}{mark}")
        print()

    print("留一法（D 在其余视频上选，在留出视频上评；只换 45°/90°）")
    views = {"45", "90"}
    for D in grid_D:
        tp, fp, fn, f1, sc, per = evaluate(preds, gt, angle_of, views, D)
        loo = {"tp": 0, "fp": 0, "fn": 0}
        per_loo = {}
        for vid in sorted(preds):
            pool = [v for v in preds if v != vid]
            best = max(grid_D, key=lambda d: evaluate(preds, gt, angle_of, views, d, videos=pool)[4])
            _t, _f, _n, _f1, _s, p = evaluate(preds, gt, angle_of, views, best, videos=[vid])
            a = re.findall(r"\d+", angle_of[vid])[0]
            x = per_loo.setdefault(a, {"tp": 0, "fp": 0, "fn": 0})
            for k in x:
                x[k] += p[a][k]; loo[k] += p[a][k]
        loo_sc = 25 * sum(prf(x["tp"], x["fp"], x["fn"])[2] for x in per_loo.values())
        print(f"  固定 D={D:>5.0f}: 样本内 {sc:>6.2f}  |  留一法 {loo_sc:>6.2f} "
              f"(TP{loo['tp']} FP{loo['fp']} FN{loo['fn']})")
    print(f"  基准（不启用）:          {base[4]:>6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
