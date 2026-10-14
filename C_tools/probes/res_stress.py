# -*- coding: utf-8 -*-
"""分辨率压力测试：把公开集仿真成其它分辨率，量"未知数据换分辨率"的风险。

为什么做这个
------------
用户的目标是"**未知数据上跑分高**"。公开集是 1920×1080，隐藏集如果**不是** 1080p，
整条规则里那些"像素量纲"的阈值就会系统性偏移：

    阈值 5.0 px/帧²  在 1080p 上对应 5.0 px/帧²
                     在 720p  上对应 7.5（1080p 等效）⇒ 偏严 1.5 倍 ⇒ 删掉真落点

代码里已经按 height/1080 缩放的：`kink_threshold_by_angle`（补丁阈值）、
`kink_min_by_angle["0"]`、`env_max`、`dx_max`（按宽度）。
**没缩放**的：全局 `kink_min`、`merge_dist`、`dedup_keep_late.dist`、
`outlier_max_resid`、`zigzag.min_step`，以及 solution 里的 50px 台面余量。

本脚本的做法：把公开集的**缓存轨迹、球台框、GT** 全部按比例 f 缩小（或放大），
把 image_width/height 按同比例传进流水线，再按官方口径（±1 帧 / 50px）打分。
这不是"真的 720p 视频"（模型的检测质量不会变），但它**精确复现了阈值与坐标的尺度错配**
——也就是我们已经在 0° 上证实过的那类 bug。

用法：
    D:\\python\\python.exe C_tools\\probes\\res_stress.py            # 扫 0.5x ~ 1.5x
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402
from bounce_detector import BounceDetector  # noqa: E402

REF_W, REF_H = 1920.0, 1080.0

# 探针用的开关：solution.py 里"缺帧后速度跳变"那道检查的速度门限（0.5 px/帧）
# 是否随分辨率缩放。True = 已修（推荐），False = 现行。
SCALE_DISC = True


def _scale_cache(cache, f):
    out = {}
    for vid, d in cache.items():
        recs = []
        for r in d["recs"]:
            if r.get("none") or "x" not in r:
                recs.append(dict(r))
            else:
                recs.append(dict(r, x=r["x"] * f, y=r["y"] * f))
        out[vid] = {"recs": recs}
    return out


def _scale_boxes(f):
    out = {}
    for vid, d in eval_off.BOXES.items():
        out[vid] = {"boxes": [None if b is None else [v * f for v in b] for b in d["boxes"]]}
    return out


def _scale_gt(f):
    return {vid: [dict(g, x=g["x"] * f, y=g["y"] * f) for g in gs]
            for vid, gs in eval_off.GT.items()}


def _scale_base(f):
    return {vid: [dict(e, x=e["x"] * f, y=e["y"] * f) for e in es]
            for vid, es in eval_off.load_baseline_pred().items()}


def match(preds, gts, tol=50.0):
    if not preds or not gts:
        return 0
    BIG = 1e9
    C = np.full((len(preds), len(gts)), BIG)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if abs(p["frame_id"] - g["frame_id"]) <= 1:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= tol:
                    C[i, j] = d
    ri, ci = linear_sum_assignment(C)
    return int(sum(1 for i, j in zip(ri, ci) if C[i, j] < BIG))


def predict(f, cfg=None, scale_margins=False):
    """在 f 倍分辨率下跑整条流水线（坐标与 image_size 同步缩放）。

    scale_margins=False：模拟**现行** solution.py（台面余量写死 50px，不缩放）。
    scale_margins=True ：模拟**修好之后**（余量按分辨率缩放）。
    """
    cache = _scale_cache(eval_off.load_cache(), f)
    boxes = _scale_boxes(f)
    base = _scale_base(f)
    det = BounceDetector(cfg)
    W, H = REF_W * f, REF_H * f
    m = f if scale_margins else 1.0
    mt, mb, msl, msr = (50.0 * m, 0.0, 50.0 * m, 0.0)
    out = {}
    for vid in sorted(cache):
        a = eval_off.ANGLE[vid]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det.extra_events(traj, base.get(vid, []), angle=a, image_height=H)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=a, image_width=W, image_height=H)
        by_fid = {p[0]: i for i, p in enumerate(traj)}
        final = []
        for e in kept:
            fid = int(e["frame_id"])
            j = by_fid.get(fid + 1)
            if j is not None and 0 < j < len(traj) - 1:
                prev, cur, nxt = traj[j - 1], traj[j], traj[j + 1]
                gap_after = nxt[0] - cur[0]
                if gap_after > 1:
                    sb = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / (cur[0] - prev[0])
                    sa = math.hypot(nxt[1] - cur[1], nxt[2] - cur[2]) / gap_after
                    disc_min = 0.5 * (f if SCALE_DISC else 1.0)
                    if min(sb, sa) > disc_min and max(sb, sa) / min(sb, sa) > 4.0:
                        continue
            b = boxes[vid]["boxes"][fid] if 0 <= fid < len(boxes[vid]["boxes"]) else None
            if b is not None and not (b[0] - msl <= e["x"] <= b[2] + msr
                                      and b[1] - mt <= e["y"] <= b[3] + mb):
                continue
            final.append(e)
        out[vid] = final
    return out


def evaluate(f, cfg=None, tol=50.0, scale_margins=False):
    preds = predict(f, cfg, scale_margins)
    gt = _scale_gt(f)
    per = {}
    for vid, p in preds.items():
        t = match(p, gt.get(vid, []), tol)
        a = eval_off.ANGLE[vid]
        d = per.setdefault(a, {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t
        d["fp"] += len(p) - t
        d["fn"] += len(gt.get(vid, [])) - t
    score = 0.0
    for d in per.values():
        p_ = d["tp"] / max(1, d["tp"] + d["fp"])
        r_ = d["tp"] / max(1, d["tp"] + d["fn"])
        d["f1"] = 0.0 if p_ + r_ == 0 else 2 * p_ * r_ / (p_ + r_)
        score += 25 * d["f1"]
    return {"per": per, "score": score,
            "total": {k: sum(d[k] for d in per.values()) for k in ("tp", "fp", "fn")},
            "n": sum(len(p) for p in preds.values())}


if __name__ == "__main__":
    print("公开集在仿真分辨率下的得分（坐标 + image_size 同步缩放）")
    print("%-8s %-12s %10s %10s" % ("f", "分辨率", "现行代码", "余量也缩放"))
    ref = None
    for f in (1.0, 0.9, 0.8333, 0.75, 2.0 / 3.0, 0.6, 0.5, 1.25, 1.5):
        a = evaluate(f, scale_margins=False)
        b = evaluate(f, scale_margins=True)
        if ref is None:
            ref = a["score"]
        print("%-8.4f %-12s %10.3f %10.3f   (%+.3f / %+.3f)"
              % (f, "%dx%d" % (round(1920 * f), round(1080 * f)),
                 a["score"], b["score"], a["score"] - ref, b["score"] - ref))
