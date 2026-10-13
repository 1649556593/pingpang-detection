"""规则安全性检验：把每条细调规则的"安全条件"分别在 5 组半集上复算。

每条规则都有一个"不能越过的线"：
  · 0° 折变下限 7.5  → 安全条件：0° 的**真点** |kink| 全都 > 7.5
  · env 强折门槛 15  → 安全条件：被 env 删掉的**误报** |kink| 全都 >= 15（弱折那侧只有真点）
  · 0° 右侧间隔 3    → 安全条件：0° 的**真点**右侧取样间隔全都 <= 3
  · 单帧位移上限     → 安全条件：真点的单帧位移全都 < 上限（已被训练集证否）

在半集上分别复算这些条件：条件在**每一半**都成立 ⇒ 规则可以跨样本，不是过拟合。
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO / "C_tools"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

import eval_off as E                                        # noqa: E402
from c_replay import load_baseline_pred, load_cache          # noqa: E402
from bounce_detector import BounceDetector, kink_value       # noqa: E402

CACHE = load_cache()
BASE = load_baseline_pred()
ALLV = sorted(CACHE)


def final_events(vid, cfg=None):
    """走完整（含台面框）流程，返回 (traj, final, gt)。"""
    det = BounceDetector(cfg)
    a = E.ANGLE[vid]
    traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in CACHE[vid]["recs"]
            if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
    ex = det.extra_events(traj, BASE.get(vid, []), angle=a, image_height=1080)
    merged = sorted(list(BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
    kept = det.filter_events(merged, traj, angle=a, image_width=1920)
    boxes = E.BOXES[vid]["boxes"]
    by = {p[0]: i for i, p in enumerate(traj)}
    final = []
    for e in kept:
        fid = int(e["frame_id"])
        j = by.get(fid + 1)
        if j is not None and 0 < j < len(traj) - 1:
            prev, cur, nxt = traj[j - 1], traj[j], traj[j + 1]
            ga = nxt[0] - cur[0]
            if ga > 1:
                sb = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / (cur[0] - prev[0])
                sa = math.hypot(nxt[1] - cur[1], nxt[2] - cur[2]) / ga
                if min(sb, sa) > 0.5 and max(sb, sa) / min(sb, sa) > 4.0:
                    continue
        b = boxes[fid] if 0 <= fid < len(boxes) else None
        if b is not None and not (b[0] - 50 <= e["x"] <= b[2] and b[1] - 50 <= e["y"] <= b[3]):
            continue
        final.append({"frame_id": fid, "x": e["x"], "y": e["y"]})
    return traj, final, E.GT.get(vid, [])


def is_tp(p, gts):
    return any(abs(p["frame_id"] - g["frame_id"]) <= 1
               and math.hypot(p["x"] - g["x"], p["y"] - g["y"]) <= 50 for g in gts)


NO_MIN = {"kink_min": 0.0, "kink_min_by_angle": {}}
NO_ENV = {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                      "by_angle": {"0": {"dx_max": 200.0, "env_max": 0.0, "env_span": 8,
                                         "env_kink_mult": 0.0, "fold_gap_after": 0},
                                   "45": {}, "90": {}}}}
NO_FGA = {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                      "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0, "env_span": 8,
                                         "env_kink_mult": 3.0, "fold_gap_after": 0},
                                   "45": {}, "90": {}}}}


def evidence(vids):
    """在给定视频集合上复算三条规则的安全条件。"""
    out = {}
    # ① 0° 真点的 |kink| 最小值（不设折变下限时）
    ks_tp = []
    for vid in vids:
        if E.ANGLE[vid] != "\u0030\u5ea6":
            continue
        traj, final, gts = final_events(vid, NO_MIN)
        idx = {t[0]: i for i, t in enumerate(traj)}
        for p in final:
            if not is_tp(p, gts):
                continue
            k = idx.get(p["frame_id"] + 1)
            if k is not None and 0 < k < len(traj) - 1:
                ks_tp.append(abs(kink_value(traj, k)))
    out["0deg_TP_min_kink"] = (round(min(ks_tp), 1), len(ks_tp)) if ks_tp else None
    # ② env 删掉的误报里，有没有弱折（<15）的
    on = {}
    for vid in vids:
        traj, final, gts = final_events(vid)
        on[vid] = {(p["frame_id"], round(p["x"], 3), round(p["y"], 3)) for p in final}
    weak_fp = strong_fp = weak_tp = 0
    for vid in vids:
        if E.ANGLE[vid] != "\u0030\u5ea6":
            continue
        traj, off, gts = final_events(vid, NO_ENV)
        idx = {t[0]: i for i, t in enumerate(traj)}
        removed = [p for p in off
                   if (p["frame_id"], round(p["x"], 3), round(p["y"], 3)) not in on[vid]]
        for p in removed:
            k = idx.get(p["frame_id"] + 1)
            ak = abs(kink_value(traj, k)) if (k is not None and 0 < k < len(traj) - 1) else 0.0
            tp = is_tp(p, gts)
            if ak >= 15.0:
                if not tp:
                    strong_fp += 1
            else:
                if tp:
                    weak_tp += 1
                else:
                    weak_fp += 1
    out["env_deleted"] = {"强折误报": strong_fp, "弱折真点": weak_tp, "弱折误报(危险)": weak_fp}
    # ③ 0° 真点里，右侧取样间隔最大的那个
    gaps = []
    for vid in vids:
        if E.ANGLE[vid] != "\u0030\u5ea6":
            continue
        traj, final, gts = final_events(vid)
        idx = {t[0]: i for i, t in enumerate(traj)}
        for p in final:
            if not is_tp(p, gts):
                continue
            k = idx.get(p["frame_id"] + 1)
            if k is not None and 0 < k < len(traj) - 1:
                gaps.append(traj[k + 1][0] - traj[k][0])
    out["0deg_TP_max_after_gap"] = (max(gaps), len(gaps)) if gaps else None
    return out


def main() -> int:
    byang = defaultdict(list)
    for v in ALLV:
        byang[E.ANGLE[v]].append(v)
    splits = []
    for s in range(5):
        rng = random.Random(100 + s)
        tr, te = [], []
        for ang, vs in byang.items():
            vs2 = sorted(vs)
            rng.shuffle(vs2)
            k = max(1, len(vs2) // 2)
            tr += vs2[:k]
            te += vs2[k:] or [vs2[-1]]
        if not (all(any(E.ANGLE[v] == a for v in te) for a in byang)
                and all(any(E.ANGLE[v] == a for v in tr) for a in byang)):
            continue
        splits.append((sorted(set(tr)), sorted(set(te))))
    print(f"全体 15 条：{evidence(ALLV)}\n")
    for i, (tr, te) in enumerate(splits):
        print(f"第 {i+1} 组")
        print(f"   训练半集({len(tr)}): {evidence(tr)}")
        print(f"   留出半集({len(te)}): {evidence(te)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
