"""Scratch offline harness that mirrors pingpang/participant/solution.py end-to-end.

  official rules (replayed) -> C kink patch -> C filter_events
  -> table-box check + discontinuity check (same as solution.py)

Exposes evaluate(bounce_cfg, table_cfg) -> dict with per-angle metrics + final preds.
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO / "C_tools"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_replay import load_baseline_pred, load_cache  # noqa: E402
from bounce_detector import BounceDetector  # noqa: E402

BOXES = json.loads((_HERE / "table_boxes.json").read_text(encoding="utf-8"))
GT: dict[str, list[dict]] = {}
for line in (REPO / "pingpang" / "public_data" / "gt_public.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        e = json.loads(line)
        if e.get("valid"):
            GT.setdefault(e["video_id"], []).append(e)
ANGLE = {v["video_id"]: v["angle"]
         for v in json.loads((REPO / "pingpang" / "public_data" / "manifest.json").read_text(encoding="utf-8"))["videos"]}


def match_count(preds, gts):
    if not preds or not gts:
        return 0
    BIG = 1e9
    C = np.full((len(preds), len(gts)), BIG)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            df = abs(p["frame_id"] - g["frame_id"])
            if df <= 1:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= 50:
                    C[i, j] = df * 1000 + d
    ri, ci = linear_sum_assignment(C)
    return int(sum(1 for i, j in zip(ri, ci) if C[i, j] < BIG))


def _traj(vid):
    return [(r["fid"], r["x"], r["y"], r["conf"]) for r in load_cache()[vid]["recs"]
            if not r.get("none") and float(r.get("conf", 0)) >= 0.75]


def predict(bounce_cfg=None, table_cfg=None, cache=None, base=None):
    table_cfg = table_cfg or {}
    use_table = table_cfg.get("use", True)
    # 与 solution.py 现行规则一致：上边 50px 余量，下边/右边是硬边界，左边保守不动
    mt = float(table_cfg.get("mt", 50.0))
    mb = float(table_cfg.get("mb", 0.0))
    msl = float(table_cfg.get("msl", 50.0))
    msr = float(table_cfg.get("msr", 0.0))
    use_disc = table_cfg.get("use_disc", True)
    cache = cache if cache is not None else load_cache()
    base = base if base is not None else load_baseline_pred()
    det = BounceDetector(bounce_cfg)
    out = {}
    for vid in sorted(cache):
        a = ANGLE[vid]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=a, image_width=1920)
        final = []
        by_fid = {p[0]: i for i, p in enumerate(traj)}
        boxes = BOXES[vid]["boxes"]
        for e in kept:
            fid = int(e["frame_id"])
            if use_disc:
                j = by_fid.get(fid + 1)
                if j is not None and 0 < j < len(traj) - 1:
                    prev, cur, nxt = traj[j - 1], traj[j], traj[j + 1]
                    gap_after = nxt[0] - cur[0]
                    if gap_after > 1:
                        sb = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / (cur[0] - prev[0])
                        sa = math.hypot(nxt[1] - cur[1], nxt[2] - cur[2]) / gap_after
                        if min(sb, sa) > 0.5 and max(sb, sa) / min(sb, sa) > 4.0:
                            continue
            if use_table:
                b = boxes[fid] if 0 <= fid < len(boxes) else None
                if b is not None and not (b[0] - msl <= e["x"] <= b[2] + msr
                                          and b[1] - mt <= e["y"] <= b[3] + mb):
                    continue
            final.append(e)
        out[vid] = final
    return out


def evaluate(bounce_cfg=None, table_cfg=None, preds=None):
    preds = preds if preds is not None else predict(bounce_cfg, table_cfg)
    per: dict[str, dict] = {}
    for vid, p in preds.items():
        t = match_count(p, GT.get(vid, []))
        a = ANGLE[vid]
        d = per.setdefault(a, {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t; d["fp"] += len(p) - t; d["fn"] += len(GT.get(vid, [])) - t
    score = 0.0
    for d in per.values():
        p_ = d["tp"] / max(1, d["tp"] + d["fp"])
        r_ = d["tp"] / max(1, d["tp"] + d["fn"])
        f1 = 0.0 if p_ + r_ == 0 else 2 * p_ * r_ / (p_ + r_)
        d["f1"] = f1
        score += 25 * f1
    total = {"tp": sum(d["tp"] for d in per.values()),
             "fp": sum(d["fp"] for d in per.values()),
             "fn": sum(d["fn"] for d in per.values())}
    return {"per": per, "score": score, "total": total,
            "n": sum(len(p) for p in preds.values())}


if __name__ == "__main__":
    r = evaluate()
    print("offline replication: n=%d total=%s score=%.3f" % (r["n"], r["total"], r["score"]))
    for a in sorted(r["per"]):
        d = r["per"][a]
        print("  %-4s tp=%d fp=%d fn=%d F1=%.4f (%.2f/25)" % (a, d["tp"], d["fp"], d["fn"], d["f1"], 25 * d["f1"]))
