"""Two margin sweeps that the FN trace pointed at:

  (a) MIN_GAP in solution.py's _emit  (official constant, but the file is ours)
      -> v000057 f10 is a REAL GT point blocked because an earlier event within
         10 frames took the slot ("first come, first served").
  (b) filters.reject_vx_reversal / vx_reversal_min
      -> 3 of the 9 remaining FN are killed by this rule (v000001 f58,
         v000066 f83, v000085 f52).

Everything runs on the cached detections (no inference), through the exact
same chain as solution.py: official _emit replay -> +patch -> filter_events
-> table box -> discontinuity.

Run:  python C_tools/probes/sweep_margins.py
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

sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "pingpang" / "participant"))

import c_replay as R                                            # noqa: E402
import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector                      # noqa: E402

CACHE = R.load_cache()
TRAJ = {vid: E._traj(vid) for vid in CACHE}


def official_events(min_gap):
    old = R.MIN_GAP
    R.MIN_GAP = min_gap
    try:
        return {vid: R.official_rule(CACHE[vid]["recs"]) for vid in CACHE}
    finally:
        R.MIN_GAP = old


def run(base, cfg=None, table_cfg=None):
    table_cfg = table_cfg or {}
    mt = float(table_cfg.get("mt", 50.0))
    mb = float(table_cfg.get("mb", 0.0))
    msl = float(table_cfg.get("msl", 50.0))
    msr = float(table_cfg.get("msr", 0.0))
    det = BounceDetector(cfg)
    out = {}
    for vid in sorted(CACHE):
        a = E.ANGLE[vid]
        traj = TRAJ[vid]
        boxes = E.BOXES[vid]["boxes"]
        ex = det.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=a, image_width=1920)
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
                    if min(sb, sa) > 0.5 and max(sb, sa) / min(sb, sa) > 4.0:
                        continue
            b = boxes[fid] if 0 <= fid < len(boxes) else None
            if b is not None and not (b[0] - msl <= e["x"] <= b[2] + msr
                                      and b[1] - mt <= e["y"] <= b[3] + mb):
                continue
            final.append(e)
        out[vid] = final
    return out


def report(label, preds):
    r = E.evaluate(preds=preds)
    print("%-34s score=%6.3f  tp/fp/fn=%2d/%d/%2d   %s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"],
             " ".join("%s:%.3f" % (a, r["per"][a]["f1"]) for a in sorted(r["per"]))))
    return r


def cfg_with(**kw):
    """copy of DEFAULT_CFG with overrides (shallow, then filters patched)."""
    import copy
    cfg = copy.deepcopy(BounceDetector().cfg)
    for k, v in kw.items():
        if k == "vx_reversal_min":
            cfg["filters"]["vx_reversal_min"] = v
        elif k == "reject_vx_reversal":
            cfg["filters"]["reject_vx_reversal"] = v
        else:
            cfg[k] = v
    return cfg


if __name__ == "__main__":
    base10 = official_events(10)
    print("-- MIN_GAP sweep (reject_vx_reversal as in the repo = ON) --")
    for g in (10, 8, 6, 5, 4, 3):
        b = official_events(g)
        report("MIN_GAP=%d" % g, run(b))
    print()
    print("-- reject_vx_reversal / vx_reversal_min sweep (MIN_GAP=10) --")
    for kw in ({"reject_vx_reversal": False},
               {"vx_reversal_min": 3.0}, {"vx_reversal_min": 4.0},
               {"vx_reversal_min": 6.0}, {"vx_reversal_min": 8.0},
               {"vx_reversal_min": 12.0}):
        report(str(kw), run(base10, cfg_with(**kw)))
    print()
    print("-- combined: best MIN_GAP x best rev setting --")
    for g in (10, 6, 5):
        b = official_events(g)
        for kw in ({"reject_vx_reversal": False}, {"vx_reversal_min": 6.0},
                   {"vx_reversal_min": 12.0}):
            report("MIN_GAP=%d %s" % (g, kw), run(b, cfg_with(**kw)))
