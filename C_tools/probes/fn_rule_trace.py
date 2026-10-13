"""For each remaining FN, decide which C-side rule (if any) is deleting the
official event.  Prints the full rule trace so the decision is auditable.

Run:  python C_tools/probes/fn_rule_trace.py
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import re
import statistics
import sys

sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "pingpang" / "participant"))

import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector, kink_value           # noqa: E402

CACHE = E.load_cache()
BASE = E.load_baseline_pred()
DET = BounceDetector()
CFG = DET.cfg

FN = [("v000001", 58), ("v000028", 35), ("v000038", 142), ("v000057", 10),
      ("v000066", 2), ("v000066", 83), ("v000085", 52),
      ("v000106", 7), ("v000106", 158)]


def trace(vid, gt_frame):
    angle = E.ANGLE[vid]
    traj = E._traj(vid)
    ex = DET.extra_events(traj, BASE.get(vid, []), angle=angle, image_height=1080)
    merged = sorted(list(BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
    near = [e for e in merged if abs(int(e["frame_id"]) - gt_frame) <= 1]
    print("=" * 78)
    print("%s (%s)  GT frame=%d" % (vid, angle, gt_frame))
    print("  official+patch events:", [int(e["frame_id"]) for e in merged])
    if not near:
        print("  >>> NO CANDIDATE EVENT within +-1 frame -> detection/kink side, not a filter")
        return
    filt = CFG.get("filters") or {}
    d = re.findall(r"\d+", str(angle))
    key = d[0] if d else ""
    spec = dict((filt.get("by_angle") or {}).get(key) or {})
    shift = int(CFG["frame_offset"])
    idx_of_fid = {t[0]: i for i, t in enumerate(traj)}
    xs = [t[1] for t in traj]
    med_x = statistics.median(sorted(xs))
    kink_min = DET.kink_min_for(angle)
    thr = DET.threshold_for(angle, 1080)
    vx_min = float(filt.get("vx_reversal_min") or 0.0)
    dx_max = float(spec.get("dx_max") or 0.0) * 1920.0 / 1920.0
    env_max = float(spec.get("env_max") or 0.0)
    span = int(spec.get("env_span") or 8)
    env_kink_mult = float(spec.get("env_kink_mult") or 0.0)
    fold_gap_after = int(spec.get("fold_gap_after") or 0)
    max_fold_gap = int(CFG.get("max_fold_gap") or 0)
    for e in near:
        fid = int(e["frame_id"])
        k = idx_of_fid.get(fid - shift)
        print("  candidate frame=%d x=%.1f y=%.1f  -> traj index k=%s"
              % (fid, e["x"], e["y"], k))
        if k is None:
            print("     k is None (no traj point at that fid) -> the table/discontinuity stage decides")
            continue
        kills = []
        if 0 < k < len(traj) - 1:
            kv = abs(kink_value(traj, k))
            print("     kink=%.2f (kink_min=%.2f, angle threshold=%.2f, env_mult*thr=%.2f)"
                  % (kv, kink_min, thr, env_kink_mult * thr))
            if kink_min > 0 and kv < kink_min:
                kills.append("kink_min")
            if fold_gap_after > 0:
                g = traj[k + 1][0] - traj[k][0]
                print("     gap_after=%d (fold_gap_after=%d)" % (g, fold_gap_after))
                if g > fold_gap_after:
                    kills.append("fold_gap_after")
        if k >= 2 and k + 2 < len(traj):
            dt_b = max(1.0, traj[k][0] - traj[k - 2][0])
            dt_a = max(1.0, traj[k + 2][0] - traj[k][0])
            vx_b = (traj[k][1] - traj[k - 2][1]) / dt_b
            vx_a = (traj[k + 2][1] - traj[k][1]) / dt_a
            print("     vx_before=%+.2f vx_after=%+.2f (vx_min=%.2f)" % (vx_b, vx_a, vx_min))
            if vx_b * vx_a < 0 and min(abs(vx_b), abs(vx_a)) >= vx_min:
                kills.append("reject_vx_reversal")
        if dx_max > 0:
            off = abs(e["x"] - med_x)
            print("     |x - median_x| = %.1f (dx_max=%.1f)" % (off, dx_max))
            if off > dx_max:
                kills.append("dx_max")
        if k is not None and env_max > 0:
            env_ok = True
            if env_kink_mult > 0 and 0 < k < len(traj) - 1:
                env_ok = abs(kink_value(traj, k)) >= env_kink_mult * thr
            lo, hi = max(0, k - span), min(len(traj), k + span + 1)
            local_low = max(t[2] for t in traj[lo:hi])
            print("     env: local_low=%.1f e.y=%.1f lift=%.1f (env_max=%.1f, env_ok=%s)"
                  % (local_low, e["y"], local_low - e["y"], env_max, env_ok))
            if env_ok and local_low - e["y"] <= env_max:
                kills.append("env_max")
        if max_fold_gap > 0 and 0 < k < len(traj) - 1:
            gb = traj[k][0] - traj[k - 1][0]
            ga = traj[k + 1][0] - traj[k][0]
            print("     fold gap before=%d after=%d (max_fold_gap=%d)" % (gb, ga, max_fold_gap))
            if gb > max_fold_gap or ga > max_fold_gap:
                kills.append("max_fold_gap")
        print("     RULES THAT FIRE:", kills or "none (kept by filter_events)")


if __name__ == "__main__":
    for vid, f in FN:
        trace(vid, f)
