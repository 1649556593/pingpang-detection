"""What exactly does `reject_vx_reversal` delete?

For every video: run the filter chain twice (rev ON vs rev OFF, everything
else identical), diff the kept sets, and for each deleted event report
  - kink strength at the event frame,
  - vx before / after,
  - whether it matches a GT point.

If every deleted event is a false positive, the rule is pure profit.
If a few deleted events are true positives with a LARGE kink, a
"strong kink is never a racket hit" exception is the surgical fix
(same shape as the existing env_kink_mult guard).

Run:  python C_tools/probes/rev_diag.py
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import sys

sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "pingpang" / "participant"))

import eval_off as E                                            # noqa: E402
import sweep_margins as S                                       # noqa: E402
from bounce_detector import BounceDetector, kink_value           # noqa: E402


def hit_gt(vid, e):
    best = None
    for g in E.GT.get(vid, []):
        df = abs(int(e["frame_id"]) - g["frame_id"])
        if df <= 1:
            d = math.hypot(e["x"] - g["x"], e["y"] - g["y"])
            if d <= 50 and (best is None or d < best):
                best = d
    return best


def main():
    base = S.official_events(10)
    det_on = BounceDetector(S.cfg_with(reject_vx_reversal=True))
    det_off = BounceDetector(S.cfg_with(reject_vx_reversal=False))
    all_rows = []
    for vid in sorted(S.CACHE):
        a = E.ANGLE[vid]
        traj = S.TRAJ[vid]
        ex = det_on.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        on = det_on.filter_events(merged, traj, angle=a, image_width=1920)
        off = det_off.filter_events(merged, traj, angle=a, image_width=1920)
        on_keys = {(int(e["frame_id"]), round(float(e["x"]), 1)) for e in on}
        idx = {t[0]: i for i, t in enumerate(traj)}
        shift = int(det_on.cfg["frame_offset"])
        for e in off:
            kk = (int(e["frame_id"]), round(float(e["x"]), 1))
            if kk in on_keys:
                continue
            k = idx.get(int(e["frame_id"]) - shift)
            kv = kink_value(traj, k) if (k is not None and 0 < k < len(traj) - 1) else float("nan")
            vb = va = float("nan")
            if k is not None and k >= 2 and k + 2 < len(traj):
                dt_b = max(1.0, traj[k][0] - traj[k - 2][0])
                dt_a = max(1.0, traj[k + 2][0] - traj[k][0])
                vb = (traj[k][1] - traj[k - 2][1]) / dt_b
                va = (traj[k + 2][1] - traj[k][1]) / dt_a
            d = hit_gt(vid, e)
            all_rows.append((vid, a, int(e["frame_id"]), abs(kv), vb, va, d))
    print("events deleted by reject_vx_reversal: %d" % len(all_rows))
    print("%-9s %-5s %5s %8s %8s %8s   %s" % ("video", "ang", "frame", "|kink|", "vx_b", "vx_a", "vs GT"))
    for row in sorted(all_rows, key=lambda r: -r[3]):
        vid, a, f, kv, vb, va, d = row
        print("%-9s %-5s %5d %8.2f %8.2f %8.2f   %s"
              % (vid, a, f, kv, vb, va,
                 ("TP dist=%.0fpx" % d) if d is not None else "FP (no GT within 50px)"))
    tp = [r for r in all_rows if r[6] is not None]
    fp = [r for r in all_rows if r[6] is None]
    print()
    print("deleted-TP kinks:", sorted(round(r[3], 1) for r in tp))
    print("deleted-FP kinks:", sorted(round(r[3], 1) for r in fp))


if __name__ == "__main__":
    main()
