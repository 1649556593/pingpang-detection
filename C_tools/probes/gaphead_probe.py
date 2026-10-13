"""Probe: "gap-head ascent" candidate rule.

Idea
----
When the ball-detector produces NO output for >=G consecutive frames and the
first visible point afterwards is followed by R consecutive frames of rising
forward motion (image y strictly decreasing), the ball must have bounced
during the gap.  The official emit rule cannot see this because it needs
y > prev_y, and there is no prev point.

This probe measures the net effect (TP/FP both) on the 15 public videos
through the SAME filter chain as solution.py (bounce filter + table box +
discontinuity), so the number is directly comparable to the 70.20 baseline.

Run:  python C_tools/probes/gaphead_probe.py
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
from pathlib import Path

sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent.parent / "pingpang" / "participant"))

import eval_off as E                                        # noqa: E402
from bounce_detector import BounceDetector                  # noqa: E402

CACHE = E.load_cache()
BASE = E.load_baseline_pred()


def gaphead(traj, gap=3, rise=3, amp=15.0):
    """Return candidate events for 'gap then monotone ascent'."""
    out = []
    n = len(traj)
    for i in range(n):
        fid = traj[i][0]
        if i == 0:
            missing = fid                       # frames 0..fid-1 unknown
        else:
            missing = fid - traj[i - 1][0] - 1
        if missing < gap:
            continue
        if i + rise >= n:
            continue
        ok = True
        for k in range(rise):
            if not (traj[i + k][2] > traj[i + k + 1][2]):
                ok = False
                break
        if not ok:
            continue
        if traj[i][2] - traj[i + rise][2] < amp:
            continue
        out.append({"frame_id": max(0, fid - 1), "x": traj[i][1], "y": traj[i][2]})
    return out


def predict(gap=3, rise=3, amp=15.0, bounce_cfg=None, use_gaphead=True):
    det = BounceDetector(bounce_cfg)
    out = {}
    n_extra = 0
    for vid in sorted(CACHE):
        a = E.ANGLE[vid]
        boxes = E.BOXES[vid]["boxes"]
        traj = E._traj(vid)
        ex = det.extra_events(traj, BASE.get(vid, []), angle=a, image_height=1080)
        if use_gaphead:
            gh = gaphead(traj, gap=gap, rise=rise, amp=amp)
            n_extra += len(gh)
            ex = list(ex) + gh
        merged = sorted(list(BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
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
            if b is not None and not (b[0] - 50 <= e["x"] <= b[2]
                                      and b[1] - 50 <= e["y"] <= b[3]):
                continue
            final.append(e)
        out[vid] = final
    return out, n_extra


def report(label, preds, n_extra=None):
    r = E.evaluate(preds=preds)
    tail = "" if n_extra is None else "  (raw gap-head candidates injected: %d)" % n_extra
    print("%-28s score=%.3f  tp/fp/fn=%d/%d/%d%s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"], tail))
    for a in sorted(r["per"]):
        d = r["per"][a]
        print("      %-5s tp=%2d fp=%d fn=%d F1=%.4f" % (a, d["tp"], d["fp"], d["fn"], d["f1"]))
    return r


if __name__ == "__main__":
    print("baseline (current repo config, no gap-head):")
    p0, _ = predict(use_gaphead=False)
    report("baseline", p0)
    print()
    for gap, rise, amp in [(3, 3, 15.0), (3, 3, 25.0), (3, 4, 25.0),
                           (4, 3, 15.0), (2, 3, 15.0), (3, 2, 15.0)]:
        p, ne = predict(gap=gap, rise=rise, amp=amp)
        report("gap=%d rise=%d amp=%.0f" % (gap, rise, amp), p, ne)
        print()
