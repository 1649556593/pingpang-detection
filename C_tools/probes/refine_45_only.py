"""The collapse-reframing only for the 45deg view.

Physical reason to expect it is view-specific: at 45deg the image-y motion
mixes the ball's height with its depth, so after the touch the image y keeps
growing (the ball travels away) even though the ball is rising.  At 0deg /
90deg the y-extremum is the touch, which is why the global rule destroyed
those two views (see touch_frame_refine.py).

Run:  python C_tools/probes/refine_45_only.py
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

import eval_off as E                                            # noqa: E402
import touch_frame_refine as T                                  # noqa: E402
from bounce_detector import BounceDetector                      # noqa: E402


def run_host(look, collapse, min_dy=1.0, angle_filter="45"):
    det = BounceDetector()
    out = {}
    moved = []
    for vid in sorted(T.CACHE):
        a = E.ANGLE[vid]
        traj = T.TRAJ[vid]
        boxes = E.BOXES[vid]["boxes"]
        ex = det.extra_events(traj, T.BASE.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(T.BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=a, image_width=1920)
        final = []
        for e in kept:
            e = dict(e)
            if angle_filter is None or angle_filter in str(a):
                T.COLLAPSE = collapse
                nf, j = T.refine_frame(traj, int(e["frame_id"]), look=look, min_dy=min_dy)
                if nf != int(e["frame_id"]):
                    moved.append((vid, a, int(e["frame_id"]), nf))
                    e["frame_id"] = nf
                    e["x"], e["y"] = traj[j][1], traj[j][2]
            fid = int(e["frame_id"])
            b = boxes[fid] if 0 <= fid < len(boxes) else None
            if b is not None and not (b[0] - 50 <= e["x"] <= b[2]
                                      and b[1] - 50 <= e["y"] <= b[3]):
                continue
            final.append(e)
        out[vid] = final
    return out, moved


def main():
    p, m = run_host(look=0, collapse=0.0)
    T.rep("baseline", p, len(m))
    best = None
    for collapse in (0.15, 0.2, 0.25, 0.3, 0.4):
        for look in (4, 6, 8, 10, 14):
            p, m = run_host(look=look, collapse=collapse)
            r = T.rep("45only collapse=%.2f look=%2d" % (collapse, look), p, len(m))
            if best is None or r["score"] > best[0]:
                best = (r["score"], collapse, look, m)
    print()
    sc, collapse, look, m = best
    print("BEST: collapse=%.2f look=%d score=%.3f" % (collapse, look, sc))
    for row in m:
        print("   moved %s (%s): %d -> %d" % row)


if __name__ == "__main__":
    main()
