"""Is the GT touch frame systematically offset from the image-y extremum?

If yes (and the offset depends on the camera angle), the "y = local max"
criterion is the wrong physical model and the offset is what a table-plane
criterion has to reproduce.

Run:  python C_tools/probes/gt_vs_extremum.py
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

import eval_off as E                                            # noqa: E402

CACHE = E.load_cache()


def extremum_frames(traj):
    """Local maxima of image y (the official bounce signature)."""
    out = []
    for j in range(1, len(traj) - 1):
        if traj[j][2] > traj[j - 1][2] and traj[j][2] >= traj[j + 1][2]:
            out.append((traj[j][0] - 1, traj[j][2]))       # real frame
    return out


def main():
    print("%-9s %-5s %6s %8s %8s   nearest y-extremum" % ("video", "ang", "gtf", "gtx", "gty"))
    by_angle = {}
    for vid in sorted(CACHE):
        a = E.ANGLE[vid]
        traj = E._traj(vid)
        ext = extremum_frames(traj)
        for g in sorted(E.GT.get(vid, []), key=lambda r: r["frame_id"]):
            f = g["frame_id"]
            if not ext:
                continue
            e = min(ext, key=lambda t: abs(t[0] - f))
            d = e[0] - f
            by_angle.setdefault(a, []).append(d)
            print("%-9s %-5s %6d %8.0f %8.0f   ext f=%3d  offset=%+d"
                  % (vid, a, f, g["x"], g["y"], e[0], d))
    print()
    for a in sorted(by_angle):
        offs = by_angle[a]
        n = len(offs)
        md = sorted(offs)[n // 2]
        print("%-5s n=%2d  offsets=%s  median=%+d  mean=%+.2f  within +-1: %d/%d"
              % (a, n, sorted(offs), md, sum(offs) / n,
                 sum(1 for o in offs if abs(o) <= 1), n))


if __name__ == "__main__":
    main()
