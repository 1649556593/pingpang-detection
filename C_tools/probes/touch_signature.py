"""Which local image signature sits on the GT touch frame?

Candidates (all computed on the detected trajectory, conf >= 0.75):
  ymax   : local max of y                      (the rule in the repo today)
  dy_max : local max of the per-frame dy       (fastest image descent)
  spd_min: local min of the per-frame speed |dP|
  a0     : frame where dy starts to decrease (y-acceleration zero crossing)

For each candidate we report, per camera angle, how many GT points have a
candidate frame within +-1 frame.  92 valid GT points in total.

Run:  python C_tools/probes/touch_signature.py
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


def series(traj):
    """traj: [(fid,x,y,conf)] -> candidate frames per signature."""
    n = len(traj)
    dy = [0.0] * n
    spd = [0.0] * n
    for j in range(1, n):
        dy[j] = traj[j][2] - traj[j - 1][2]
        spd[j] = math.hypot(traj[j][1] - traj[j - 1][1], traj[j][2] - traj[j - 1][2])
    ymax, dymax, spdmin, a0 = [], [], [], []
    for j in range(1, n - 1):
        if traj[j][2] > traj[j - 1][2] and traj[j][2] >= traj[j + 1][2]:
            ymax.append(traj[j][0] - 1)
        # dy as a function of position j (the segment ending at j)
        if dy[j] > dy[j - 1] and dy[j] >= dy[j + 1]:
            dymax.append(traj[j][0] - 1)
        if j >= 1 and spd[j] < spd[j - 1] and spd[j] <= spd[j + 1]:
            spdmin.append(traj[j][0] - 1)
        # dy[j] = y[j]-y[j-1]; dy starts to decrease => the vertex j is the last
        # frame of the fastest descent
        if dy[j + 1] < dy[j] and dy[j] >= dy[j - 1]:
            a0.append(traj[j][0] - 1)
    return {"ymax": ymax, "dy_max": dymax, "spd_min": spdmin, "a0": a0}


def main():
    names = ["ymax", "dy_max", "spd_min", "a0"]
    stats = {k: {} for k in names}
    for vid in sorted(CACHE):
        ang = E.ANGLE[vid]
        traj = E._traj(vid)
        cand = series(traj)
        for g in E.GT.get(vid, []):
            f = g["frame_id"]
            for k in names:
                if not cand[k]:
                    continue
                best = min(cand[k], key=lambda t: abs(t - f))
                stats[k].setdefault(ang, []).append(abs(best - f) <= 1)
    print("%-9s %-14s %-14s %-14s" % ("signature", "0deg", "45deg", "90deg"))
    for k in names:
        cells = []
        tot = ok = 0
        for ang in ("0度", "45度", "90度"):
            v = stats[k].get(ang, [])
            o = sum(v)
            cells.append("%2d/%2d" % (o, len(v)))
            tot += o; ok += len(v)
        print("%-9s %-14s %-14s %-14s  ALL %2d/%2d" % (k, cells[0], cells[1], cells[2], tot, ok))


if __name__ == "__main__":
    main()
