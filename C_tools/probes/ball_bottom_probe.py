"""Direction A, measurable form: is the touch frame the extremum of the ball's
BOTTOM edge (y + a*r) instead of the ball's centre (y)?

`r` (apparent ball radius, original pixels) comes from A's scale cache
(A_tools/cache/pingpang_val_scale, field r_orig).

For every GT point we compare the frame offset of
    argmax_t ( y(t) + a * r(t) )
against the GT frame, for a in {0, 0.5, 1.0, 1.5, 2.0}.  a = 0 is the
current rule.  If a > 0 systematically aligns better (especially for the
45deg / 90deg views), the physical criterion "the ball's bottom touches the
table" is the right model and worth porting.

Run:  python C_tools/probes/ball_bottom_probe.py
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import sys
from pathlib import Path

sys.path.insert(0, str(_HERE))

import eval_off as E                                            # noqa: E402

SCALE_DIR = (_HERE.parent.parent / "A_tools" / "cache" / "pingpang_val_scale")


def load_scale():
    out = {}
    for p in sorted(SCALE_DIR.glob("*.jsonl")):
        with p.open(encoding="utf-8-sig") as f:
            head = json.loads(f.readline())
            recs = [json.loads(l) for l in f if l.strip()]
        out[head["video_id"]] = {r["fid"]: r for r in recs}
    return out


SCALE = load_scale()


def traj_with_r(vid):
    """[(fid, x, y, conf, r)] for conf >= 0.75, fid = frame + 1."""
    base = E.load_cache()[vid]["recs"]
    sc = SCALE.get(vid, {})
    out = []
    for r in base:
        if r.get("none") or float(r.get("conf", 0)) < 0.75:
            continue
        rr = sc.get(r["fid"], {})
        rad = float(rr.get("r_orig") or 0.0)
        out.append((r["fid"], r["x"], r["y"], r["conf"], rad))
    return out


def extremum(traj, a):
    vals = [t[2] + a * t[4] for t in traj]
    best, bi = None, None
    for j in range(1, len(traj) - 1):
        if vals[j] > vals[j - 1] and vals[j] >= vals[j + 1]:
            if best is None or vals[j] > best:
                best, bi = vals[j], j
    return None


def extrema(traj, a):
    vals = [t[2] + a * t[4] for t in traj]
    out = []
    for j in range(1, len(traj) - 1):
        if vals[j] > vals[j - 1] and vals[j] >= vals[j + 1]:
            out.append((traj[j][0] - 1, vals[j]))
    return out


def main():
    a_values = [0.0, 0.5, 1.0, 1.5, 2.0]
    stats = {a: {} for a in a_values}
    detail = {}
    for vid in sorted(E.load_cache()):
        ang = E.ANGLE[vid]
        traj = traj_with_r(vid)
        for a in a_values:
            ex = extrema(traj, a)
            if not ex:
                continue
            for g in E.GT.get(vid, []):
                f = g["frame_id"]
                e = min(ex, key=lambda t: abs(t[0] - f))
                d = e[0] - f
                stats[a].setdefault(ang, []).append(d)
                if a in (0.0, 1.0) and abs(d) > 1:
                    detail.setdefault((vid, f), {})[a] = (e[0], d)
    for a in a_values:
        print("a = %.1f" % a)
        tot_n = tot_ok = 0
        for ang in sorted(stats[a]):
            offs = stats[a][ang]
            ok = sum(1 for o in offs if abs(o) <= 1)
            tot_n += len(offs); tot_ok += ok
            print("   %-5s within +-1: %2d/%2d   median=%+d"
                  % (ang, ok, len(offs), sorted(offs)[len(offs) // 2]))
        print("   ALL   within +-1: %2d/%2d" % (tot_ok, tot_n))
    print()
    print("GT points still >1 frame off, a=0 vs a=1 (frame, offset):")
    for (vid, f), d in sorted(detail.items()):
        z = d.get(0.0)
        o = d.get(1.0)
        print("   %-9s f=%3d   a=0: ext=%s off=%s | a=1: ext=%s off=%s"
              % (vid, f, z[0] if z else "-", z[1] if z else "-",
                 o[0] if o else "-", o[1] if o else "-"))


if __name__ == "__main__":
    main()
