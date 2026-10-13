"""The ch0/ch2 heat-maps only help if used as a *fallback*, not as a max.

Naive "per-frame best of 3 channels" corrupts the trajectory (63.74 vs 70.20).
Here we keep the official ch1 point whenever it exists and only borrow a point
from ch0/ch2 when
   * the official channel has no detection at that frame, and
   * the borrowed confidence is >= CONF_MIN, and
   * the borrowed position is within D px of the straight line between the
     nearest official detections before/after it (a gap is only filled when
     the recovered point lands where the ball can plausibly be).

Run:  python C_tools/probes/ch3_conservative.py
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

import ch3_full as C3                                           # noqa: E402

CH3 = C3.load_ch3()

import c_replay as R                                            # noqa: E402
_A_CACHE = R.load_cache()          # the official ch1-only decode (ground truth for the pipeline)


def _official_ch1(vid):
    """frame -> (conf, x, y) for the official ch1 decode (conf >= 0.7)."""
    pts = {}
    for r in _A_CACHE[vid]["recs"]:
        if not r.get("none"):
            pts[r["fid"] - 1] = r          # cache fid = frame + 1
    return pts


def recs_official_and_borrowed(vid, conf_min=0.85, dmax=60.0):
    """Return (recs, borrowed) with conservative gap filling.

    Official ch1 points are kept verbatim; a point is borrowed from ch0/ch2
    only where ch1 has nothing at all.
    """
    frames = CH3[vid]
    fids = sorted(frames)
    ch1_pts = _official_ch1(vid)
    official_frames = sorted(ch1_pts)
    out = []
    borrowed = []
    for f in fids:
        r = frames[f]
        keep = ch1_pts.get(f)
        if keep is None:
            # borrow: nearest official detections on both sides
            lo = [g for g in official_frames if g < f]
            hi = [g for g in official_frames if g > f]
            if lo and hi and r["x"] is not None and r["conf"] >= conf_min and r["ch"] != 1:
                fl, fh = lo[-1], hi[0]
                a = ch1_pts[fl]
                b = ch1_pts[fh]
                t = (f - fl) / float(fh - fl)
                px = a["x"] + (b["x"] - a["x"]) * t
                py = a["y"] + (b["y"] - a["y"]) * t
                if math.hypot(r["x"] - px, r["y"] - py) <= dmax:
                    keep = {"conf": r["conf"], "x": r["x"], "y": r["y"]}
                    borrowed.append((vid, f, r["ch"], r["conf"],
                                     math.hypot(r["x"] - px, r["y"] - py)))
        if keep is None:
            out.append({"fid": r["fid"], "none": 1})
        else:
            out.append({"fid": r["fid"], "x": keep["x"], "y": keep["y"], "conf": keep["conf"]})
    return out, borrowed


def build_preds(conf_min, dmax):
    import c_replay as R
    import eval_off as E
    from bounce_detector import BounceDetector
    det = BounceDetector()
    out = {}
    n_borrow = 0
    for vid in sorted(CH3):
        recs, borrowed = recs_official_and_borrowed(vid, conf_min, dmax)
        n_borrow += len(borrowed)
        base = R.official_rule(recs)
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        a = E.ANGLE[vid]
        boxes = E.BOXES[vid]["boxes"]
        ex = det.extra_events(traj, base, angle=a, image_height=1080)
        merged = sorted(list(base) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=a, image_width=1920)
        final = []
        for e in kept:
            fid = int(e["frame_id"])
            b = boxes[fid] if 0 <= fid < len(boxes) else None
            if b is not None and not (b[0] - 50 <= e["x"] <= b[2]
                                      and b[1] - 50 <= e["y"] <= b[3]):
                continue
            final.append(e)
        out[vid] = final
    return out, n_borrow


def rep(label, preds, n=None):
    r = C3.evaluate(preds)
    print("%-30s score=%6.3f  tp/fp/fn=%2d/%d/%2d   %s%s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"],
             " ".join("%s:%.3f" % (a, r["per"][a]["f1"]) for a in sorted(r["per"])),
             "" if n is None else "   borrowed=%d" % n))


if __name__ == "__main__":
    for conf_min, dmax in [(0.85, 60.0), (0.90, 60.0), (0.85, 30.0),
                           (0.90, 30.0), (0.95, 60.0)]:
        p, n = build_preds(conf_min, dmax)
        rep("conf>=%.2f dmax=%.0f" % (conf_min, dmax), p, n)
