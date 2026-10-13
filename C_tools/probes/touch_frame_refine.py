"""Direction A, usable form: keep the event *set* identical, but move each
event's reported frame to the "fastest image descent" vertex that precedes the
y-extremum (within a bounded, contiguous window).

Motivation (measured, see touch_signature.py): the y-extremum sits on the GT
touch frame in 72/92 cases, the max-|dy| vertex in 80/92.

Only the post-processing stage is changed:
   events -> (existing C filter chain) -> frame refine -> table box -> output
Also tested: refine *before* the filter chain (frame_refine_first=True), which
changes the kink values the filters see.

Run:  python C_tools/probes/touch_frame_refine.py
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
from bounce_detector import BounceDetector                      # noqa: E402

CACHE = E.load_cache()
BASE = E.load_baseline_pred()
TRAJ = {vid: E._traj(vid) for vid in CACHE}
COLLAPSE = 1.0


def refine_frame(traj, frame_id, look=6, min_dy=1.0, max_step=2):
    """Move `frame_id` back to the max-dy vertex of the current descent."""
    shift = -1                       # cfg["frame_offset"]
    idx = {t[0]: i for i, t in enumerate(traj)}
    k = idx.get(frame_id - shift)
    if k is None or k < 2:
        return frame_id, None
    # only when the descent rate COLLAPSED at the extremum: dy(k) is small
    # compared with the fastest descent in the look-back window.
    dy_k = traj[k][2] - traj[k - 1][2]
    peak_j, peak_dy = None, 0.0
    j = k
    while j - 1 >= 1 and (traj[j][0] - traj[j - 1][0]) <= max_step and (traj[k][0] - traj[j - 1][0]) <= look:
        dy = traj[j][2] - traj[j - 1][2]
        if dy > peak_dy:
            peak_dy, peak_j = dy, j
        j -= 1
    if peak_j is None or peak_j == k:
        return frame_id, None
    if peak_dy < min_dy or dy_k > COLLAPSE * peak_dy:
        return frame_id, None              # no collapse -> keep the extremum frame
    best_j, best_dy = k, None
    j = k
    while j - 1 >= 1 and (traj[j][0] - traj[j - 1][0]) <= max_step and (traj[k][0] - traj[j - 1][0]) <= look:
        dy = traj[j][2] - traj[j - 1][2]
        if dy > min_dy and (best_dy is None or dy > best_dy):
            best_dy, best_j = dy, j
        j -= 1
    if best_j == k:
        return frame_id, None
    return traj[best_j][0] - 1, best_j


def run(look=6, refine_first=False, min_dy=1.0):
    det = BounceDetector()
    out = {}
    moved = 0
    for vid in sorted(CACHE):
        a = E.ANGLE[vid]
        traj = TRAJ[vid]
        boxes = E.BOXES[vid]["boxes"]
        ex = det.extra_events(traj, BASE.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])

        def apply_refine(evs):
            nonlocal moved
            res = []
            for e in evs:
                nf, j = refine_frame(traj, int(e["frame_id"]), look=look, min_dy=min_dy)
                if nf != int(e["frame_id"]):
                    moved += 1
                    e = dict(e)
                    e["frame_id"] = nf
                    e["x"], e["y"] = traj[j][1], traj[j][2]
                res.append(e)
            return res

        if refine_first:
            merged = apply_refine(merged)
        kept = det.filter_events(merged, traj, angle=a, image_width=1920)
        if not refine_first:
            kept = apply_refine(kept)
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
    return out, moved


def rep(label, preds, moved=None):
    r = E.evaluate(preds=preds)
    print("%-34s score=%6.3f  tp/fp/fn=%2d/%d/%2d   %s%s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"],
             " ".join("%s:%.3f" % (a, r["per"][a]["f1"]) for a in sorted(r["per"])),
             "" if moved is None else "  reframed=%d" % moved))
    return r


if __name__ == "__main__":
    p, m = run(look=0)
    rep("baseline (look=0)", p, m)
    for look in (3, 5, 6, 8, 12):
        p, m = run(look=look)
        rep("refine look=%d (after filter)" % look, p, m)
    for look in (5, 8):
        p, m = run(look=look, refine_first=True)
        rep("refine look=%d (BEFORE filter)" % look, p, m)
