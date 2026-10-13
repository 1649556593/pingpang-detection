"""Pick the STRONGEST kink inside the min-gap window instead of the first one.

Diagnosis (v000038, 45deg):
    fid=142 (frame 141)  kink = -31.80   pos (621.0, 542.1)   dist to GT = 66px
    fid=143 (frame 142)  kink = -32.13   pos (579.0, 576.3)   dist to GT = 13px  <-- GT
    fid=147 (frame 146)  kink = -34.66   (the official y-maximum event)
The repo's patch pass walks left to right and consumes the min-gap budget with
the FIRST candidate, so it keeps frame 141 and drops frame 142 -- only 1 frame
apart in time but 60px apart on the table.

This probe re-implements the patch's main kink pass with a `select` option
("first" reproduces the repo, "best" takes the max |kink| of the window) and
sweeps the 45deg confidence gate, then scores end to end.

Run:  python C_tools/probes/best_kink_probe.py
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
import sys

sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector, kink_value, _speed_ratio   # noqa: E402

CACHE = E.load_cache()
BASE = E.load_baseline_pred()
TRAJ = {vid: E._traj(vid) for vid in CACHE}

# the official+cached patch cfg uses "cache_scale" style detection points;
# 0.75 here matches eval_off (which keeps conf >= 0.75) and the official CONF_TH
CONF_SEEN = 0.75


def _g(o, k):
    return o[k] if isinstance(o, dict) else getattr(o, k)


def kink_pass(traj, existing, det, angle, select="best", conf_min=None,
              min_gap=None, merge_dt=None, merge_dist=None, max_ratio=None):
    thr = det.threshold_for(angle, 1080)
    min_gap = int(det.cfg["min_gap"] if min_gap is None else min_gap)
    merge_dt = int(det.cfg["merge_dt"] if merge_dt is None else merge_dt)
    merge_dist = float(det.cfg["merge_dist"] if merge_dist is None else merge_dist)
    shift = int(det.cfg["frame_offset"])
    if conf_min is None:
        conf_min = det.conf_min_for(angle)
    if max_ratio is None:
        max_ratio = float(det.cfg.get("max_speed_ratio") or 0.0)

    taken = [(float(_g(e, "frame_id")), float(_g(e, "x")), float(_g(e, "y"))) for e in existing]
    added = []
    last_hit = -10_000
    j = 1
    while j < len(traj) - 1:
        fid = traj[j][0]
        if fid - last_hit < min_gap:
            j += 1
            continue
        # collect every kink candidate inside this min-gap window
        cands = []
        k = j
        while k < len(traj) - 1 and traj[k][0] - traj[j][0] < min_gap:
            if kink_value(traj, k) <= -thr:
                # a candidate already covered by an existing landing must not
                # consume the window budget (the repo pass lets it, which wastes
                # the whole window on a duplicate)
                of = max(0, traj[k][0] + shift)
                dup = any(abs(of - f) <= merge_dt
                          and math.hypot(traj[k][1] - px, traj[k][2] - py) <= merge_dist
                          for f, px, py in taken)
                if not dup:
                    cands.append(k)
            k += 1
        if not cands:
            j += 1
            continue
        if select == "first":
            pick = cands[0]
        else:
            pick = max(cands, key=lambda q: abs(kink_value(traj, q)))
        last_hit = traj[pick][0]
        out_fid = max(0, traj[pick][0] + shift)
        x, y = traj[pick][1], traj[pick][2]
        merge_bad = any(abs(out_fid - f) <= merge_dt
                        and math.hypot(x - px, y - py) <= merge_dist
                        for f, px, py in taken)
        conf_ok = float(traj[pick][3]) >= conf_min
        ratio_ok = True
        if max_ratio > 0:
            r = _speed_ratio(traj, pick)
            ratio_ok = not (r is not None and r > max_ratio)
        if not merge_bad and conf_ok and ratio_ok:
            added.append({"frame_id": out_fid, "x": x, "y": y,
                          "fid": traj[pick][0], "conf": float(traj[pick][3])})
            taken.append((float(out_fid), float(x), float(y)))
        j = pick + 1
    return added


def run(select="best", conf_override=None, use_repo_patch=True):
    det = BounceDetector()
    out = {}
    for vid in sorted(CACHE):
        a = E.ANGLE[vid]
        traj = TRAJ[vid]
        boxes = E.BOXES[vid]["boxes"]
        ev = list(BASE.get(vid, []))
        if use_repo_patch:
            ev += det.extra_events(traj, ev, angle=a, image_height=1080)
        if select:
            ev += kink_pass(traj, BASE.get(vid, []), det, a,
                            select=select, conf_min=conf_override)
        merged = sorted(ev, key=lambda e: e["frame_id"])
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
    return out


def rep(label, preds):
    r = E.evaluate(preds=preds)
    print("%-40s score=%6.3f  tp/fp/fn=%2d/%d/%2d   %s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"],
             " ".join("%s:%.3f" % (a, r["per"][a]["f1"]) for a in sorted(r["per"]))))
    return r


if __name__ == "__main__":
    ref = rep("repo patch only (CLEAN reference)", run(use_repo_patch=True, select=None))
    for select in ("first", "best"):
        for cm in (0.86, 0.80, 0.75):
            r = rep("select=%s conf=%.2f (+repo patch)" % (select, cm),
                    run(select=select, conf_override=cm))
            print("        delta vs reference: %+.3f" % (r["score"] - ref["score"]))
    print()
    for select in ("first", "best"):
        for cm in (0.86, 0.80, 0.75):
            rep("select=%s conf=%.2f (patch REPLACED)" % (select, cm),
                run(select=select, conf_override=cm, use_repo_patch=False))
