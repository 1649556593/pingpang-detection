"""Full 3-channel re-decode of the 15 public videos + score impact.

The official decoder reads only `heat[1]` (middle frame of the 3-frame stack).
Each call also carries the heat-map of the previous and the next frame
(`heat[0]` / `heat[2]`), so for every real frame we get up to THREE independent
heat-maps at zero extra inference cost.  This script

  1. runs the real ONNX model once over all 15 videos (CPU, ~5 min),
     recording per real frame the best of {ch0, ch1, ch2} (max conf + its
     weighted centroid), normalised into the "fid = frame + 1" slot so the
     official _emit replay works unchanged;
  2. caches that to ch3_cache.jsonl (re-runs read the cache);
  3. replays the official rule + the current C patch/filter chain on top and
     prints the per-angle score, so the delta vs 70.20 is measured, not guessed.

Run:  python C_tools/probes/ch3_full.py            (use cache)
      python C_tools/probes/ch3_full.py --rebuild  (re-run model)
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = _HERE.parent.parent
CACHE_OUT = (_HERE / "ch3_cache.jsonl")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pingpang"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(REPO / "C_tools"))

from participant.ball_detector import BallDetector, IN_W, IN_H   # noqa: E402

ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"
MANIFEST = REPO / "pingpang" / "public_data" / "manifest.json"


def best_centroid(h):
    """(288,512) heat -> (conf, cx, cy) in 288x512 grid, or (max, None, None)."""
    mx = float(h.max())
    mask = h > 0.7
    if not mask.any():
        return mx, None, None
    ys, xs = np.nonzero(mask)
    w = h[ys, xs].astype(np.float64)
    tot = w.sum()
    return mx, float((xs * w).sum() / tot), float((ys * w).sum() / tot)


def build():
    import onnxruntime as ort
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))["videos"]
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    last = {}

    def infer(x):
        o = sess.run(None, {iname: np.ascontiguousarray(x, dtype=np.float32)})[0]
        last["o"] = o
        return o

    det = BallDetector(infer, ONNX)
    rows = []
    for v in man:
        vid = v["video_id"]
        path = REPO / "pingpang" / "public_data" / v["path"]
        cap = cv2.VideoCapture(str(path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        det.reset()
        per_frame = {}          # real frame -> (conf, x_px, y_px, which_ch)
        k = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det.detect(rgb, w, h)
            o = last["o"][0]
            for c in range(3):
                f = k - (2 - c)
                if f < 0:
                    continue
                conf, cx, cy = best_centroid(o[c])
                if cx is None:
                    cur = per_frame.get(f)
                    if cur is None:
                        per_frame[f] = (conf, None, None, c)
                    continue
                old = per_frame.get(f)
                if old is None or conf > old[0]:
                    per_frame[f] = (conf, cx * w / IN_W, cy * h / IN_H, c)
            k += 1
        cap.release()
        for f in sorted(per_frame):
            conf, x, y, c = per_frame[f]
            rows.append({"video_id": vid, "frame": f, "fid": f + 1,
                         "conf": round(conf, 4),
                         "x": None if x is None else round(x, 2),
                         "y": None if y is None else round(y, 2),
                         "ch": c})
        print("  built %s: %d frames" % (vid, k), flush=True)
    with CACHE_OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote %s (%d rows)" % (CACHE_OUT, len(rows)))


def load_ch3():
    per: dict[str, dict[int, dict]] = {}
    for line in CACHE_OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            per.setdefault(r["video_id"], {})[r["frame"]] = r
    return per


def recs_from_ch3(frames):
    """Normalise to the official cache layout: one row per call fid=frame+1."""
    out = []
    for f in sorted(frames):
        r = frames[f]
        if r["x"] is None or r["conf"] < 0.7:
            out.append({"fid": r["fid"], "none": 1})
        else:
            out.append({"fid": r["fid"], "x": r["x"], "y": r["y"], "conf": r["conf"]})
    return out


def evaluate(preds):
    import eval_off as E
    return E.evaluate(preds=preds)


def run_pipeline(ch3, use_ch1_only=False):
    import c_replay as R
    import eval_off as E
    from bounce_detector import BounceDetector
    det = BounceDetector()
    out = {}
    for vid in sorted(ch3):
        a = E.ANGLE[vid]
        recs = recs_from_ch3(ch3[vid])
        if use_ch1_only:
            recs = [r for r in recs]
        base = R.official_rule(recs)
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        boxes = E.BOXES[vid]["boxes"]
        ex = det.extra_events(traj, base, angle=a, image_height=1080)
        merged = sorted(list(base) + list(ex), key=lambda e: e["frame_id"])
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
    return out


def report(label, preds):
    r = evaluate(preds)
    print("%-22s score=%6.3f  tp/fp/fn=%2d/%d/%2d   %s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"],
             " ".join("%s:%.3f" % (a, r["per"][a]["f1"]) for a in sorted(r["per"]))))


if __name__ == "__main__":
    if "--rebuild" in sys.argv or not CACHE_OUT.exists():
        build()
    ch3 = load_ch3()
    n_frames = sum(len(v) for v in ch3.values())
    n_rec = sum(1 for v in ch3.values() for f in v.values() if f["x"] is not None and f["conf"] >= 0.7)
    print("ch3 frames=%d, frames with a >=0.7 detection in SOME channel=%d" % (n_frames, n_rec))
    from collections import Counter
    print("which channel supplied the best:", dict(Counter(f["ch"] for v in ch3.values()
                                                           for f in v.values() if f["x"] is not None)))
    preds = run_pipeline(ch3)
    report("3-channel max", preds)
