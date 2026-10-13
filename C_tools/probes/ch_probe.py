"""Probe: can the 3 output channels of the ball model recover missed frames?

The framework's decoder (`BallDetector.detect`) only reads `heat[1]` (the
middle frame of the 3-frame stack).  The ONNX output actually carries one
heat-map per stacked frame, so the heat-map of the *same* real frame is also
available as ch2 of the previous call and ch0 of the next call -- at zero
extra inference cost.

This script runs the real ONNX model on a few videos and prints, for every
frame, the max response of all three channels at the frame of interest, so we
can see whether a frame that ch1 scores < 0.7 is scored > 0.7 by ch0/ch2.

Run:  $env:PINGPANG_BACKEND="cpu"; python C_tools/probes/ch_probe.py
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pingpang"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from participant.ball_detector import BallDetector, IN_W, IN_H   # noqa: E402

ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"
MANIFEST = REPO / "pingpang" / "public_data" / "manifest.json"

CASES = {
    "v000028": 45,          # GT frames 26/35 area; detections missing around 32-34
    "v000106": 175,         # GT frames 7 and 158
}


def video_path(vid):
    import json
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for v in man["videos"]:
        if v["video_id"] == vid:
            return REPO / "pingpang" / "public_data" / v["path"]
    raise KeyError(vid)


def decode_all(heat):
    """heat: (3,288,512). Return per-channel (conf, x, y) in ORIGINAL pixels."""
    out = []
    for c in range(heat.shape[0]):
        h = heat[c]
        mx = float(h.max())
        mask = h > 0.7
        if not mask.any():
            out.append((mx, None, None))
            continue
        ys, xs = np.nonzero(mask)
        w = h[ys, xs].astype(np.float64)
        tot = w.sum()
        out.append((mx, float((xs * w).sum() / tot), float((ys * w).sum() / tot)))
    return out


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    last = {}

    def infer(x):
        o = sess.run(None, {iname: np.ascontiguousarray(x, dtype=np.float32)})[0]
        last["o"] = o
        return o

    det = BallDetector(infer, ONNX)
    for vid, max_frames in CASES.items():
        p = video_path(vid)
        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        det.reset()
        print("=" * 78)
        print("%s  %dx%d  %s" % (vid, w, h, p.name))
        # ch of call k: 0=frame k-2, 1=frame k-1, 2=frame k
        per_frame = {}
        k = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det.detect(rgb, w, h)
            ch = decode_all(last["o"][0])
            for c in range(3):
                f = k - (2 - c)          # real frame this channel describes
                conf, cx, cy = ch[c]
                if f >= 0:
                    per_frame.setdefault(f, {})[c] = (conf, cx, cy)
            k += 1
            if k > max_frames:
                break
        cap.release()
        print("%6s | %-22s | %-22s | %-22s" % ("frame", "ch0 (oldest)", "ch1 (official)", "ch2 (newest)"))
        for f in sorted(per_frame):
            cells = []
            for c in range(3):
                v = per_frame[f].get(c)
                if v is None:
                    cells.append("   -")
                else:
                    conf, cx, cy = v
                    cells.append("%.2f%s" % (conf, "" if cx is None else "@%4.0f,%4.0f" % (
                        cx * w / IN_W, cy * h / IN_H)))
            print("%6d | %-22s | %-22s | %-22s" % (f, cells[0], cells[1], cells[2]))


if __name__ == "__main__":
    main()
