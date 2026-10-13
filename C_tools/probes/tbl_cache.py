"""Scratch: precompute the table-detector box for every frame of the 15 val videos.

Replicates exactly what pingpang/participant/solution.py does per frame:
    h, w = frame.shape[:2]
    scale = min(640/w, 640/h); rw, rh = round(w*scale), round(h*scale)
    frame_small = cv2.resize(frame, (rw, rh)); sx, sy = w/rw, h/rh
    box = TableDetector().detect(frame_small)   # coords in the small frame
    -> original coords = box * (sx, sy)
Output: C_tools/probes/table_boxes.json  {video_id: {"W":w,"H":h,"boxes":[...]}}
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

import av
import cv2
import numpy as np

REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO / "pingpang" / "participant"))
from table_detector import TableDetector  # noqa: E402

OUT = (_HERE / "table_boxes.json")


def main() -> int:
    man = json.loads((REPO / "pingpang" / "public_data" / "manifest.json").read_text(encoding="utf-8"))
    det = TableDetector()
    out: dict = {}
    for v in man["videos"]:
        vid = v["video_id"]
        path = REPO / "pingpang" / "public_data" / v["path"]
        boxes = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                rgb = frame.to_ndarray(format="rgb24")
                h, w = rgb.shape[:2]
                scale = min(640.0 / w, 640.0 / h)
                rw, rh = round(w * scale), round(h * scale)
                small = cv2.resize(rgb, (rw, rh))
                sx, sy = w / rw, h / rh
                b = det.detect(small)
                if b is None:
                    boxes.append(None)
                else:
                    boxes.append([b["x1"] * sx, b["y1"] * sy, b["x2"] * sx, b["y2"] * sy, b["conf"]])
        out[vid] = {"W": v["width"], "H": v["height"], "n": len(boxes), "boxes": boxes}
        nnone = sum(1 for b in boxes if b is None)
        print(f"{vid}: {len(boxes)} frames, no-box {nnone}", flush=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
