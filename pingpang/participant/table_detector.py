"""Optional single-frame table detector using the trained YOLOv8n ONNX weight.

This module is independent of the landing pipeline. A detected bounding rectangle
is not by itself a reliable landing filter, so Solution does not call it yet.
"""

from pathlib import Path

import cv2
import numpy as np


class TableDetector:
    def __init__(self, weight_path=None, confidence=0.25):
        import onnxruntime as ort

        path = Path(weight_path) if weight_path else Path(__file__).parent / "weights" / "table_detector_yolov8n.onnx"
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.confidence = float(confidence)

    def detect(self, frame_rgb):
        """Return the best table box as x1/y1/x2/y2/conf, or None."""
        h, w = frame_rgb.shape[:2]
        scale = min(640 / w, 640 / h)
        rw, rh = round(w * scale), round(h * scale)
        px, py = (640 - rw) // 2, (640 - rh) // 2
        image = np.full((640, 640, 3), 114, dtype=np.uint8)
        image[py:py + rh, px:px + rw] = cv2.resize(frame_rgb, (rw, rh))
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None] / 255.0, dtype=np.float32)
        output = self.session.run(None, {self.input_name: tensor})[0][0]
        idx = int(np.argmax(output[4]))
        conf = float(output[4, idx])
        if conf < self.confidence:
            return None
        cx, cy, bw, bh = output[:4, idx]
        return {
            "x1": float(np.clip((cx - bw / 2 - px) / scale, 0, w)),
            "y1": float(np.clip((cy - bh / 2 - py) / scale, 0, h)),
            "x2": float(np.clip((cx + bw / 2 - px) / scale, 0, w)),
            "y2": float(np.clip((cy + bh / 2 - py) / scale, 0, h)),
            "conf": conf,
        }
