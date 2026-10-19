"""Local ORT-GPU Solution for validation only. Not part of submission."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from participant.ball_detector import BallDetector
from participant.solution import Solution as _Base


class Solution(_Base):
    def prepare(self, context) -> None:
        os.environ["PINGPANG_BACKEND"] = "cpu"
        super().prepare(context)

        from A_tools.ort_backend import make_session

        root = Path(__file__).resolve().parent.parent
        onnx_path = root / "pingpang" / "participant" / "weights" / "ball.onnx"
        sess = make_session(onnx_path, device=os.environ.get("PP_DEVICE", "cuda"))
        iname = sess.get_inputs()[0].name

        def infer(x_np):
            return sess.run(None, {iname: np.ascontiguousarray(x_np, dtype=np.float32)})[0]

        self.det = BallDetector(infer, onnx_path)
        self.det.detect(np.zeros((288, 512, 3), np.uint8), 512, 288)
        context.info["backend"] = "ort_gpu:" + sess.get_providers()[0]
        print("推理后端：" + context.info["backend"])
