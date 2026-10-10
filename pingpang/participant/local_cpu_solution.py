"""本地 CPU 开发用 Solution：把官方参考实现的 TensorRT 后端换成 ONNX Runtime。

背景（为什么需要这个文件）：
    官方参考实现 `participant/solution.py` 的 `prepare()` 里**无条件**调用
    `core.trt.load_or_build()`，而 `core/trt.py` 会 `import tensorrt` 并需要
    torch/CUDA。本机是 Windows + RTX 5060(sm_120)，没有也无法装 cu118 版
    torch/tensorrt，因此**官方参考实现无法在本地运行**。

    本文件不改动官方参考实现，只继承它并覆写 `prepare()`：
        TRT engine 构建  →  onnxruntime CPU InferenceSession
    其余落点算法（process_frame / reset / finish_video / _emit）**完全继承**，
    保证本地跑出来的行为与官方参考实现一致，只是推理后端不同。

用法（在 pingpang/ 目录下执行）：
    python run.py --input public_data --output ../out/local_cpu \
        --solution participant.local_cpu_solution:Solution --decoder cpu

注意：
    1. 本文件仅供本地验证"框架能端到端跑通"，其 CPU 数字**不得**作为提交依据；
    2. 正式提交仍使用 `participant/solution.py`（TRT 后端），本文件不参与评测；
    3. 放在 participant/ 下是为了复用参考实现的相对 import（.base_solution 等）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.types import RunContext

from .ball_detector import BallDetector
from .solution import Solution as _TrtSolution


class _OrtModel:
    """最小 ONNX Runtime 封装：接口与 core.trt.TrtModel 一致（只有 .infer）。"""

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        # 注意：不要设 intra_op_num_threads。实测本机默认线程最快（约 117 ms/帧），
        # 显式设 8/16/24 线程反而慢 5~14 倍（线程过度订阅）。
        so.log_severity_level = 3
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in avail]
        self._sess = ort.InferenceSession(str(onnx_path), so, providers=providers)
        self._in = self._sess.get_inputs()[0].name
        self.backend = f"onnxruntime_{self._sess.get_providers()[0]}"

    def infer(self, x_np: np.ndarray) -> np.ndarray:
        if not x_np.flags["C_CONTIGUOUS"]:
            x_np = np.ascontiguousarray(x_np)
        return self._sess.run(None, {self._in: x_np.astype(np.float32, copy=False)})[0]


class Solution(_TrtSolution):
    """与官方参考实现算法完全一致，仅把模型后端从 TensorRT 换成 ONNX Runtime。"""

    def prepare(self, context: RunContext) -> None:
        onnx_path = Path(__file__).resolve().parent / "weights" / "ball.onnx"
        assert onnx_path.exists(), f"缺少权重: {onnx_path}"

        model = _OrtModel(onnx_path)

        self.det = BallDetector(model.infer, onnx_path)

        # warmup：吃掉 ORT 首次的图优化/内存池开销，避免算进第一段视频
        self.det.detect(np.zeros((288, 512, 3), np.uint8), 512, 288)

        context.info["backend"] = model.backend

        self.traj: list[tuple[int, float, float, float]] = []
        self.last_emit = -10_000
