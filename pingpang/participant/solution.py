"""官方参考实现：球检测 + 落点启发式（接入样例，非精度基线）。

**参赛者直接改本文件（participant/ 就是你的代码区）**——本文件实现 run.py 调用的
四个生命周期方法（prepare/reset/process_frame/finish_video），TRT 转换在 prepare
里直接写明，落点判定算法在本类内部。

落点启发式：图像 y 向下为正，"下落转上升"= 球心 y 的局部极大值。每帧重扫已积累
轨迹（短片 O(n) 可忽略），配下落/反弹最小幅度门控；MIN_GAP 帧内只出一个；
尾帧在 finish_video 降级判定。参数在 public 验证集上粗调过（见 README 基线）。
"""


"""乒乓球检测与落点判断：支持 CPU 调试和 TensorRT GPU 推理。"""


import os
from pathlib import Path

import numpy as np

from core.types import Landing, RunContext, VideoMeta

from .base_solution import BaseSolution
from .ball_detector import BallDetector
from .bounce_detector import BounceDetector


# 保留官方原来的落点判断参数
MIN_GAP = 10
CONF_TH = 0.75
FALL_AMP = 2.0
RISE_AMP = 1.0


class Solution(BaseSolution):

    def prepare(self, context: RunContext) -> None:

        # 1. 找到官方 ONNX 权重
        onnx_path = (
            Path(__file__).resolve().parent
            / "weights"
            / "ball.onnx"
        )

        assert onnx_path.exists(), f"缺少权重: {onnx_path}"

        # 2. 读取环境变量，决定使用 CPU 还是 TensorRT
        # 默认使用 trt，保持比赛原有运行方式
        backend = os.environ.get(
            "PINGPANG_BACKEND", "trt"
        ).strip().lower()

        if backend == "cpu":

            # 3A. CPU 模式：使用 ONNX Runtime
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"]
            )

            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name

            # 定义 CPU 推理函数
            def infer_cpu(x_np):
                x_np = np.ascontiguousarray(
                    x_np, dtype=np.float32
                )

                outputs = session.run(
                    [output_name],
                    {input_name: x_np}
                )

                return outputs[0]

            infer_fn = infer_cpu

            context.info["backend"] = "onnxruntime_cpu"

            print("当前推理模式：ONNX Runtime CPU")

        elif backend == "trt":

            # 3B. GPU 模式：保留官方 TensorRT 实现
            from core.trt import load_or_build

            trt_cache = (
                Path(context.output_dir) / "trt_cache"
            )

            model, how = load_or_build(
                onnx_path,
                trt_cache,
                input_name="input",
                shape=(1, 9, 288, 512),
                log=print
            )

            infer_fn = model.infer

            context.info["backend"] = f"tensorrt_{how}"

            print("当前推理模式：TensorRT GPU")

        else:
            raise ValueError(
                f"不支持的推理模式: {backend}"
            )

        # 4. 将推理函数交给 BallDetector
        self.det = BallDetector(
            infer_fn,
            onnx_path
        )

        # 5. 预热模型
        self.det.detect(
            np.zeros((288, 512, 3), np.uint8),
            512,
            288
        )

        # 6. 初始化轨迹和落点状态
        self.traj: list[
            tuple[int, float, float, float]
        ] = []

        self.last_emit = -10_000

        # 7. 触台补丁 + 视角专属过滤（成员 C）
        #    事件先"扣住"，到 finish_video 统一过滤后一次性返回：
        #    因为 core/runner.py 是**逐帧写出**的，官方事件一旦在 process_frame
        #    里返回就进文件了，之后无法再删。详见 bounce_detector.py 的说明。
        self.bounce = BounceDetector()
        self._held: list[Landing] = []

    def reset(self, video_meta: VideoMeta) -> None:
        self.det.reset()
        self.traj = []
        self.last_emit = -10_000
        self._held = []

    def process_frame(
        self, frame_rgb, frame_meta
    ) -> list[Landing]:

        fid = frame_meta["frame_id"]

        det = self.det.detect(
            frame_rgb,
            frame_meta["width"],
            frame_meta["height"]
        )

        if det and det["conf"] >= CONF_TH:
            self.traj.append(
                (
                    fid,
                    det["x"],
                    det["y"],
                    det["conf"]
                )
            )

        self._held.extend(self._emit(need_future=2))
        return []

    def finish_video(
        self, video_meta: VideoMeta
    ) -> list[Landing]:

        self._held.extend(self._emit(need_future=1))

        angle = getattr(video_meta, "angle", None)
        extra = self.bounce.extra_events(
            self.traj,
            list(self._held),
            angle=angle,
            image_height=getattr(video_meta, "height", None),
        )
        merged = sorted(
            list(self._held) + list(extra),
            key=lambda e: int(
                e["frame_id"] if isinstance(e, dict) else e.frame_id
            ),
        )
        kept = self.bounce.filter_events(
            merged,
            self.traj,
            angle=angle,
            image_width=getattr(video_meta, "width", None),
        )
        return [
            e if isinstance(e, Landing)
            else Landing(
                frame_id=int(e["frame_id"]),
                x=float(e["x"]),
                y=float(e["y"]),
            )
            for e in kept
        ]

    def _emit(self, need_future: int) -> list[Landing]:

        out: list[Landing] = []
        n = len(self.traj)

        for j in range(1, n - need_future):

            fid, x, y, conf = self.traj[j]

            if fid - self.last_emit < MIN_GAP:
                continue

            prev_y = self.traj[j - 1][2]
            next_y = self.traj[j + 1][2]

            if (
                y > prev_y
                and y >= next_y
                and (y - prev_y) >= FALL_AMP
                and (y - next_y) >= RISE_AMP
            ):

                out.append(
                    Landing(
                        frame_id=max(0, fid - 1),
                        x=x,
                        y=y
                    )
                )

                self.last_emit = fid

        return out
