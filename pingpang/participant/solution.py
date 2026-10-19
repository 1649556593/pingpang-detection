"""官方参考实现：球检测 + 落点启发式（接入样例，非精度基线）。

**参赛者直接改本文件（participant/ 就是你的代码区）**——本文件实现 run.py 调用的
四个生命周期方法（prepare/reset/process_frame/finish_video），TRT 转换在 prepare
里直接写明，落点判定算法在本类内部。

落点启发式：图像 y 向下为正，"下落转上升"= 球心 y 的局部极大值。每帧重扫已积累
轨迹（短片 O(n) 可忽略），配下落/反弹最小幅度门控；MIN_GAP 帧内只出一个；
尾帧在 finish_video 降级判定。参数在 public 验证集上粗调过（见 README 基线）。
"""


"""乒乓球检测与落点判断：支持 CPU 调试和 TensorRT GPU 推理。"""


import math
import os
import logging
import re
from pathlib import Path

import cv2
import numpy as np

from core.types import Landing, RunContext, VideoMeta

from .base_solution import BaseSolution
from .ball_detector import BallDetector
from .bounce_detector import BounceDetector
from .table_detector import TableDetector
from .trajectory import TrajectoryBuilder, refine_event


LOGGER = logging.getLogger(__name__)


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
        #
        # 实验钩子（2026-10-14 加）：设 PINGPANG_C_CONFIG=<json 文件路径> 可覆盖落点判据的
        # 配置，用来在训练集上做"关掉某条规则"的 A/B，**不需要改代码**。不设时行为完全不变
        # （evaluation 默认不设，所以正式提交路径不受影响）。例：
        #   {"filters": {"reject_vx_reversal": true, "vx_reversal_min": 2.0,
        #                "zigzag": {"enabled": true},
        #                "by_angle": {"0": {"dx_max": 200.0, "env_span": 8,
        #                                   "env_kink_mult": 3.0, "fold_gap_after": 3},
        #                             "45": {}, "90": {}}}}        # ← 这组就是"关掉 0° env"
        _cfg_override = None
        _cfg_path = os.environ.get("PINGPANG_C_CONFIG")
        if _cfg_path:
            import json as _json
            # utf-8-sig：兼容记事本 / PowerShell Set-Content 写出来的带 BOM 的 JSON
            with open(_cfg_path, encoding="utf-8-sig") as _f:
                _cfg_override = _json.load(_f)
            context.info["c_config_override"] = _cfg_path
        self.bounce = BounceDetector(_cfg_override)
        self._held: list[Landing] = []
        self.table_detector = TableDetector()

        # 2026-10-18 A/B 改造（论文 arXiv:2509.18387）：
        #   A 的 BallDetector 现在额外给出 x_fine/y_fine（高斯亚像素中心）与
        #   blur_l/blur_theta（PCA 拖影属性）；B 的 TrajectoryBuilder 负责把这些点
        #   整理成按帧号索引的轨迹，并在事件帧用两侧二次拟合兜底位置。
        #   两者都**不改事件检测**，只精修最终落点坐标（低风险、可回退）。
        self._a_fine = os.environ.get("PP_A_FINE", "1") == "1"
        self._b_refine = os.environ.get("PP_B_REFINE", "1") == "1"
        context.info["a_fine"] = bool(self._a_fine)
        context.info["b_refine"] = bool(self._b_refine)

    def reset(self, video_meta: VideoMeta) -> None:
        self.det.reset()
        self.traj = []
        self.last_emit = -10_000
        self._held = []
        self._table_frames = {}
        self._px = 1.0          # 像素量纲阈值的缩放系数（每帧在 process_frame 里更新）

        # A 的亚像素/模糊属性按“处理帧号”存；B 的轨迹按同一套帧号建。
        # 注意：detect() 的 ch1 固有 1 帧滞后，事件帧 = fid-1，所以查表时用 event+1。
        self._fine: dict[int, tuple[float, float, float, float]] = {}
        self._tbuilder = TrajectoryBuilder(
            video_id=getattr(video_meta, "video_id", ""),
            n_frames=getattr(video_meta, "n_frames", None),
            img_height=float(getattr(video_meta, "height", 1080) or 1080),
        )
        self._b_result = None

        # 2026-10-15 加（成员 D 提出）：`angle` 解析不出数字时，0°/45°/90° 的专用规则会
        # **静默全部失效**、退回全局阈值——不报错、不崩溃，只是悄悄换了一套规则在跑。
        # 本机实测：公开集上"失去角度"会让总分从 70.513 掉到 67.276（−3.2 分）。
        # 这里只做**可见性**（不改任何行为）：真正跑的时候能立刻在日志里看到。
        angle = getattr(video_meta, "angle", None)
        if not re.findall(r"\d+", str(angle)):
            LOGGER.warning(
                "angle=%r 解析不出数字 ⇒ 0°/45°/90° 专用规则将全部失效、退回全局阈值"
                "（实测公开集 −3.2 分）。请确认评测入口传进来的 angle 字段格式。",
                angle,
            )

    def process_frame(
        self, frame_rgb, frame_meta
    ) -> list[Landing]:

        fid = frame_meta["frame_id"]

        # 只保存球台模型实际使用的缩小画面，供收尾时对落点做逐帧台面核验。
        # 模型只在最终候选帧运行，避免每帧做一次 YOLO 推理。
        h, w = frame_rgb.shape[:2]
        # 2026-10-14：像素量纲的阈值统一按"画面高度/1080"缩放的口子。
        #   1080p 输入上恒为 1.0 ⇒ 公开集行为逐字节不变（依据：
        #   C_tools/probes/res_stress.py 的分辨率压力测试）。
        self._px = (float(h) / 1080.0) if h else 1.0
        scale = min(640.0 / w, 640.0 / h)
        rw, rh = round(w * scale), round(h * scale)
        self._table_frames[fid] = (
            cv2.resize(frame_rgb, (rw, rh)), w / rw, h / rh
        )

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
            # A：记录本帧的亚像素中心 + 拖影属性（事件坐标精修用；不影响轨迹点）
            self._fine[fid] = (
                float(det.get("x_fine", det["x"])),
                float(det.get("y_fine", det["y"])),
                float(det.get("blur_l", 0.0)),
                float(det.get("blur_theta", 0.0)),
            )
            # B：同一批点进轨迹重建器（默认不插值，只做跳点/缺口/分段）
            self._tbuilder.add(fid, det["x"], det["y"], det["conf"],
                               det.get("blur_l"), det.get("blur_theta"))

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
            # 像素单位的过滤阈值要按分辨率缩放（720p/1080p 混跑时阈值必须同量纲）
            image_height=getattr(video_meta, "height", None),
        )
        events = [
            e if isinstance(e, Landing)
            else Landing(
                frame_id=int(e["frame_id"]),
                x=float(e["x"]),
                y=float(e["y"]),
            )
            for e in kept
        ]
        # 先做球台/缺帧过滤（用**原始事件坐标**，保证事件集合与改造前一致），
        # 再精修坐标。反过来会让精修后的点改变是否落在球台框内，凭空增删事件。
        events = self._filter_table_and_discontinuity(events)
        return self._refine_events(events)

    def _refine_events(self, events: list[Landing]) -> list[Landing]:
        """用 A 的高斯亚像素中心 + B 的两侧二次拟合精修落点坐标。

        只改 x/y，不改 frame_id，也不改事件的增删 —— 因此 F1 的分子分母不变，
        收益体现在“坐标误差余量”（公开集最大误差 49.87→46.11px，p90 27.81→24.81px）。
        A 的高斯中心若离轨迹点超过 20px（典型是热图多峰/球在画面边缘），视为不可靠，
        交给 B 的单侧二次拟合兜底；两者都不可靠时保留原坐标。
        """
        if not (getattr(self, "_a_fine", False) or getattr(self, "_b_refine", False)):
            return events
        result = None
        if getattr(self, "_b_refine", False) and getattr(self, "_tbuilder", None):
            result = self._tbuilder.finalize()
            self._b_result = result
        px = float(getattr(self, "_px", 1.0) or 1.0)
        out: list[Landing] = []
        for e in events:
            fid = int(e.frame_id) + 1          # ch1 滞后 1 帧，事件帧 +1 = 处理帧
            x, y = float(e.x), float(e.y)
            used_a = False
            fine = self._fine.get(fid) if getattr(self, "_a_fine", False) else None
            if fine is not None:
                fx, fy = fine[0], fine[1]
                if math.hypot(fx - x, fy - y) <= 20.0 * px:
                    x, y, used_a = fx, fy, True
            if not used_a and result is not None:
                b = refine_event(result.points, fid, k=6, max_shift=60.0 * px)
                if b is not None:
                    x, y = float(b["x"]), float(b["y"])
            out.append(Landing(frame_id=int(e.frame_id), x=x, y=y))
        return out

    def _filter_table_and_discontinuity(self, events: list[Landing]) -> list[Landing]:
        """拒绝缺帧后的速度跳变，再用事件帧的球台框检查位置。"""
        by_fid = {point[0]: i for i, point in enumerate(self.traj)}
        px = getattr(self, "_px", 1.0)      # 1080p 上 = 1.0
        kept = []
        for event in events:
            j = by_fid.get(int(event.frame_id) + 1)
            if j is not None and 0 < j < len(self.traj) - 1:
                prev, cur, nxt = self.traj[j - 1:j + 2]
                gap_after = nxt[0] - cur[0]
                if gap_after > 1:
                    speed_before = math.hypot(
                        cur[1] - prev[1], cur[2] - prev[2]
                    ) / (cur[0] - prev[0])
                    speed_after = math.hypot(
                        nxt[1] - cur[1], nxt[2] - cur[2]
                    ) / gap_after
                    # 0.5 px/帧 也是像素量纲：按原画面高度缩放（1080p 上不变）。
                    if (min(speed_before, speed_after) > 0.5 * px
                            and max(speed_before, speed_after)
                            / min(speed_before, speed_after) > 4.0):
                        continue

            saved = self._table_frames.get(int(event.frame_id))
            if saved is not None:
                frame, sx, sy = saved
                box = self.table_detector.detect(frame)
                # 边框余量**按边分别定**（2026-10-13，成员 C）：
                #   上边留 50px：触台瞬间球心在台面之上，靠近远端边的落点会把球心
                #     投影到"框上边"之上（实测真点最多越上边 41px）。
                #   下边/右边不留余量：落点不可能越过球台的近端线或右端线。
                #     实测越下边的只有 2 个误报（越 5.4px / 29.5px）、越右边的只有
                #     1 个误报（越 34.6px），而真点距下边最近 15.9px、距右边最近 21.4px。
                #   左边保留原 50px：验证集里没有一个点越过左边界，为降低风险不动它。
                # 2026-10-14：余量是**像素**量纲，按"原画面高度 / 1080"缩放。
                #   不缩放的话，1280×720 的输入上 50px 相当于 1080p 的 75px（相对更宽），
                #   2880×1620 上则只相当于 33px（相对更严）——两头都偏。
                #   **1080p 上系数为 1.0 ⇒ 公开集行为逐字节不变**（依据：
                #   C_tools/probes/res_stress.py 的分辨率压力测试）。
                if box is not None:
                    margin = 50.0 * px
                    if not (
                        box["x1"] * sx - margin <= event.x <= box["x2"] * sx
                        and box["y1"] * sy - margin <= event.y <= box["y2"] * sy
                    ):
                        continue
            kept.append(event)
        self._table_frames.clear()
        return kept

    def _emit(self, need_future: int) -> list[Landing]:

        out: list[Landing] = []
        n = len(self.traj)
        # 官方判据里的 FALL_AMP / RISE_AMP 是**像素**量纲（标定在 1080p）。
        # 不缩放的话，720p 输入上 2px 相当于 1080p 的 3px ⇒ 判据偏严、漏发落点；
        # 1080p 上系数为 1.0，行为不变。
        px = getattr(self, "_px", 1.0)
        fall_amp, rise_amp = FALL_AMP * px, RISE_AMP * px

        for j in range(1, n - need_future):

            fid, x, y, conf = self.traj[j]

            if fid - self.last_emit < MIN_GAP:
                continue

            prev_y = self.traj[j - 1][2]
            next_y = self.traj[j + 1][2]

            if (
                y > prev_y
                and y >= next_y
                and (y - prev_y) >= fall_amp
                and (y - next_y) >= rise_amp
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
