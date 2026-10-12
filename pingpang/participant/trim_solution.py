"""候选提交实现：官方参考实现 + 两条**零新增阈值**的落点筛选规则。

═══════════════════════════════════════════════════════════════════════════════
改了哪两条（其余逐行继承官方 `Solution`，未动任何原有阈值）
═══════════════════════════════════════════════════════════════════════════════
规则 1「丢掉视频最后一个落点」
    官方 `_emit` 会在轨迹的每个"y 局部极大"处报落点，**包括视频最后一个**。

规则 2「拐点两侧必须有检测支撑」
    候选点两侧的相邻轨迹点，与它的帧差 - 1（= 中间空掉的帧数）不得超过 ALLOW_GAP。
    即：不允许"候选点正好落在某段轨迹的边界上"。

═══════════════════════════════════════════════════════════════════════════════
证据（全部可复算，实验台为 `A_tools/event_lab.py`）
═══════════════════════════════════════════════════════════════════════════════
基线：TP61 / FP47 / FN31，F1 **0.6100**，精度分 44.05/75

① FP 归因（`event_lab --attrib`）：
     尾巴（最后一次有效落点之后）  23 个   ← 规则 1 针对
     回合内假拐点                  24 个   ← 规则 2 针对
     命中 GT 标为 valid=false 的点  2 个
   尾巴段的检测置信度**仍是 0.9+**，所以靠 conf 门槛无法区分 —— 它不是误检，
   是**回合已经结束**（真正得分的落点之后球会被接回、继续产生检测）。

② 回合内假拐点的成因（逐个量化基线的 108 个候选）：
     候选点紧邻检测缺口的比例         TP      回合内FP
     右侧缺口 ≥1 帧                  8.2%     62.5%
     任一侧缺口 ≥1 帧                9.8%     70.8%
   ⇒ 7~8 倍富集。物理原因：某一帧漏检后，下一帧的检出位置相对上一帧是**大跳变**
     （实例 v000047 f20→f21：检测从 (1093,555) 跳到 (116,332)，conf 0.82），
     y 的差分被这一跳污染，"y 比左右都大"被运动学假象满足。真触台是**看得见**的
     连续轨迹上的拐点，所以要求两侧有真实检测支撑即可把它剔掉。

③ 端到端（团队自测口径 ±1 帧 / 50px / Hungarian，GT 只取 valid=true）：
     官方基线                 F1 0.6100   精度分 44.05/75
     + 规则 1                 F1 0.6270   精度分 45.62/75
     + 规则 1 + 规则 2        F1 **0.6474**  精度分 **47.22/75**（P 0.6914 R 0.6087）

④ **过拟合护栏**（`event_lab --cv` 逐视频留一，看胜/负而非只看总体）：
     仅规则 1                 胜 12 / 负 3
     规则 1 + 规则 2           胜 **11 / 负 4**
   ⇒ 两条规则都不是靠个别视频扛起来的。
   作为对照，同期试过的"折角判据替换"总体 F1 更高（0.6587），但只有 **7 胜 6 负**
   且 v000047 单独 −0.42 ⇒ 已否掉，不进提交物。

═══════════════════════════════════════════════════════════════════════════════
试运行（**本地只能这么跑**：本机无 tensorrt/torch，官方 solution.py 起不来）
═══════════════════════════════════════════════════════════════════════════════
    .venv\\Scripts\\python run.py --input public_data --output ..\\out\\trim_cpu ^
        --solution participant.trim_solution:Solution --decoder cpu
    .venv\\Scripts\\python -m A_tools.eval_detection --pred ..\\out\\trim_cpu\\predictions.jsonl

⚠ 提交前需队长确认：本文件的 `prepare()` 用 ONNX Runtime（本机唯一可用后端），
  评测环境应改回官方 TensorRT 路径（`core.trt.load_or_build`）。
  两条规则本身与推理后端无关，可原样搬进 `participant/solution.py`。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.types import Landing, RunContext, VideoMeta

from .solution import Solution as _Official

ALLOW_GAP = 2        # 候选点与相邻支撑点之间最多允许空掉的帧数
TRIM_LAST = True     # 是否丢掉视频最后一个落点
# 调试开关（默认关；只影响是否打印 trace / 是否额外写一份对照产物，不改变判定）
import os as _os
_TRACE = bool(_os.environ.get("PP_TRACE_EMIT"))
# 设 PP_DUAL_OUT=<路径> 时：**同一次运行**里用完全相同的检测轨迹再跑一遍
# "官方判据（无门）"，把结果写到该路径。用途是消除"两次独立推理"带来的
# 任何不确定性，让"带门 vs 不带门"成为严格的同轨迹对照。
_DUAL_OUT = _os.environ.get("PP_DUAL_OUT")


class _OrtModel:
    """本地 CPU 开发用的最小 ONNX Runtime 封装（接口与 core.trt.TrtModel 一致）。"""

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort

        so = ort.SessionOptions()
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


class Solution(_Official):
    """官方参考实现 + 两条落点筛选规则。"""

    def prepare(self, context: RunContext) -> None:
        # 与官方 prepare 的唯一差别：TRT 后端换成本地可用的 ONNX Runtime。
        # ⚠ 评测环境有 tensorrt/torch，应改回官方那套 load_or_build。
        onnx_path = Path(__file__).resolve().parent / "weights" / "ball.onnx"
        assert onnx_path.exists(), f"缺少权重: {onnx_path}"
        model = _OrtModel(onnx_path)
        from .ball_detector import BallDetector
        self.det = BallDetector(model.infer, onnx_path)
        self.det.detect(np.zeros((288, 512, 3), np.uint8), 512, 288)   # warmup
        context.info["backend"] = model.backend
        context.info["rule"] = "official + drop_last + require_gap_support"
        self.traj: list[tuple[int, float, float, float]] = []
        self.last_emit = -10_000
        self._pending: list[Landing] = []   # 被压后一拍的结果，见 process_frame
        self._last_dual = -10_000
        # 可选：同轨迹对照产物（官方判据，无门无 trim）
        self._dual: list = []
        if _DUAL_OUT:
            import atexit

            def _flush() -> None:
                try:
                    with open(_DUAL_OUT, "a", encoding="utf-8") as fh:
                        for r in self._dual:
                            fh.write(json.dumps(
                                {"video_id": r[0], "frame_id": int(r[1]),
                                 "x": float(r[2]), "y": float(r[3])},
                                ensure_ascii=False) + "\n")
                except Exception as e:            # noqa: BLE001
                    print(f"[DUAL] 写失败: {e}", flush=True)

            atexit.register(_flush)

    def reset(self, video_meta: VideoMeta) -> None:
        self.det.reset()
        self.traj = []
        self.last_emit = -10_000
        self._last_dual = -10_000
        self._pending = []

    def process_frame(self, frame_rgb, frame_meta) -> list[Landing]:
        """为什么要把结果**压后一拍**再返回：

        "丢掉最后一个落点"本质上需要一个**未来信息** —— 只有知道后面不再有落点时，
        才能确定哪个是最后一个。所以把上一次 `_emit_filtered` 的结果暂存，下次调用
        再交出去。延迟一拍对评测无影响：评测只看最终 predictions.jsonl，而官方接口
        本身就允许内部延迟若干帧再输出（`core/types.py` 的 docstring 明确写了）。
        """
        fid = frame_meta["frame_id"]
        det = self.det.detect(frame_rgb, frame_meta["width"], frame_meta["height"])
        if det and det["conf"] >= self._conf_gate():
            self.traj.append((fid, det["x"], det["y"], det["conf"]))
        out = self._pending
        self._pending = self._emit_filtered(need_future=2)
        if _DUAL_OUT:
            self._dual_emit(need_future=2, video_id=frame_meta.get("video_id", "?"))
        return out

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        """尾帧降级扫一遍；tail 里若有新落点，它是新的"最后一个" ⇒ 丢弃。"""
        tail = self._emit_filtered(need_future=1)
        if _DUAL_OUT:
            self._dual_emit(need_future=1, video_id=video_meta.video_id)
        out = self._pending
        self._pending = []
        if tail:
            return out
        if TRIM_LAST and out:
            return out[:-1]
        return out

    # ── 内部 ────────────────────────────────────────────────────────────────
    @staticmethod
    def _conf_gate() -> float:
        from . import solution as _s
        return _s.CONF_TH

    def _dual_emit(self, need_future: int, video_id: str) -> None:
        """同轨迹、官方判据（无缺口门、无 trim）的对照产物。

        用途：把"带门 vs 不带门"变成**严格同轨迹**对照 —— 两次独立推理之间
        任何微小的不确定性（以及"改代码后忘记重跑"）都被排除。
        注意它**不复用** self.last_emit（那会互相干扰），而是自己维护 last_dual。
        """
        from .solution import FALL_AMP, MIN_GAP, RISE_AMP
        n = len(self.traj)
        for j in range(1, n - need_future):
            fid, x, y, _ = self.traj[j]
            if fid - self._last_dual < MIN_GAP:
                continue
            py, ny = self.traj[j - 1][2], self.traj[j + 1][2]
            if (y > py and y >= ny and (y - py) >= FALL_AMP and (y - ny) >= RISE_AMP):
                self._dual.append((video_id, max(0, fid), x, y))
                self._last_dual = fid

    def _emit_filtered(self, need_future: int) -> list[Landing]:
        """官方 `_emit` 的逐行复刻 + 规则 2（两侧检测支撑）。

        与官方唯一的差别：在"y 局部极大 + 下落/反弹幅度门控"全部通过之后，
        再检查候选点两侧的相邻轨迹点离它有多远（中间空了几帧）。
        其余（MIN_GAP、`fid-1` 滞后补偿、`last_emit` 时序）与官方完全一致。
        """
        from .solution import FALL_AMP, MIN_GAP, RISE_AMP
        out: list[Landing] = []
        n = len(self.traj)
        for j in range(1, n - need_future):
            fid, x, y, conf = self.traj[j]
            if fid - self.last_emit < MIN_GAP:
                continue
            prev_y = self.traj[j - 1][2]
            next_y = self.traj[j + 1][2]
            if not (y > prev_y and y >= next_y
                    and (y - prev_y) >= FALL_AMP
                    and (y - next_y) >= RISE_AMP):
                continue
            gap_r = (self.traj[j + 1][0] - fid) - 1
            gap_l = (fid - self.traj[j - 1][0]) - 1
            if gap_r > ALLOW_GAP or gap_l > ALLOW_GAP:
                continue
            # 帧对齐：ch1 解码的是 3 帧栈的中间帧（滞后 1 帧）——见官方同处注释
            out.append(Landing(frame_id=max(0, fid - 1), x=x, y=y))
            self.last_emit = fid
            if _TRACE:
                print(f"[TRACE] emit raw_fid={fid} reported={max(0, fid - 1)} "
                      f"gap_l={gap_l} gap_r={gap_r} y={y:.1f}", flush=True)
        return out
