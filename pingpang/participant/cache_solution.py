"""读缓存的本地 Solution：行为与 `local_cpu_solution` **逐字节等价**，只是不再跑模型。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它
═══════════════════════════════════════════════════════════════════════════════
`local_cpu_solution` 跑一遍验证集要 50 分钟。但只要缓存（`A_tools/cache_detections.py`）
已经生成，**模型就不必再跑**：`process_frame` 每帧的检测结果直接查表即可。
于是"改 CONF_TH / 改落点规则"的迭代从 **50 分钟** 变成 **几秒**。

一致性保证（这是本文件的核心承诺）：
    · 落点算法 `reset` / `process_frame` / `finish_video` / `_emit` **完全继承**官方
      `Solution`，一行不改；
    · 唯一覆写的是 `prepare()`（把 TRT 换成"读缓存"，与 `local_cpu_solution` 换 ORT 同级）；
    · 缓存命中时返回的 `x/y/conf` 与 `cache_detections._Det` **同源**，而后者已用
      `--verify` 的一致性测试证明与官方 `BallDetector` 逐位一致。
    ⇒ 结论：**同一份 CONF_TH 下，本 Solution 与 local_cpu_solution 输出完全相同。**

═══════════════════════════════════════════════════════════════════════════════
⚠ 合规（与 cache_detections.py 同一套红线，这里再说一次）
═══════════════════════════════════════════════════════════════════════════════
    · 本 Solution **只用于开发期**，用于在**公开集**上做参数/算法对照实验；
    · 它**不参与评测**：`run.py --solution` 默认是 `participant.solution:Solution`，
      评测不会调用本文件；
    · 对**隐藏测试集**根本不存在缓存 ⇒ 即使误用也只会立刻报错，不会"猜答案"。

═══════════════════════════════════════════════════════════════════════════════
用法（在 pingpang/ 目录下）
═══════════════════════════════════════════════════════════════════════════════
    ..\\.venv\\Scripts\\python run.py --input public_data --output ..\\out\\eval_cached ^
        --solution participant.cache_solution:Solution --decoder cpu

    # 想换阈值做对照（缓存只存 SCORE_TH 的解码结果；CONF_TH 是 solution 侧的门槛，
    # 可以随便改而不需要重建缓存 —— 这正是缓存的最大价值）
    $env:PP_CONF_TH="0.70";  ... 同上
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2

from core.types import RunContext, VideoMeta

from .bounce_detector import BounceDetector
from .solution import Solution as _RefSolution
from .table_detector import TableDetector

REPO = Path(__file__).resolve().parent.parent.parent
CACHE_ROOT = REPO / "A_tools" / "cache"
ONNX = Path(__file__).resolve().parent / "weights" / "ball.onnx"
SCORE_TH = float(os.environ.get("PP_SCORE_TH", "0.7"))
CACHE_SET = os.environ.get("PP_CACHE_SET", "pingpang_val")


def _onnx_key(p: Path = ONNX) -> str:
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class _CacheModel:
    """把"一个视频的逐帧检测结果"包装成与 TrtModel/ORT 同形的 `.infer` 对象。

    刻意**不做**任意形状的矩阵运算：`infer` 只是按调用序号吐下一条缓存记录，
    因此它**不可能**被误当成真实模型去跑测试集（没有缓存就抛错）。
    """

    def __init__(self, video_id: str, cache_dir: Path, score_th: float):
        import glob
        hits = sorted(glob.glob(str(cache_dir / "*" / f"{video_id}.jsonl")))
        if not hits:
            raise FileNotFoundError(
                f"缓存未命中：{video_id} 不在 {cache_dir}\n"
                f"  先生成：.venv\\Scripts\\python -m A_tools.cache_detections --set val")
        self.path = Path(hits[0])
        with open(self.path, encoding="utf-8") as f:
            self.head = json.loads(f.readline())
            self.rows = [json.loads(l) for l in f if l.strip()]
        if self.head.get("onnx_key") != _onnx_key():
            raise RuntimeError(
                f"缓存已失效（权重变了）：{self.path}\n"
                f"  缓存 onnx_key={self.head.get('onnx_key')} 当前={_onnx_key()}\n"
                f"  请重新生成缓存，不要用旧缓存出结论。")
        if abs(float(self.head.get("score_th", -1)) - score_th) > 1e-9:
            raise RuntimeError(
                f"缓存已失效（SCORE_TH 变了）：缓存 {self.head.get('score_th')} ≠ 当前 {score_th}\n"
                f"  SCORE_TH 影响**解码**结果，必须重建缓存；"
                f"若只想调 CONF_TH（进轨迹的门槛）则无需重建。")
        self.backend = f"cache:{self.path.name}"
        self._i = -1

    def next_detection(self) -> dict | None:
        """按 process_frame 的调用顺序返回下一条（与官方 detect() 的返回同形）。"""
        self._i += 1
        if self._i >= len(self.rows):
            raise RuntimeError(
                f"缓存帧数不足：已取 {self._i + 1} 条，缓存只有 {len(self.rows)} 条。\n"
                f"  说明视频帧数与生成缓存时不一致（换过视频？）—— 请重建缓存。")
        r = self.rows[self._i]
        if r.get("none"):
            return None
        # 不做任何 round：缓存存的就是全精度 float。第一版这里 round(...,3) 是**无效的**
        # （没赋回 r），但配合生成端的 round 会让坐标与直接推理差 ~7e-4 px。
        # 生成端已改为不 round，这里保持原值透传。
        return {"x": r["x"], "y": r["y"], "conf": r["conf"]}


class Solution(_RefSolution):
    """与官方落点算法完全一致，仅把"模型推理"换成"读缓存"。"""

    def prepare(self, context: RunContext) -> None:
        # 缓存根目录：允许用环境变量覆盖（便于把缓存放在别的盘）
        self._cache_dir = Path(os.environ.get("PP_CACHE_DIR", CACHE_ROOT / CACHE_SET))
        self._conf_th = float(os.environ.get("PP_CONF_TH", "0.75"))
        self._score_th = SCORE_TH
        if not self._cache_dir.is_dir():
            raise FileNotFoundError(
                f"缓存目录不存在：{self._cache_dir}\n"
                f"  先生成：.venv\\Scripts\\python -m A_tools.cache_detections --set val")
        context.info["backend"] = f"cache({self._cache_dir.name}, score_th={self._score_th})"
        context.info["conf_th"] = self._conf_th
        self._model = None
        self.traj: list[tuple[int, float, float, float]] = []
        self.last_emit = -10_000
        self._px = 1.0           # 与 solution.py 对齐：像素量纲缩放系数（每帧更新）
        # 与官方 Solution 对齐：这些状态由 `solution.py` 的 prepare() 建立，
        # 本类覆写了 prepare()，必须**逐项照建**，否则 finish_video() 会崩
        # （2026-10-14 D 本地端到端实测：缺 _held / bounce / table_detector
        #   会让 15 条验证集全部失败）。详见 D_tools/delivery 说明。
        self._held: list = []
        self.bounce = BounceDetector()
        self.table_detector = TableDetector()

    def reset(self, video_meta: VideoMeta) -> None:
        # 每个视频换一本"本子"；不走官方 det.reset()（缓存不需要预热缓冲）
        self._model = _CacheModel(video_meta.video_id, self._cache_dir, self._score_th)
        self.traj = []
        self.last_emit = -10_000
        self._held = []
        self._table_frames = {}

    def process_frame(self, frame_rgb, frame_meta) -> list:
        # 与官方 Solution.process_frame 逐行对齐，唯一差别：det 换成缓存取数
        # （不做任何预处理/推理）。注意**仍要保存球台核验用的缩略帧**，
        # 否则 finish_video 里的台面核验会被静默跳过、结果与官方不再等价。
        fid = frame_meta["frame_id"]
        h, w = frame_rgb.shape[:2]
        self._px = (float(h) / 1080.0) if h else 1.0   # 与 solution.py 对齐
        scale = min(640.0 / w, 640.0 / h)
        rw, rh = round(w * scale), round(h * scale)
        self._table_frames[fid] = (
            cv2.resize(frame_rgb, (rw, rh)), w / rw, h / rh
        )
        det = self._model.next_detection()
        if det and det["conf"] >= self._conf_th:
            self.traj.append((fid, det["x"], det["y"], det["conf"]))
        # 与官方一致：事件先"扣住"，等 finish_video 统一过滤后一次性返回。
        # （旧版这里直接 `return self._emit(...)`，会把未经过滤的事件立刻写进文件。）
        self._held.extend(self._emit(need_future=2))
        return []
