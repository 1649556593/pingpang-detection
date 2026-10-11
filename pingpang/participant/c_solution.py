r"""成员 C 的接入适配层（**新增文件，不修改任何官方文件**）。

作用：把 `bounce_detector.py`（增量补丁 + 视角专属过滤）接进官方 `Solution`，
用于本地端到端验证。

为什么要在 `process_frame` 里"扣住"事件
---------------------------------------
`core/runner.py` 是**逐帧写出**的（`preds += writer.write(video_id, out)`），
所以官方规则在 `process_frame` 阶段产生的事件一旦返回就写进文件了，
到 `finish_video` 再想"过滤掉"已经来不及。
因此本适配层在 `process_frame` 阶段**不返回**事件（先存到 `self._held`），
等轨迹收齐后，在 `finish_video` 里一次性返回
「官方事件 + 补丁事件」经过全部过滤后的最终列表 —— 与离线流水线完全等价。

用法（在 pingpang/ 目录下执行）：
    $env:PINGPANG_BACKEND="cpu"
    python run.py --input public_data --output ..\out\c_local \
        --solution participant.c_solution:Solution --decoder cpu
"""

from __future__ import annotations

from core.types import Landing

from .bounce_detector import BounceDetector
from .solution import Solution as _OfficialSolution


def _frame_id(e) -> int:
    return int(e["frame_id"]) if isinstance(e, dict) else int(e.frame_id)


def _as_landing(e) -> Landing:
    if isinstance(e, Landing):
        return e
    return Landing(frame_id=int(e["frame_id"]), x=float(e["x"]), y=float(e["y"]))


class Solution(_OfficialSolution):
    """在官方参考实现之上叠加 C 的补丁与过滤，不改动官方文件。"""

    def prepare(self, context) -> None:
        super().prepare(context)
        self.bounce = BounceDetector()
        self._held: list = []

    def reset(self, video_meta) -> None:
        super().reset(video_meta)
        self._held = []

    def process_frame(self, frame_rgb, frame_meta):
        # 官方逐帧判定照跑，但先扣住不返回（runner 会立刻写文件）
        out = super().process_frame(frame_rgb, frame_meta)
        self._held.extend(out)
        return []

    def finish_video(self, video_meta):
        # 官方收尾判定（尾帧 flush）也要接住
        self._held.extend(super().finish_video(video_meta))

        angle = getattr(video_meta, "angle", None)
        extra = self.bounce.extra_events(
            self.traj, list(self._held),
            angle=angle, image_height=getattr(video_meta, "height", None))
        merged = sorted(list(self._held) + list(extra), key=_frame_id)
        kept = self.bounce.filter_events(
            merged, self.traj, angle=angle,
            image_width=getattr(video_meta, "width", None))
        return [_as_landing(e) for e in kept]
