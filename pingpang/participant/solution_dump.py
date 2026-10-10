"""调试用：在官方参考实现外面套一层，把逐帧球检测结果 dump 成 jsonl。

**完全不改动 solution.py**，靠 --solution 参数切换即可：

    python3 run.py --input <数据目录> --output <输出目录> \
        --solution participant.solution_dump:SolutionDump --decoder gpu

或者用官方 run.sh 的环境变量：

    SOLUTION=participant.solution_dump:SolutionDump ./run.sh <输入> <输出>

产出：<输出目录>/detections.jsonl，每帧一行：

    {"video_id":"v000001","frame_id":122,"x":951.2,"y":514.7,"conf":0.91,"observed":true}
    {"video_id":"v000001","frame_id":123,"observed":false}

注意两点：

1. frame_id 已经做过**滞后校正**（= 官方 frame_id - 1）。官方 BallDetector 取的是
   3 帧栈的中间帧，天然滞后 1 帧；如果不校正，轨迹会和 GT 差一帧。
2. observed=false 表示这一帧没检测到球，x/y 直接省略，下游不要当 (0,0) 处理。

这个文件是给 B（轨迹分析）准备数据用的，正式提交时用回 participant.solution:Solution。
"""

from __future__ import annotations

import json
from pathlib import Path

from .solution import Solution


class SolutionDump(Solution):
    """官方方案 + 逐帧检测日志。"""

    def prepare(self, context) -> None:
        super().prepare(context)
        self._vid = ""
        self._fid = -1
        self._fh = (Path(context.output_dir) / "detections.jsonl").open(
            "w", encoding="utf-8")
        # 包一层：不改变原有逻辑，只是把每次检测结果记下来
        orig = self.det.detect

        def wrapped(frame_rgb, width, height):
            det = orig(frame_rgb, width, height)
            self._dump(det)
            return det

        self.det.detect = wrapped
        context.info["dump"] = "detections.jsonl"

    def reset(self, video_meta) -> None:
        super().reset(video_meta)
        self._vid = video_meta.video_id

    def process_frame(self, frame_rgb, frame_meta):
        self._fid = int(frame_meta["frame_id"])
        return super().process_frame(frame_rgb, frame_meta)

    def finish_video(self, video_meta):
        out = super().finish_video(video_meta)
        self._fh.flush()
        return out

    # ── 内部 ────────────────────────────────────────────────────────────────
    def _dump(self, det) -> None:
        frame = self._fid - 1          # 滞后校正
        if frame < 0:
            return
        rec = {"video_id": self._vid, "frame_id": int(frame)}
        if det is None:
            rec["observed"] = False
        else:
            rec["observed"] = True
            rec["x"] = round(float(det["x"]), 2)
            rec["y"] = round(float(det["y"]), 2)
            rec["conf"] = round(float(det["conf"]), 3)
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
