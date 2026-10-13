"""埋点版 Solution —— 只为做"过滤器消融"，**不是提交物**。

怎么用（三步）：

  1. 把本文件复制到 `pingpang/participant/` 下（临时，用完删掉）：
         Copy-Item D_tools\instr_solution_ablation.py <repo>\pingpang\participant\instr_solution.py
  2. 跑一次端到端（本地 CPU 约 4 分钟）：
         cd pingpang
         $env:PINGPANG_BACKEND="cpu"; $env:ABL_LOG="..\work\abl_log.jsonl"
         ..\.venv\Scripts\python.exe run.py --input public_data --output ..\out\mine\instr ^
             --solution participant.instr_solution:Solution --decoder cpu
  3. 算消融表：
         python -m D_tools.ablation filters --log work\abl_log.jsonl

它能一次给出 4 组消融（原C / 只加球台 / 只加连续性 / 正式版），
因为它在每个候选事件上分别记录了"连续性过滤"和"球台过滤"的判定。

**可信性自证**：本文件在收尾时会调用官方父类方法再算一遍，逐条比对，
并把结果写进日志的 `_check` 行；实测埋点版与正式版跑出的 predictions.jsonl
SHA256 完全相同，证明埋点没有改变任何行为。

⚠ 不要提交本文件到 `participant/`；评测入口是 `participant.solution:Solution`。
"""

from __future__ import annotations

import atexit
import json
import math
import os

from .solution import Solution as _Base

_LOG_PATH = os.environ.get("ABL_LOG", "abl_log.jsonl")
_RECORDS: list[dict] = []


def _flush() -> None:
    if not _RECORDS:
        return
    with open(_LOG_PATH, "a", encoding="utf-8") as f:
        for r in _RECORDS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    _RECORDS.clear()


atexit.register(_flush)


class Solution(_Base):
    def reset(self, video_meta) -> None:
        super().reset(video_meta)
        self._vid = getattr(video_meta, "video_id", "?")

    def finish_video(self, video_meta):
        self._vid = getattr(video_meta, "video_id", "?")
        return super().finish_video(video_meta)

    def _filter_table_and_discontinuity(self, events):
        by_fid = {point[0]: i for i, point in enumerate(self.traj)}
        recs = []
        replica = []
        for event in events:
            fid = int(event.frame_id)
            rec = {
                "video_id": self._vid, "frame_id": fid,
                "x": float(event.x), "y": float(event.y),
                "pass_continuity": True, "has_box": False, "pass_table": True,
            }
            j = by_fid.get(fid + 1)
            if j is not None and 0 < j < len(self.traj) - 1:
                prev, cur, nxt = self.traj[j - 1:j + 2]
                gap_after = nxt[0] - cur[0]
                if gap_after > 1:
                    sb = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / (cur[0] - prev[0])
                    sa = math.hypot(nxt[1] - cur[1], nxt[2] - cur[2]) / gap_after
                    if min(sb, sa) > 0.5 and max(sb, sa) / min(sb, sa) > 4.0:
                        rec["pass_continuity"] = False

            # 球台判定：为消融表对**所有**事件都算一列（indep_pass_table）。
            # 官方流程是"连续性没过就不做球台检查"，所以 replica 的判定另记在 pass_table。
            in_box = True
            saved = self._table_frames.get(fid)
            if saved is not None:
                frame, sx, sy = saved
                box = self.table_detector.detect(frame)
                rec["has_box"] = box is not None
                if box is not None:
                    in_box = (box["x1"] * sx - 50 <= event.x <= box["x2"] * sx + 50
                              and box["y1"] * sy - 50 <= event.y <= box["y2"] * sy + 50)
            rec["indep_pass_table"] = bool(in_box)
            if rec["pass_continuity"] and not in_box:
                rec["pass_table"] = False
            recs.append(rec)
            if rec["pass_continuity"] and rec["pass_table"]:
                replica.append(event)

        official = super()._filter_table_and_discontinuity(events)

        def key(e):
            return (int(e.frame_id), round(float(e.x), 6), round(float(e.y), 6))

        _RECORDS.extend(recs)
        _RECORDS.append({
            "video_id": self._vid, "_check": True,
            "replica_matches_official": sorted(map(key, replica)) == sorted(map(key, official)),
            "n_in": len(events), "n_replica": len(replica), "n_official": len(official),
        })
        _flush()
        return official
