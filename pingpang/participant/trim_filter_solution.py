"""A7 诊断验证专用：trim 的 **filter-only（两遍）** 语义变体。

═══════════════════════════════════════════════════════════════════════════════
它验证什么（`HISTORY_A.md` §2.101 [23:50] 的预测）
═══════════════════════════════════════════════════════════════════════════════
`trim_solution` 是**一遍扫描**：边扫边推进 `last_emit`，被规则否掉的候选**不推进**
`last_emit`。于是"否决"会**反过来改变别的候选出不出场**——实测 `v000038`：

    基线候选 [4, 46, 59, 77, 92, 115, 129, 146, 184]（TP4/FP5）
    rule 2 否掉 4 / 46 ⇒ `last_emit` 不推进 ⇒ 原本被 MIN_GAP 压住的 **FP 53** 漏出来
    53 一报出 ⇒ **真 TP 59** 被 MIN_GAP 压掉（59-53=6 < 10）
    再否掉 TP 77、丢 184 ⇒ 只剩 [53, 92, 129, 184] = TP2/FP2（F1 0.5333 → 0.4000）

本变体改成**两遍**：
    第一遍：**完全走官方 `_emit`**（含 MIN_GAP 与 `last_emit` 语义），拿到官方候选集；
    第二遍：把 rule 1（丢最后一个）/ rule 2（两侧缺口门）当作**纯过滤器**作用在候选集上
            —— **不重跑 `last_emit`，因此不会放行任何新候选**。

由此可判定（预测，**验证前不得当结论**）：
    · `v000038` 应回到 **[59, 92, 129] = 3 TP / 0 FP**（F1 **0.6670**，而非 0.4000）；
    · 同时也检验 14:50「replay ≠ 真实」：官方候选集 + 纯过滤，正是重放的语义
      ⇒ 真实值应更接近重放的 81 条。

⚠ 开发期对照用，**不是提交物**；评测跑的是 `participant.solution:Solution`。
用法（仓库根目录）：
    $env:PP_CACHE_DIR='<...>/A_audit/out/inject/anchor'
    cd pingpang
    ..\\.venv\\Scripts\\python run.py --input public_data --output ..\\A_audit\\out\\e2e_filter_only ^
        --solution participant.trim_filter_solution:Solution --decoder cpu
"""

from __future__ import annotations

from core.types import Landing, RunContext, VideoMeta

from .cache_solution import Solution as _Cache
from .trim_solution import ALLOW_GAP, TRIM_LAST


def _gap_of(traj: list[tuple[int, float, float, float]], x: float, y: float):
    """按 (x,y) 找回该候选在轨迹里的下标，返回 (gap_l, gap_r)；找不到返回 None。"""
    for j, t in enumerate(traj):
        if t[1] == x and t[2] == y:
            gl = gr = None
            if j > 0:
                gl = (t[0] - traj[j - 1][0]) - 1
            if j + 1 < len(traj):
                gr = (traj[j + 1][0] - t[0]) - 1
            return gl, gr
    return None


class Solution(_Cache):
    """读缓存；候选集由**官方 `_emit`** 决定，两条规则只做**纯过滤**。"""

    def prepare(self, context: RunContext) -> None:
        super().prepare(context)
        self._buf: list[Landing] = []
        context.info["rule"] = "official candidates + filter-only (drop_last, gap_support)"

    def reset(self, video_meta: VideoMeta) -> None:
        super().reset(video_meta)
        self._buf = []

    def process_frame(self, frame_rgb, frame_meta) -> list[Landing]:
        # 走**官方路径**拿候选（`_Cache.process_frame` 就是官方 `_emit` + 读缓存），
        # 但一条都不立刻交出去 —— 全部攒到 finish_video，才能做"纯过滤"。
        self._buf.extend(_Cache.process_frame(self, frame_rgb, frame_meta))
        return []

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        self._buf.extend(_Cache.finish_video(self, video_meta))
        cands = self._buf
        self._buf = []

        kept: list[Landing] = []
        for ld in cands:
            g = _gap_of(self.traj, ld.x, ld.y)
            if g is None:                       # 找不到对应轨迹点：保守保留（并留痕）
                print(f"[filter] 未匹配到轨迹点，保留 frame={ld.frame_id} "
                      f"({ld.x:.1f},{ld.y:.1f})", flush=True)
                kept.append(ld)
                continue
            gl, gr = g
            if (gl is not None and gl > ALLOW_GAP) or (gr is not None and gr > ALLOW_GAP):
                continue                        # rule 2：两侧必须有检测支撑
            kept.append(ld)
        if TRIM_LAST and kept:                  # rule 1：丢掉最后一个落点
            kept = kept[:-1]
        return kept
