"""A7 叠加实验专用：**读缓存 + trim 两条规则**。

═══════════════════════════════════════════════════════════════════════════════
为什么需要这个文件
═══════════════════════════════════════════════════════════════════════════════
A7 臂 A 的结论是"**清检测流**"有效（真实端到端 +0.0194），
而 `trim_solution` 是"**否候选**"有效（真实端到端 +0.0239）。
要判断两者能否**叠加**，必须在**同一条轨迹**上同时施加两种机制：

    · 检测流来自"已注入（跳变已中性化）的缓存" ⇒ 由 `PP_CACHE_DIR` 指定；
    · 落点判定用 trim 的两条规则 ⇒ 复用 `trim_solution._emit_filtered`。

`trim_solution` 自己做 ONNX 推理、`cache_solution` 用官方 `_emit`，
两者都不能单独完成这件事，所以这里只做**最小胶水**：
    · `prepare` / `reset` 继承 `cache_solution`（读缓存，不跑模型）；
    · `process_frame` / `finish_video` 复刻 `trim_solution` 的**压后一拍**语义，
      判定调用 `trim_solution.Solution._emit_filtered`（**不复制规则代码**）。

⚠ 本文件**只用于开发期对照实验**，不是提交物；评测跑的是 `participant.solution:Solution`。

用法（仓库根目录）：
    $env:PP_CACHE_DIR='<...>/A_audit/out/inject/a1_robust100'
    cd pingpang
    ..\\.venv\\Scripts\\python run.py --input public_data --output ..\\A_audit\\out\\e2e_a1_plus_trim ^
        --solution participant.trim_cache_solution:Solution --decoder cpu
"""

from __future__ import annotations

from core.types import Landing, RunContext, VideoMeta

from .cache_solution import Solution as _Cache
from .trim_solution import Solution as _Trim, TRIM_LAST


class Solution(_Cache):
    """读缓存（prepare/reset 走 `_Cache`）+ trim 的两条规则（判定走 `_Trim`）。"""

    def prepare(self, context: RunContext) -> None:
        super().prepare(context)                     # 读缓存 + conf_th 等
        self._pending: list[Landing] = []            # 被压后一拍的结果
        context.info["rule"] = "cache + drop_last + require_gap_support"

    def reset(self, video_meta: VideoMeta) -> None:
        super().reset(video_meta)                    # 换一本"本子"（_model / traj / last_emit）
        self._pending = []

    def process_frame(self, frame_rgb, frame_meta) -> list[Landing]:
        """与 `cache_solution.process_frame` 相同的取数，但判定换成 trim 的 `_emit_filtered`，
        并把结果**压后一拍**再交出去（"丢掉最后一个落点"需要未来信息）。"""
        fid = frame_meta["frame_id"]
        det = self._model.next_detection()
        if det and det["conf"] >= self._conf_th:
            self.traj.append((fid, det["x"], det["y"], det["conf"]))
        out = self._pending
        self._pending = _Trim._emit_filtered(self, need_future=2)
        return out

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        """尾帧降级扫一遍；tail 里若有新落点，它就是新的"最后一个" ⇒ 丢弃。"""
        tail = _Trim._emit_filtered(self, need_future=1)
        out = self._pending
        self._pending = []
        if tail:
            return out
        if TRIM_LAST and out:
            return out[:-1]
        return out
