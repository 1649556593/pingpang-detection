"""B 模块：轨迹重建、漏检补偿与异常点处理。

职责边界
========
本模块只负责"把逐帧球检测点整理成一条可信轨迹"，**不判断触台事件**
（那是 C 的 bounce_detector 的职责）。输出的每个点都带 source 标记，
C 可以对"实测点"和"插值点"采用不同判据。

只用 Python 标准库，不引入任何第三方依赖，方便集成进官方框架。

四条设计原则（每条都对应官方参考实现的一个真实缺陷）
====================================================

1. 按"真实帧号"索引，不拿列表下标当时间轴。
   官方 solution.py 里 self.traj 是个 list，相邻两个元素可能隔着好几帧，
   所以它比较的"相邻点"其实在时间上并不相邻。本模块用 dict[frame] 存点，
   任何"前后相邻"的判断都基于帧号。

2. 绝不跨触台插值（最重要的一条）。
   触台前后球的 y 是先增大后减小（图像坐标 y 向下）。如果一段缺失正好
   落在触台处，线性插值会把那个"峰"抹成一条直线——而那正是 C 要判的信号。
   本模块识别出这种缺口后只标记 possible_bounce=True，**不补点**，把判断
   权交给 C。

3. 跳点剔除不能"偏离前后连线就删"。
   触台点本身就偏离前后两点连线（它是个凸起的峰），一刀切会误杀真落点。
   本模块只把"既远离前后连线、又不是 y 方向局部极大"的点判为跳点。

4. 缺帧容忍有上限，并且输出明确的分段边界。
   跨越未补缺口的两个点在时间上是不连续的，下游不能当成相邻帧使用。

用法
====
    tb = TrajectoryBuilder(video_id="v000001", n_frames=125)
    for fid, det in 每帧检测:
        tb.add(fid, *(det if det else (None, None, 0.0)))
    result = tb.finalize()
    result.points      # list[TrackPoint]，按帧号升序，带 source / segment
    result.gaps        # list[Gap]，缺口清单（含 possible_bounce 标记）
    result.rejected    # list[dict]，被判为跳点而剔除的原始检测

命令行：
    python tracking.py --log detections.jsonl --out track.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# ── 可调参数 ────────────────────────────────────────────────────────────────
DEFAULT_CFG: dict = {
    "min_conf": 0.35,      # 低于此置信度的检测不进轨迹（按缺失处理）
    "spike_tol": 90.0,     # 偏离前后连线超过这么多像素才可能是跳点
    "max_gap_fill": 4,     # 最多用线性插值补几帧的缺口
    "slope_win": 3,        # 判断缺口两侧趋势时使用的点数
    "bounce_eps": 1.0,     # 判定"在下落 / 在上升"的最小斜率（px/帧）
}


@dataclass
class TrackPoint:
    """轨迹上的一个点。"""

    frame: int
    x: float
    y: float
    conf: float
    source: str = "observed"    # observed=模型实测 / interp=插值估计
    segment: int = 0            # 第几段连续轨迹，跨段即不连续
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "frame_id": int(self.frame),
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "conf": round(float(self.conf), 3),
            "source": self.source,
            "segment": int(self.segment),
        }


@dataclass
class Gap:
    """两段实测点之间的缺口。"""

    prev_frame: int
    next_frame: int
    length: int                 # 缺了几帧
    possible_bounce: bool       # 缺口内是否可能发生触台
    filled: bool                # 是否已用插值补上
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "prev_frame": int(self.prev_frame),
            "next_frame": int(self.next_frame),
            "length": int(self.length),
            "possible_bounce": bool(self.possible_bounce),
            "filled": bool(self.filled),
            "reason": self.reason,
        }


@dataclass
class TrackResult:
    """一个视频的轨迹结果。"""

    video_id: str
    points: list[TrackPoint] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    n_frames: int | None = None

    def observed(self) -> list[TrackPoint]:
        return [p for p in self.points if p.source == "observed"]

    def segments(self) -> list[list[TrackPoint]]:
        """按 segment 切分，方便下游避开跨缺口的不连续点。"""
        out: list[list[TrackPoint]] = []
        for p in self.points:
            if not out or out[-1][0].segment != p.segment:
                out.append([p])
            else:
                out[-1].append(p)
        return out

    def summary(self) -> dict:
        n_obs = sum(1 for p in self.points if p.source == "observed")
        n_interp = sum(1 for p in self.points if p.source == "interp")
        return {
            "video_id": self.video_id,
            "points": len(self.points),
            "observed": n_obs,
            "interp": n_interp,
            "rejected_spikes": len(self.rejected),
            "gaps": len(self.gaps),
            "gaps_possible_bounce": sum(1 for g in self.gaps if g.possible_bounce),
            "gaps_unfilled": sum(1 for g in self.gaps if not g.filled),
            "segments": len(self.segments()),
        }

    def to_jsonl(self, path: str | Path | None = None) -> str:
        lines = [json.dumps(p.to_dict(), ensure_ascii=False) for p in self.points]
        text = "\n".join(lines) + ("\n" if lines else "")
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text


class TrajectoryBuilder:
    """把逐帧检测点整理成可信轨迹。"""

    def __init__(self, video_id: str = "", n_frames: int | None = None,
                 cfg: dict | None = None):
        self.video_id = video_id
        self.n_frames = n_frames
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_CFG})
        self.raw: dict[int, tuple[float, float, float]] = {}

    # ── 输入 ────────────────────────────────────────────────────────────────
    def add(self, frame: int, x=None, y=None, conf: float = 0.0) -> bool:
        """喂一帧。x/y 传 None（或置信度太低）表示这一帧没检测到球。"""
        frame = int(frame)
        if x is None or y is None or not _finite(x) or not _finite(y):
            return False
        if float(conf) < float(self.cfg["min_conf"]):
            return False
        self.raw[frame] = (float(x), float(y), float(conf))
        return True

    # ── 输出 ────────────────────────────────────────────────────────────────
    def finalize(self) -> TrackResult:
        frames = sorted(self.raw)
        kept, rejected = self._despike(frames)
        points, gaps = self._fill(kept)
        return TrackResult(video_id=self.video_id, points=points, gaps=gaps,
                           rejected=rejected, n_frames=self.n_frames)

    # ── 内部：跳点剔除 ──────────────────────────────────────────────────────
    def _despike(self, frames: list[int]) -> tuple[list[int], list[dict]]:
        tol = float(self.cfg["spike_tol"])
        eps = float(self.cfg["bounce_eps"])
        n = len(frames)
        # 第一步：对每个内部点算出"到前后连线的距离"，并记录它是不是 y 局部极大
        dev = [0.0] * n              # 到前后连线（弦）的距离
        usable = [False] * n         # 前后点是否都足够近，可以参与判断
        is_peak = [False] * n        # 是否为 y 方向局部极大（可能是触台峰）
        for i in range(1, n - 1):
            fp, f, fn = frames[i - 1], frames[i], frames[i + 1]
            if not (0 < f - fp <= 3 and 0 < fn - f <= 3):
                continue
            usable[i] = True
            xp, yp, _ = self.raw[fp]
            xn, yn, _ = self.raw[fn]
            x, y, _ = self.raw[f]
            # 关键：y 方向的局部极大 = 可能的触台峰，绝不剔除
            is_peak[i] = (y > yp + eps) and (y > yn + eps)
            t = (f - fp) / float(fn - fp)
            dev[i] = math.hypot(x - (xp + t * (xn - xp)), y - (yp + t * (yn - yp)))
        # 第二步：只剔除"离弦最远"的那一个。
        # 否则一个跳点会把它左右两个正常点也一起拖下水（它们与跳点连成的弦同样离谱）。
        kept: list[int] = []
        rejected: list[dict] = []
        for i, f in enumerate(frames):
            if (usable[i] and dev[i] > tol and not is_peak[i]
                    and dev[i] >= dev[i - 1] and dev[i] >= dev[i + 1]):
                x, y, _ = self.raw[f]
                rejected.append({
                    "frame_id": f, "x": round(x, 2), "y": round(y, 2),
                    "dist_to_chord": round(dev[i], 1),
                    "reason": "偏离前后连线且为局部最大，判定为跳点",
                })
                continue
            kept.append(f)
        return kept, rejected

    # ── 内部：缺口判断与补偿 ────────────────────────────────────────────────
    def _trend(self, kept: list[int], from_i: int, to_i: int) -> float | None:
        """返回 y 关于帧号的平均斜率（px/帧）。正=下落，负=上升。"""
        a, b = kept[from_i], kept[to_i]
        if b == a:
            return None
        return (self.raw[b][1] - self.raw[a][1]) / float(b - a)

    def _looks_like_bounce(self, kept: list[int], i: int) -> bool:
        """缺口 [kept[i], kept[i+1]] 内部是否可能藏着触台。"""
        eps = float(self.cfg["bounce_eps"])
        w = int(self.cfg["slope_win"])
        # 缺口前需要有"下落"，缺口后需要有"上升"
        if i - 1 < 0 or i + 2 >= len(kept):
            # 信息不足时按"可能触台"处理：宁可不补点，也不能把峰抹平
            return True
        pre_w = min(w, i)
        post_w = min(w, len(kept) - 1 - (i + 1))
        pre = self._trend(kept, i - pre_w, i)
        post = self._trend(kept, i + 1, i + 1 + post_w)
        if pre is None or post is None:
            return True
        return pre > eps and post < -eps

    def _fill(self, kept: list[int]) -> tuple[list[TrackPoint], list[Gap]]:
        maxfill = int(self.cfg["max_gap_fill"])
        points: list[TrackPoint] = []
        gaps: list[Gap] = []
        seg = 0
        for i, f in enumerate(kept):
            x, y, c = self.raw[f]
            points.append(TrackPoint(f, x, y, c, "observed", seg))
            if i + 1 >= len(kept):
                break
            nf = kept[i + 1]
            length = nf - f - 1
            if length <= 0:
                continue
            bounce = self._looks_like_bounce(kept, i)
            filled = False
            if bounce:
                reason = "缺口可能跨越触台，按设计不插值（交给 C 判定）"
            elif length > maxfill:
                reason = "缺口 %d 帧 > 上限 %d 帧，不插值" % (length, maxfill)
            else:
                nx, ny, nc = self.raw[nf]
                for k in range(1, length + 1):
                    t = k / float(length + 1)
                    points.append(TrackPoint(
                        f + k, x + (nx - x) * t, y + (ny - y) * t,
                        min(c, nc) * 0.5, "interp", seg, "线性插值"))
                filled = True
                reason = "线性插值 %d 帧" % length
            gaps.append(Gap(f, nf, length, bounce, filled, reason))
            if not filled:
                seg += 1        # 轨迹在此断开，后续点属于新的一段
        return points, gaps


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


# ── 便捷入口：从检测日志文件构建 ────────────────────────────────────────────
def build_from_jsonl(path: str | Path, video_id: str | None = None,
                     cfg: dict | None = None) -> TrackResult:
    """读检测日志（每行一个 JSON，含 video_id / frame_id / x / y / conf）。

    日志里缺哪一帧就代表那一帧没检测到球。
    """
    by_video: dict[str, dict[int, tuple[float, float, float]]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        vid = str(rec.get("video_id", ""))
        if video_id is not None and vid != video_id:
            continue
        if rec.get("observed", True) is False or "x" not in rec:
            by_video.setdefault(vid, {})
            continue
        by_video.setdefault(vid, {})[int(rec["frame_id"])] = (
            float(rec["x"]), float(rec["y"]), float(rec.get("conf", 1.0)))
    target = video_id if video_id is not None else (
        max(by_video, key=lambda k: len(by_video[k])) if by_video else "")
    tb = TrajectoryBuilder(video_id=target, cfg=cfg)
    for f, (x, y, c) in by_video.get(target, {}).items():
        tb.add(f, x, y, c)
    return tb.finalize()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="轨迹重建（B 模块）")
    ap.add_argument("--log", required=True, help="逐帧检测日志 jsonl")
    ap.add_argument("--out", default=None, help="输出轨迹 jsonl")
    ap.add_argument("--video", default=None, help="只看指定 video_id")
    a = ap.parse_args(argv)

    res = build_from_jsonl(a.log, a.video)
    print(json.dumps(res.summary(), ensure_ascii=False, indent=1))
    for g in res.gaps:
        print("缺口 %d->%d (%d 帧) 可能触台=%s 已补=%s  %s"
              % (g.prev_frame, g.next_frame, g.length, g.possible_bounce,
                 g.filled, g.reason))
    for r in res.rejected:
        print("剔除跳点 frame=%d dist=%.1f" % (r["frame_id"], r["dist_to_chord"]))
    if a.out:
        res.to_jsonl(a.out)
        print("已写出 ->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
