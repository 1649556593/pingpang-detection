"""B 模塊：轨迹重建 + 论文式「位置 + 运动模糊」二次轨迹拟合。

论文 arXiv:2509.18387 §4.5 的做法：
    P'(t) = l * (cos(theta), sin(theta)) / t_exp          (Eq. 8)
    J = sum ||P(t_k)-p_k||^2 + w * sum ||P'(t_k)-l_k*u_k/t_exp||^2   (Eq. 9/10)
本文件对 t_exp 做一维网格搜索，每个 t_exp 下用线性最小二乘闭式求 [a,b,c]，
数学上等价于论文的 Nelder-Mead，且不依赖 scipy。

同时提供轨迹重建：按帧号索引、跳点剔除、缺口标记（可能跨触台则不插值）、分段。
默认不插值，因为 C 的拐折判据依赖原始缺口；插值只作为可选实验。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_CFG: dict = {
    "ref_height": 1080.0,
    "min_conf": 0.35,
    "spike_mode": "x",
    "spike_x_tol": 150.0,
    "spike_gap": 6,
    "max_gap_fill": 4,
    "slope_win": 3,
    "bounce_bulge": 8.0,
    "bounce_eps": 1.0,
    "fill_method": "none",
    "fill_win": 8,
    "fill_bounce": False,
    "cand_win": 3,
    "max_x_resid": 90.0,
    "cut_shift": 250.0,
    "cut_follow": 80.0,
}


@dataclass
class TrackPoint:
    frame: int
    x: float
    y: float
    conf: float
    source: str = "observed"
    segment: int = 0
    note: str = ""
    l: float | None = None
    theta: float | None = None

    def to_dict(self) -> dict:
        return {
            "frame_id": int(self.frame), "x": float(self.x), "y": float(self.y),
            "conf": float(self.conf), "source": self.source,
            "segment": int(self.segment), "note": self.note,
            "l": None if self.l is None else float(self.l),
            "theta": None if self.theta is None else float(self.theta),
        }


@dataclass
class Gap:
    prev_frame: int
    next_frame: int
    length: int
    possible_bounce: bool
    filled: bool
    bulge: float | None = None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "prev_frame": int(self.prev_frame), "next_frame": int(self.next_frame),
            "length": int(self.length), "possible_bounce": bool(self.possible_bounce),
            "filled": bool(self.filled),
            "bulge": None if self.bulge is None else round(float(self.bulge), 1),
            "reason": self.reason,
        }


@dataclass
class TrackResult:
    video_id: str
    points: list[TrackPoint] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    n_frames: int | None = None

    def observed(self) -> list[TrackPoint]:
        return [p for p in self.points if p.source == "observed"]

    def segments(self) -> list[list[TrackPoint]]:
        out: list[list[TrackPoint]] = []
        for p in self.points:
            if not out or out[-1][0].segment != p.segment:
                out.append([p])
            else:
                out[-1].append(p)
        return out

    def summary(self) -> dict:
        return {
            "video_id": self.video_id, "points": len(self.points),
            "observed": sum(p.source == "observed" for p in self.points),
            "interp": sum(p.source == "interp" for p in self.points),
            "rejected_spikes": len(self.rejected), "gaps": len(self.gaps),
            "gaps_possible_bounce": sum(g.possible_bounce for g in self.gaps),
            "gaps_unfilled": sum(not g.filled for g in self.gaps),
            "segments": len(self.segments()),
        }

    def to_jsonl(self, path: str | Path | None = None) -> str:
        lines = [json.dumps(p.to_dict(), ensure_ascii=False) for p in self.points]
        text = "\n".join(lines) + ("\n" if lines else "")
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text


@dataclass
class QuadraticFit:
    ax: tuple[float, float, float]
    ay: tuple[float, float, float]
    t_exp: float | None
    cost: float
    n: int
    weight: float = 0.2

    def predict(self, t: float) -> tuple[float, float]:
        a, b, c = self.ax
        d, e, f = self.ay
        return (a * t * t + b * t + c, d * t * t + e * t + f)

    def velocity(self, t: float) -> tuple[float, float]:
        a, b, _ = self.ax
        d, e, _ = self.ay
        return (2.0 * a * t + b, 2.0 * d * t + e)


def _lstsq3(A: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return coef if np.all(np.isfinite(coef)) else None
    except np.linalg.LinAlgError:
        return None


def _quad_pos(ts: np.ndarray, vs: np.ndarray) -> np.ndarray | None:
    A = np.stack([ts * ts, ts, np.ones_like(ts)], axis=1)
    return _lstsq3(A, vs)


def fit_quadratic_blur(ts: Iterable[float], xs: Iterable[float], ys: Iterable[float],
                       blurs: Iterable[tuple[float, float] | None] | None = None,
                       fps: float = 25.0, weight: float = 0.2,
                       t_exp_grid: Iterable[float] | None = None) -> QuadraticFit:
    """二次轨迹拟合：位置项 + 模糊速度项（论文 Eq.8-10，w=0.2）。"""
    ts = np.asarray(list(ts), dtype=np.float64)
    xs = np.asarray(list(xs), dtype=np.float64)
    ys = np.asarray(list(ys), dtype=np.float64)
    n = len(ts)
    if n == 0:
        return QuadraticFit((0, 0, 0), (0, 0, 0), None, float("inf"), 0, weight)
    Apos = np.stack([ts * ts, ts, np.ones_like(ts)], axis=1)
    ax = _quad_pos(ts, xs)
    ay = _quad_pos(ts, ys)
    if ax is None or ay is None:
        ax = np.array([0.0, 0.0, float(xs.mean())])
        ay = np.array([0.0, 0.0, float(ys.mean())])
    pos_cost = float(((Apos @ ax - xs) ** 2).sum() + ((Apos @ ay - ys) ** 2).sum())
    bl = list(blurs) if blurs is not None else [None] * n
    valid = [(float(t), b) for t, b in zip(ts, bl) if b is not None and b[0] > 0]
    if not valid or weight <= 0:
        return QuadraticFit(tuple(ax), tuple(ay), None, pos_cost, n, weight)
    if t_exp_grid is None:
        # 上限 0.2s：BlurBall 的 l 是阈值 mask 的半长，通常小于真实拖影，
        # 等效 t_exp 会偏大；25 条训练集扫描 0.1→0.2 让 MAE 均值再降约 1.7px。
        t_exp_grid = np.geomspace(1e-5, 0.2, 120)
    tv = np.array([v[0] for v in valid], dtype=np.float64)
    Ad = np.stack([2.0 * tv, np.ones_like(tv), np.zeros_like(tv)], axis=1)
    tx = np.array([v[1][0] * math.cos(v[1][1]) for v in valid], dtype=np.float64)
    ty = np.array([v[1][0] * math.sin(v[1][1]) for v in valid], dtype=np.float64)
    sw = math.sqrt(weight)
    Ax = np.vstack([Apos, sw * Ad])
    Ay = np.vstack([Apos, sw * Ad])
    best = None
    for te in t_exp_grid:
        vx = tx / (float(te) * fps)
        vy = ty / (float(te) * fps)
        bx = np.concatenate([xs, sw * vx])
        by = np.concatenate([ys, sw * vy])
        cx = _lstsq3(Ax, bx)
        cy = _lstsq3(Ay, by)
        if cx is None or cy is None:
            continue
        cost = float(((Ax @ cx - bx) ** 2).sum() + ((Ay @ cy - by) ** 2).sum())
        if best is None or cost < best[0]:
            best = (cost, tuple(cx), tuple(cy), float(te))
    if best is None:
        return QuadraticFit(tuple(ax), tuple(ay), None, pos_cost, n, weight)
    return QuadraticFit(best[1], best[2], best[3], best[0], n, weight)


class TrajectoryBuilder:
    """按帧号整理轨迹；默认不插值，只做重建、跳点剔除、缺口/分段标记。"""

    def __init__(self, video_id: str = "", n_frames: int | None = None,
                 cfg: dict | None = None, img_height: float = 1080.0):
        self.video_id = video_id
        self.n_frames = n_frames
        self.img_height = float(img_height)
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_CFG})
        self.raw: dict[int, tuple[float, float, float, float | None, float | None]] = {}

    def _scale(self) -> float:
        ref = float(self.cfg.get("ref_height", 1080.0))
        return (self.img_height / ref) if ref > 0 else 1.0

    def add(self, frame: int, x=None, y=None, conf: float = 0.0,
            l: float | None = None, theta: float | None = None) -> bool:
        frame = int(frame)
        try:
            if x is None or y is None:
                return False
            x, y = float(x), float(y)
            if not (math.isfinite(x) and math.isfinite(y)):
                return False
            if float(conf) < float(self.cfg["min_conf"]):
                return False
        except (TypeError, ValueError):
            return False
        self.raw[frame] = (x, y, float(conf), l, theta)
        return True

    def finalize(self, fill_method: str | None = None,
                 max_gap_fill: int | None = None) -> TrackResult:
        frames = sorted(self.raw)
        kept, rejected = self._despike(frames)
        cuts = self._find_cuts(kept)
        method = self.cfg.get("fill_method", "none") if fill_method is None else fill_method
        limit = int(self.cfg["max_gap_fill"]) if max_gap_fill is None else int(max_gap_fill)
        points, gaps = self._fill(kept, cuts, method=method, max_gap_fill=limit)
        return TrackResult(self.video_id, points, gaps, rejected, self.n_frames)

    def _despike(self, frames: list[int]) -> tuple[list[int], list[dict]]:
        s = self._scale()
        mode = str(self.cfg.get("spike_mode", "x"))
        tol = float(self.cfg["spike_x_tol"]) * s
        win = int(self.cfg.get("cand_win", 3))
        gap_win = int(self.cfg.get("spike_gap", 6))
        pts = {f: (v[0], v[1], v[2]) for f, v in self.raw.items()}
        dev: dict[int, float] = {}
        usable: set[int] = set()
        for i in range(1, len(frames) - 1):
            fp, f, fn = frames[i - 1], frames[i], frames[i + 1]
            if not (0 < f - fp <= gap_win and 0 < fn - f <= gap_win):
                continue
            usable.add(f)
            if mode == "x":
                r = x_residual(pts, f, win)
                dev[f] = 0.0 if r is None else r
            else:
                xp, yp, _ = pts[fp]
                xn, yn, _ = pts[fn]
                x, y, _ = pts[f]
                t = (f - fp) / float(fn - fp)
                dev[f] = math.hypot(x - (xp + t * (xn - xp)), y - (yp + t * (yn - yp)))
        kept, rejected = [], []
        for f in frames:
            d = dev.get(f)
            if (f in usable and d is not None and d > tol
                    and d >= dev.get(f - 1, -1.0) and d >= dev.get(f + 1, -1.0)):
                x, y, c = self.raw[f][:3]
                rejected.append({"frame_id": f, "x": round(x, 2), "y": round(y, 2),
                                 "x_resid": round(d, 1),
                                 "reason": "x 连续性被破坏，判定为跳点"})
                continue
            kept.append(f)
        return kept, rejected

    def _gap_bulge(self, kept: list[int], i: int) -> float | None:
        w = int(self.cfg["slope_win"])
        if i - w < 0 or i + 1 + w >= len(kept):
            return None
        f1, f2 = kept[i - w], kept[i]
        f3, f4 = kept[i + 1], kept[i + 1 + w]
        if f4 <= f1:
            return None
        y1, y2 = self.raw[f1][1], self.raw[f2][1]
        y3, y4 = self.raw[f3][1], self.raw[f4][1]
        slope = (y4 - y1) / float(f4 - f1)
        return min(y2 - (y1 + slope * (f2 - f1)), y3 - (y1 + slope * (f3 - f1)))

    def _find_cuts(self, kept: list[int]) -> set[int]:
        s = self._scale()
        th = float(self.cfg["cut_shift"]) * s
        fol = float(self.cfg["cut_follow"]) * s
        cuts: set[int] = set()
        for i in range(1, len(kept)):
            f0, f1 = kept[i - 1], kept[i]
            if f1 - f0 > 2:
                continue
            dx = self.raw[f1][0] - self.raw[f0][0]
            if abs(dx) < th:
                continue
            same = 0
            for j in range(i + 1, min(i + 3, len(kept))):
                if kept[j] - kept[j - 1] > 2:
                    break
                d2 = self.raw[kept[j]][0] - self.raw[kept[j - 1]][0]
                if d2 * dx > 0 and abs(d2) > fol:
                    same += 1
            if same >= 2:
                cuts.add(f1)
        return cuts

    def _fill(self, kept: list[int], cuts: set[int], method: str,
              max_gap_fill: int) -> tuple[list[TrackPoint], list[Gap]]:
        bulge_th = float(self.cfg["bounce_bulge"]) * self._scale()
        points: list[TrackPoint] = []
        gaps: list[Gap] = []
        seg = 0
        for i, f in enumerate(kept):
            x, y, c, l, th = self.raw[f]
            points.append(TrackPoint(f, x, y, c, "observed", seg, "", l, th))
            if i + 1 >= len(kept):
                break
            nf = kept[i + 1]
            length = nf - f - 1
            if length <= 0:
                continue
            bulge = self._gap_bulge(kept, i)
            possible = True if bulge is None else (bulge >= bulge_th)
            filled = False
            if nf in cuts:
                reason = "疑似镜头切换，切断分段（不插值）"
            elif possible and not self.cfg.get("fill_bounce", False):
                reason = "缺口可能跨触台（bulge=%s），按设计不插值" % (
                    "判不出" if bulge is None else "%.1f" % bulge)
            elif method == "none":
                reason = "未启用插值（B 默认；C 依赖原始拐折）"
            elif length > max_gap_fill:
                reason = "缺口 %d 帧 > 上限 %d" % (length, max_gap_fill)
            else:
                nx, ny, nc = self.raw[nf][:3]
                for k in range(1, length + 1):
                    t = k / float(length + 1)
                    xx = x + (nx - x) * t
                    yy = y + (ny - y) * t
                    if method in ("parabola", "apex"):
                        near = [(ff, self.raw[ff][1]) for ff in kept
                                if abs(ff - (f + nf) / 2.0) <= float(self.cfg["fill_win"])]
                        if len(near) >= 5:
                            ts = np.array([p[0] - nf for p in near], dtype=np.float64)
                            vs = np.array([p[1] for p in near], dtype=np.float64)
                            co = _quad_pos(ts, vs)
                            if co is not None:
                                d = (f + k) - nf
                                yy = float(co[0] * d * d + co[1] * d + co[2])
                    points.append(TrackPoint(f + k, xx, yy, min(c, nc) * 0.5,
                                             "interp", seg, "插值"))
                filled = True
                reason = "%s 插值 %d 帧" % (method, length)
            gaps.append(Gap(f, nf, length, possible, filled, bulge, reason))
            if not filled:
                seg += 1
        return points, gaps


def x_residual(pts: dict, frame: int, win: int = 3) -> float | None:
    """x 偏离邻域直线的距离；真球 x 光滑，锁到干扰物时 x 会突然跳。"""
    if frame not in pts:
        return None
    near = [f for f in pts if f != frame and abs(f - frame) <= win]
    if len(near) < 4:
        return None
    n = len(near)
    sx = float(sum(near))
    sy = float(sum(pts[f][0] for f in near))
    sxx = float(sum(f * f for f in near))
    sxy = float(sum(f * pts[f][0] for f in near))
    den = n * sxx - sx * sx
    if abs(den) < 1e-9:
        return None
    a = (n * sxy - sx * sy) / den
    b = (sy - a * sx) / n
    return abs(pts[frame][0] - (a * frame + b))


def refine_event(points: Iterable, frame: int, k: int = 6,
                 max_shift: float = 60.0) -> dict | None:
    """事件帧两侧二次拟合外推（触台是折角点，只取单侧，避免抹平峰）。"""
    pts = []
    for p in points:
        if isinstance(p, TrackPoint):
            pts.append((int(p.frame), float(p.x), float(p.y)))
        elif isinstance(p, dict):
            pts.append((int(p["frame_id"]), float(p["x"]), float(p["y"])))
        else:
            pts.append((int(p[0]), float(p[1]), float(p[2])))
    left = [(f, x, y) for f, x, y in pts if frame - k <= f < frame]
    right = [(f, x, y) for f, x, y in pts if frame < f <= frame + k]

    def fit(seg):
        if len(seg) < 5:
            return None
        ts = np.array([f - frame for f, _, _ in seg], dtype=np.float64)
        A = np.stack([ts * ts, ts, np.ones_like(ts)], axis=1)
        cx = _lstsq3(A, np.array([x for _, x, _ in seg], dtype=np.float64))
        cy = _lstsq3(A, np.array([y for _, _, y in seg], dtype=np.float64))
        if cx is None or cy is None:
            return None
        return float(cx[2]), float(cy[2])

    a = fit(left)
    b = fit(right)
    if a is None and b is None:
        return None
    if a is not None and b is not None:
        x, y = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        src = "b_both"
    else:
        x, y = a if a is not None else b
        src = "b_left" if a is not None else "b_right"
    base = next((p for p in pts if p[0] == frame), None)
    shift = None
    if base is not None:
        shift = math.hypot(x - base[1], y - base[2])
        if shift > max_shift:
            return None
    return {"x": x, "y": y, "source": src, "shift": shift}


def _selftest() -> int:
    ts = list(range(6))
    xs = [2.0 * t + 10.0 for t in ts]
    ys = [3.0 * t + 20.0 for t in ts]
    blurs = [(4.0, math.atan2(3.0, 2.0)) for _ in ts]
    fit = fit_quadratic_blur(ts, xs, ys, blurs, fps=25.0, weight=0.2)
    err = max(abs(fit.predict(t)[0] - xs[t]) + abs(fit.predict(t)[1] - ys[t])
              for t in ts)
    ok1 = err < 0.2
    tb = TrajectoryBuilder("t", 10)
    for t, x, y in zip(ts, xs, ys):
        tb.add(t, x, y, 0.9)
    res = tb.finalize()
    ok2 = len(res.points) == 6 and len(res.gaps) == 0
    print("B selftest:", "PASS" if (ok1 and ok2) else "FAIL",
          "fit_err=%.3g" % err, "points=", len(res.points))
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
