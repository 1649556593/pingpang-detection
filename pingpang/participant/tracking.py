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
    # 所有"像素"阈值都是在 1080p 下标定的；实际使用时按画面高度等比缩放
    #（ref_height=1080 ⇒ 720p 下 150px 会变成 100px）。与 C 的做法一致。
    "ref_height": 1080.0,
    "min_conf": 0.35,      # 低于此置信度的检测不进轨迹（按缺失处理）
    "spike_tol": 90.0,     # 偏离前后连线超过这么多像素才可能是跳点
    # 跳点判据用哪个：
    #   "chord" = 到前后连线的距离（旧版）。缺点：**球道的飞行最高点**
    #             （y 的局部极小）天然远离连线，会被误删 —— 实测在 154 条训练
    #             视频上剔除准确率只有 13%（15 个里 13 个是好的）。
    #   "x"     = x 方向的连续性。真点的 x 是光滑的（中位偏离 1.3px），
    #             假检测跳到别的物体上时 x 会突然跳（中位 50px+）。
    #             **不受 y 极值影响**，所以不会误删飞行最高点。
    "spike_mode": "x",
    # x 模式的阈值（与候选点体检的 max_x_resid 分开：体检是 90，剔跳点更保守取 150）
    # 依据：154 条训练视频扫描 —— 150 时准确率 25% / 召回 50%（旧 chord@90 是 10% / 33%）
    "spike_x_tol": 150.0,
    "spike_gap": 6,        # 跳点判定的最大邻居间隔（帧）。
                           # 太小会漏掉"长缺口边缘"的假检测 —— 而那里正是
                           # 插值的端点，漏掉它会让插值横跨整个画面（见文档）
    "max_gap_fill": 4,     # 最多用线性插值补几帧的缺口
    "slope_win": 3,        # 凸起判据里，缺口两侧各取几个"外侧点"来连弦
    "bounce_bulge": 8.0,   # 缺口两端凸出弦至少多少像素，才判为"可能触台"
    "bounce_eps": 1.0,     # 判定"y 方向局部极大"的最小差值（跳点剔除用）
    # ── 缺口怎么补 ────────────────────────────────────────────────────────
    "fill_method": "linear",   # linear=直线插值 / parabola=局部二次拟合
    "fill_win": 8,             # 抛物线拟合用的邻域半径（帧）
    "fill_bounce": False,      # True=连"可能触台"的缺口也用抛物线补（反转设计，见文档）
    # ── 候选点体检（交给落点规则用的过滤器）────────────────────────────
    "cand_win": 3,         # 候选点连续性检查的邻域半径（帧）
    "max_x_resid": 90.0,   # 候选点 x 偏离邻域直线的上限（px）；0=关闭该过滤
    # ── 镜头切换保护 ──────────────────────────────────────────────────────
    "cut_shift": 250.0,    # 连续位移超过这么多像素、且之后持续同向 ⇒ 疑似切换
    "cut_follow": 80.0,    # 后续帧判"持续同向"的最小位移（px）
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
    possible_bounce: bool       # 缺口内是否可能发生触台（按阈值判定，可靠性见接口文档）
    filled: bool                # 是否已用插值补上
    bulge: float | None = None  # 缺口端点凸出弦的高度(px)；None=外侧点不足，判不出来
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "prev_frame": int(self.prev_frame),
            "next_frame": int(self.next_frame),
            "length": int(self.length),
            "possible_bounce": bool(self.possible_bounce),
            "filled": bool(self.filled),
            "bulge": None if self.bulge is None else round(float(self.bulge), 1),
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
                 cfg: dict | None = None, img_height: float = 1080.0):
        self.video_id = video_id
        self.n_frames = n_frames
        self.img_height = float(img_height)
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_CFG})
        self.raw: dict[int, tuple[float, float, float]] = {}

    def _scale(self) -> float:
        """把"1080p 标定"的像素阈值换算到当前画面高度。"""
        ref = float(self.cfg.get("ref_height", 1080.0))
        if ref <= 0:
            return 1.0
        return self.img_height / ref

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
        cuts = self._find_cuts(kept)
        points, gaps = self._fill(kept, cuts)
        return TrackResult(video_id=self.video_id, points=points, gaps=gaps,
                           rejected=rejected, n_frames=self.n_frames)

    # ── 内部：跳点剔除 ──────────────────────────────────────────────────────
    def _despike(self, frames: list[int]) -> tuple[list[int], list[dict]]:
        s = self._scale()
        tol = float(self.cfg["spike_tol"]) * s
        eps = float(self.cfg["bounce_eps"]) * s
        n = len(frames)
        gap_win = int(self.cfg.get("spike_gap", 6))
        mode = str(self.cfg.get("spike_mode", "x"))
        # "x" 模式：用 x 连续性（不受 y 极值干扰）；阈值沿用 max_x_resid
        x_tol = float(self.cfg.get("spike_x_tol", 150.0)) * s
        x_win = int(self.cfg.get("cand_win", 3))
        pts_all = {f: self.raw[f] for f in frames}
        # 第一步：对每个内部点算出"到前后连线的距离"，并记录它是不是 y 局部极大
        dev = [0.0] * n              # 到前后连线（弦）的距离
        usable = [False] * n         # 前后点是否都足够近，可以参与判断
        is_peak = [False] * n        # 是否为 y 方向局部极大（可能是触台峰）
        for i in range(1, n - 1):
            fp, f, fn = frames[i - 1], frames[i], frames[i + 1]
            if not (0 < f - fp <= gap_win and 0 < fn - f <= gap_win):
                continue
            usable[i] = True
            xp, yp, _ = self.raw[fp]
            xn, yn, _ = self.raw[fn]
            x, y, _ = self.raw[f]
            # 关键：y 方向的局部极大 = 可能的触台峰，绝不剔除
            is_peak[i] = (y > yp + eps) and (y > yn + eps)
            t = (f - fp) / float(fn - fp)
            dev[i] = math.hypot(x - (xp + t * (xn - xp)), y - (yp + t * (yn - yp)))
            if mode == "x":
                # 换成 x 连续性：只看横向，不受 y 的峰/谷影响
                r = x_residual(pts_all, f, x_win)
                dev[i] = 0.0 if r is None else r
        # 第二步：只剔除"离弦最远"的那一个。
        # 否则一个跳点会把它左右两个正常点也一起拖下水（它们与跳点连成的弦同样离谱）。
        kept: list[int] = []
        rejected: list[dict] = []
        for i, f in enumerate(frames):
            thr = x_tol if mode == "x" else tol
            # x 模式下不需要 y 峰保护（x 连续性天然不受 y 峰/谷影响）
            if (usable[i] and dev[i] > thr and (mode == "x" or not is_peak[i])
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
    def _gap_bulge(self, kept: list[int], i: int) -> float | None:
        """缺口 [kept[i], kept[i+1]] 两端凸出"外侧弦"的高度（px）。

        做法：把缺口**外侧**的点连成一条弦，量缺口两端各凸出多少。

                ●  ← 缺口端点
              ╱   ╲
            ●       ●  ← 缺口外侧的点，用来连弦
            └───弦────┘

        返回两端凸起里较小的那个（保守），外侧点不够时返回 None。

        ⚠ 实测局限（15 条公开验证视频，2026-10-10）：
          真落点落在缺口里的只有 4 个，其中 3 个在检测数据里**根本没有 y 峰**
          （球的 y 是一路单调变化的）。几何方法对这 3 个无能为力。
          所以本值**只是一个参考信号，不是判定结论**：凸起大 ⇒ 更可能是峰，
          但凸起小**不能**推出"没有触台"。普通的下落/上升段同样可能是凸的。
        """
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
        line2 = y1 + slope * (f2 - f1)
        line3 = y1 + slope * (f3 - f1)
        return min(y2 - line2, y3 - line3)

    def _find_cuts(self, kept: list[int]) -> set:
        """找出**疑似镜头切换**的帧号，在这些地方必须切断轨迹。

        为什么要区分两种大跳
        --------------------
        实测验证集 15 条视频的统计（2026-10-11）：
            大幅跳变 17 次，**全部是孤立尖刺**（检测器锁到干扰物），
            **疑似镜头切换 0 次** —— 也就是说验证集是单镜头的回合片段。

        但测试集是未知的。镜头切换会让球瞬间"跳到"完全无关的位置，
        如果把切换前后的点当成同一条轨迹，后面的判定全是错的。

        判据（保守）：
            某一帧位移 > cut_shift，**且**随后几帧持续同向位移 > cut_follow
            ⇒ 位置发生了持续性平移，而不是跳一下又跳回来的尖刺。

        只在极端情况下触发，不影响正常数据。
        """
        s = self._scale()
        th = float(self.cfg.get("cut_shift", 250.0)) * s
        fol = float(self.cfg.get("cut_follow", 80.0)) * s
        cuts: set = set()
        n = len(kept)
        for i in range(1, n):
            f0, f1 = kept[i - 1], kept[i]
            if f1 - f0 > 2:
                continue
            dx = self.raw[f1][0] - self.raw[f0][0]
            if abs(dx) < th:
                continue
            same = 0
            for j in range(i + 1, min(i + 3, n)):
                if kept[j] - kept[j - 1] > 2:
                    break
                d2 = self.raw[kept[j]][0] - self.raw[kept[j - 1]][0]
                if d2 * dx > 0 and abs(d2) > fol:
                    same += 1
            if same >= 2:
                cuts.add(f1)
        return cuts

    def _apex_gap(self, kept: list[int], i: int):
        """用缺口两侧的趋势外推求交点，估出"峰"的帧号与高度。

        为什么需要它
        ------------
        直线插值在峰那一帧填出的值**永远落在两个邻居之间**：

            真值     y(44)=350   y(45)=355(峰)   y(46)=328
            直线补               →  (350+328)/2 = 339
            局部极大判据  339 >= 350 ?  ✗

        所以直线（以及任何"端点加权平均"式的插值）**补完峰就没了**，
        落点规则根本看不见它。抛物线也一样有这个毛病。

        正确做法：把趋势外推出去，求左右两条直线的交点 —— 那才是峰的所在。
        返回 (峰帧号, 峰高度)；判不出来或交点不在缺口内时返回 None。
        """
        L, R = self._gap_lines(kept, i)
        if L is None:
            return None
        (al, bl), (ar, br) = L, R
        f, nf = kept[i], kept[i + 1]
        # 对缺口里每一帧，取"左右两条趋势线外推值"中较小的那个 ——
        # 这天然构成一个人字形：交点左边由左侧趋势主导，右边由右侧趋势主导。
        # 比"先求交点、要求交点落在缺口内"宽松得多（交点落在外面也能用）。
        cand = {}
        for k in range(1, nf - f):
            m = f + k
            cand[m] = max(al * m + bl, ar * m + br)
        return cand

    def _gap_lines(self, kept: list[int], i: int):
        """缺口两侧各拟合一条直线，返回 ((斜率,截距), (斜率,截距))。"""
        w = int(self.cfg.get("fill_win", 8))
        left = [(k, self.raw[k][1]) for k in kept[max(0, i - w):i + 1]]
        right = [(k, self.raw[k][1]) for k in kept[i + 1:i + w + 2]]
        if len(left) < 3 or len(right) < 3:
            return None, None
        L, R = _fit_line(left), _fit_line(right)
        if L is None or R is None:
            return None, None
        return L, R

    def _fill(self, kept: list[int],
              cuts: set | None = None) -> tuple[list[TrackPoint], list[Gap]]:
        cuts = cuts or set()
        maxfill = int(self.cfg["max_gap_fill"])
        bulge_th = float(self.cfg["bounce_bulge"]) * self._scale()
        method = str(self.cfg.get("fill_method", "linear"))
        fill_win = int(self.cfg.get("fill_win", 8))
        fill_bounce = bool(self.cfg.get("fill_bounce", False))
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
            bulge = self._gap_bulge(kept, i)
            # 判不出来（视频首尾外侧点不足）时保守处理：不补点
            bounce = True if bulge is None else (bulge >= bulge_th)
            filled = False
            if nf in cuts:
                # 疑似镜头切换：绝不跨越它插值，而且必须切断分段
                reason = "疑似镜头切换，切断分段（不插值）"
            elif bounce and not fill_bounce:
                reason = ("缺口可能跨越触台（凸起 %s px），按设计不插值（交给 C 判定）"
                          % ("判不出" if bulge is None else "%.1f" % bulge))
            elif length > maxfill:
                reason = "缺口 %d 帧 > 上限 %d 帧，不插值" % (length, maxfill)
            else:
                nx, ny, nc = self.raw[nf]
                # 三种补法：
                #   linear   直线（大样本实测最准，见接口文档）
                #   parabola 局部二次拟合
                #   apex     ★ 两侧趋势外推求交点，把峰重建出来（人字形）
                vv = None
                if method == "apex":
                    cand = self._apex_gap(kept, i)
                    # 只有当重建出来的峰明显高出两端，才认它（否则说明缺口里没峰）
                    if cand and max(cand.values()) > max(y, ny) + 2.0:
                        vv = cand
                abc = None
                if method == "parabola" and vv is None:
                    fit = [(ff - nf, self.raw[ff][1]) for ff in kept
                           if abs(ff - nf) <= fill_win]
                    abc = _fit_quad(fit)
                for k in range(1, length + 1):
                    ff = f + k
                    t = k / float(length + 1)
                    xx = x + (nx - x) * t                  # x 仍走直线（球横向近似匀速）
                    if vv is not None and ff in vv:
                        yy = vv[ff]                        # 人字形（趋势外推）
                    elif abc is None:
                        yy = y + (ny - y) * t              # 退化时回落到直线
                    else:
                        a_, b_, c_ = abc
                        d = ff - nf
                        yy = a_ * d * d + b_ * d + c_
                    points.append(TrackPoint(
                        ff, xx, yy, min(c, nc) * 0.5, "interp", seg,
                        "峰重建" if vv is not None
                        else ("抛物线插值" if abc is not None else "线性插值")))
                filled = True
                tag = ("峰重建" if vv is not None
                       else ("抛物线插值" if abc is not None else "线性插值"))
                extra = "，且为可能触台缺口" if bounce else ""
                reason = "%s %d 帧%s" % (tag, length, extra)
            gaps.append(Gap(f, nf, length, bounce, filled, bulge, reason))
            if not filled:
                seg += 1        # 轨迹在此断开，后续点属于新的一段
        return points, gaps


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _fit_quad(points: list) -> tuple | None:
    """最小二乘二次拟合 y = a·x² + b·x + c，返回 (a, b, c)；点不足或退化返回 None。

    只用标准库（法方程 + 3×3 高斯消元），保持本模块零依赖。
    """
    n = len(points)
    if n < 5:
        return None
    sx = sx2 = sx3 = sx4 = sy = sxy = sx2y = 0.0
    for x, y in points:
        x2 = x * x
        sx += x
        sx2 += x2
        sx3 += x2 * x
        sx4 += x2 * x2
        sy += y
        sxy += x * y
        sx2y += x2 * y
    A = [[float(n), sx, sx2],
         [sx, sx2, sx3],
         [sx2, sx3, sx4]]
    B = [sy, sxy, sx2y]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(A[r][c]))
        if abs(A[p][c]) < 1e-9:
            return None
        A[c], A[p] = A[p], A[c]
        B[c], B[p] = B[p], B[c]
        for r in range(c + 1, 3):
            f = A[r][c] / A[c][c]
            for k in range(c, 3):
                A[r][k] -= f * A[c][k]
            B[r] -= f * B[c]
    s = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s[r] = (B[r] - sum(A[r][k] * s[k] for k in range(r + 1, 3))) / A[r][r]
    c_, b_, a_ = s[0], s[1], s[2]
    return a_, b_, c_


def _fit_line(points: list) -> tuple | None:
    """最小二乘直线拟合 y = a·x + b，返回 (a, b)；点不足或退化返回 None。"""
    n = len(points)
    if n < 2:
        return None
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0] * p[0] for p in points)
    sxy = sum(p[0] * p[1] for p in points)
    den = n * sxx - sx * sx
    if abs(den) < 1e-9:
        return None
    a = (n * sxy - sx * sy) / den
    b = (sy - a * sx) / n
    return a, b


# ── 交给落点规则用的"候选点体检" ────────────────────────────────────────────
def x_residual(pts: dict, frame: int, win: int = 3) -> float | None:
    """候选点的 x 偏离"邻域直线"的距离（px），None 表示邻域点不足判不出来。

    为什么用 x 而不是 y
    -------------------
    检测器偶尔会锁到干扰物（白色鞋子、记分牌、场边灯），球心坐标会突然跳
    几百像素。这一跳在 **y** 上看起来就是个"局部极大"，非常容易被误当成触台；
    但真触台的 x 走的是光滑直线，假峰的 x 会跳。

    实测（15 条公开验证视频，A 的检测缓存）：
        真落点：x 偏离 中位  5.3 px，P90  20.8 px
        假峰  ：x 偏离 中位 24.7 px，P90 336.8 px

    所以 x 的连续性是一个干净的判别特征，而 y 的特征（凸起大小）分不开。
    """
    if frame not in pts:
        return None                      # 该帧没有点，无从判断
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


def filter_candidates(cands: list, pts: dict, cfg: dict | None = None,
                      img_height: float = 1080.0) -> list:
    """剔除 x 不连续的候选点 —— 即"检测器锁到干扰物"造成的假峰。

    参数
    ----
    cands : [(frame, score), ...]  落点规则算出来的候选（顺序/含义不变）
    pts   : {frame: (x, y, conf)}  检测点（或轨迹点）
    cfg   : 可覆盖 max_x_resid / cand_win；max_x_resid<=0 表示不过滤

    返回过滤后的候选列表。**用法就是包一层**，落点规则本身一个字都不用改：

        cands = filter_candidates(cands, self.pts)

    实测效果（本地测量台 + 交叉验证，见 TRACKING_INTERFACE.md 第 6 节）：
        综合 F1 0.618 → 0.638，误检 40 → 36，真落点 59 → 60
        （砍掉假峰还腾出了 MIN_GAP 的名额，让被压住的真落点报了回来）
    """
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update({k: v for k, v in cfg.items() if k in DEFAULT_CFG})
    ref = float(c.get("ref_height", 1080.0))
    scale = (float(img_height) / ref) if ref > 0 else 1.0
    th = float(c["max_x_resid"]) * scale
    if th <= 0:
        return list(cands)
    win = int(c["cand_win"])
    out = []
    for item in cands:
        frame = item[0]
        if frame in pts:
            r = x_residual(pts, int(frame), win)
            if r is not None and r > th:
                continue
        out.append(item)
    return out


# ── 触台判据支持诊断（方向二，2026-10-12）────────────────────────────────────
# 背景：想靠"补轨迹洞"把 C 定稿规则下剩的 10 个 LOST_GAP 救回来，逐帧拆完后
# 证明这条路线**不可行**——它们不是"轨迹洞"，而是 C 的门控 / 视频开头无锚点 /
# 拐折偏弱（详见下方 classify_bounce_miss 的分类说明）。
# 这里用纯标准库复现 C 的两个核心量（kink、速度比），并把"漏检原因"固化成一个
# 可复用的分类函数，团队以后不必再手动翻日志。
KINK_TH_BY_ANGLE = {"0": 5.0, "45": 18.0, "90": 16.0}   # 与 C 定稿一致（px/帧²）
CONF_MIN_BY_ANGLE = {"0": 0.0, "45": 0.86, "90": 0.86}   # C 补丁新增点的 conf 门槛
MAX_SPEED_RATIO = 4.0                                    # C 速度连续性门槛


def kink_value(traj: list, j: int) -> float | None:
    """复现 C 的 y 速度拐折量：v_after - v_before（px/帧²）。

    traj 元素形如 (fid, x, y, conf)，按 fid 升序。负值 = 由慢突然变快（触台），
    正值 = 飞行最高点方向。None = 端点或时间不可用。
    """
    if j is None or j <= 0 or j + 1 >= len(traj):
        return None
    dt_b = traj[j][0] - traj[j - 1][0]
    dt_a = traj[j + 1][0] - traj[j][0]
    if dt_b <= 0 or dt_a <= 0:
        return None
    v_b = (traj[j][2] - traj[j - 1][2]) / dt_b
    v_a = (traj[j + 1][2] - traj[j][2]) / dt_a
    return v_a - v_b


def bounce_speed_ratio(traj: list, j: int) -> float | None:
    """复现 C 的"拐点前后 2D 速度大小之比"，None=无法判断或一方近乎静止。"""
    if j is None or j < 2 or j + 2 >= len(traj):
        return None
    dt_b = traj[j][0] - traj[j - 2][0]
    dt_a = traj[j + 2][0] - traj[j][0]
    if dt_b <= 0 or dt_a <= 0:
        return None
    vb = math.hypot(traj[j][1] - traj[j - 2][1],
                    traj[j][2] - traj[j - 2][2]) / dt_b
    va = math.hypot(traj[j + 2][1] - traj[j][1],
                    traj[j + 2][2] - traj[j][2]) / dt_a
    if min(vb, va) <= 0.5:
        return None
    return max(vb, va) / min(vb, va)


def classify_bounce_miss(traj: list, gt_frame: int, angle: str = "45度",
                         image_height: float = 1080.0,
                         kink_thresholds: dict | None = None,
                         conf_min_by_angle: dict | None = None,
                         max_speed_ratio: float | None = None,
                         existing: list | None = None,
                         min_gap: int = 10) -> dict:
    """诊断"某个 GT 落点为什么没报出来"，把原因归到明确的类别。

    参数
    ----
    traj      : [(fid, x, y, conf), ...]，按 fid 升序。fid 是"处理帧号"，
                A 缓存里等于真实帧 + 1（与 C 的口径一致）。
    gt_frame  : 真实帧号（0 基）。
    angle     : "0度"/"45度"/"90度"。
    existing  : 已报出的落点（dict 或对象，含 frame_id/x/y），用于判断去重。
    其余为 C 的门控参数，默认值与 C 定稿一致。

    返回 {"frame","fid","angle","cause","kink","conf","speed_ratio","detail"}。

    cause 取值与公开验证集 10 个 LOST_GAP 的实测对应关系：
      HOLE_AT_BOUNCE   触台帧没有检测点（含视频开头无锚点）      3 个
      WEAK_KINK        拐折存在但低于该视角阈值                   3 个
      WRONG_SIGN_KINK  拐折为正（该视角球朝镜头飞）               1 个
      GATED_MIN_GAP    拐折够强但被更早的强拐折吃掉最小间隔       2 个
      GATED_SPEED      拐折够强但前后速度比过大被剔               1 个
      GATED_CONF / GATED_DEDUP / KINK_OK_UNEXPLAINED             其它门控/待查

    ⚠ 结论：这些 LOST_GAP **都不是"补轨迹洞"能救的**。线性插值会把拐折抹成 0
    （见模块 docstring 设计原则 2），而真正卡住它们的是 C 的门控与视频开头缺数据。
    """
    th_by_angle = dict(KINK_TH_BY_ANGLE)
    if kink_thresholds:
        th_by_angle.update(kink_thresholds)
    conf_by_angle = dict(CONF_MIN_BY_ANGLE)
    if conf_min_by_angle:
        conf_by_angle.update(conf_min_by_angle)
    mr = MAX_SPEED_RATIO if max_speed_ratio is None else float(max_speed_ratio)
    key = "".join(ch for ch in str(angle) if ch.isdigit()) or "45"
    thr = float(th_by_angle.get(key, 16.0))
    if image_height and image_height > 0:
        thr *= float(image_height) / 1080.0

    fid = int(gt_frame) + 1
    idx = next((i for i, t in enumerate(traj) if t[0] == fid), None)
    base = {"frame": int(gt_frame), "fid": fid, "angle": str(angle),
            "threshold": round(thr, 2)}
    if idx is None:
        near = [t for t in traj if abs(t[0] - fid) <= 2]
        if not near:
            return {**base, "cause": "HOLE_AT_BOUNCE",
                    "detail": "触台帧无检测，且 ±2 帧内也无点（视频开头/整段缺失）"}
        return {**base, "cause": "HOLE_AT_BOUNCE",
                "detail": "触台帧无检测，±2 帧内有点但插值会抹平拐折，不补"}

    k = kink_value(traj, idx)
    conf = float(traj[idx][3])
    sr = bounce_speed_ratio(traj, idx)
    base.update({"kink": None if k is None else round(k, 2),
                 "conf": round(conf, 3),
                 "speed_ratio": None if sr is None else round(sr, 2)})
    if k is None:
        return {**base, "cause": "KINK_UNDEFINED", "detail": "拐折无法计算（端点）"}
    if k > 0:
        return {**base, "cause": "WRONG_SIGN_KINK",
                "detail": "拐折为正（该视角球朝镜头飞，撞台在图像 y 上不反转）"}
    if k > -thr:
        return {**base, "cause": "WEAK_KINK",
                "detail": "拐折 %.1f 未到阈值 %.1f" % (k, thr)}
    # 拐折够强，逐个查门控（顺序与 C 的流水线一致）
    for j in range(1, idx):
        kj = kink_value(traj, j)
        if kj is not None and kj <= -thr and (traj[idx][0] - traj[j][0]) < min_gap:
            return {**base, "cause": "GATED_MIN_GAP",
                    "detail": "更早的强拐折 fid=%d 吃掉了最小间隔" % traj[j][0]}
    if sr is not None and sr > mr:
        return {**base, "cause": "GATED_SPEED",
                "detail": "速度比 %.1f > %.1f，被连续性规则剔" % (sr, mr)}
    cmin = float(conf_by_angle.get(key, 0.86))
    if conf < cmin:
        return {**base, "cause": "GATED_CONF",
                "detail": "conf %.2f < 该视角门槛 %.2f" % (conf, cmin)}
    if existing:
        for e in existing:
            f = _get_attr(e, "frame_id")
            x = _get_attr(e, "x")
            y = _get_attr(e, "y")
            if f is None or x is None or y is None:
                continue
            if abs(int(f) - int(gt_frame)) <= 1 and \
                    math.hypot(float(x) - traj[idx][1],
                               float(y) - traj[idx][2]) <= 60.0:
                return {**base, "cause": "GATED_DEDUP",
                        "detail": "与已有落点 frame=%s 距离≤60px 被去重" % f}
    return {**base, "cause": "KINK_OK_UNEXPLAINED",
            "detail": "拐折够强且未命中已知门控，需要再查"}


def _get_attr(obj, key):
    """同时支持 dict 与对象。"""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


# ── 便捷入口：从检测日志文件构建 ────────────────────────────────────────────
def build_from_jsonl(path: str | Path, video_id: str | None = None,
                     cfg: dict | None = None) -> TrackResult:
    """读一份检测数据，构建轨迹。**两种格式自动识别**，直接吃 A 的缓存。

    支持：
      1) A 的检测缓存（推荐，A_tools/cache/...）：首行是表头
         {"cache_version":1,"video_id":"v000001","n_frames":125,...}
         之后每行 {"fid":2,"x":..,"y":..,"conf":..} 或 {"fid":0,"none":1}
         ⚠ fid 对应**真实帧 fid-1**（官方检测器滞后 1 帧），这里会自动换算。
      2) 逐帧检测日志：{"video_id":..,"frame_id":..,"x":..,"y":..,"conf":..,"observed":..}
         没检测到的帧可以直接不出现在文件里，或写 "observed": false。
    """
    vid, n_frames, height, pts = load_detections(path, video_id)
    tb = TrajectoryBuilder(video_id=vid, n_frames=n_frames, cfg=cfg,
                           img_height=height if height else 1080.0)
    for f in sorted(pts):
        tb.add(f, *pts[f])
    return tb.finalize()


def load_detections(path: str | Path, video_id: str | None = None):
    """读检测数据 → (video_id, n_frames 或 None, {frame: (x, y, conf)})。

    自动识别 A 的缓存格式与通用逐帧日志格式（见 build_from_jsonl 的说明）。
    缓存格式会把 fid 换算成真实帧号 fid-1。
    """
    lines = [s for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if not lines:
        return (video_id or ""), None, None, {}

    pts: dict[int, tuple[float, float, float]] = {}
    head = json.loads(lines[0])

    if isinstance(head, dict) and "cache_version" in head:
        # ── A 的检测缓存格式 ──
        vid = str(head.get("video_id", video_id or ""))
        n_frames = head.get("n_frames")
        height = head.get("h")
        if video_id is not None and vid != video_id:
            return vid, n_frames, height, {}
        for line in lines[1:]:
            rec = json.loads(line)
            raw = int(rec.get("fid", 0))
            frame = raw - 1                      # ★ 滞后 1 帧，换算成真实帧号
            if frame < 0 or rec.get("none"):
                continue
            if "x" not in rec:
                continue
            pts[frame] = (float(rec["x"]), float(rec["y"]),
                          float(rec.get("conf", 1.0)))
        return vid, (int(n_frames) if n_frames else None), height, pts

    # ── 通用逐帧日志格式（首行就是数据行） ──
    vid = video_id or ""
    for line in lines:
        rec = json.loads(line)
        v = str(rec.get("video_id", video_id or ""))
        if video_id is not None and v != video_id:
            continue
        if not vid or (vid != v and video_id is None):
            # 未指定 video_id 时，取第一条记录的视频（也可以在调用处先筛）
            vid = v
        if v != vid:
            continue
        if rec.get("observed", True) is False or "x" not in rec:
            continue
        pts[int(rec["frame_id"])] = (float(rec["x"]), float(rec["y"]),
                                     float(rec.get("conf", 1.0)))
    return vid, None, pts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="轨迹重建（B 模块）")
    ap.add_argument("--log", required=True,
                    help="检测数据：A 的缓存文件/目录，或逐帧检测日志 jsonl")
    ap.add_argument("--out", default=None, help="输出轨迹 jsonl")
    ap.add_argument("--video", default=None, help="只看指定 video_id")
    a = ap.parse_args(argv)

    src = Path(a.log)
    if src.is_dir():
        # 一次跑完整个缓存目录（例如 A_tools/cache/pingpang_val/public）
        files = sorted(src.glob("*.jsonl"))
        if not files:
            print("目录里没有 jsonl: %s" % src)
            return 1
        chunks = []
        for f in files:
            res = build_from_jsonl(f, a.video)
            s = res.summary()
            print("%-10s 点 %-4d 实测 %-4d 插值 %-3d 缺口 %-3d(疑触台 %-2d) 跳点 %-2d 段 %d"
                  % (res.video_id, s["points"], s["observed"], s["interp"],
                     s["gaps"], s["gaps_possible_bounce"],
                     s["rejected_spikes"], s["segments"]))
            chunks.append(res.to_jsonl())
        if a.out:
            Path(a.out).write_text("".join(chunks), encoding="utf-8")
            print("\n已写出 %d 条视频的轨迹 -> %s" % (len(files), a.out))
        return 0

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
