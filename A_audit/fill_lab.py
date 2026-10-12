#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A 层检测质量对账 + 单帧空洞补点实验（**训练集逐帧球 bbox** 口径）。

背景（为什么要有这个脚本）
────────────────────────────────────────────────────────────────────────────
臂 B 的"缺口补全"此前是用**落点 F1** 评判的，结论是 −0.0100、方向关闭。
但"补点"是 **A 层动作**（改变的是"这一帧有没有球、球在哪"），
用下游事件层的落点 F1 评判它，等于让 C 层的规则去决定 A 层该不该做。
训练集有**逐帧球 bbox**（154 条 / ≈2.3 万帧），可以**直接在 A 层对账**。

本脚本回答四个问题：
  1. 不补点时，A 层在 train 上的帧级检测质量到底如何（命中/漏检/误检/位置误差）；
  2. 只补"孤立单帧空洞"（f−1、f+1 都有检测、f 有真实球、f 没有检测）时，
     用左右两段折线的**交点**预测 f 的位置，再用**热图原图**验证，补得准不准；
  3. 补完之后 A 层指标变好还是变坏（**只看 A 层，不看落点 F1**）；
  4. 哪些点需要人眼判读。

口径（全部写死在这里，避免事后解释）
────────────────────────────────────────────────────────────────────────────
· 真实第 f 帧 ↔ 缓存第 `fid = f+1` 行（官方 `solution.py` 的 1 帧滞后，已补偿）；
· "真实有球" = 标注 JSON 里该帧有 `ball` bbox；
· "我们检测到" = 缓存该行存在 `x/y`（即 `hmax > SCORE_TH=0.7`，
  与官方 `ball_detector.detect()` 的二值判定**逐字一致**；官方是"全图 >0.7 像素的
  置信加权质心"，不是局部极大值）；
· 位置误差 = 检测点 ↔ ball bbox 中心 的欧氏距离（像素）；
· 热图原图 = `A_tools/cache/pingpang_heat/train/<group>/<vid>.bin` 的 **ch1**（=真实帧 f）；
  热图 288×512 ↔ 原图 1280×720，换算 `x_img = x_heat * w/512`。
· 50px = 官方落点容差（只用来说明"这个补点算不算准"，不是本实验的判据）。

红线：只读 `pingpang/train_data`、`A_tools/cache/**`；**不改** core/run.py/validate.py/
solution.py/ball_detector.py；产物只写 `A_audit/out/`。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_review as br  # noqa: E402  （复用缓存/标注/热图的**同一套**口径）
from A_tools.cache_heatmaps import find_heat  # noqa: E402

TRAIN_ROOT = br.TRAIN_ROOT
TRAIN_CACHE = br.TRAIN_CACHE
HEAT_SHAPE = br.HEAT_SHAPE
HEAT_Q = br.HEAT_Q
HEAT_BYTES = br.HEAT_BYTES
OUT_DIR = REPO / "A_audit" / "out" / "fill_lab"

# ── 常量（写死，事后不许改口径）────────────────────────────────────────────
SCORE_TH = 0.7          # 官方二值化阈值（ball_detector.SCORE_TH）
CONF_TH = 0.75          # 官方进轨迹的置信门槛（solution.py CONF_TH）
TOL_PX = 50.0           # 官方落点容差
R_WIN = 25.0            # 热图"附近"窗口半径（原图像素）：±25px ≈ ±10 热图像素
NEAR_MISS = 6           # 找"最近检测点"的帧窗 ±6
SERVE_N = 15            # "发球段"= 视频最前 15 帧（前 0.5 秒 @30fps）
HEAD_WINDOW = 10        # 【首帧补球】只处理真实帧 0..9（前 10 帧）内的开头空洞
BORDER_PX = 2.0         # bbox 贴边判定
LEFT_N, RIGHT_N = 3, 3  # 折线拟合窗口：左 3 帧 / 右 3 帧
ILLEGAL_FRAME = 1e9


# ═══════════════════════════════════════════════════════════════════════════
# 热图读取（按视频保持文件句柄，避免 3 万次 open）
# ═══════════════════════════════════════════════════════════════════════════
class HeatReader:
    def __init__(self) -> None:
        self._fh: dict[str, object] = {}
        self._path: dict[str, Path] = {}
        self.reads = 0
        self.misses = 0

    def bin_path(self, vid: str, set_name: str = "train") -> Path | None:
        if vid in self._path:
            return self._path[vid]
        hit = find_heat(vid, set_name)
        p = None if hit is None else hit[1]
        self._path[vid] = p
        return p

    def ch1(self, vid: str, frame: int, set_name: str = "train"):
        """返回真实帧 frame 的 ch1 热图 (288,512) float32，或 None。"""
        bp = self.bin_path(vid, set_name)
        if bp is None:
            self.misses += 1
            return None
        key = str(bp)
        fh = self._fh.get(key)
        if fh is None:
            try:
                fh = open(bp, "rb")
            except OSError:
                self.misses += 1
                return None
            self._fh[key] = fh
        off = (frame + 1) * HEAT_BYTES          # 第 fid 行 = 真实帧 fid-1
        fh.seek(off)
        raw = fh.read(HEAT_BYTES)
        self.reads += 1
        if len(raw) < HEAT_BYTES:
            self.misses += 1
            return None
        vol = np.frombuffer(raw, dtype=np.int16).reshape(HEAT_SHAPE)
        return vol[1].astype(np.float32) / HEAT_Q

    def close_all(self) -> None:
        for fh in self._fh.values():
            try:
                fh.close()
            except Exception:  # noqa: BLE001
                pass
        self._fh.clear()


# ═══════════════════════════════════════════════════════════════════════════
# 几何 / 统计小工具
# ═══════════════════════════════════════════════════════════════════════════
def dist(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    i = q * (len(sorted_vals) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    if lo == hi:
        return float(sorted_vals[lo])
    f = i - lo
    return float(sorted_vals[lo] * (1 - f) + sorted_vals[hi] * f)


def dist_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(s),
        "median": round(pct(s, 0.50), 3),
        "mean": round(float(np.mean(s)), 3),
        "p90": round(pct(s, 0.90), 3),
        "p99": round(pct(s, 0.99), 3),
        "max": round(s[-1], 3),
        "le_50px_ratio": round(sum(1 for v in s if v <= TOL_PX) / len(s), 4),
    }


def point_in(rect, x: float, y: float) -> bool:
    return bool(rect) and rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def img2heat(x: float, y: float, w: int, h: int):
    return x * HEAT_SHAPE[2] / float(w), y * HEAT_SHAPE[1] / float(h)


def heat2img(hx: float, hy: float, w: int, h: int):
    return hx * float(w) / HEAT_SHAPE[2], hy * float(h) / HEAT_SHAPE[1]


def win_stats(heat, cx: float, cy: float, w: int, h: int, r_img: float = R_WIN) -> dict:
    """以 (cx,cy)（原图坐标）为中心，取热图窗口内的响应统计。"""
    hx, hy = img2heat(cx, cy, w, h)
    rx = max(1, int(round(r_img * HEAT_SHAPE[2] / float(w))))
    ry = max(1, int(round(r_img * HEAT_SHAPE[1] / float(h))))
    x0 = max(0, int(round(hx)) - rx)
    x1 = min(HEAT_SHAPE[2], int(round(hx)) + rx + 1)
    y0 = max(0, int(round(hy)) - ry)
    y1 = min(HEAT_SHAPE[1], int(round(hy)) + ry + 1)
    sub = heat[y0:y1, x0:x1]
    if sub.size == 0:
        return {"win_max": 0.0, "win_mean": 0.0, "win_px_n": 0,
                "n_gt_070": 0, "n_gt_050": 0, "n_gt_030": 0,
                "peak_xy": None, "peak_dist": None}
    iy, ix = np.unravel_index(int(sub.argmax()), sub.shape)
    mx = float(sub[iy, ix])
    px, py = heat2img(x0 + ix, y0 + iy, w, h)
    return {
        "win_max": round(mx, 5),
        "win_mean": round(float(sub.mean()), 6),
        "win_px_n": int(sub.size),
        "n_gt_070": int((sub > 0.70).sum()),
        "n_gt_050": int((sub > 0.50).sum()),
        "n_gt_030": int((sub > 0.30).sum()),
        "peak_xy": [round(px, 2), round(py, 2)],
        "peak_dist": round(dist((px, py), (cx, cy)), 2),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 折线（左右两段）交点预测
# ═══════════════════════════════════════════════════════════════════════════
def _wls(ts, vs, ws):
    """加权最小二乘 v = a*t + b；返回 (a,b) 或 None（退化）。"""
    W = float(ws.sum())
    if W <= 0:
        return None
    tb = float((ws * ts).sum() / W)
    vb = float((ws * vs).sum() / W)
    den = float((ws * (ts - tb) ** 2).sum())
    if den <= 1e-9:
        return None
    a = float((ws * (ts - tb) * (vs - vb)).sum() / den)
    return a, vb - a * tb


def predict_fill(det, f: int, left_n: int = LEFT_N, right_n: int = RIGHT_N) -> dict:
    """用 f 左右两段检测点各拟合一条直线，取**交点**作为 f 的预测位置。

    两条直线都写成 `P(t) = (ax*t+bx, ay*t+by)`（t = 帧号）。求 (tL,tR) 使
    `P_L(tL) = P_R(tR)`：2 方程 2 未知数，解 2×2 线性系统。
    退化（两侧几乎平行 / 一侧不足 2 点 / 交点跑到窗口外）时退回"左右最近点线性插值"。
    """
    L = [ff for ff in range(f - left_n, f) if 0 <= ff < len(det) and det[ff] is not None]
    R = [ff for ff in range(f + 1, f + 1 + right_n)
         if 0 <= ff < len(det) and det[ff] is not None]
    info = {
        "left_frames": L, "right_frames": R,
        "left_xy": [[round(det[ff][0], 2), round(det[ff][1], 2)] for ff in L],
        "right_xy": [[round(det[ff][0], 2), round(det[ff][1], 2)] for ff in R],
        "left_conf": [round(det[ff][2], 4) for ff in L],
        "right_conf": [round(det[ff][2], 4) for ff in R],
    }

    def interp(reason: str) -> dict:
        if L and R:
            f1, f2 = L[-1], R[0]
            p1, p2 = det[f1], det[f2]
            t = (f - f1) / float(f2 - f1)
            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t
            return {**info, "method": f"interp({reason})", "x": round(x, 3),
                    "y": round(y, 3), "tL": None, "tR": None}
        if L:
            p1 = det[L[-1]]
            return {**info, "method": f"hold_left({reason})", "x": round(p1[0], 3),
                    "y": round(p1[1], 3), "tL": None, "tR": None}
        if R:
            p1 = det[R[0]]
            return {**info, "method": f"hold_right({reason})", "x": round(p1[0], 3),
                    "y": round(p1[1], 3), "tL": None, "tR": None}
        return {**info, "method": f"no_point({reason})", "x": None, "y": None,
                "tL": None, "tR": None}

    if len(L) < 2 or len(R) < 2:
        return interp(f"L{len(L)}/R{len(R)}")

    tL_ = np.array(L, float)
    tR_ = np.array(R, float)
    wL = np.array([det[ff][2] for ff in L], float)
    wR = np.array([det[ff][2] for ff in R], float)
    ax1 = _wls(tL_, np.array([det[ff][0] for ff in L], float), wL)
    ay1 = _wls(tL_, np.array([det[ff][1] for ff in L], float), wL)
    ax2 = _wls(tR_, np.array([det[ff][0] for ff in R], float), wR)
    ay2 = _wls(tR_, np.array([det[ff][1] for ff in R], float), wR)
    if not all((ax1, ay1, ax2, ay2)):
        return interp("fit_degenerate")

    # [ ax1  -ax2 ] [tL]   [bx2-bx1]
    # [ ay1  -ay2 ] [tR] = [by2-by1]
    det_m = ax1[0] * (-ay2[0]) - (-ax2[0]) * ay1[0]
    if abs(det_m) < 1e-9:
        return interp("parallel")
    r1 = ax2[1] - ax1[1]
    r2 = ay2[1] - ay1[1]
    # 克莱姆法则（展开写，别用矩阵库，便于逐项核对）
    tL = (r1 * (-ay2[0]) - (-ax2[0]) * r2) / det_m
    tR = (ax1[0] * r2 - r1 * ay1[0]) / det_m
    if not (math.isfinite(tL) and math.isfinite(tR)):
        return interp("nonfinite")
    # 交点必须落在"补帧窗口"内才算可信（否则是外推，退化为插值）
    if abs(tL - f) > left_n + 1.0 or abs(tR - f) > right_n + 1.0:
        return interp(f"outside({tL:.2f},{tR:.2f})")
    x = ax1[0] * tL + ax1[1]
    y = ay1[0] * tL + ay1[1]
    x2 = ax2[0] * tR + ax2[1]
    y2 = ay2[0] * tR + ay2[1]
    if abs(x - x2) > 3.0 or abs(y - y2) > 3.0:      # 数值兜底
        return interp(f"mismatch({abs(x - x2):.1f},{abs(y - y2):.1f})")
    return {**info, "method": "intersect", "x": round(x, 3), "y": round(y, 3),
            "tL": round(tL, 3), "tR": round(tR, 3)}


# ═══════════════════════════════════════════════════════════════════════════
# 首帧补球（本轮新增的第三个补球状态）
# ═══════════════════════════════════════════════════════════════════════════
def find_head_fill(det, conf_th: float = CONF_TH,
                   head_window: int = HEAD_WINDOW) -> dict | None:
    """【首帧补球】只补视频开头那**一个**「第一个检测之前的最后一帧」。

    ═══ 规则（用户 2026-10-12 口述，逐字落地）═══
    视频开头几帧因为 3 帧栈还没填满（blank+blank+frame0），模型常常**没有输出**，
    于是轨迹在真实帧 0~9 里出现一段「开头空洞」。本状态只做一件事：

      · 找**第一个够格进轨迹的检测** f0（conf >= CONF_TH=0.75）；
      · 若 f0-1 落在真实帧 **0..9**（HEAD_WINDOW=10）内、且该帧**确实没有检测**，
        就用 f0 与**下一个够格检测** f1 求每帧位移（速度）
            v = (P(f1) - P(f0)) / (f1 - f0)
        再把速度**反推一步**到空洞里，得到 f0-1 的位置：
            P(f0-1) = P(f0) - v
      · **只补这一帧**。更早的开头帧（例如 f0-2）不补 —— 那需要外推第二步，
        误差会放大，用户明确说「1 帧不管他」。

    例（用户原话）：有 1,2,3,4,5，其中 1、2 无输出；用 3、4 求速度，反推 2 的位置；
    1 不补。对应 0 基帧号即 t=1（=f0-1），锚点 f0=2、f1=3。

    ⚠ 与「中间补点」的关键差别：**开头帧的热图响应≈0**（预热），所以 §4.1 那条
      「resp_pred >= 0.50」的响应门在这里**必须关掉**，否则会把几乎全部首帧补球杀掉
      （实测 142 个候选里只有 19 个 resp>=0.5）。首帧补球是**纯位置外推**。

    返回 dict（含 frame / anchor_frames / step / 速度 / x / y / head_missing）或 None。
    """
    n = len(det)
    f0 = None
    for f in range(n):
        d = det[f]
        if d is not None and d[2] >= conf_th:
            f0 = f
            break
    if f0 is None:
        return None
    t = f0 - 1
    if t < 0 or t >= head_window or det[t] is not None:
        return None
    f1 = None
    for f in range(f0 + 1, n):
        d = det[f]
        if d is not None and d[2] >= conf_th:
            f1 = f
            break
    if f1 is None:
        return None
    step = f1 - f0
    vx = (det[f1][0] - det[f0][0]) / step
    vy = (det[f1][1] - det[f0][1]) / step
    return {
        "frame": t, "anchor_frames": [f0, f1], "step": step,
        "vx": round(vx, 4), "vy": round(vy, 4),
        "anchor_xy": [[round(det[f0][0], 2), round(det[f0][1], 2)],
                      [round(det[f1][0], 2), round(det[f1][1], 2)]],
        "x": round(det[f0][0] - vx * (f0 - t), 3),
        "y": round(det[f0][1] - vy * (f0 - t), 3),
        "head_missing": sum(1 for f in range(0, t + 1) if det[f] is None),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 单条视频
# ═══════════════════════════════════════════════════════════════════════════
def list_videos(only: list[str] | None = None):
    out = []
    vroot = TRAIN_ROOT / "rallies_videos"
    for gdir in sorted(p for p in vroot.iterdir() if p.is_dir()):
        g = gdir.name
        for mp4 in sorted(gdir.glob("*.mp4")):
            vid = f"train_{g}_{mp4.stem}"
            if only and vid not in only:
                continue
            if not (TRAIN_CACHE / g / f"{vid}.jsonl").exists():
                continue
            out.append((vid, g, mp4.stem))
    return out


def process_video(vid: str, g: str, stem: str, hr: HeatReader, args,
                  want_heat_for_all_miss: bool) -> dict:
    cpath = TRAIN_CACHE / g / f"{vid}.jsonl"
    head, rows = br.load_cache(cpath)
    w, h = int(head["w"]), int(head["h"])
    n = int(head["n_frames"])
    ann = br.train_ann_for(vid)

    det = [None] * n
    gt = [None] * n
    gtb = [None] * n
    norow = [False] * n
    for f in range(n):
        r = rows.get(f + 1)
        norow[f] = r is None
        if r is not None and not r.get("none") and "x" in r:
            det[f] = (float(r["x"]), float(r["y"]), float(r["conf"]))
        rec = ann.get(f) or {}
        b = rec.get("ball")
        if b is not None:
            gtb[f] = b
            gt[f] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    # ── 基线逐帧分类 ────────────────────────────────────────────────────
    # ⚠ 结构未覆盖：真实帧 f 的检测在缓存第 fid=f+1 行。缓存只有 fid=0..n_frames-1
    #    ⇒ 真实最后一帧（f=n-1）**在官方 1 帧滞后流水线下根本没有输出**（预热/收尾结构性问题，
    #    不是模型漏检）。必须单独归类，否则会把 154 条视频的末帧全算成漏检。
    cls = []
    hits, misses, fps_, cno, miss_struct = 0, 0, 0, 0, 0
    for f in range(n):
        has_gt = gt[f] is not None
        has_det = det[f] is not None
        if has_gt and has_det:
            cls.append("hit")
            hits += 1
        elif has_gt and not has_det:
            if norow[f]:
                cls.append("miss_struct")
                miss_struct += 1
            else:
                cls.append("miss")
                misses += 1
        elif (not has_gt) and has_det:
            cls.append("fp")
            fps_ += 1
        else:
            cls.append("correct_none")
            cno += 1

    # 位置误差（命中帧）
    hit_d = [dist(det[f], gt[f]) for f in range(n) if cls[f] == "hit"]
    # 缓存自带的 gt_dist 做交叉验证（抽查）
    xtab = []
    for f in range(n):
        if cls[f] != "hit":
            continue
        r = rows.get(f + 1) or {}
        if "gt_dist" in r:
            xtab.append(abs(float(r["gt_dist"]) - dist(det[f], gt[f])))
    xtab_max = max(xtab) if xtab else 0.0

    # ── 漏检帧逐帧归因 ──────────────────────────────────────────────────
    miss_recs = []
    runs = []
    cur = []
    for f in range(n):
        if cls[f] == "miss":
            cur.append(f)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    run_of = {}
    for ri, run in enumerate(runs):
        for f in run:
            run_of[f] = (ri, len(run))

    miss_frames_list = [f for f in range(n) if cls[f] == "miss"]
    for f in miss_frames_list:
        rec = ann.get(f) or {}
        people = rec.get("people", [])
        table = rec.get("table")
        gx, gy = gt[f]
        # 最近检测点（±NEAR_MISS 与 ±15 两档）
        def nearest(win):
            best = None
            for o in range(-win, win + 1):
                if o == 0:
                    continue
                ff = f + o
                if 0 <= ff < n and det[ff] is not None:
                    d = dist(det[ff], gt[f])
                    if best is None or d < best[0]:
                        best = (d, o, ff)
            return best
        nb6 = nearest(NEAR_MISS)
        nb15 = nearest(15)
        ri, rl = run_of.get(f, (-1, 0))
        bb = gtb[f]
        bw, bh = (bb[2] - bb[0], bb[3] - bb[1]) if bb else (None, None)
        border = bool(bb) and (bb[0] <= BORDER_PX or bb[1] <= BORDER_PX
                               or bb[2] >= w - BORDER_PX or bb[3] >= h - BORDER_PX)
        heatstats = None
        if (want_heat_for_all_miss or nb6 is not None) and not norow[f]:
            heat = hr.ch1(vid, f)
            if heat is not None:
                heatstats = {
                    "frame_hmax": round(float(heat.max()), 5),
                    "frame_hmean": round(float(heat.mean()), 6),
                    "at_gt": win_stats(heat, gx, gy, w, h),
                }
        miss_recs.append({
            "video_id": vid, "frame": f, "gt_xy": [round(gx, 2), round(gy, 2)],
            "bbox_wh": [round(bw, 2), round(bh, 2)] if bb else None,
            "in_person": any(point_in(p, gx, gy) for p in people),
            "in_table": point_in(table, gx, gy) if table else False,
            "border": border,
            "serve": f < SERVE_N,
            "warmup": f <= 2,
            "run_id": ri, "run_len": rl,
            "isolated": rl == 1 and f - 1 >= 0 and f + 1 < n
                        and det[f - 1] is not None and det[f + 1] is not None,
            "nb6_dist": None if nb6 is None else round(nb6[0], 2),
            "nb6_off": None if nb6 is None else nb6[1],
            "nb15_dist": None if nb15 is None else round(nb15[0], 2),
            "heat": heatstats,
            "left_conf": (round(det[f - 1][2], 4) if f - 1 >= 0 and det[f - 1] else None),
            "right_conf": (round(det[f + 1][2], 4) if f + 1 < n and det[f + 1] else None),
            "left_xy": ([round(det[f - 1][0], 2), round(det[f - 1][1], 2)]
                        if f - 1 >= 0 and det[f - 1] else None),
            "right_xy": ([round(det[f + 1][0], 2), round(det[f + 1][1], 2)]
                         if f + 1 < n and det[f + 1] else None),
        })

    # ── 误检帧逐帧归因 ──────────────────────────────────────────────────
    fp_recs = []
    for f in [f for f in range(n) if cls[f] == "fp"]:
        rec = ann.get(f) or {}
        people = rec.get("people", [])
        table = rec.get("table")
        dx, dy = det[f][0], det[f][1]
        # 邻近帧的真实球心（标注缺失代理：FP 贴着"邻帧球心" ⇒ 很可能本帧其实有球）
        best = None
        for o in range(-NEAR_MISS, NEAR_MISS + 1):
            ff = f + o
            if ff == f or not (0 <= ff < n) or gt[ff] is None:
                continue
            d = dist((dx, dy), gt[ff])
            if best is None or d < best[0]:
                best = (d, ff)
        # 轨迹连续性：FP 落在前后检测点的连线上 ⇒ 更像真球（标注缺失）
        pmid = None
        if 0 < f < n - 1 and det[f - 1] is not None and det[f + 1] is not None:
            mx = (det[f - 1][0] + det[f + 1][0]) / 2.0
            my = (det[f - 1][1] + det[f + 1][1]) / 2.0
            pmid = dist((dx, dy), (mx, my))
        heat = hr.ch1(vid, f)
        hs = None
        if heat is not None:
            iy, ix = np.unravel_index(int(heat.argmax()), heat.shape)
            gpx, gpy = heat2img(ix, iy, w, h)
            hs = {
                "frame_hmax": round(float(heat.max()), 5),
                "at_det": win_stats(heat, dx, dy, w, h),
                "global_peak_xy": [round(gpx, 2), round(gpy, 2)],
                "global_peak_dist_det": round(dist((gpx, gpy), (dx, dy)), 2),
                "global_peak_dist_nearest_gt":
                    None if best is None else round(dist((gpx, gpy), gt[best[1]]), 2),
            }
        fp_recs.append({
            "video_id": vid, "frame": f, "det_xy": [round(dx, 2), round(dy, 2)],
            "conf": round(det[f][2], 4),
            "nearest_gt_dist": None if best is None else round(best[0], 2),
            "nearest_gt_frame": None if best is None else best[1],
            "nearest_gt_off": None if best is None else best[1] - f,
            "traj_mid_dist": None if pmid is None else round(pmid, 2),
            "in_person": any(point_in(p, dx, dy) for p in people),
            "in_table": point_in(table, dx, dy) if table else False,
            "serve": f < SERVE_N,
            "heat": hs,
        })

    # ── 补点候选：孤立单帧空洞（f−1、f+1 都有**够格进轨迹**的检测）────────
    fill_recs = []
    for f in range(1, n - 1):
        if cls[f] != "miss" or det[f - 1] is None or det[f + 1] is None:
            continue
        if not (det[f - 1][2] >= CONF_TH and det[f + 1][2] >= CONF_TH):
            continue
        pr = predict_fill(det, f)
        gx, gy = gt[f]
        rec = {
            "video_id": vid, "frame": f, "gt_xy": [round(gx, 2), round(gy, 2)],
            **pr,
        }
        if pr["x"] is not None:
            rec["dist_gt"] = round(dist((pr["x"], pr["y"]), (gx, gy)), 2)
            rec["in_50px"] = bool(rec["dist_gt"] <= TOL_PX)
            heat = hr.ch1(vid, f)
            if heat is not None:
                st_pred = win_stats(heat, pr["x"], pr["y"], w, h)
                st_gt = win_stats(heat, gx, gy, w, h)
                rec["heat"] = {
                    "frame_hmax": round(float(heat.max()), 5),
                    "frame_hmean": round(float(heat.mean()), 6),
                    "at_pred": st_pred,
                    "at_gt": st_gt,
                }
            else:
                rec["heat"] = None
        fill_recs.append(rec)

    # ── 命中帧热图标定抽样：真实球心处的响应分布（阈值只能这样定）────────
    calib = []
    if args.calib_every > 0:
        hf = [f for f in range(n) if cls[f] == "hit"]
        for i, f in enumerate(hf):
            if i % args.calib_every:
                continue
            if len(calib) >= args.calib_max_per_video:
                break
            heat = hr.ch1(vid, f)
            if heat is None:
                continue
            st = win_stats(heat, gt[f][0], gt[f][1], w, h)
            calib.append({"video_id": vid, "frame": f, "win_max": st["win_max"],
                          "frame_hmax": round(float(heat.max()), 5)})
    # ── 背景噪声底标定：miss 帧上"随机点"的窗口峰（证明阈值落在空档里）────
    bg = []
    for f in [f for f in range(n) if cls[f] == "miss"][:args.bg_per_video]:
        heat = hr.ch1(vid, f)
        if heat is None:
            continue
        for _ in range(3):
            rx = args.rng.uniform(0.05, 0.95) * w
            ry = args.rng.uniform(0.05, 0.95) * h
            st = win_stats(heat, rx, ry, w, h)
            bg.append({"video_id": vid, "frame": f, "win_max": st["win_max"]})

    # ── 首帧补球候选（本轮新状态）：开头 0..9 内、第一个检测之前的最后一帧 ──
    head_recs = []
    hf = find_head_fill(det)
    if hf is not None:
        t = hf["frame"]
        rec = {"video_id": vid, **hf}
        if gt[t] is not None:
            rec["has_gt"] = True
            rec["gt_xy"] = [round(gt[t][0], 2), round(gt[t][1], 2)]
            rec["dist_gt"] = round(dist((hf["x"], hf["y"]), gt[t]), 2)
            rec["in_50px"] = bool(rec["dist_gt"] <= TOL_PX)
        else:
            rec["has_gt"] = False
            rec["gt_xy"] = None
            rec["dist_gt"] = None
            rec["in_50px"] = None
        heat = hr.ch1(vid, t)
        if heat is not None:
            rec["heat"] = {
                "frame_hmax": round(float(heat.max()), 5),
                "frame_hmean": round(float(heat.mean()), 6),
                "at_pred": win_stats(heat, hf["x"], hf["y"], w, h),
                "at_gt": (win_stats(heat, gt[t][0], gt[t][1], w, h)
                          if gt[t] is not None else None),
            }
        else:
            rec["heat"] = None
        head_recs.append(rec)

    return {
        "video_id": vid, "group": g, "n_frames": n, "w": w, "h": h,
        "counts": {"hit": hits, "miss": misses, "fp": fps_, "correct_none": cno,
                   "miss_struct": miss_struct,
                   "gt_frames": hits + misses + miss_struct,
                   "nogt_frames": fps_ + cno},
        "hit_dist": dist_stats(hit_d),
        "hit_dists": [round(d, 3) for d in hit_d],
        "gt_dist_xtab_max": round(xtab_max, 6),
        "n_det_total": sum(1 for f in range(n) if det[f] is not None),
        "miss_recs": miss_recs, "fp_recs": fp_recs, "fill_recs": fill_recs,
        "head_recs": head_recs,
        "calib": calib, "bg": bg,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 汇总 / 判定
# ═══════════════════════════════════════════════════════════════════════════
def classify_fill(rec: dict, strong_th: float, weak_th: float) -> str:
    if rec.get("x") is None:
        return "无预测（折线退化）"
    resp = (rec.get("heat") or {}).get("at_pred", {}).get("win_max")
    near = bool(rec.get("in_50px"))
    if resp is None:
        return "热图缺失"
    if near and resp >= strong_th:
        return "有效补点"
    if near and resp >= weak_th:
        return "弱响应补点"
    if near and resp < weak_th:
        return "近距但无响应"
    if (not near) and resp >= strong_th:
        return "折线预测错误"
    if (not near) and resp >= weak_th:
        return "折线预测错误(弱响应)"
    return "遮挡/无响应"


def main() -> int:
    ap = argparse.ArgumentParser(description="A 层 train 对账 + 单帧空洞补点实验")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（试跑）")
    ap.add_argument("--only", default="", help="逗号分隔的视频 ID 白名单")
    ap.add_argument("--calib-every", type=int, default=8,
                    help="命中帧热图标定抽样间隔（0=不标定）")
    ap.add_argument("--calib-max-per-video", type=int, default=30)
    ap.add_argument("--bg-per-video", type=int, default=4,
                    help="每条视频取几个漏检帧做背景噪声底标定")
    ap.add_argument("--seed", type=int, default=20261012)
    args = ap.parse_args()
    args.rng = random.Random(args.seed)

    only = [s for s in args.only.split(",") if s] or None
    vids = list_videos(only)
    if args.limit:
        vids = vids[:args.limit]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[fill_lab] videos={len(vids)} out={outdir}", flush=True)
    hr = HeatReader()
    t0 = time.time()
    per_video = []
    all_miss, all_fp, all_fill, all_head, all_calib, all_bg = [], [], [], [], [], []
    agg = collections.Counter()
    errors = []
    for i, (vid, g, stem) in enumerate(vids, 1):
        try:
            r = process_video(vid, g, stem, hr, args,
                              want_heat_for_all_miss=True)
        except Exception as e:  # noqa: BLE001
            errors.append({"video_id": vid, "error": f"{type(e).__name__}: {e}"})
            print(f"  !! {vid}: {type(e).__name__}: {e}", flush=True)
            continue
        per_video.append({k: r[k] for k in
                          ("video_id", "group", "n_frames", "counts", "hit_dist",
                           "hit_dists", "n_det_total", "gt_dist_xtab_max")})
        all_miss += r["miss_recs"]
        all_fp += r["fp_recs"]
        all_fill += r["fill_recs"]
        all_head += r["head_recs"]
        all_calib += r["calib"]
        all_bg += r["bg"]
        for k, v in r["counts"].items():
            agg[k] += v
        hr.close_all()
        if i % 10 == 0 or i == len(vids):
            el = time.time() - t0
            print(f"  [{i}/{len(vids)}] {vid} 讲 {el:.0f}s  "
                  f"miss={len(all_miss)} fp={len(all_fp)} fill={len(all_fill)}",
                  flush=True)

    # ── 阈值标定（只用 train 的命中帧 + 漏检帧背景底）────────────────────
    calib_hit = sorted(c["win_max"] for c in all_calib)
    calib_bg = sorted(b["win_max"] for b in all_bg)
    strong_th = 0.50          # 官方 SCORE_TH(0.7) 的一半：落在实测空档里
    weak_th = 0.15
    calib = {
        "n_hit": len(calib_hit), "n_bg": len(calib_bg),
        "hit_win_max": {q: round(pct(calib_hit, q), 4) for q in
                        (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)},
        "bg_win_max": {q: round(pct(calib_bg, q), 4) for q in
                       (0.50, 0.90, 0.99, 0.999)},
        "strong_th": strong_th, "weak_th": weak_th,
        "official_score_th": SCORE_TH,
        "note": ("阈值取在【背景底 q99.9】与【命中帧窗口峰 q01】之间的空档；"
                 "逐帧数字见 calib_hit/bg"), 
    }

    # ── 漏检帧分类计数 ──────────────────────────────────────────────────
    miss_cls = collections.Counter()
    for m in all_miss:
        if m["isolated"]:
            miss_cls["孤立单帧空洞"] += 1
        else:
            miss_cls["连续多帧空洞"] += 1
        if m["warmup"]:
            miss_cls["预热段(f<=2)"] += 1
        if m["serve"]:
            miss_cls["发球段(前15帧)"] += 1
        if m["border"]:
            miss_cls["贴边/疑似出画"] += 1
        if m["in_person"]:
            miss_cls["球心落在人框内"] += 1
        h = m.get("heat")
        if h:
            v = h["at_gt"]["win_max"]
            if v < weak_th:
                miss_cls["球心处热图【无】响应(<0.15)"] += 1
            elif v < strong_th:
                miss_cls["球心处热图【弱】响应(0.15~0.5)"] += 1
            else:
                miss_cls["球心处热图【强】响应(>=0.5 但全局<=0.7)"] += 1
    nb6 = [m["nb6_dist"] for m in all_miss if m["nb6_dist"] is not None]
    nb6_stats = dist_stats(nb6)

    # ── 误检帧分类 ──────────────────────────────────────────────────────
    fp_cls = collections.Counter()
    fp_near = []
    for r in all_fp:
        d = r["nearest_gt_dist"]
        if d is not None and d <= TOL_PX:
            fp_cls[f"邻帧球心 <=50px（疑似标注缺失）"] += 1
            fp_near.append(d)
        elif d is not None and d <= 150:
            fp_cls["邻帧球心 50~150px（轨迹附近）"] += 1
        else:
            fp_cls["真离群（附近无球标注）"] += 1
        if r["in_person"]:
            fp_cls["落在人框内"] += 1
        if r["in_table"]:
            fp_cls["落在台面框内"] += 1
        if r["serve"]:
            fp_cls["发球段(前15帧)"] += 1
        tm = r["traj_mid_dist"]
        if tm is not None and tm <= 20:
            fp_cls["落在前后检测点连线中点<=20px（轨迹连续）"] += 1
    fp_hmax = sorted(r["heat"]["frame_hmax"] for r in all_fp
                     if r.get("heat") and r["heat"].get("frame_hmax") is not None)

    # ── 补点实验 ────────────────────────────────────────────────────────
    fills_ok = [r for r in all_fill if r.get("x") is not None]
    for r in all_fill:
        r["class"] = classify_fill(r, strong_th, weak_th)
    fill_cls = collections.Counter(r["class"] for r in all_fill)
    fill_dist = dist_stats([r["dist_gt"] for r in fills_ok if "dist_gt" in r])
    fill_in50 = sum(1 for r in fills_ok if r.get("in_50px"))
    fill_method = collections.Counter(r["method"].split("(")[0] for r in all_fill)
    resp_pred = [(r.get("heat") or {}).get("at_pred", {}).get("win_max")
                 for r in fills_ok]
    resp_gt = [(r.get("heat") or {}).get("at_gt", {}).get("win_max")
               for r in fills_ok]
    fill_heat = {
        "n_fill": len(all_fill), "n_predicted": len(fills_ok),
        "resp_pred": {k: round(v, 4) for k, v in
                      zip(("min", "p25", "p50", "p75", "max"),
                          (pct(sorted(x for x in resp_pred if x is not None), q)
                           for q in (0.0, 0.25, 0.5, 0.75, 1.0)))},
        "resp_gt": {k: round(v, 4) for k, v in
                    zip(("min", "p25", "p50", "p75", "max"),
                        (pct(sorted(x for x in resp_gt if x is not None), q)
                         for q in (0.0, 0.25, 0.5, 0.75, 1.0)))},
        "n_pred_resp_ge_050": sum(1 for x in resp_pred if x is not None and x >= 0.5),
        "n_pred_resp_015_050": sum(1 for x in resp_pred
                                   if x is not None and 0.15 <= x < 0.5),
        "n_pred_resp_lt_015": sum(1 for x in resp_pred if x is not None and x < 0.15),
        "n_gt_resp_ge_050": sum(1 for x in resp_gt if x is not None and x >= 0.5),
        "n_gt_resp_070_below": sum(1 for x in resp_gt
                                   if x is not None and 0.5 <= x < 0.7),
    }

    # ── 补点后重新对账 ─────────────────────────────────────────────────
    # 补点全部落在"有 GT"的帧上 ⇒ 只会把 miss 变成 hit，不会新增 fp。
    filled_frames = {(r["video_id"], r["frame"]) for r in fills_ok}
    filled_ok50 = {(r["video_id"], r["frame"]) for r in fills_ok if r.get("in_50px")}
    before = {
        "frames": (agg["hit"] + agg["miss"] + agg["fp"] + agg["correct_none"]
                   + agg["miss_struct"]),
        "gt_frames": agg["gt_frames"], "nogt_frames": agg["nogt_frames"],
        "hit": agg["hit"], "miss": agg["miss"], "fp": agg["fp"],
        "correct_none": agg["correct_none"],
        "miss_struct_uncovered": agg["miss_struct"],
        "gt_frames_model_evaluable": agg["hit"] + agg["miss"],
        "recall": round(agg["hit"] / max(1, agg["gt_frames"]), 5),
        "recall_excl_struct": round(
            agg["hit"] / max(1, agg["hit"] + agg["miss"]), 5),
        "precision": round(agg["hit"] / max(1, agg["hit"] + agg["fp"]), 5),
        "fp_rate_nogt": round(agg["fp"] / max(1, agg["nogt_frames"]), 5),
    }
    all_hit_d = [d for pv in per_video for d in pv["hit_dists"]]
    fill_d_all = [r["dist_gt"] for r in fills_ok if "dist_gt" in r]
    after = {
        "hit": agg["hit"] + len(fills_ok),
        "hit_at_50px": agg["hit"] + sum(1 for r in fills_ok if r.get("in_50px")),
        "miss": agg["miss"] - len(fills_ok),
        "fp": agg["fp"], "correct_none": agg["correct_none"],
        "miss_struct_uncovered": agg["miss_struct"],
    }
    after["frames"] = (after["hit"] + after["miss"] + after["fp"]
                       + after["correct_none"] + after["miss_struct_uncovered"])
    after["gt_frames"] = agg["gt_frames"]
    after["nogt_frames"] = agg["nogt_frames"]
    after["gt_frames_model_evaluable"] = after["hit"] + after["miss"]
    after["recall"] = round(after["hit"] / max(1, agg["gt_frames"]), 5)
    after["recall_excl_struct"] = round(
        after["hit"] / max(1, after["hit"] + after["miss"]), 5)
    after["recall_at_50px"] = round(after["hit_at_50px"] / max(1, agg["gt_frames"]), 5)
    after["recall_at_50px_excl_struct"] = round(
        after["hit_at_50px"] / max(1, after["hit"] + after["miss"]), 5)
    after["precision"] = round(after["hit"] / max(1, after["hit"] + after["fp"]), 5)
    after["fp_rate_nogt"] = round(after["fp"] / max(1, agg["nogt_frames"]), 5)

    # 位置误差 before/after（after 把补点也计入"检出"，所以分母 = hit + fill）
    position_before = dist_stats(all_hit_d)
    position_after = dist_stats(all_hit_d + fill_d_all)
    position_after_50 = {
        "n": len(all_hit_d) + len(fill_d_all),
        "le_50px_ratio": round((sum(1 for v in all_hit_d if v <= TOL_PX)
                                + sum(1 for v in fill_d_all if v <= TOL_PX))
                               / max(1, len(all_hit_d) + len(fill_d_all)), 4),
    }

    # ── 首帧补球（本轮新状态）：统计 + 三条件对照 ─────────────────────
    head_true = [r for r in all_head if r.get("has_gt")]
    head_false = [r for r in all_head if not r.get("has_gt")]
    head_dist = dist_stats([r["dist_gt"] for r in head_true
                            if r.get("dist_gt") is not None])
    head_in50 = sum(1 for r in head_true if r.get("in_50px"))
    head_resp = [(r.get("heat") or {}).get("at_pred", {}).get("win_max")
                 for r in all_head]
    head_resp_gt = [((r.get("heat") or {}).get("at_gt") or {}).get("win_max")
                    for r in head_true]
    head_fill = {
        "candidates": len(all_head),
        "with_gt": len(head_true),
        "without_gt": len(head_false),
        "in_50px": head_in50,
        "dist_gt": head_dist,
        "resp_pred": {k: round(v, 4) for k, v in
                      zip(("min", "p25", "p50", "p75", "max"),
                          (pct(sorted(x for x in head_resp if x is not None), q)
                           for q in (0.0, 0.25, 0.5, 0.75, 1.0)))},
        "resp_gt": {k: round(v, 4) for k, v in
                    zip(("min", "p25", "p50", "p75", "max"),
                        (pct(sorted(x for x in head_resp_gt if x is not None), q)
                         for q in (0.0, 0.25, 0.5, 0.75, 1.0)))},
        "n_resp_ge_050": sum(1 for x in head_resp if x is not None and x >= 0.5),
        "head_missing_hist": {str(k): v for k, v in sorted(
            collections.Counter(r["head_missing"] for r in all_head).items())},
        "target_frame_hist": {str(k): v for k, v in sorted(
            collections.Counter(r["frame"] for r in all_head).items())},
        "step_hist": {str(k): v for k, v in sorted(
            collections.Counter(r["step"] for r in all_head).items())},
        "rule": "首帧补球：只补第一个够格检测 f0 之前的最后一帧 t=f0-1（t∈0..9、且 t 帧确无检测）；用 f0 与下一个够格检测 f1 求速度 v=(P(f1)-P(f0))/(f1-f0)，反推 P(t)=P(f0)-v；只补这一帧。",
    }

    # ── 三条件对照（判据 = A 层帧级“找球”指标）────────────────────────
    mid_d = fill_d_all
    head_true_d = [r["dist_gt"] for r in head_true if "dist_gt" in r]

    def _cond(name, true_list, dists, false_n=0):
        hit = agg["hit"] + len(true_list)
        miss = agg["miss"] - len(true_list)
        fp = agg["fp"] + false_n
        return {
            "condition": name,
            "fills_true": len(true_list), "fills_false_new_fp": false_n,
            "hit": hit, "miss": miss, "fp": fp,
            "recall": round(hit / max(1, agg["gt_frames"]), 5),
            "recall_excl_struct": round(hit / max(1, hit + miss), 5),
            "precision": round(hit / max(1, hit + fp), 5),
            "fp_rate_nogt": round(fp / max(1, agg["nogt_frames"]), 5),
            "position": dist_stats(all_hit_d + dists),
        }

    conditions = {
        "A_no_fill": _cond("完全不补", [], []),
        "B_mid_fill": _cond("补充中间漏帧（孤立单帧空洞 / 带 GT 条件）",
                            fills_ok, mid_d),
        "C_mid_plus_head": _cond("补中间帧 + 开头帧（首帧补球 / 带 GT 条件）",
                                 fills_ok + head_true, mid_d + head_true_d),
        "note": "A/B/C 三条件都用「带 GT」口径（与 §4 一致）：补点候选只在真有球的帧上产生 ⇒ 不新增误检。可部署口径（无 GT）见 fill_cost.json 与本轮 report：中间补点加 resp>=0.5 门后 134 真 / 19 假；首帧补球不能用响应门（预热帧响应 p50≈0.018），盲补 126 真 / 10 假。",
    }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": "train（154 条 / 官方训练集公开数据）· 团队自测口径，非官方分",
        "constants": {"SCORE_TH": SCORE_TH, "CONF_TH": CONF_TH, "TOL_PX": TOL_PX,
                      "R_WIN": R_WIN, "LEFT_N": LEFT_N, "RIGHT_N": RIGHT_N,
                      "SERVE_N": SERVE_N, "HEAD_WINDOW": HEAD_WINDOW},
        "videos": len(vids), "processed": len(per_video), "errors": errors,
        "before": before, "after": after,
        "position_before": position_before,
        "position_after": position_after,
        "position_after_50px": position_after_50,
        "miss_class": dict(miss_cls), "miss_nearest_det": nb6_stats,
        "fp_class": dict(fp_cls), "fp_near_dist": dist_stats(fp_near),
        "fp_hmax": {k: round(v, 4) for k, v in
                    zip(("p05", "p50", "p95", "max"),
                        (pct(fp_hmax, q) for q in (0.05, 0.5, 0.95, 1.0)))}
        if fp_hmax else {},
        "fill": {"candidates": len(all_fill), "predicted": len(fills_ok),
                 "in_50px": fill_in50,
                 "class": dict(fill_cls), "dist_gt": fill_dist,
                 "heat": fill_heat, "methods": dict(fill_method)},
        "head_fill": head_fill,
        "conditions": conditions,
        "calib": calib,
        "structural": {
            "miss_struct_uncovered": agg["miss_struct"],
            "note": ("真实帧 f 的结果在缓存第 fid=f+1 行；缓存只有 fid=0..n_frames-1，"
                     "所以每条视频的**最后一帧在官方 1 帧滞后流水线下没有任何输出**"
                     "（预热/收尾结构性问题，不是模型漏检）。它已从 miss 里单独拆出。"),
            "warmup_miss_frames_le2": miss_cls.get("预热段(f<=2)", 0),
            "isolated_total": miss_cls.get("孤立单帧空洞", 0),
            "isolated_with_conf_gate": len(all_fill),
        },
        "heat_reads": hr.reads, "heat_misses": hr.misses,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (outdir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    write_jsonl(outdir / "per_video.jsonl", per_video)
    write_jsonl(outdir / "miss_frames.jsonl", all_miss)
    write_jsonl(outdir / "fp_frames.jsonl", all_fp)
    write_jsonl(outdir / "fills.jsonl", all_fill)
    write_jsonl(outdir / "head_fills.jsonl", all_head)
    write_jsonl(outdir / "calib_hit.jsonl", all_calib)
    write_jsonl(outdir / "calib_bg.jsonl", all_bg)

    print(f"[fill_lab] done {time.time() - t0:.0f}s "
          f"hit={before['hit']} miss={before['miss']} fp={before['fp']} "
          f"fills={len(fills_ok)} head_fills={len(all_head)} "
          f"(head true={len(head_true)} false={len(head_false)}) "
          f"heat_reads={hr.reads}", flush=True)
    return 0


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
