#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/matrix_experiment.py —— 矩阵实验（离线 / 纯 CPU / 零推理）。

═══════════════════════════════════════════════════════════════════════════════
本轮要回答的问题（用户 2026-10-12 指定）
───────────────────────────────────────────────────────────────────────────────
  热图阈值 SCORE_TH : 0.5 / 0.6 / 当前标准 0.7      （3 档）
  中间补球 gap 上限 : 1 帧 / 2 帧                   （2 档）
  首帧补球          : 开 / 关                        （2 档）
  => 例如 4 x 4 x 2 = 32 次（阈值/gap/首帧由 --ths/--gaps/--heads 指定）

每次都要给出"每一个训练集帧正确与否"的逐帧判定：
  TP = 有球标注 & 有输出
  FN = 有球标注 & 无输出
  FP = 无球标注 & 有输出
  TN = 无球标注 & 无输出
  STRUCT = 每条视频真实末帧（官方 1 帧滞后下结构性无输出，单列不计入）

═══════════════════════════════════════════════════════════════════════════════
为什么不需要 GPU（但仍可用 .venv-gpu 运行）
───────────────────────────────────────────────────────────────────────────────
热图已经全量缓存在 A_tools/cache/pingpang_heat/train（154 条 / 20.96 GB）。
本实验只是"把缓存热图按不同阈值重新解码 + 补球 + 对账"，瓶颈是磁盘 I/O 与
CPU 上的一次 numpy 质心，GPU 插不上手，也不需要再跑任何推理。GPU（RTX 5060,
.venv-gpu 的 CUDAExecutionProvider）已在位，若要重算热图它随时可用，但本脚本用不到。

═══════════════════════════════════════════════════════════════════════════════
口径（全部写死，避免事后解释）
───────────────────────────────────────────────────────────────────────────────
  · 真实第 f 帧的热图 = 热图缓存第 fid=f+1 行的 ch1（官方 [old,mid,new] 的 mid）；
  · 官方解码 = mask = heat > th 的 conf 加权质心，conf = mask 内最大；
  · 检出存在 = 该帧质心存在（即全图最大 > th），与 A 层既有评价框架一致；
  · 中间补球 = 两段检测之间缺口长度 1..gap 的每一帧，用左右各 3 点的加权最小二乘
    折线求交点（退化退回左右最近点插值），与 A_audit/fill_lab.py 同一算法；
  · 首帧补球 = A_audit/fill_lab.py 的 find_head_fill：第一个检测 f0 之前的最后一帧
    t=f0-1（t in 0..9、t 帧确无检测），用 f0 与下一个检测 f1 求速度反推一帧；
  · 补球候选只看检测（不看 GT）；补出来的帧若正好无球标注，就是 FP —— 这是诚实口径。

只读 pingpang/train_data 与 A_tools/cache/pingpang_heat；只写 matrix_exp/。
不 import A_tools/A_audit 的任何模块，避免离线时的依赖/导入面。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

# ── 路径 ────────────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent
TRAIN_ROOT = REPO / "pingpang" / "train_data"
ANN_ROOT = TRAIN_ROOT / "annotations"
HEAT_ROOT = REPO / "A_tools" / "cache" / "pingpang_heat" / "train"
DET_CACHE_ROOT = REPO / "A_tools" / "cache" / "pingpang_train"
DEFAULT_OUT = REPO / "matrix_exp"

# ── 常量 ────────────────────────────────────────────────────────────────────
IN_H, IN_W = 288, 512
HEAT_SHAPE = (3, IN_H, IN_W)
HEAT_Q = 20000.0
FRAME_BYTES = 3 * IN_H * IN_W * 2          # int16
CH_BYTES = IN_H * IN_W * 2                 # 单个通道 int16（ch1 的字节数）

CONF_TH = 0.75
LEFT_N, RIGHT_N = 3, 3
HEAD_WINDOW = 10
TOL_PX = 50.0

THS_ALL = [0.70, 0.60, 0.50]               # 0.70 = 当前标准
GAPS_ALL = [1, 2]
HEADS_ALL = [False, True]


# ═══════════════════════════════════════════════════════════════════════════
# 日志：同时写屏 + 写文件（保证双击后有完整日志）
# ═══════════════════════════════════════════════════════════════════════════
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:  # noqa: BLE001
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:  # noqa: BLE001
                pass


# ═══════════════════════════════════════════════════════════════════════════
# 基础工具
# ═══════════════════════════════════════════════════════════════════════════
def dist(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 3)
    i = q * (len(sorted_vals) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    if lo == hi:
        return round(float(sorted_vals[lo]), 3)
    f = i - lo
    return round(float(sorted_vals[lo] * (1 - f) + sorted_vals[hi] * f), 3)


def dist_stats(vals) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(s),
        "median": pct(s, 0.50),
        "mean": round(float(np.mean(s)), 3),
        "p90": pct(s, 0.90),
        "p99": pct(s, 0.99),
        "max": round(float(s[-1]), 3),
        "le_50px_ratio": round(sum(1 for v in s if v <= TOL_PX) / len(s), 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 热图缓存读取
# ═══════════════════════════════════════════════════════════════════════════
class HeatReader:
    def __init__(self):
        self._fh = {}
        self._meta = {}
        self.reads = 0
        self.misses = 0

    def meta(self, jl: Path) -> dict:
        key = str(jl)
        if key not in self._meta:
            with jl.open(encoding="utf-8") as fh:
                self._meta[key] = json.loads(fh.readline())
        return self._meta[key]

    def ch1(self, binp: Path, frame: int):
        key = str(binp)
        fh = self._fh.get(key)
        if fh is None:
            try:
                fh = open(binp, "rb")
            except OSError:
                self.misses += 1
                return None
            self._fh[key] = fh
        # 只读 ch1（中间帧通道）：布局 [ch0, ch1, ch2]，省掉 2/3 的磁盘读
        fh.seek((frame + 1) * FRAME_BYTES + CH_BYTES)
        raw = fh.read(CH_BYTES)
        self.reads += 1
        if len(raw) < CH_BYTES:
            self.misses += 1
            return None
        vol = np.frombuffer(raw, dtype=np.int16).reshape(IN_H, IN_W)
        return vol.astype(np.float32) / HEAT_Q

    def close_all(self):
        for fh in self._fh.values():
            try:
                fh.close()
            except Exception:  # noqa: BLE001
                pass
        self._fh.clear()


def list_videos(only=None):
    out = []
    if not HEAT_ROOT.is_dir():
        return out
    pats = sorted(HEAT_ROOT.glob("*/*.jsonl")) + sorted(HEAT_ROOT.glob("*.jsonl"))
    for jl in pats:
        vid = jl.stem
        binp = jl.with_suffix(".bin")
        if not binp.exists():
            continue
        if only and vid not in only:
            continue
        out.append((vid, jl.parent.name, jl, binp))
    return out


def load_gt(vid: str) -> dict:
    parts = vid.split("_")
    if len(parts) < 3:
        return {}
    p = ANN_ROOT / parts[1] / (parts[2] + ".json")
    if not p.exists():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for fr in doc.get("frames", []):
        ball = None
        for a in fr.get("annotations", []):
            if a.get("label") == "ball":
                boxes = a.get("bbox_xyxy") or []
                if boxes:
                    ball = boxes[0]
                    break
        if ball:
            out[int(fr["frame_id"])] = ((float(ball[0]) + float(ball[2])) / 2.0,
                                        (float(ball[1]) + float(ball[3])) / 2.0)
    return out


def load_det_cache(vid: str, group: str):
    p = DET_CACHE_ROOT / group / (vid + ".jsonl")
    if not p.exists():
        return None
    rows = {}
    try:
        with p.open(encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows[r["fid"]] = r
    except Exception:  # noqa: BLE001
        return None
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# 官方解码（全图 >th 的 conf 加权质心）
# ═══════════════════════════════════════════════════════════════════════════
def decode_centroid(heat, th: float, w: int, h: int):
    mask = heat > th
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    ww = heat[ys, xs].astype(np.float64)
    tot = float(ww.sum())
    if tot <= 0:
        return None
    cx = float((xs * ww).sum() / tot) * w / float(IN_W)
    cy = float((ys * ww).sum() / tot) * h / float(IN_H)
    return (cx, cy, float(ww.max()))


# ═══════════════════════════════════════════════════════════════════════════
# 中间补球：左右折线交点（与 A_audit/fill_lab.py 同一算法）
# ═══════════════════════════════════════════════════════════════════════════
def _wls(ts, vs, ws):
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


def predict_fill(det, f: int, left_n: int = LEFT_N, right_n: int = RIGHT_N):
    n = len(det)
    L = [ff for ff in range(f - left_n, f) if 0 <= ff < n and det[ff] is not None]
    R = [ff for ff in range(f + 1, f + 1 + right_n) if 0 <= ff < n and det[ff] is not None]

    def interp():
        if L and R:
            f1, f2 = L[-1], R[0]
            p1, p2 = det[f1], det[f2]
            t = (f - f1) / float(f2 - f1)
            return {"method": "interp", "x": p1[0] + (p2[0] - p1[0]) * t,
                    "y": p1[1] + (p2[1] - p1[1]) * t}
        if L:
            p1 = det[L[-1]]
            return {"method": "hold_left", "x": p1[0], "y": p1[1]}
        if R:
            p1 = det[R[0]]
            return {"method": "hold_right", "x": p1[0], "y": p1[1]}
        return {"method": "none", "x": None, "y": None}

    if len(L) < 2 or len(R) < 2:
        return interp()
    tL_ = np.array(L, float)
    tR_ = np.array(R, float)
    wL = np.array([det[ff][2] for ff in L], float)
    wR = np.array([det[ff][2] for ff in R], float)
    ax1 = _wls(tL_, np.array([det[ff][0] for ff in L], float), wL)
    ay1 = _wls(tL_, np.array([det[ff][1] for ff in L], float), wL)
    ax2 = _wls(tR_, np.array([det[ff][0] for ff in R], float), wR)
    ay2 = _wls(tR_, np.array([det[ff][1] for ff in R], float), wR)
    if not all((ax1, ay1, ax2, ay2)):
        return interp()
    det_m = ax1[0] * (-ay2[0]) - (-ax2[0]) * ay1[0]
    if abs(det_m) < 1e-9:
        return interp()
    r1 = ax2[1] - ax1[1]
    r2 = ay2[1] - ay1[1]
    tL = (r1 * (-ay2[0]) - (-ax2[0]) * r2) / det_m
    tR = (ax1[0] * r2 - r1 * ay1[0]) / det_m
    if not (math.isfinite(tL) and math.isfinite(tR)):
        return interp()
    if abs(tL - f) > left_n + 1.0 or abs(tR - f) > right_n + 1.0:
        return interp()
    x = ax1[0] * tL + ax1[1]
    y = ay1[0] * tL + ay1[1]
    x2 = ax2[0] * tR + ax2[1]
    y2 = ay2[0] * tR + ay2[1]
    if abs(x - x2) > 3.0 or abs(y - y2) > 3.0:
        return interp()
    return {"method": "intersect", "x": x, "y": y}


def apply_middle_fill(det, max_gap: int):
    """在缺口长度 1..max_gap 的每一帧插入补点。返回 (new_det, src)；src 1=补点。"""
    n = len(det)
    out = list(det)
    src = [0] * n
    f = 0
    while f < n:
        if out[f] is not None:
            f += 1
            continue
        a = f - 1
        if a < 0:                      # 开头空洞：交给首帧补球，这里不补
            b = f
            while b < n and out[b] is None:
                b += 1
            f = b
            continue
        b = f
        while b < n and out[b] is None:
            b += 1
        if b >= n:                     # 尾巴空洞：没有右侧信息，不补
            break
        glen = b - a - 1
        if 1 <= glen <= max_gap:
            conf = min(out[a][2], out[b][2]) * 0.5
            for ff in range(a + 1, b):
                pr = predict_fill(det, ff)          # 用原始 det，避免顺序依赖
                if pr["x"] is not None:
                    out[ff] = (pr["x"], pr["y"], conf)
                    src[ff] = 1
        f = b
    return out, src


# ═══════════════════════════════════════════════════════════════════════════
# 首帧补球（与 A_audit/fill_lab.py 的 find_head_fill 同一规则）
# ═══════════════════════════════════════════════════════════════════════════
def find_head_fill(det, head_window: int = HEAD_WINDOW):
    n = len(det)
    f0 = None
    for f in range(n):
        if det[f] is not None:
            f0 = f
            break
    if f0 is None:
        return None
    t = f0 - 1
    if t < 0 or t >= head_window or det[t] is not None:
        return None
    f1 = None
    for f in range(f0 + 1, n):
        if det[f] is not None:
            f1 = f
            break
    if f1 is None:
        return None
    step = f1 - f0
    vx = (det[f1][0] - det[f0][0]) / step
    vy = (det[f1][1] - det[f0][1]) / step
    return {"frame": t, "f0": f0, "f1": f1, "step": step,
            "x": det[f0][0] - vx * (f0 - t),
            "y": det[f0][1] - vy * (f0 - t)}


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def preflight(ths, gaps, heads) -> int:
    print("═" * 74)
    print(" 乒乓球 A 层 12 组合矩阵实验 —— 离线自检（不读热图）")
    print("═" * 74)
    print(" 仓库            :", REPO)
    print(" 训练标注        :", ANN_ROOT, "存在" if ANN_ROOT.is_dir() else "缺失")
    print(" 热图缓存        :", HEAT_ROOT, "存在" if HEAT_ROOT.is_dir() else "缺失")
    print(" 检测缓存(仅核对):", DET_CACHE_ROOT, "存在" if DET_CACHE_ROOT.is_dir() else "缺失")
    vids = list_videos()
    print(" 热图视频数      :", len(vids))
    ths_s = ", ".join(f"{t:g}" for t in ths)
    print(" 阈值            :", ths_s)
    print(" 中间补球 gap 上限:", ", ".join(str(g) for g in gaps))
    print(" 首帧补球        :", ", ".join("开" if h else "关" for h in heads))
    print(" 组合数          :", len(ths) * len(gaps) * len(heads))
    n_missing_ann = 0
    for vid, _g, _jl, _bp in vids[:5]:
        if not load_gt(vid):
            n_missing_ann += 1
    if not vids:
        print(" !! 找不到热图缓存，无法实验。请确认 A_tools/cache/pingpang_heat/train 完整。")
        return 2
    if n_missing_ann:
        print(f" !! 前 5 条里有 {n_missing_ann} 条读不到标注，请确认 pingpang/train_data 完整。")
    print(" 自检通过。")
    print("═" * 74)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="12 组合矩阵实验（离线，读缓存热图）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条视频（调试用）")
    ap.add_argument("--only", default="", help="逗号分隔的视频 ID 白名单")
    ap.add_argument("--ths", default=",".join(f"{t:g}" for t in THS_ALL))
    ap.add_argument("--gaps", default=",".join(str(g) for g in GAPS_ALL))
    ap.add_argument("--heads", default="0,1", help="0=关 1=开")
    ap.add_argument("--preflight", action="store_true", help="只自检，不跑")
    args = ap.parse_args()

    ths = [float(s) for s in args.ths.split(",") if s.strip()]
    gaps = [int(s) for s in args.gaps.split(",") if s.strip()]
    heads = [bool(int(s)) for s in args.heads.split(",") if s.strip()]

    if args.preflight:
        return preflight(ths, gaps, heads)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    frames_dir = outdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    logfh = open(outdir / "run.log", "w", encoding="utf-8")
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = Tee(real_out, logfh)
    sys.stderr = Tee(real_err, logfh)
    t0 = time.time()
    try:
        rc = _run(ths, gaps, heads, outdir, frames_dir, args)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout, sys.stderr = real_out, real_err
        try:
            logfh.close()
        except Exception:  # noqa: BLE001
            pass
    return rc


def _run(ths, gaps, heads, outdir: Path, frames_dir: Path, args) -> int:
    print("=" * 74)
    print(" 乒乓球 A 层 12 组合矩阵实验")
    print("  阈值:", ths, " gap上限:", gaps, " 首帧补球:", heads)
    print("  输出:", outdir)
    print("  开始:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 74)
    t0 = time.time()

    only = [s for s in args.only.split(",") if s] or None
    vids = list_videos(only)
    if args.limit:
        vids = vids[:args.limit]
    if not vids:
        print("!! 找不到热图缓存，终止。")
        return 2
    print(f"视频数: {len(vids)}")

    combos = []
    for th in ths:
        for gap in gaps:
            for head in heads:
                combos.append({
                    "name": f"th{th:.2f}_gap{gap}_head{'ON' if head else 'OFF'}",
                    "th": th, "gap": gap, "head": head,
                    "tp": 0, "fn": 0, "fp": 0, "tn": 0,
                    "struct_gt": 0, "struct_nogt": 0,
                    "dists": [],
                    "mid_fill": 0, "mid_fill_tp": 0, "mid_fill_fp": 0,
                    "head_fill": 0, "head_fill_tp": 0, "head_fill_fp": 0,
                    "rows": [],
                })

    hr = HeatReader()
    base_chk = {"frames": 0, "exist_mismatch": 0, "pos_gt_1px": 0, "pos_max": 0.0,
                "cache_missing": 0}
    errors = []
    base_th = 0.70 if any(abs(t - 0.70) < 1e-9 for t in ths) else None

    for i, (vid, group, jl, binp) in enumerate(vids, 1):
        try:
            head = hr.meta(jl)
            n = int(head["n_frames"])
            w = int(head["w"])
            h = int(head["h"])
            gt = load_gt(vid)

            det_by_th = {th: [None] * n for th in ths}
            for f in range(n - 1):
                heat = hr.ch1(binp, f)
                if heat is None:
                    continue
                for th in ths:
                    det_by_th[th][f] = decode_centroid(heat, th, w, h)

            # ── 与 0.7 检测缓存核对（证明重放忠实）──────────────────────
            if base_th is not None:
                rows = load_det_cache(vid, group)
                if rows is None:
                    base_chk["cache_missing"] += 1
                else:
                    for f in range(n - 1):
                        r = rows.get(f + 1)
                        cache_has = bool(r is not None and not r.get("none") and "x" in r)
                        heat_has = det_by_th[base_th][f] is not None
                        base_chk["frames"] += 1
                        if cache_has != heat_has:
                            base_chk["exist_mismatch"] += 1
                        elif cache_has and heat_has:
                            d = dist(det_by_th[base_th][f],
                                     (float(r["x"]), float(r["y"])))
                            base_chk["pos_max"] = max(base_chk["pos_max"], d)
                            if d > 1.0:
                                base_chk["pos_gt_1px"] += 1

            # ── 12 组合 ────────────────────────────────────────────────
            for combo in combos:
                det = list(det_by_th[combo["th"]])
                src = ["none"] * n
                for f in range(n):
                    if det[f] is not None:
                        src[f] = "real"
                if combo["head"]:
                    hf = find_head_fill(det)
                    if hf is not None:
                        det[hf["frame"]] = (hf["x"], hf["y"], CONF_TH)
                        src[hf["frame"]] = "head"
                det, midsrc = apply_middle_fill(det, combo["gap"])
                for f in range(n):
                    if midsrc[f] == 1:
                        src[f] = "mid"

                combos_rows = combo["rows"]
                for f in range(n):
                    g = gt.get(f)
                    has_gt = g is not None
                    if f == n - 1:
                        if has_gt:
                            combo["struct_gt"] += 1
                        else:
                            combo["struct_nogt"] += 1
                        combos_rows.append((vid, f, "STRUCT", 1 if has_gt else 0,
                                            0, "none", ""))
                        continue
                    d = det[f]
                    if has_gt and d is not None:
                        cls = "TP"
                        combo["tp"] += 1
                        dd = dist(d, g)
                        combo["dists"].append(dd)
                        dist_str = round(dd, 3)
                    elif has_gt:
                        cls, dist_str = "FN", ""
                        combo["fn"] += 1
                    elif d is not None:
                        cls, dist_str = "FP", ""
                        combo["fp"] += 1
                    else:
                        cls, dist_str = "TN", ""
                        combo["tn"] += 1
                    if src[f] == "mid":
                        combo["mid_fill"] += 1
                        if cls == "TP":
                            combo["mid_fill_tp"] += 1
                        elif cls == "FP":
                            combo["mid_fill_fp"] += 1
                    elif src[f] == "head":
                        combo["head_fill"] += 1
                        if cls == "TP":
                            combo["head_fill_tp"] += 1
                        elif cls == "FP":
                            combo["head_fill_fp"] += 1
                    combos_rows.append((vid, f, cls, 1 if has_gt else 0,
                                        1 if d is not None else 0, src[f], dist_str))
        except Exception as e:  # noqa: BLE001
            errors.append({"video_id": vid, "error": f"{type(e).__name__}: {e}"})
            print(f"  !! {vid}: {type(e).__name__}: {e}")
        finally:
            hr.close_all()

        if i % 10 == 0 or i == len(vids):
            print(f"  [{i}/{len(vids)}] {vid}  {time.time()-t0:.0f}s  "
                  f"heat_reads={hr.reads}", flush=True)

    # ── 逐组合汇总 ──────────────────────────────────────────────────────
    summary_rows = []
    for combo in combos:
        tp, fn, fp, tn = combo["tp"], combo["fn"], combo["fp"], combo["tn"]
        recall = tp / max(1, tp + fn)
        precision = tp / max(1, tp + fp)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        summary_rows.append({
            "combo": combo["name"],
            "th": combo["th"], "gap": combo["gap"], "head": combo["head"],
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "struct_gt": combo["struct_gt"], "struct_nogt": combo["struct_nogt"],
            "gt_frames": tp + fn, "nogt_frames": fp + tn,
            "recall": round(recall, 5),
            "precision": round(precision, 5),
            "f1": round(f1, 5),
            "fp_rate_nogt": round(fp / max(1, fp + tn), 5),
            "position": dist_stats(combo["dists"]),
            "mid_fill": combo["mid_fill"],
            "mid_fill_tp": combo["mid_fill_tp"],
            "mid_fill_fp": combo["mid_fill_fp"],
            "head_fill": combo["head_fill"],
            "head_fill_tp": combo["head_fill_tp"],
            "head_fill_fp": combo["head_fill_fp"],
        })

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": "train 154 条 / 逐帧 ball bbox · 团队自测口径，非官方分",
        "config": {"ths": ths, "gaps": gaps, "heads": heads,
                   "conf_th": CONF_TH, "head_window": HEAD_WINDOW,
                   "left_n": LEFT_N, "right_n": RIGHT_N, "tol_px": TOL_PX},
        "videos": len(vids),
        "videos_processed": len(vids) - len(errors),
        "errors": errors,
        "base_check_vs_0.7_detection_cache": base_chk,
        "combos": summary_rows,
        "notes": [
            "TP=有球标注&有输出；FN=有球标注&无输出；FP=无球标注&有输出；TN=无球标注&无输出。",
            "每条视频真实末帧在官方 1 帧滞后下结构性无输出，记 STRUCT 并单列，不计入 TP/FN/FP/TN。",
            "热图阈值为 SCORE_TH：检出存在 = 全图最大 > th，位置 = >th 像素的 conf 加权质心。",
            "中间补球用左右各 3 点加权最小二乘折线交点；首帧补球只补第一个检测前的那一帧。",
            "补球候选只看检测、不看 GT；补到无球标注帧就是 FP（诚实口径）。",
            "本实验吃已缓存热图，纯 CPU、零推理；GPU 不是瓶颈，也不需要。",
        ],
        "elapsed_sec": round(time.time() - t0, 1),
        "heat_reads": hr.reads,
        "heat_misses": hr.misses,
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── 逐帧 CSV ────────────────────────────────────────────────────────
    for combo in combos:
        p = frames_dir / (combo["name"] + ".csv")
        with p.open("w", encoding="utf-8", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["video_id", "frame", "cls", "has_gt", "detected",
                         "source", "dist_gt_px"])
            wr.writerows(combo["rows"])

    # ── REPORT.md ───────────────────────────────────────────────────────
    def g(r, k, d=""):
        v = r.get(k)
        return d if v is None else v

    lines = []
    A = lines.append
    th_s = " / ".join(f"{t:g}" for t in ths)
    gap_s = " / ".join(str(x) for x in gaps)
    n_combo = len(ths) * len(gaps) * len(heads)
    A(f"# A 层矩阵实验（热图阈值 {th_s} × 中间补球 gap 上限 {gap_s} × 首帧补球 关/开）")
    A("")
    A(f"> 生成：{summary['generated_at']}｜数据：train 154 条 / 逐帧 ball bbox｜团队自测口径，非官方分")
    A("> 纯 CPU、零推理，读已缓存热图（A_tools/cache/pingpang_heat/train）。")
    A("")
    A("## 0. 一句话")
    A("")
    A(f"固定热图阈值 SCORE_TH（{th_s}）× 中间补球 gap 上限（{gap_s}）× 首帧补球（关 / 开），")
    A(f"共 {n_combo} 组；每组给出逐帧 TP/FN/FP/TN（见 frames/ 下 {n_combo} 个 CSV）与汇总指标。")
    A("")
    A(f"## 1. {n_combo} 组汇总（按 recall 降序）")
    A("")
    A("| # | 组合 | TP | FN | FP | TN | recall | precision | F1 | FP率(无球) | 位置中位 | <=50px | 中补(TP/FP) | 首补(TP/FP) |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    ordered = sorted(summary_rows, key=lambda r: (-r["recall"], -r["precision"]))
    for i, r in enumerate(ordered, 1):
        pos = r["position"]
        A(f"| {i} | {g(r,'combo')} | {g(r,'tp')} | {g(r,'fn')} | {g(r,'fp')} | {g(r,'tn')} | "
          f"{r['recall']*100:.2f}% | {r['precision']*100:.2f}% | {r['f1']*100:.2f}% | "
          f"{r['fp_rate_nogt']*100:.2f}% | {pos.get('median')} | "
          f"{pos.get('le_50px_ratio',0)*100:.2f}% | "
          f"{g(r,'mid_fill_tp')}/{g(r,'mid_fill_fp')} | {g(r,'head_fill_tp')}/{g(r,'head_fill_fp')} |")
    A("")
    A("## 2. 怎么读")
    A("")
    A("- 只比同一行之外的一个变量：例如固定 gap=1、head=关，看 th 从 0.70 降到 0.50 的 recall/precision/FP变化。")
    A("- recall = TP/(TP+FN)（只看有球帧）；precision = TP/(TP+FP)；FP率 = FP/(FP+TN)（只看无球帧）。")
    A("- 位置中位/<=50px 只在 TP 帧上算。补出来的帧若命中球标注算 TP、若落在无球帧算 FP。")
    A("- 中补(TP/FP) = 中间补球插入的帧里有多少 TP / 多少 FP；首补(TP/FP) 同理。")
    A("")
    A("## 3. 产物")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A(f"| summary.json | {n_combo} 组完整指标 + 配置 + 与 0.7 检测缓存的一致性核对 |")
    A(f"| frames/th*_gap*_head*.csv | {n_combo} 个逐帧表（video_id, frame, cls, has_gt, detected, source, dist_gt_px） |")
    A("| run.log | 本次运行的完整控制台日志 |")
    A("")
    A("## 4. 口径与红线")
    A("")
    A("- 检出存在 = 全图最大 > SCORE_TH；位置 = >th 像素的 conf 加权质心（官方 ball_detector 规则）。")
    A("- 真实第 f 帧对应热图缓存第 f+1 行的 ch1；每条视频真实末帧结构性无输出，记 STRUCT 单列。")
    A("- 中间补球与首帧补球都只看检测、不看 GT；补到无球标注帧即为 FP。")
    A("- 未改 core/、run.py、validate.py、solution.py、ball_detector.py；只写 matrix_exp/。")
    (outdir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ── 终端速览 ────────────────────────────────────────────────────────
    print("")
    print("=" * 74)
    print(" 结果速览（按 recall 降序）")
    print(" 组合                        TP    FN    FP    TN   recall  prec    F1")
    print("-" * 74)
    for r in ordered:
        print(f" {r['combo']:<26} {r['tp']:>6} {r['fn']:>5} {r['fp']:>5} {r['tn']:>5}"
              f"  {r['recall']*100:>6.2f}% {r['precision']*100:>6.2f}% {r['f1']*100:>6.2f}%")
    print("=" * 74)
    print(f"0.7 与检测缓存一致性: 帧={base_chk['frames']} 存在性不一致={base_chk['exist_mismatch']} "
          f"位置>1px={base_chk['pos_gt_1px']} max={base_chk['pos_max']:.4f}px")
    print(f"完成 用时 {summary['elapsed_sec']}s  heat_reads={hr.reads}  错误={len(errors)}")
    print(f"结果目录: {outdir}")
    print(f"逐帧CSV : {frames_dir}")
    print(f"汇总    : {outdir / 'REPORT.md'}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
