# -*- coding: utf-8 -*-
"""几何法（换判据）的可行性闸门：我们到底有没有"球的大小"这个信号？（2026-10-15）

背景
----
0° 的失分里有**一类**是"y 极值 ≠ 触台帧"——`gt_vs_extremum.py` 量到 0° 只有 12/21 对齐，
还有偏移 7~9 帧的点。**只有换判据（用球相对台面的高度过零，而不是图像 y 极值）才可能修它。**

而"高度"需要**球到相机的距离**；单目下距离只能从**球的成像大小**推。
先前 `ball_bottom_probe.py` 的结论是"球的成像半径几乎恒定 ⇒ 用 y+α·r 判极值纯 no-op"，
所以整条路看起来是死的。**本脚本重新查这件事，结论是那条结论下得太早。**

信号在哪
--------
`ball_detector.detect()` 只返回 `x/y/conf`（没有尺寸）。但评测缓存里保留了热图的
`hmax`（峰值）与 `hmean`（全图均值）。若热图是一个 blob，则

    hmean ≈ (峰值 × blob 面积) / 图像像素数
    ⇒ 面积 ∝ hmean / hmax    ⇒  **像半径代理 r ≈ sqrt(hmean / hmax)**

实测（公开集 5 条 0° 视频）
---------------------------
  * r 代理**在同一个视频内部变化 1.34 ~ 1.67 倍** ⇒ 它不是常数，是**真信号**；
  * 用**同一套程序**找局部极值（GT ±15 帧内）并与 GT 对齐：

        现行判据（y 极值）        11 / 21
        r 代理极值（几何）        15 / 21

  ⇒ 尺寸信号**存在**，且比 y 极值更贴 GT；但 n=21 上差 4 个点（二项噪声 ≈2.3 个）
    **还不足以定论**，必须走完标定才能判。

⚠ 边界：这个探针只回答"信号在不在"，**不是**"几何法一定能提分"。
标定还要过两关：① r→距离的映射（受透视影响，只有 5 条 0° 视频可标定，易过拟合）；
② 台面四边形（现在的框缓存是轴对齐 x1,y1,x2,y2，**不足以恢复单应**，要改 TableDetector 输出角点）。

用法：D:\\python\\python.exe C_tools\\probes\\geometry_gate_probe.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402

CACHE = eval_off.load_cache()
GT = eval_off.GT
ANGLE = eval_off.ANGLE
SPAN = 15


def radius_proxy(rec) -> float:
    return math.sqrt(max(rec["hmean"], 1e-12) / max(rec["hmax"], 1e-9))


def align(vid, series):
    """GT ±SPAN 帧内找局部极值，统计 |offset| <= 1 的点数。"""
    fids = sorted(series)
    idx = {f: i for i, f in enumerate(fids)}
    hit, total = 0, 0
    for g in GT.get(vid, []):
        gf = int(g["frame_id"])
        total += 1
        best = 99
        for f in fids:
            if abs(f - gf) > SPAN:
                continue
            i = idx[f]
            if i == 0 or i == len(fids) - 1:
                continue
            a, b, c = series[fids[i - 1]], series[f], series[fids[i + 1]]
            if (a < b > c) or (a > b < c):
                best = min(best, abs(f - gf))
        if best <= 1:
            hit += 1
    return hit, total


def main() -> int:
    print("闸门：hmean/hmax 能不能当\"球的像面积\"用（公开集 0°）")
    print("%-9s %8s %10s %10s %9s %14s %14s"
          % ("video", "GT点", "r代理min", "r代理max", "max/min", "y极值对齐", "r代理对齐"))
    ty = tr = n = 0
    for vid in sorted(CACHE):
        if not str(ANGLE[vid]).startswith("0"):
            continue
        recs = [r for r in CACHE[vid]["recs"] if not r.get("none")]
        if len(recs) < 10:
            continue
        y = {r["fid"]: r["y"] for r in recs}
        rp = {r["fid"]: radius_proxy(r) for r in recs}
        ay, m = align(vid, y)
        ar, _ = align(vid, rp)
        ty += ay
        tr += ar
        n += m
        vals = list(rp.values())
        print("%-9s %8d %10.5f %10.5f %9.2f %10d/%-3d %10d/%-3d"
              % (vid, m, min(vals), max(vals), max(vals) / min(vals), ay, m, ar, m))
    print()
    print("合计 /%d ：  现行判据（y 极值） %d    r 代理（几何） %d" % (n, ty, tr))
    print("⇒ 尺寸信号存在；但 n=%d 上差 %d 个点，还不足以定论，需要走完标定。" % (n, tr - ty))
    return 0


if __name__ == "__main__":
    sys.exit(main())
