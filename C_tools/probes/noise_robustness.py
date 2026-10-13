# -*- coding: utf-8 -*-
"""坐标噪声稳健性：70.20 在"坐标微漂"下能守住多少分？

回答 D 的风险提示（"安全余量只有 0.2~1.0，CPU→GPU 的坐标微漂就可能击穿"）：
给缓存里每个检测点 (x, y) 加高斯噪声后**重放整条流水线**（官方规则 → 补丁 →
后视过滤 → 台面核验），看总分什么时候开始掉。B 部分是**整体平移**，模拟系统性偏置。

实测（2026-10-13，σ 每档 10 次；含"弹道一致性"规则后的定稿配置）
--------------------------------------------------------
  σ=0.00  → 70.51          0° F1 0.9500 / 45° 0.917
  σ=0.01  → 70.51          0.9500     ← A 实测的 CPU↔GPU 坐标差就在这个量级
  σ=0.05  → 70.51          0.9500
  σ=0.10  → 70.32(69.39~70.51)
  σ=0.25  → 68.90(68.21~69.93)  0.9276
  σ=0.50  → 67.53(65.72~69.07)  0.8976

  整体平移 +dy/+dx ≤0.5px → 70.51 不变；平移 1.0px → 70.20（45° 掉一点）
  （加规则前的同口径数字：70.20 / 70.20 / 70.20 / 70.01 / 68.60 / 67.23）

结论：**决策边界确实很近（0.25px 噪声就掉 1.6 分），但真实后端漂移是 0.01px 量级，
在这个量级上分数一分不掉。** 敏感性预算：要守住 ≥70 分，后端坐标差需 ≤0.1px；
放宽到 0.25px 就是 68.6 分。

Run:  D:\\python\\python.exe C_tools\\probes\\noise_robustness.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import c_replay as R                                            # noqa: E402
import eval_off as E                                            # noqa: E402

CACHE = E.load_cache()
SIGMAS = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5]
TRIALS = 10
SHIFTS = [0.0, 0.25, 0.5, 1.0]


def perturb(cache, rng, sigma):
    c = copy.deepcopy(cache)
    for vid in c:
        for r in c[vid]["recs"]:
            if not r.get("none"):
                r["x"] = float(r["x"]) + rng.normal(0.0, sigma)
                r["y"] = float(r["y"]) + rng.normal(0.0, sigma)
    return c


def shifted(cache, dx, dy):
    c = copy.deepcopy(cache)
    for vid in c:
        for r in c[vid]["recs"]:
            if not r.get("none"):
                r["x"] = float(r["x"]) + dx
                r["y"] = float(r["y"]) + dy
    return c


def score(cache):
    base = {vid: R.official_rule(cache[vid]["recs"]) for vid in cache}
    return E.evaluate(preds=E.predict(cache=cache, base=base))


def main() -> int:
    print("== A. 逐点独立噪声（模拟后端数值抖动）==")
    print("%-9s %-26s %-26s %s" % ("sigma(px)", "总分/75 (最小~最大)", "0° F1 (最小~最大)", "45°/90° F1"))
    for sigma in SIGMAS:
        sc, f0, f45, f90 = [], [], [], []
        for trial in range(TRIALS if sigma > 0 else 1):
            rng = np.random.default_rng(1000 + trial)
            r = score(CACHE if sigma == 0 else perturb(CACHE, rng, sigma))
            sc.append(r["score"])
            f0.append(r["per"]["0度"]["f1"])
            f45.append(r["per"]["45度"]["f1"])
            f90.append(r["per"]["90度"]["f1"])
        print("%-9.2f %-26s %-26s %s"
              % (sigma,
                 "%.2f (%.2f~%.2f)" % (np.mean(sc), min(sc), max(sc)),
                 "%.4f (%.4f~%.4f)" % (np.mean(f0), min(f0), max(f0)),
                 "%.3f / %.3f" % (np.mean(f45), np.mean(f90))))
    print()
    print("== B. 整体平移（系统性偏置）==")
    for d in SHIFTS:
        r_dy = score(shifted(CACHE, 0.0, d))
        r_dx = score(shifted(CACHE, d, 0.0))
        r_bo = score(shifted(CACHE, d, d))
        print("  平移 %.2fpx: +dy %.2f 分 | +dx %.2f 分 | dx+dy 后 0°/45°/90° F1 = %.3f/%.3f/%.3f"
              % (d, r_dy["score"], r_dx["score"], r_bo["per"]["0度"]["f1"],
                 r_bo["per"]["45度"]["f1"], r_bo["per"]["90度"]["f1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
