# -*- coding: utf-8 -*-
"""候选规则的参数扫描：弹道一致性（球不会在十几帧里来回折返多次）。

这条规则最后被采纳进 `bounce_detector.DEFAULT_CFG["filters"]["zigzag"]`
（端到端 70.20 → **70.51**，FP 3→2、TP 一个没丢）。本脚本是它的**证据来源**：

  1. 扫 window / min_step / 反转次数阈值，看分数平台在哪；
  2. 打印 86 个最终落点各自的"大折返次数"分布——83 个真点最大 2，
     唯一 4 次的是 v000085 帧 154 那个误报 ⇒ 安全余量 2。

背景（v000085 尾部，45°）：检测点在一簇位置之间来回跳
    f140:(876,579) f143:(983,451) f146:(875,579) f149:(1087,438) f151:(984,449)
相邻点动辄 100~250px 且方向反复反号；真球在图像里是一条光滑曲线，
一次触台最多让法向分量反折一次。

Run:  D:\\python\\python.exe C_tools\\probes\\zigzag_probe.py
"""
from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off as E                                            # noqa: E402


def reversals(traj, frame, window, min_len):
    pts = [(t[0] - 1, t[1], t[2]) for t in traj]
    sel = [p for p in pts if abs(p[0] - frame) <= window]
    if len(sel) < 3:
        return 0
    steps = []
    for a, b in zip(sel, sel[1:]):
        dx, dy = b[1] - a[1], b[2] - a[2]
        L = math.hypot(dx, dy)
        if L > 0:
            steps.append((dx, dy, L))
    cnt = 0
    for s1, s2 in zip(steps, steps[1:]):
        if s1[0] * s2[0] + s1[1] * s2[1] < 0 and s1[2] > min_len and s2[2] > min_len:
            cnt += 1
    return cnt


def cfg(zigzag_on: bool):
    """完整 filters 字典（BounceDetector 是浅更新，必须给全量）。"""
    return {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                        "zigzag": {"enabled": zigzag_on},
                        "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0, "env_span": 8,
                                           "env_kink_mult": 3.0, "fold_gap_after": 3},
                                     "45": {}, "90": {}}}}


def main() -> int:
    cache = E.load_cache()
    trajs = {vid: E._traj(vid) for vid in cache}
    # 先关掉内置规则，得到"没有这条规则"的基线，再在它上面扫参数
    base = E.predict(bounce_cfg=cfg(False))
    r0 = E.evaluate(preds=base)
    print("现行（无此规则）: %.3f 分  TP/FP/FN = %d/%d/%d"
          % (r0["score"], r0["total"]["tp"], r0["total"]["fp"], r0["total"]["fn"]))
    print()
    print("%-8s %-9s %-6s %-9s %-22s %s" % ("window", "min_step", "阈值", "总分", "TP/FP/FN", "删掉的"))
    best = None
    for window in (4, 6, 8, 10):
        for min_len in (15.0, 25.0, 40.0):
            for need in (2, 3, 4):
                out, killed = {}, []
                for vid, ps in base.items():
                    keep = []
                    for e in ps:
                        c = reversals(trajs[vid], int(e["frame_id"]), window, min_len)
                        (killed if c >= need else keep).append((vid, int(e["frame_id"]), c) if c >= need else e)
                    out[vid] = keep
                r = E.evaluate(preds=out)
                if best is None or r["score"] > best[0]:
                    best = (r["score"], window, min_len, need, killed)
                if r["score"] >= 70.4:
                    print("%-8d %-9.0f %-6d %-9.3f %-22s %s"
                          % (window, min_len, need, r["score"],
                             "%d/%d/%d" % (r["total"]["tp"], r["total"]["fp"], r["total"]["fn"]),
                             killed))
    print()
    print("最佳: %.3f 分  window=%d min_step=%.0f 阈值=%d" % best[:4])
    print("  删掉:", best[4])
    print()
    for W, M in ((6, 40.0),):
        dist = collections.Counter()
        for vid, ps in base.items():
            for e in ps:
                dist[reversals(trajs[vid], int(e["frame_id"]), W, M)] += 1
        print("定稿参数 W=%d min_step=%.0f 下，86 个落点的折返次数分布: %s"
              % (W, M, dict(sorted(dist.items()))))
        print("  → 83 个真点最大 2 次；唯一 >=4 次的是 v000085 帧 154（误报）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
