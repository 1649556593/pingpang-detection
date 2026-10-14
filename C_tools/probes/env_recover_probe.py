# -*- coding: utf-8 -*-
"""env 第五条候选（量化版"回升"）：真触台会**回升掉大部分下落量**，出界不会。

前一条候选（"有没有回升"）用的是阈值 0，太弱——4 个误报后面的球也都"回升了"。
这里量**幅度**：
    回落量 fall = y_event - y_prev          （触台前球在图像里下落了多少）
    回升量 rise = y_event - min(y_after)    （触台后球回升了多少，只看之后 N 帧）
判据候选：只删「rise / fall < t」的点（= 掉下去之后基本没回来 = 出界/落地）。
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent           # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import statistics


import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector                      # noqa: E402

N_AFTER = 12


def is_tp(vid, e):
    for g in E.GT.get(vid, []):
        if abs(g["frame_id"] - int(e["frame_id"])) <= 1 and \
                ((g["x"] - e["x"]) ** 2 + (g["y"] - e["y"]) ** 2) ** 0.5 <= 50:
            return True
    return False


def measure(traj, frame):
    idx = {t[0]: i for i, t in enumerate(traj)}
    k = idx.get(int(frame) + 1)
    if k is None or k < 1:
        return None
    y = traj[k][2]
    fall = y - traj[k - 1][2]
    after = [t[2] for t in traj[k + 1:k + 1 + N_AFTER]]
    if not after or fall <= 0:
        return None
    rise = y - min(after)
    return fall, rise, rise / fall


def main():
    preds = E.predict()
    base = E.load_baseline_pred()
    off = BounceDetector({"filters": {
        "reject_vx_reversal": True, "vx_reversal_min": 2.0, "zigzag": {"enabled": True},
        "by_angle": {"0": {"dx_max": 200.0, "env_span": 8, "env_kink_mult": 3.0,
                           "fold_gap_after": 3}, "45": {}, "90": {}}}})
    tp, fpd = [], []
    for vid in sorted(E.load_cache()):
        a = E.ANGLE[vid]
        if not str(a).startswith("0"):
            continue
        traj = E._traj(vid)
        for e in preds.get(vid, []):
            if is_tp(vid, e):
                m = measure(traj, e["frame_id"])
                if m:
                    tp.append((vid, int(e["frame_id"])) + m)
        ex = off.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        kept = off.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                        key=lambda e: e["frame_id"]),
                                 traj, angle=a, image_width=1920, image_height=1080)
        on = {(int(e["frame_id"]), round(float(e["x"]), 1)) for e in preds.get(vid, [])}
        for e in kept:
            if (int(e["frame_id"]), round(float(e["x"]), 1)) not in on:
                m = measure(traj, e["frame_id"])
                if m:
                    fpd.append((vid, int(e["frame_id"])) + m)

    print("%-9s %-6s %-9s %-9s %s" % ("video", "frame", "回落fall", "回升rise", "rise/fall"))
    print("-- 真点（不应删） --")
    for r in tp:
        print("%-9s %-6d %-9.1f %-9.1f %.2f" % r)
    print("-- env 删掉的（公开集上都是误报） --")
    for r in fpd:
        print("%-9s %-6d %-9.1f %-9.1f %.2f" % r)
    tr = sorted(x[4] for x in tp if x[4] is not None)
    er = sorted(x[4] for x in fpd if x[4] is not None)
    print()
    if tr:
        print("真点   rise/fall: 最小 %.2f 中位 %.2f 最大 %.2f" % (tr[0], tr[len(tr)//2], tr[-1]))
    if er:
        print("误报   rise/fall: 最小 %.2f 中位 %.2f 最大 %.2f" % (er[0], er[len(er)//2], er[-1]))
    print()
    print("判据候选：只删「rise/fall < t」")
    for t in (0.2, 0.3, 0.5, 0.7, 1.0):
        print("    t=%.1f → 命中 %d/%d，误伤真点 %d/%d"
              % (t, sum(1 for r in er if r < t), len(er),
                 sum(1 for r in tr if r < t), len(tr)))


if __name__ == "__main__":
    main()
