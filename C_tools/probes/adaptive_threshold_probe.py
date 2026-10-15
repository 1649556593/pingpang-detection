# -*- coding: utf-8 -*-
"""自适应阈值探针：让 0° 的折变下限跟着**每个视频自己的尺度**走（2026-10-15）。

动机
----
现行做法：0° 的拐折候选阈值 / 折变下限是**每个角度一个固定值**（5.0 / 7.0），
只按 `height/1080` 缩放。但"尺度"不止来自分辨率 —— 机位距离、压缩、球的大小、
轨迹噪声都会改变同一个物理事件的像素幅度。

本脚本先量前提，再测形式：

  1. **前提**：逐视频算轨迹的折变尺度（|kink| 的中位数），看跨视频差多少倍；
  2. **形式**：把 0° 的候选阈值改成 `c × 该视频的折变中位数`，扫 c，看公开集分。

实测（2026-10-15，公开集 15 条 / 1080p）
----------------------------------------
  前提：折变中位数跨视频 **2.75 ~ 8.70（3.16 倍）**，而阈值是固定值。
  形式：c = 1.2 / 1.4 时总分 **70.513**（与现行**完全相同**，0° 19/0/2）；
        c = 0.8/1.0 → 69.840；c = 1.6 → 68.558；c = 2.5 → 67.495。

怎么读这个结果
--------------
1. **"跟着自己的尺度走"这个形式能在公开集上不亏分**（c ∈ [1.2, 1.4] 是平台）——
   说明它至少是一个**可行的形式**，不是一改就崩。
2. ⚠ 但它**不能解释训练集为什么需要更宽松的阈值**：在 720p 上折变值整体变小，
   自适应形式给出的是**更低的**绝对阈值；而队长的低分辨率分支要的是**更高**的
   （参考值 18 → 720p 12）。⇒ **训练集 0° 的问题不是"尺度"，是分布**
   （弱折变里真落点的比例不一样）。这一条对判断队长那套改动很关键。
3. 要判定自适应形式在 720p / 训练集上到底好不好，**必须有训练集的逐帧轨迹**
   （现在只有预测，没有轨迹）⇒ 见给 A 的请求。

用法：D:\\python\\python.exe C_tools\\probes\\adaptive_threshold_probe.py
"""
from __future__ import annotations

import copy
import math
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402
from bounce_detector import BounceDetector, DEFAULT_CFG, kink_value  # noqa: E402

CACHE = eval_off.load_cache()
BOXES = eval_off.BOXES
GT = eval_off.GT
ANGLE = eval_off.ANGLE
BASE_PRED = eval_off.load_baseline_pred()


def traj_of(vid):
    return [(r["fid"], r["x"], r["y"], r["conf"]) for r in CACHE[vid]["recs"]
            if not r.get("none") and float(r.get("conf", 0)) >= 0.75]


def kink_scale(vid) -> float:
    t = traj_of(vid)
    ks = [abs(kink_value(t, i)) for i in range(1, len(t) - 1)]
    return statistics.median(ks) if ks else 0.0


SCALE = {v: kink_scale(v) for v in CACHE}


def predict_with(overrides):
    """overrides: {"0": lambda scale -> threshold}；只覆盖指定角度的候选阈值。"""
    out = {}
    for vid in sorted(CACHE):
        cfg = copy.deepcopy(DEFAULT_CFG)
        ang = ANGLE[vid]
        for a, fn in overrides.items():
            if str(ang).startswith(a):
                cfg["kink_threshold_by_angle"][a] = fn(SCALE[vid])
        det = BounceDetector(cfg)
        traj = traj_of(vid)
        ex = det.extra_events(traj, BASE_PRED.get(vid, []), angle=ang, image_height=1080)
        merged = sorted(list(BASE_PRED.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=ang, image_width=1920)
        final, by = [], {p[0]: i for i, p in enumerate(traj)}
        boxes = BOXES[vid]["boxes"]
        for e in kept:
            fid = int(e["frame_id"])
            j = by.get(fid + 1)
            if j is not None and 0 < j < len(traj) - 1:
                prev, cur, nxt = traj[j - 1], traj[j], traj[j + 1]
                gap = nxt[0] - cur[0]
                if gap > 1:
                    sb = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / (cur[0] - prev[0])
                    sa = math.hypot(nxt[1] - cur[1], nxt[2] - cur[2]) / gap
                    if min(sb, sa) > 0.5 and max(sb, sa) / min(sb, sa) > 4.0:
                        continue
            b = boxes[fid] if 0 <= fid < len(boxes) else None
            if b is not None and not (b[0] - 50 <= e["x"] <= b[2]
                                      and b[1] - 50 <= e["y"] <= b[3]):
                continue
            final.append(e)
        out[vid] = final
    return out


def score(preds):
    per = {}
    for vid, p in preds.items():
        t = eval_off.match_count(p, GT.get(vid, []))
        d = per.setdefault(str(ANGLE[vid])[0], {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t
        d["fp"] += len(p) - t
        d["fn"] += len(GT.get(vid, [])) - t
    s = 0.0
    for d in per.values():
        pr = d["tp"] / max(1, d["tp"] + d["fp"])
        rc = d["tp"] / max(1, d["tp"] + d["fn"])
        d["f1"] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        s += 25 * d["f1"]
    return s, per


def main() -> int:
    z = {v: round(SCALE[v], 2) for v in sorted(CACHE) if str(ANGLE[v]).startswith("0")}
    print("0° 各视频的折变中位数:", z)
    vals = list(SCALE.values())
    print("跨视频范围 %.2f ~ %.2f（%.2f 倍）—— 而阈值是固定的"
          % (min(vals), max(vals), max(vals) / min(vals)))
    s0, p0 = score(predict_with({}))
    print()
    print("固定阈值（现行）: 总分 %.3f  0° %.2f  (%d/%d/%d)"
          % (s0, 25 * p0["0"]["f1"], p0["0"]["tp"], p0["0"]["fp"], p0["0"]["fn"]))
    print()
    print("自适应：0° 候选阈值 = c × 该视频折变中位数")
    print("%-6s %10s %9s %14s" % ("c", "总分", "0°分", "0° TP/FP/FN"))
    for c in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.5):
        s, p = score(predict_with({"0": (lambda cc: (lambda sc: cc * sc))(c)}))
        d = p["0"]
        mark = "   <= 与现行同分" if abs(s - s0) < 1e-9 else ""
        print("%-6.1f %10.3f %9.2f %14s%s"
              % (c, s, 25 * d["f1"], "%d/%d/%d" % (d["tp"], d["fp"], d["fn"]), mark))
    return 0


if __name__ == "__main__":
    sys.exit(main())
