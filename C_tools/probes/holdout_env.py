# -*- coding: utf-8 -*-
"""0° 消融的 5 折留出：`env` 到底该不该留（无偏的**相对**判断）。

为什么需要它
------------
`env` 在两边方向相反：A 的训练集 0° 组删掉它 **+0.097 F1**，可见验证集删掉它 **−1.80 分**。
两边都有偏（验证集是 `env` 的调参集、对它有利；训练集是模型见过的数据、绝对分偏乐观），
所以只能看"在**没参与调参**的那部分数据上，方向是否稳定"。本脚本做两件事：

  1. 按 **group** 分折（`train_<组>_<编号>` 的同组视频很可能同机位，随机按 video_id 分折会泄漏），
     0° 子集共 11 个组、贪心配平成 5 折（全体 152 条是 25 个组）；
  2. 对关键对比做**配对**比较（同一折内视频完全相同 ⇒ 配对差的标准误远小于绝对分的标准误），
     并用"只保留 `reached_end=True` 的视频"做对照（没到末帧的视频 GT 可能不全）。

实测（2026-10-14，A 的 15 组逐组预测 + 805 点人工 GT，0° 组 74 条 / 323 点）
--------------------------------------------------------------------------
  配对差（0° F1，相对 `base`）：
    env_off       +0.019 / +0.196 / +0.045 / +0.053 / +0.171 → 平均 **+0.097**，配对 SE 0.032，**每折同向**
    dx_off        +0.026 / +0.053 / +0.015 / +0.009 / +0.023 → 平均 +0.025，SE 0.007，每折同向 ✅ 已采纳
    kink_5        +0.087 / +0.012 / +0.126 / +0.021 / +0.018 → 平均 +0.053，SE 0.020，每折同向
    env_dx_kink5  +0.123 / +0.244 / +0.165 / +0.097 / +0.209 → 平均 **+0.168**，SE 0.024（训练集最强）
  "只到末帧"的 65 条对照组结论不变（env_off 0.686 vs base 0.579）。

结论与用法：`env` 在训练分布上稳定有效，但可见验证集（更接近隐藏集）是 −1.80。
按 `1.8·p = 2.4·(1−p)` 算，**只有当"隐藏集 0° 与公开同机位"的把握 > 57% 时才该保留 env**。

输入（A 交付的 zip，解压后目录里含 `landings_gt.jsonl` / `videos.csv` / `<组>/predictions.jsonl`）
    --root  D:\\code\\_c_run\\A_ablate\\<解压目录>

Run:  D:\\python\\python.exe C_tools\\probes\\holdout_env.py --root <解压目录>
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

N_FOLD = 5


def match_count(ps, gs):
    """±1 帧 / 50px / 一对一 Hungarian（与 A_tools.eval_detection 同口径）。"""
    if not ps or not gs:
        return 0
    big = 1e9
    C = np.full((len(ps), len(gs)), big)
    for i, p in enumerate(ps):
        for j, g in enumerate(gs):
            if abs(p["frame_id"] - g["frame_id"]) <= 1:
                d = math.hypot(p["x"] - g["x"], p["y"] - g["y"])
                if d <= 50:
                    C[i, j] = d
    ri, ci = linear_sum_assignment(C)
    return int(sum(1 for i, j in zip(ri, ci) if C[i, j] < big))


def f1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def group_of(vid):
    parts = vid.split("_")           # train_<组>_<编号>
    return parts[1] if len(parts) >= 3 else vid


def fold_by_group(vids):
    gs = collections.defaultdict(list)
    for v in vids:
        gs[group_of(v)].append(v)
    folds = [[] for _ in range(N_FOLD)]
    for _, vs in sorted(gs.items(), key=lambda kv: -len(kv[1])):
        folds.sort(key=len)
        folds[0].extend(vs)
    return folds


def eval_fold(arm, vids, gt):
    tp = fp = fn = 0
    for v in vids:
        g, p = gt.get(v, []), arm.get(v, [])
        t = match_count(p, g)
        tp += t
        fp += len(p) - t
        fn += len(g) - t
    return tp, fp, fn, f1(tp, fp, fn)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="解压后的消融包目录")
    a = ap.parse_args()
    root = Path(a.root)

    gt = collections.defaultdict(list)
    for line in (root / "landings_gt.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if str(e["angle"]).startswith("0"):
                gt[e["video_id"]].append(e)
    reached = {}
    with (root / "videos.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            reached[row["video_id"]] = str(row.get("reached_end", "")).lower() in ("true", "1", "yes")
    arms = {}
    for d in sorted(root.iterdir()):
        p = d / "predictions.jsonl"
        if d.is_dir() and p.exists():
            pred = collections.defaultdict(list)
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    pred[e["video_id"]].append(e)
            arms[d.name] = pred

    vids = sorted(gt)
    print("0° 有 GT 的视频 %d 条 / GT %d 点；组数 %d；其中 reached_end 的 %d 条"
          % (len(vids), sum(len(v) for v in gt.values()),
             len({group_of(v) for v in vids}), sum(1 for v in vids if reached.get(v))))
    tp, fp, fn, _ = eval_fold(arms["base"], vids, gt)
    print("口径自检 base：TP %d / FP %d / FN %d（与 A 的 score.json per_video 逐视频一致）"
          % (tp, fp, fn))

    for label, subset in (("全量", vids), ("只到末帧", [v for v in vids if reached.get(v)])):
        folds = fold_by_group(subset)
        print()
        print("== %s（%d 条；折大小 %s）==" % (label, len(subset), [len(x) for x in folds]))
        rows = []
        for name, arm in arms.items():
            per = [eval_fold(arm, fo, gt) for fo in folds]
            fs = [p[3] for p in per]
            tot = [sum(p[i] for p in per) for i in range(3)]
            rows.append((name, f1(*tot), statistics.mean(fs), fs))
        rows.sort(key=lambda r: -r[1])
        print("%-16s %8s %8s %8s   %s" % ("组", "全量F1", "折均值", "折间SE", "各折 F1"))
        for name, full, mean, fs in rows:
            print("%-16s %8.4f %8.4f %8.4f   %s"
                  % (name, full, mean, statistics.pstdev(fs) / math.sqrt(len(fs)),
                     " ".join("%.4f" % x for x in fs)))
        by_name = {r[0]: r[3] for r in rows}
        print()
        for name in ("env_off", "dx_off", "kink_5", "env_dx_off", "env_dx_kink5"):
            if name not in by_name:
                continue
            d = [x - y for x, y in zip(by_name[name], by_name["base"])]
            se = statistics.pstdev(d) / math.sqrt(len(d))
            print("  %-14s − base : %s  平均 %+.4f  配对SE %.4f  ⇒ %s"
                  % (name, " ".join("%+.4f" % x for x in d), statistics.mean(d), se,
                     "每折同向" if all(x > 0 for x in d) or all(x < 0 for x in d) else "折间有反例"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
