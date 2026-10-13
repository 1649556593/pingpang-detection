# -*- coding: utf-8 -*-
"""给"没有落点 GT"的数据集估分会被骗多少？—— 代理口径的校准实验。

问题
----
训练集（154 条）没有落点标注，A 在上面跑出 825 个预测，想知道"能得多少分"。
常见的临时做法是**自己造一个代理 GT**：把人工球轨迹里"y 是局部极大 + 落在球台框内"
的帧当作触台点，再拿预测去比。这个做法看起来合理，但它是**自我指涉**的：
代理 GT 用的正是算法自己那条判据，算法漏掉的触台它同样看不见。

本脚本把这件事量化：**在验证集上**（真值已知 = F1 0.9326 / 70.20）用同一把代理尺子
量一遍，先看尺子本身差多少；再拿这把尺子去量训练集。

实测（2026-10-13）
------------------
  验证集 真 GT 口径            : TP/FP/FN = 83/3/9    平均 F1 0.9229
  验证集 代理口径（y 极值自造）  : TP/FP/FN = 52/34/16  平均 F1 0.6522   ← 少给 0.28（≈21 分）
  训练集 代理口径              : TP/FP/FN = 566/259/246  F1 0.6915      ← 折算 51.9 / 75

结论：**代理口径天生少给约 20 分**（代理 GT 只有 68 个候选，覆盖不到真实的 92 个触台），
所以"训练集 52 分"这个数字**不能当作分数**，也不能简单地 +20 修正（训练集真实的触台
数量未知，偏差不可外推）。想给训练集打分，只能拿到带落点标注的数据。

Run:
    D:\\python\\python.exe C_tools\\probes\\proxy_score.py ^
        --train-pred D:\\code\\_c_run\\A_train_pred.jsonl ^
        --train-ann  D:\\code\\_c_run\\train_ann\\pingpang\\train_data\\annotations
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO = _HERE.parent.parent
FRAME_TOL, DIST_TOL = 1, 50.0
GAP = 10          # 代理 GT 两点之间的最小间隔（与官方 MIN_GAP 同量级）


def match(preds, gts):
    if not preds or not gts:
        return 0
    big = 1e9
    C = np.full((len(preds), len(gts)), big)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if abs(p["frame_id"] - g["frame_id"]) <= FRAME_TOL:
                d = math.hypot(p["x"] - g["x"], p["y"] - g["y"])
                if d <= DIST_TOL:
                    C[i, j] = d
    ri, ci = linear_sum_assignment(C)
    return int(sum(1 for i, j in zip(ri, ci) if C[i, j] < big))


def f1(preds, gts):
    tp = match(preds, gts)
    fp, fn = len(preds) - tp, len(gts) - tp
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    if p + r == 0:
        return 0.0, tp, fp, fn
    return 2 * p * r / (p + r), tp, fp, fn


def pseudo_gt(points, box, gap=GAP, margin_top=50.0):
    """points: {frame: (x, y)} -> 代理触台点（y 局部极大 + 框内 + 最小间隔）。"""
    cand = []
    for f in sorted(points):
        if (f - 1) not in points or (f + 1) not in points:
            continue
        y0, y1_, y2_ = points[f - 1][1], points[f][1], points[f + 1][1]
        if not (y1_ >= y0 and y1_ >= y2_):
            continue
        x, y = points[f]
        if box is not None:
            x1, y1b, x2, y2b = box
            if not (x1 <= x <= x2 and y1b - margin_top <= y <= y2b):
                continue
        cand.append({"frame_id": f, "x": x, "y": y})
    kept = []
    for e in cand:
        f = e["frame_id"]
        k = abs(points[f][1] - points[f - 1][1]) + abs(points[f + 1][1] - points[f][1])
        if kept and f - kept[-1]["frame_id"] < gap:
            pf = kept[-1]["frame_id"]
            pk = abs(points[pf][1] - points[pf - 1][1]) + abs(points[pf + 1][1] - points[pf][1])
            if k > pk:
                kept[-1] = e
            continue
        kept.append(e)
    return kept


def val_calibration():
    """验证集：真 GT 口径 vs 代理口径（同一份预测）。"""
    gt = defaultdict(list)
    gt_file = REPO / "pingpang/public_data/gt_public.jsonl"
    for line in gt_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("valid"):
                gt[e["video_id"]].append(e)
    pred_file = _HERE / "val_predictions.jsonl"
    if not pred_file.exists():
        print("跳过验证集校准：缺少 %s" % pred_file)
        return None, None
    preds = defaultdict(list)
    for line in pred_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            preds[e["video_id"]].append(e)
    from c_replay import load_cache
    cache = load_cache()
    boxes = json.loads((_HERE / "table_boxes.json").read_text(encoding="utf-8"))
    real_scores, proxy_scores = [], []
    for vid in sorted(cache):
        pts = {r["fid"] - 1: (r["x"], r["y"]) for r in cache[vid]["recs"]
               if not r.get("none") and float(r.get("conf", 0)) >= 0.75}
        b = boxes[vid]["boxes"]
        pg = []
        for e in pseudo_gt(pts, None):
            box = None
            for k in (e["frame_id"], e["frame_id"] - 1, e["frame_id"] + 1):
                if 0 <= k < len(b) and b[k]:
                    box = b[k]
                    break
            if box and box[0] <= e["x"] <= box[2] and box[1] - 50 <= e["y"] <= box[3]:
                pg.append(e)
        real_scores.append(f1(preds.get(vid, []), gt.get(vid, []))[0])
        proxy_scores.append(f1(preds.get(vid, []), pg)[0])
    n = len(real_scores)
    print("【验证集校准】%d 条视频" % n)
    print("  真 GT   平均 F1 = %.4f  （官方口径 F1 = 0.9326 / 70.20）" % (sum(real_scores) / n))
    print("  代理口径 平均 F1 = %.4f  → 这把尺子少给 %.4f（≈%.0f 分）"
          % (sum(proxy_scores) / n,
             sum(real_scores) / n - sum(proxy_scores) / n,
             75 * (sum(real_scores) / n - sum(proxy_scores) / n)))
    return sum(real_scores) / n, sum(proxy_scores) / n


def train_proxy(pred_path: Path, ann_root: Path):
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["video_id"]].append(r)
    tp = fp = fn = 0
    per = []
    for vid, rs in sorted(by.items()):
        short = vid.replace("train_", "")
        d, f = short.split("_")
        p = ann_root / d / (f + ".json")
        if not p.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        pts, box = {}, None
        for fr in doc["frames"]:
            for a in fr.get("annotations", []):
                bb = a.get("bbox_xyxy")
                if not bb:
                    continue
                b0 = bb[0] if isinstance(bb[0], (list, tuple)) else bb
                if a.get("label") == "ball":
                    x1, y1, x2, y2 = b0
                    pts[fr["frame_id"]] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                elif a.get("label") == "table" and box is None:
                    box = tuple(b0)
        s, a, b, c = f1(rs, pseudo_gt(pts, box))
        per.append(s)
        tp += a
        fp += b
        fn += c
    print()
    print("【训练集】%d 条视频 / %d 个预测" % (len(per), tp + fp))
    P = tp / max(1, tp + fp)
    R = tp / max(1, tp + fn)
    F = 2 * P * R / max(1e-9, P + R)
    print("  代理口径: TP/FP/FN = %d/%d/%d  P=%.4f R=%.4f F1=%.4f  → 折算 %.1f / 75"
          % (tp, fp, fn, P, R, F, 75 * F))
    print("  （代理 GT 只有 %d 个点；验证集上这把尺子的偏差见上）" % (tp + fn))
    return F


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pred", default=r"D:\code\_c_run\A_train_pred.jsonl")
    ap.add_argument("--train-ann",
                    default=r"D:\code\_c_run\train_ann\pingpang\train_data\annotations")
    a = ap.parse_args()
    val_calibration()
    train_proxy(Path(a.train_pred), Path(a.train_ann))
    print()
    print("提醒：代理口径自我指涉（用的就是算法那条判据），实测少给约 20 分，")
    print("      且偏差不可外推 ⇒ 训练集上这个数字**不能当作分数**。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
