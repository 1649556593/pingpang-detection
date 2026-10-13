# -*- coding: utf-8 -*-
""""弹道一致性"规则的**独立数据**检验（反过拟合的核心证据）。

规则（`bounce_detector.DEFAULT_CFG["filters"]["zigzag"]`）的前提是：
**真球在图像里不会在 ±W 帧内出现 >=R 次"大折返"**（单段位移 > M 且方向反号）。

这条规则的收益只有 1 个误报（公开集 70.20 → 70.51），形状很像过拟合，
所以不能只用那 15 条视频自证。这里换**完全独立的数据**验它的前提：
A 的训练集 154 条（720p、另一套机位、模型训练用过的数据但**人工标注的球轨迹**），
逐帧人工球框取球心当"真值轨迹"。

实测（2026-10-13，W=6 / M=40px / R=4）
-------------------------------------
  人工球轨迹 20,846 帧：折返次数分布 {0: 20758, 1: 88} ⇒ **最大 1 次，触发 0 帧**
      阈值 4 的**安全余量 = 3**
  A 的 825 个预测所在帧（814 个可比）：分布 {0: 808, 1: 6} ⇒ **触发 0 个**
  对照：公开验证集 83 个真点最大 2 次（余量 2），被删的那个误报是 4 次

  同一规则跑在**检测器轨迹**上（噪声比人工标注大）：全部 1656 帧里
      阈值>=2 触发 3.02%、>=3 触发 1.09%、**>=4 触发 0.24%**
  ⇒ 触发区几乎全是检测噪声构成的，真事件落进去的概率约 0.24%。

结论：规则的前提在独立数据上成立且余量宽（3 次）；它删掉的那 1 个点在公开集上
是误报、在独立数据的"真球折返分布"里根本没有对应物。**这不是被某一条视频选出来的规则。**

Run:
    D:\\python\\python.exe C_tools\\probes\\zigzag_independent.py ^
        --ann D:\\code\\_c_run\\train_ann\\pingpang\\train_data\\annotations ^
        --pred D:\\code\\_c_run\\A_train_pred.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

W, M, R = 6, 40.0, 4          # 定稿参数


def rev_count(pts, f, w=W, m=M):
    sel = [pts[g] for g in range(f - w, f + w + 1) if g in pts]
    if len(sel) < 3:
        return 0
    steps = []
    for a, b in zip(sel, sel[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        steps.append((dx, dy, math.hypot(dx, dy)))
    c = 0
    for s1, s2 in zip(steps, steps[1:]):
        if s1[0] * s2[0] + s1[1] * s2[1] < 0 and s1[2] > m and s2[2] > m:
            c += 1
    return c


def load_track(doc):
    pts = {}
    for fr in doc["frames"]:
        for a in fr.get("annotations", []):
            if a.get("label") != "ball":
                continue
            bb = a.get("bbox_xyxy")
            if not bb:
                continue
            b0 = bb[0] if isinstance(bb[0], (list, tuple)) else bb
            x1, y1, x2, y2 = b0
            pts[fr["frame_id"]] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="训练集人工标注目录（00/001.json ...）")
    ap.add_argument("--pred", required=True, help="A 的训练集预测 JSONL")
    a = ap.parse_args()

    preds = [json.loads(l) for l in Path(a.pred).read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_frames = collections.defaultdict(set)
    for r in preds:
        pred_frames[r["video_id"]].add(int(r["frame_id"]))

    tot = fire = pred_total = pred_hit = 0
    dist_all, dist_pred = collections.Counter(), collections.Counter()
    for p in sorted(Path(a.ann).glob("*/*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        pts = load_track(doc)
        if len(pts) < 10:
            continue
        vid = "train_" + p.parent.name + "_" + p.stem
        for f in pts:
            tot += 1
            c = rev_count(pts, f)
            dist_all[c] += 1
            fire += 1 if c >= R else 0
        for f in pred_frames.get(vid, ()):
            if f in pts:
                pred_total += 1
                c = rev_count(pts, f)
                dist_pred[c] += 1
                pred_hit += 1 if c >= R else 0

    print("独立数据（训练集人工球轨迹）检验：W=%d, 步长>%.0fpx, 阈值>=%d" % (W, M, R))
    print("  总帧数 %d，会触发 %d = %.3f%%" % (tot, fire, 100.0 * fire / max(1, tot)))
    print("  A 的预测帧 %d 个可比，其中触发 %d = %.2f%%"
          % (pred_total, pred_hit, 100.0 * pred_hit / max(1, pred_total)))
    print("  全帧折返分布 %s" % dict(sorted(dist_all.items())))
    print("  预测帧折返分布 %s" % dict(sorted(dist_pred.items())))
    print("  → 独立数据最大折返 = %d，阈值 %d，安全余量 %d"
          % (max(dist_all), R, R - max(dist_all)))
    print()
    print("对照：公开验证集 83 个真点最大 2 次（余量 2），被删的 v000085 f154 是 4 次；")
    print("      同一规则跑在检测器轨迹上触发率 0.24%（4/1656 帧，全是噪声区）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
