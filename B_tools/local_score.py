#!/usr/bin/env python3
"""本地打分器：predictions.jsonl vs 公开 GT（纯标准库，不依赖 numpy/torch/GPU）。

用法：
    python local_score.py --manifest public_data/manifest.json \
                          --gt       public_data/gt_public.jsonl \
                          --pred     out/pingpang/predictions.jsonl

匹配规则与官方一致：帧号 ±1、位置 <=50px、一对一贪心匹配。
GT 里 "valid": false 的是干扰点（二次弹跳/桌边/遮挡），不计入评分——
命中它们的预测也不算误检，会先从预测里剔除。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

TOL_FRAME = 1
TOL_DIST = 50.0


def _hit(p, g) -> bool:
    return (abs(p[0] - g[0]) <= TOL_FRAME
            and math.hypot(p[1] - g[1], p[2] - g[2]) <= TOL_DIST)


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _angle_key(angle) -> str:
    digits = "".join(ch for ch in str(angle) if ch.isdigit())
    return digits or str(angle)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()

    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    angle_of = {v["video_id"]: _angle_key(v.get("angle", "?"))
                for v in man["videos"]}

    gt_valid: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    gt_bad: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for r in _read_jsonl(Path(a.gt)):
        t = (int(r["frame_id"]), float(r["x"]), float(r["y"]))
        bucket = gt_valid if r.get("valid", True) else gt_bad
        bucket[r["video_id"]].append(t)

    preds: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    n_pred = 0
    for r in _read_jsonl(Path(a.pred)):
        preds[r["video_id"]].append(
            (int(r["frame_id"]), float(r["x"]), float(r["y"])))
        n_pred += 1

    stats = defaultdict(lambda: [0, 0, 0])          # angle -> [TP, FP, FN]
    killed = 0                                       # 命中干扰点被剔除的预测数
    for vid in sorted(set(preds) | set(gt_valid)):
        ang = angle_of.get(vid, "?")
        bad = gt_bad.get(vid, [])
        keep = []
        for p in preds.get(vid, []):
            if any(_hit(p, g) for g in bad):
                killed += 1
                continue
            keep.append(p)
        gt = list(gt_valid.get(vid, []))

        pairs = []
        for i, g in enumerate(gt):
            for j, p in enumerate(keep):
                if _hit(p, g):
                    pairs.append((math.hypot(p[1] - g[1], p[2] - g[2]),
                                  abs(p[0] - g[0]), i, j))
        pairs.sort()
        used_g, used_p = set(), set()
        for _d, _df, i, j in pairs:
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
        tp = len(used_g)
        s = stats[ang]
        s[0] += tp
        s[1] += len(keep) - len(used_p)
        s[2] += len(gt) - tp

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    print(f"预测 {n_pred} 条；命中干扰点被剔除 {killed} 条")
    print(f"{'视角':<6}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>9}{'R':>9}{'F1':>9}")
    total = [0, 0, 0]
    score = 0.0
    for ang in sorted(stats):
        tp, fp, fn = stats[ang]
        p, r, f = prf(tp, fp, fn)
        print(f"{ang:<6}{tp:>5}{fp:>5}{fn:>5}{p:>9.3f}{r:>9.3f}{f:>9.3f}")
        for k in range(3):
            total[k] += stats[ang][k]
        if ang in ("0", "45", "90"):
            score += 25 * f
    tp, fp, fn = total
    p, r, f = prf(tp, fp, fn)
    print(f"{'ALL':<6}{tp:>5}{fp:>5}{fn:>5}{p:>9.3f}{r:>9.3f}{f:>9.3f}")
    print(f"\n精度分估算（F1_0*25 + F1_45*25 + F1_90*25）= {score:.2f} / 75")
    print("注：贪心一对一匹配是官方口径的近似（官方未公开配对细节），")
    print("    数值可能与评测略有出入，用于横向比较自己的改动即可。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
