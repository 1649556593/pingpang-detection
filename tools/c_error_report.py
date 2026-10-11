"""最终版 vs 基线：逐视角的"差了多少"报告（坐标误差 + 帧号误差）。

输出：
  - 每个视角的 TP / FP / FN / P / R / F1
  - 命中对的**坐标误差**：中位 / p90 / 最大（官方容差 50px）
  - 命中对的**帧号误差**：差 0 帧 / 差 1 帧 各多少（官方容差 ±1 帧）
  - 与官方公布基线的对照
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
MAN = REPO / "pingpang" / "public_data" / "manifest.json"
BASELINE_PRED = REPO / "out" / "local_cpu" / "predictions.jsonl"
FINAL_PRED = REPO / "out" / "c_final" / "predictions.jsonl"


def load_gt():
    out = {}
    for line in GT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("valid"):
                out.setdefault(e["video_id"], []).append(e)
    return out


def load_pred(path: Path):
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            e = json.loads(line)
            out.setdefault(e["video_id"], []).append(e)
    return out


def match_detail(preds, gts):
    """返回 (TP 对数, [(帧差, 像素距离), ...])。"""
    if not preds or not gts:
        return 0, []
    BIG = 1e9
    C = np.full((len(preds), len(gts)), BIG)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            df = abs(p["frame_id"] - g["frame_id"])
            if df <= 1:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= 50:
                    C[i, j] = df * 1000 + d
    ri, ci = linear_sum_assignment(C)
    pairs = []
    for i, j in zip(ri, ci):
        if C[i, j] < BIG:
            df = abs(preds[i]["frame_id"] - gts[j]["frame_id"])
            d = float(np.hypot(preds[i]["x"] - gts[j]["x"], preds[i]["y"] - gts[j]["y"]))
            pairs.append((df, d))
    return len(pairs), pairs


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def report(pred_path: Path, title: str):
    gt = load_gt()
    preds = load_pred(pred_path)
    angle_of = {v["video_id"]: v["angle"]
                for v in json.loads(MAN.read_text(encoding="utf-8"))["videos"]}
    per = {}
    for vid in sorted(gt):
        a = angle_of[vid]
        t, pairs = match_detail(preds.get(vid, []), gt[vid])
        d = per.setdefault(a, {"tp": 0, "fp": 0, "fn": 0, "pairs": []})
        d["tp"] += t
        d["fp"] += len(preds.get(vid, [])) - t
        d["fn"] += len(gt[vid]) - t
        d["pairs"].extend(pairs)

    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(f"{'视角':<6}{'TP':>4}{'FP':>4}{'FN':>4}{'P':>8}{'R':>8}{'F1':>8}"
          f"{'坐标误差 中位':>13}{'p90':>8}{'最大':>8}{'帧差0':>7}{'帧差1':>7}")
    TP = FP = FN = 0
    all_pairs = []
    f1s = {}
    for a in sorted(per):
        d = per[a]
        p, r, f1 = prf(d["tp"], d["fp"], d["fn"])
        f1s[a] = f1
        dists = np.array([x[1] for x in d["pairs"]]) if d["pairs"] else np.array([0.0])
        dfs = [x[0] for x in d["pairs"]]
        print(f"{a:<6}{d['tp']:>4}{d['fp']:>4}{d['fn']:>4}{p:>8.4f}{r:>8.4f}{f1:>8.4f}"
              f"{np.median(dists):>13.2f}{np.percentile(dists, 90):>8.2f}{dists.max():>8.2f}"
              f"{sum(1 for x in dfs if x == 0):>7}{sum(1 for x in dfs if x == 1):>7}")
        TP += d["tp"]; FP += d["fp"]; FN += d["fn"]
        all_pairs.extend(d["pairs"])
    p, r, f1 = prf(TP, FP, FN)
    dists = np.array([x[1] for x in all_pairs])
    dfs = [x[0] for x in all_pairs]
    print(f"{'总体':<6}{TP:>4}{FP:>4}{FN:>4}{p:>8.4f}{r:>8.4f}{f1:>8.4f}"
          f"{np.median(dists):>13.2f}{np.percentile(dists, 90):>8.2f}{dists.max():>8.2f}"
          f"{sum(1 for x in dfs if x == 0):>7}{sum(1 for x in dfs if x == 1):>7}")
    print(f"精度分(25×ΣF1) = {25 * sum(f1s.values()):.2f} / 75")
    print(f"坐标误差分布：中位 {np.median(dists):.2f}px | p90 {np.percentile(dists, 90):.2f}px "
          f"| 最大 {dists.max():.2f}px （容差 50px，命中对100%在容差内）")
    print(f"帧号误差：完全同帧 {sum(1 for x in dfs if x == 0)} 对、"
          f"差 1 帧 {sum(1 for x in dfs if x == 1)} 对（容差 ±1 帧）")
    return f1s


def main() -> int:
    base = report(BASELINE_PRED, "基线（官方参考实现）")
    mine = report(FINAL_PRED, "成员 C 定稿版")
    pub = {"0\u5ea6": 0.408, "45\u5ea6": 0.644, "90\u5ea6": 0.6866}
    print(f"\n{'=' * 78}\n对照\n{'=' * 78}")
    print(f"{'视角':<6}{'官方公开基线':>13}{'本地复现的官方实现':>20}{'C 定稿版':>12}{'变化':>10}")
    for a in sorted(mine):
        pubv = pub.get(a, float("nan"))
        print(f"{a:<6}{pubv:>13.3f}{base[a]:>20.4f}{mine[a]:>12.4f}"
              f"{mine[a] - base[a]:>+10.4f}")
    tot_pub = 25 * sum(pub.values())
    print(f"{'精度分':<6}{tot_pub:>13.2f}{25 * sum(base.values()):>20.2f}"
          f"{25 * sum(mine.values()):>12.2f}{25 * sum(mine.values()) - 25 * sum(base.values()):>+10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
