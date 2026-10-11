"""在**真实 GT** 上做「精度过滤」：给补出来的事件加一道置信度门槛，并按视角分别定。

为什么需要
----------
补丁把 Recall 从 0.663 拉到 0.89，但 FP 也从 47 涨到 72 —— **精度成了主要矛盾**。
缓存里每条检测都带 `conf`（= 热图峰值），实测：
    补出来的点里，TP 的 conf 中位 0.938，FP 的中位只有 0.893
而基线自身的点没有这个区分度（TP 0.925 vs FP 0.911）⇒ **只对补丁加点过滤**。

按视角分别定阈值（比赛算的是 25×(F1_0°+F1_45°+F1_90°)，每个视角权重相同）。

用法：
    python tools/c_conf_filter.py            # 打印分视角最优 + 留一法
    python tools/c_conf_filter.py --json A_tools/out/c_conf.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import sys
TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_replay import load_baseline_pred, load_cache      # noqa: E402
from c_eval_patch import angle_key, prf                  # noqa: E402
from bounce_detector import BounceDetector               # noqa: E402

GT_PATH = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
MANIFEST = REPO / "pingpang" / "public_data" / "manifest.json"
FRAME_TOL, DIST_TOL = 1, 50.0
CONF_GRID = [0.0, 0.80, 0.84, 0.86, 0.88, 0.90, 0.92]


def load_gt() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for line in GT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("valid"):
            out.setdefault(e["video_id"], []).append(e)
    return out


def match_count(preds: list[dict], gts: list[dict]) -> int:
    """官方口径：±1 帧、≤50px、一对一（匈牙利，帧号优先）。"""
    if not preds or not gts:
        return 0
    BIG = 1e9
    cost = np.full((len(preds), len(gts)), BIG)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            df = abs(p["frame_id"] - g["frame_id"])
            if df <= FRAME_TOL:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= DIST_TOL:
                    cost[i, j] = df * 1000.0 + d
    ri, ci = linear_sum_assignment(cost)
    return int(sum(1 for i, j in zip(ri, ci) if cost[i, j] < BIG))


def build() -> tuple[dict, dict, dict]:
    gt = load_gt()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    angle_of = {v["video_id"]: v["angle"] for v in manifest["videos"]}
    cache, base = load_cache(), load_baseline_pred()
    det = BounceDetector()
    data = {}
    for vid in sorted(cache):
        byfid = {r["fid"]: r for r in cache[vid]["recs"] if not r.get("none")}
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        extra = det.extra_events(traj, base.get(vid, []),
                                 angle=angle_of[vid], image_height=1080)
        data[vid] = (
            list(base.get(vid, [])),
            [dict(e, conf=float((byfid.get(e["frame_id"] + 1) or {}).get("conf", 1.0)))
             for e in extra],
        )
    return data, gt, angle_of


def stats(data, gt, angle_of, angle: str, conf: float, videos=None) -> dict:
    tp = fp = fn = 0
    for vid in (videos or data):
        if angle_of[vid] != angle:
            continue
        b, e = data[vid]
        preds = list(b) + [x for x in e if x["conf"] >= conf]
        t = match_count(preds, gt.get(vid, []))
        tp += t; fp += len(preds) - t; fn += len(gt.get(vid, [])) - t
    p, r, f1 = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "P": p, "R": r, "F1": f1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    data, gt, angle_of = build()
    angles = sorted(set(angle_of.values()))
    print(f"真实 GT：{sum(len(v) for v in gt.values())} 个 valid 落点；视角 {angles}\n")

    print(f"{'c_extra':>8}" + "".join(f"{a:>12}" for a in angles))
    grid = {}
    for c in CONF_GRID:
        row = f"{c:>8.2f}"
        for a in angles:
            f1 = stats(data, gt, angle_of, a, c)["F1"]
            grid[(a, c)] = f1
            row += f"{f1:>12.4f}"
        print(row)

    chosen = {a: max(CONF_GRID, key=lambda c: grid[(a, c)]) for a in angles}
    print("\n── 分视角最优 c_extra ──")
    total_f1 = 0.0
    summary = {}
    for a in angles:
        s = stats(data, gt, angle_of, a, chosen[a])
        total_f1 += s["F1"]
        summary[a] = {**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()},
                      "c_extra": chosen[a]}
        print(f"  {a}: c={chosen[a]:<5} TP{s['tp']:>3} FP{s['fp']:>3} FN{s['fn']:>3} "
              f"P{s['P']:.3f} R{s['R']:.3f} F1 {s['F1']:.4f}")
    tp = sum(summary[a]["tp"] for a in angles)
    fp = sum(summary[a]["fp"] for a in angles)
    fn = sum(summary[a]["fn"] for a in angles)
    p, r, f1 = prf(tp, fp, fn)
    print(f"  总体: TP{tp} FP{fp} FN{fn}  P{p:.4f} R{r:.4f} F1 {f1:.4f}")
    print(f"  精度分 = {25 * total_f1:.2f} / 75   （基线 44.05 / 49.79）")

    # 留一法：每折用其余视频为该视角选 c
    res = {"tp": 0, "fp": 0, "fn": 0}
    loo_per: dict[str, dict] = {a: {"tp": 0, "fp": 0, "fn": 0} for a in angles}
    picked: dict[str, dict] = {}
    for vid in sorted(data):
        a = angle_of[vid]
        pool = [v for v in data if v != vid and angle_of[v] == a]
        c = max(CONF_GRID, key=lambda cc: stats(data, gt, angle_of, a, cc, videos=pool)["F1"])
        picked.setdefault(a, {})[c] = picked.setdefault(a, {}).get(c, 0) + 1
        b, e = data[vid]
        preds = list(b) + [x for x in e if x["conf"] >= c]
        t = match_count(preds, gt.get(vid, []))
        res["tp"] += t; res["fp"] += len(preds) - t; res["fn"] += len(gt.get(vid, [])) - t
        loo_per[a]["tp"] += t; loo_per[a]["fp"] += len(preds) - t
        loo_per[a]["fn"] += len(gt.get(vid, [])) - t
    p, r, f1 = prf(res["tp"], res["fp"], res["fn"])
    loo_score = 25 * sum(prf(d["tp"], d["fp"], d["fn"])[2] for d in loo_per.values())
    print(f"\n留一法: TP {res['tp']} FP {res['fp']} FN {res['fn']} "
          f"P {p:.4f} R {r:.4f} F1 {f1:.4f}  精度分 {loo_score:.2f}/75")
    print("  留一法分视角: " + "  ".join(
        f"{a} F1 {prf(d['tp'], d['fp'], d['fn'])[2]:.4f}" for a, d in sorted(loo_per.items())))
    print("  各视角选到的 c 分布:", {a: dict(sorted(d.items())) for a, d in picked.items()})

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"chosen_c_extra": chosen, "per_angle": summary,
             "overall": {"tp": tp, "fp": fp, "fn": fn, "P": round(p, 4),
                         "R": round(r, 4), "F1": round(f1, 4)},
             "score_out_of_75": round(25 * total_f1, 3),
             "loo": {"tp": res["tp"], "fp": res["fp"], "fn": res["fn"],
                     "F1": round(f1, 4), "score_out_of_75": round(loo_score, 3),
                     "per_angle": {a: round(prf(d["tp"], d["fp"], d["fn"])[2], 4)
                                   for a, d in loo_per.items()},
                     "picked": {a: {str(k): v for k, v in d.items()}
                                for a, d in picked.items()}}},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
