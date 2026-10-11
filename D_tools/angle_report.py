"""三视角错误分析：把评测结果拆成 0° / 45° / 90° 三张"责任表"。

为什么需要它（团队文档 4.5 的 P0）：
    `eval_detection.py` 给的是"总分"；但三个视角的数据量、景深、遮挡程度完全不同，
    混在一起看会掩盖问题。0° 视角只有 5 条视频却贡献了最多的 FP，只在总分里看是
    "F1=0.61，还行"，拆开看才知道 0° 已经烂到 F1=0.42。
本脚本只读数据，不改算法；口径与 `A_tools/eval_detection.py` 完全一致
（±1 帧 / 50px / valid==True / 一对一 Hungarian），确保表和图不会打架。

用法（在仓库根目录执行）：
    .venv\\Scripts\\python -m D_tools.angle_report
    .venv\\Scripts\\python -m D_tools.angle_report --pred out\\mine\\baseline_cached\\predictions.jsonl

产物：
    out\\mine\\angle_report.json   结构化结果（含每个 FP/FN 的明细，供后续引用）
    终端打印的 Markdown 表格（直接贴进报告）
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_PRED = REPO / "out" / "mine" / "baseline_cached" / "predictions.jsonl"
DEFAULT_OUT = REPO / "out" / "mine" / "angle_report.json"
FN_DIAG = REPO / "A_tools" / "out" / "fn_diag.json"
ANGLES = ("0度", "45度", "90度")


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _fn_causes() -> dict[tuple[str, int], str]:
    """A 的 fn_diag 已经把 31 个漏检归过因，这里只做查询，不重算。"""
    if not FN_DIAG.exists():
        return {}
    doc = json.loads(FN_DIAG.read_text(encoding="utf-8"))
    return {(r["video_id"], int(r["gt_frame"])): r["cause"] for r in doc.get("rows", [])}


def analyze(pred_path: Path) -> dict:
    from A_tools.eval_detection import (DEFAULT_MATCH, load_gt, load_manifest,
                                        match_events)

    videos = load_manifest()
    gt_by_v: dict[str, list[dict]] = defaultdict(list)
    for r in load_gt():
        gt_by_v[r["video_id"]].append(r)
    for rows in gt_by_v.values():
        rows.sort(key=lambda r: r["frame_id"])

    preds_by_v: dict[str, list[dict]] = defaultdict(list)
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            preds_by_v[d["video_id"]].append(
                {"frame_id": int(d["frame_id"]), "x": float(d["x"]), "y": float(d["y"])})
    for rows in preds_by_v.values():
        rows.sort(key=lambda r: r["frame_id"])

    causes = _fn_causes()

    acc = {a: {"tp": 0, "fp": 0, "fn": 0, "n_gt": 0, "n_gt_invalid": 0,
               "df": Counter(), "dist": [], "fp_rows": [], "fn_rows": [],
               "fn_cause": Counter(), "fp_near_miss": 0, "fp_far": 0,
               "fp_coincident_but_far": 0, "fp_isolated": 0,
               "fp_per_video": Counter(), "fp_min_dist": []}
           for a in ANGLES}
    per_video = []

    for meta in videos:
        vid, angle = meta["video_id"], meta["angle"]
        gts_all = gt_by_v.get(vid, [])
        gts = [g for g in gts_all if g.get("valid", True)]
        ps = preds_by_v.get(vid, [])
        m = match_events(ps, gts, DEFAULT_MATCH)
        tp_pred = {int(x["pred"]) for x in m["matches"]}
        tp_gt = {int(x["gt"]) for x in m["matches"]}

        a = acc[angle]
        a["tp"] += m["tp"]
        a["fp"] += m["fp"]
        a["fn"] += m["fn"]
        a["n_gt"] += len(gts)
        a["n_gt_invalid"] += len(gts_all) - len(gts)

        for x in m["matches"]:
            a["df"][str(int(x["df"]))] += 1
            a["dist"].append(float(x["dist"]))

        # FP：把"差一点点就命中"和"完全乱报"分开，两者的责任方完全不同。
        # min_df / min_dist 用"最接近的那个 valid GT"来度量：
        #   min_df<=1 且 min_dist>50  -> 时间对上了但位置错（坐标/球台映射问题）
        #   min_df>1                   -> 时间上就没有对应事件（纯多余触台判定）
        for i, p in enumerate(ps):
            if i in tp_pred:
                continue
            near = False
            best = None
            for g in gts:
                df = abs(p["frame_id"] - g["frame_id"])
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if best is None or (df, d) < best:
                    best = (df, d)
                if df <= 1 and d <= 100.0:
                    near = True
                    break
            min_df, min_dist = best if best else (None, None)
            if min_df is not None and min_df <= 1 and min_dist is not None and min_dist > 50:
                a["fp_coincident_but_far"] += 1
            elif min_df is not None and min_df > 1:
                a["fp_isolated"] += 1
            row = {"video_id": vid, "angle": angle, "frame_id": p["frame_id"],
                   "x": round(p["x"], 1), "y": round(p["y"], 1),
                   "near_miss_le_100px": near,
                   "min_df_to_gt": min_df,
                   "min_dist_to_gt": round(min_dist, 1) if min_dist is not None else None}
            a["fp_rows"].append(row)
            a["fp_near_miss" if near else "fp_far"] += 1
            a["fp_per_video"][vid] += 1
            if min_dist is not None:
                a["fp_min_dist"].append(min_dist)

        # FN：带上 A 给的成因
        for j, g in enumerate(gts):
            if j in tp_gt:
                continue
            cause = causes.get((vid, g["frame_id"]), "UNKNOWN")
            a["fn_rows"].append({"video_id": vid, "angle": angle,
                                 "frame_id": g["frame_id"], "x": g["x"], "y": g["y"],
                                 "cause": cause})
            a["fn_cause"][cause] += 1

        p_, r_, f_ = _f1(m["tp"], m["fp"], m["fn"])
        per_video.append({
            "video_id": vid, "angle": angle, "n_gt": len(gts),
            "n_gt_invalid": len(gts_all) - len(gts), "n_pred": len(ps),
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "precision": round(p_, 4), "recall": round(r_, 4), "f1": round(f_, 4),
        })

    out = {"pred": str(pred_path), "rule": "±1 frame / 50px / valid==True / one-to-one",
           "per_angle": {}, "per_video": per_video,
           "totals": {"tp": sum(a["tp"] for a in acc.values()),
                      "fp": sum(a["fp"] for a in acc.values()),
                      "fn": sum(a["fn"] for a in acc.values())},
           "disclaimer": "团队自测口径，非官方分数。官方匹配实现未公开。"}

    for ang in ANGLES:
        a = acc[ang]
        p_, r_, f_ = _f1(a["tp"], a["fp"], a["fn"])
        dist = a["dist"]
        out["per_angle"][ang] = {
            "tp": a["tp"], "fp": a["fp"], "fn": a["fn"],
            "precision": round(p_, 4), "recall": round(r_, 4), "f1": round(f_, 4),
            "n_gt": a["n_gt"], "n_gt_invalid": a["n_gt_invalid"],
            "match_df_hist": dict(sorted(a["df"].items(), key=lambda kv: int(kv[0]))),
            "match_dist_px": {
                "median": round(float(np.median(dist)), 2) if dist else None,
                "p90": round(float(np.percentile(dist, 90)), 2) if dist else None,
                "max": round(max(dist), 2) if dist else None,
            },
            "fp_near_miss_le_100px": a["fp_near_miss"],
            "fp_far": a["fp_far"],
            "fp_profile": {
                "coincident_but_far": a["fp_coincident_but_far"],
                "isolated": a["fp_isolated"],
                "min_dist_to_gt_px": {
                    "median": round(float(np.median(a["fp_min_dist"])), 1) if a["fp_min_dist"] else None,
                    "min": round(min(a["fp_min_dist"]), 1) if a["fp_min_dist"] else None,
                },
                "top_videos": a["fp_per_video"].most_common(3),
            },
            "fn_cause": dict(a["fn_cause"]),
            "fp_rows": sorted(a["fp_rows"], key=lambda r: (r["video_id"], r["frame_id"])),
            "fn_rows": sorted(a["fn_rows"], key=lambda r: (r["video_id"], r["frame_id"])),
        }
    return out


def print_markdown(doc: dict) -> None:
    print("\n## 三视角总表\n")
    print("| 视角 | 视频 | GT(valid) | TP | FP | FN | Precision | Recall | F1 | 精度分 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    score = 0.0
    for ang in ANGLES:
        s = doc["per_angle"][ang]
        n_vid = sum(1 for v in doc["per_video"] if v["angle"] == ang)
        score += 25 * s["f1"]
        print(f"| {ang} | {n_vid} | {s['n_gt']} | {s['tp']} | {s['fp']} | {s['fn']} | "
              f"{s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | {25*s['f1']:.2f} |")
    t = doc["totals"]
    p_, r_, f_ = _f1(t["tp"], t["fp"], t["fn"])
    print(f"| **总体** | 15 | {sum(s['n_gt'] for s in doc['per_angle'].values())} | "
          f"{t['tp']} | {t['fp']} | {t['fn']} | {p_:.4f} | {r_:.4f} | {f_:.4f} | "
          f"{score:.2f} |")

    print("\n## 各视角误差形态\n")
    print("| 视角 | 帧差分布 | 坐标误差中位 | p90 | max | FP 近失(≤100px) | FP 远报 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for ang in ANGLES:
        s = doc["per_angle"][ang]
        d = s["match_dist_px"]
        print(f"| {ang} | {s['match_df_hist']} | {d['median']} | {d['p90']} | {d['max']} | "
              f"{s['fp_near_miss_le_100px']} | {s['fp_far']} |")

    print("\n## 各视角漏检成因（来自 A 的 fn_diag）\n")
    print("| 视角 | 漏检数 | " + " | ".join(
        sorted({k for s in doc["per_angle"].values() for k in s["fn_cause"]})) + " |")
    print("|---|---:|" + "---:|" * len(sorted({k for s in doc["per_angle"].values()
                                              for k in s["fn_cause"]})))
    keys = sorted({k for s in doc["per_angle"].values() for k in s["fn_cause"]})
    for ang in ANGLES:
        s = doc["per_angle"][ang]
        print(f"| {ang} | {s['fn']} | " + " | ".join(str(s["fn_cause"].get(k, 0)) for k in keys) + " |")

    print("\n## 各视角误报画像\n")
    print("| 视角 | FP 总数 | 时间对上但位置错(Δ≤1帧且>50px) | 纯多余事件(Δ>1帧) | FP到最近GT距离中位 | FP 最多的视频 |")
    print("|---|---:|---:|---:|---:|---|")
    for ang in ANGLES:
        s = doc["per_angle"][ang]
        fp = s["fp_profile"]
        top = "、".join(f"{v}({n})" for v, n in fp["top_videos"]) or "-"
        print(f"| {ang} | {s['fp']} | {fp['coincident_but_far']} | {fp['isolated']} | "
              f"{fp['min_dist_to_gt_px']['median']} | {top} |")

    print("\n## 逐视频明细\n")
    print("| video | 视角 | GT(valid) | GT(invalid) | pred | TP | FP | FN | F1 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(doc["per_video"], key=lambda r: (r["angle"], r["f1"])):
        print(f"| {r['video_id']} | {r['angle']} | {r['n_gt']} | {r['n_gt_invalid']} | "
              f"{r['n_pred']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['f1']:.4f} |")


def main() -> int:
    ap = argparse.ArgumentParser(description="三视角错误分析")
    ap.add_argument("--pred", default=str(DEFAULT_PRED))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()

    p = Path(a.pred)
    if not p.exists():
        print(f"预测文件不存在：{p}")
        return 1
    doc = analyze(p)
    print_markdown(doc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
