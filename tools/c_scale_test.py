"""检验"球的成像尺寸"这个新信息通道的区分度。

物理直觉：球的表观大小 ∝ 1/距离。固定机位下，**台面只占一个距离区间**，
所以真落点处的球半径应落在一个带内；球拍击球（离镜头更近/更远）、落地、
出界等误报的半径可能跑到带外。这和 0° 用 x 居中带约束是同一类思路。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from c_conf_filter import build, match_count        # noqa: E402
from c_pipeline import final_predictions            # noqa: E402

SCALE_DIR = REPO / "A_tools" / "cache" / "pingpang_val_scale"


def load_scale() -> dict[str, dict[int, dict]]:
    out = {}
    for p in sorted(SCALE_DIR.rglob("*.jsonl")):
        with p.open(encoding="utf-8-sig") as f:
            head = json.loads(f.readline())
            out[head["video_id"]] = {r["fid"]: r
                                     for r in (json.loads(l) for l in f if l.strip())}
    return out


def main() -> int:
    _d, gt, angle_of = build()
    preds_all = final_predictions()
    scale = load_scale()
    rows = []
    for vid in sorted(preds_all):
        a = re.findall(r"\d+", angle_of[vid])[0]
        sc = scale.get(vid, {})
        gts = gt.get(vid, [])
        P = preds_all[vid]
        # 一对一标注 TP/FP
        used = set(); lab = []
        for e in P:
            hit = False
            for j, g in enumerate(gts):
                if j in used:
                    continue
                if abs(e["frame_id"] - g["frame_id"]) <= 1 and \
                   np.hypot(e["x"] - g["x"], e["y"] - g["y"]) <= 50:
                    used.add(j); hit = True; break
            lab.append(hit)
        for e, h in zip(P, lab):
            r = sc.get(e["frame_id"] + 1) or {}
            # 邻近帧的半径变化率（近似径向速度）
            r_prev = (sc.get(e["frame_id"]) or {}).get("r_orig", np.nan)
            r_next = (sc.get(e["frame_id"] + 2) or {}).get("r_orig", np.nan)
            rows.append({"vid": vid, "angle": a, "frame": e["frame_id"], "tp": h,
                         "r": float(r.get("r_orig", np.nan)),
                         "r_rms": float(r.get("r_rms", np.nan)),
                         "area": float(r.get("area", np.nan)),
                         "dr": (r_next - r_prev) if not np.isnan(r_prev) and not np.isnan(r_next) else np.nan})
    print(f"参与统计的落点 {len(rows)} 个（其中 TP {sum(1 for r in rows if r['tp'])}），"
          f"有尺寸数据的 {sum(1 for r in rows if not np.isnan(r['r']))} 个\n")
    for a in sorted({r["angle"] for r in rows}):
        sel = [r for r in rows if r["angle"] == a]
        tp = np.array([r["r"] for r in sel if r["tp"] and not np.isnan(r["r"])])
        fp = np.array([r["r"] for r in sel if not r["tp"] and not np.isnan(r["r"])])
        if not len(tp) or not len(fp):
            continue
        spread = (np.mean(tp) - np.mean(fp)) / (np.std(np.r_[tp, fp]) + 1e-9)
        print(f"  视角 {a}: TP n={len(tp)} 半径 中位 {np.median(tp):.2f}px (p10~p90 "
              f"{np.percentile(tp,10):.2f}~{np.percentile(tp,90):.2f})  |  "
              f"FP n={len(fp)} 中位 {np.median(fp):.2f} (p10~p90 "
              f"{np.percentile(fp,10):.2f}~{np.percentile(fp,90):.2f})  标准化差 {spread:+.2f}")
    # 各特征的全局区分度
    print("\n全局特征区分度（标准化差，越大越可分）：")
    for key in ("r", "r_rms", "area", "dr"):
        tp = np.array([r[key] for r in rows if r["tp"]], float)
        fp = np.array([r[key] for r in rows if not r["tp"]], float)
        tp, fp = tp[~np.isnan(tp)], fp[~np.isnan(fp)]
        if not len(tp) or not len(fp):
            continue
        spread = (np.mean(tp) - np.mean(fp)) / (np.std(np.r_[tp, fp]) + 1e-9)
        print(f"  {key:<6} TP 中位 {np.median(tp):>7.2f}  FP 中位 {np.median(fp):>7.2f}  "
              f"标准化差 {spread:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
