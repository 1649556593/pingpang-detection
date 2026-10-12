#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/score_sweep.py —— 在**热图原图**上重放官方解码器并扫 SCORE_TH（train 口径）。

要回答的问题（本轮第 5 步"哪些漏检是 A 层可回收的"）：
  · 官方解码规则（`ball_detector.detect`）是"**全图 > SCORE_TH 的像素做 conf 加权质心**"，
    不是局部极大值。所以 `none` ⟺ 全图 heat 最大 ≤ SCORE_TH。
  · 如果 78% 的漏检帧在**真实球心处**其实有 ≥0.15 的热图响应（本目录 fill_lab 已测出），
    那么把 SCORE_TH 降下来，理论上能回收一部分 —— 但代价是什么？
    代价有两块：① 无球帧上新增误检；② **阈值一变，所有帧的质心都要重算**（位置会漂）。

本脚本就是把这个"收益/代价"在 **train（154 条 / 逐帧球 bbox）** 上量清楚，
不碰 val，不改官方文件，只读热图缓存。

两种解码变体：
  centroid —— 完全照官方：mask = heat > th，位置 = mask 内 conf 加权质心，conf = mask 内最大
  peak     —— 备选：位置 = 全图 argmax（局部峰），conf = 该峰高
判据：帧级 recall / precision / FP 率 / 位置误差 / 已有点的位置漂移。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_review as br      # noqa: E402
import fill_lab as fl          # noqa: E402

OUT = REPO / "A_audit" / "out" / "fill_lab"
THS = [0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30]
BASE_TH = 0.70


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(fl.pct(s, q), 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "score_sweep.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vids = fl.list_videos()
    if args.limit:
        vids = vids[:args.limit]
    hr = fl.HeatReader()
    t0 = time.time()

    # 每个 (变体, 阈值) 的累加器
    acc = {v: {th: {"gt_frames": 0, "nogt_frames": 0, "hit": 0, "fp": 0,
                    "dists": [], "recov": 0, "recov_d": [],
                    "drift": [], "conf": []}
              for th in THS} for v in ("centroid", "peak")}
    # 基线（SCORE_TH=0.7 的官方缓存）漏检帧集合，用于"回收率"
    miss_hits = {"centroid": {th: 0 for th in THS}, "peak": {th: 0 for th in THS}}
    n_base_miss = 0
    n_base_gt = 0

    for i, (vid, g, stem) in enumerate(vids, 1):
        cpath = fl.TRAIN_CACHE / g / f"{vid}.jsonl"
        head, rows = br.load_cache(cpath)
        w, h = int(head["w"]), int(head["h"])
        n = int(head["n_frames"])
        ann = br.train_ann_for(vid)
        gt = [None] * n
        for f in range(n):
            b = (ann.get(f) or {}).get("ball")
            if b is not None:
                gt[f] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        # 官方缓存基线（用于定义"基线漏检帧"和"位置漂移"）
        base_det = [None] * n
        for f in range(n):
            d = br.detect_at(rows, f)
            if d:
                base_det[f] = d

        for f in range(n - 1):            # 末帧在官方滞后下无输出，跳过（见 fill_lab 口径）
            heat = hr.ch1(vid, f)
            if heat is None:
                continue
            hm = float(heat.max())
            base_is_miss = (gt[f] is not None and base_det[f] is None)
            for th in THS:
                # ── 变体 1：官方质心 ────────────────────────────────────
                mask = heat > th
                if mask.any():
                    ys, xs = np.nonzero(mask)
                    ww = heat[ys, xs].astype(np.float64)
                    tot = ww.sum()
                    cx = float((xs * ww).sum() / tot) * w / 512.0
                    cy = float((ys * ww).sum() / tot) * h / 288.0
                    conf = float(ww.max())
                    det = (cx, cy, conf)
                else:
                    det = None
                # ── 变体 2：全局峰 ─────────────────────────────────────
                iy, ix = np.unravel_index(int(heat.argmax()), heat.shape)
                pdet = None if hm <= th else (ix * w / 512.0, iy * h / 288.0, hm)

                for variant, d in (("centroid", det), ("peak", pdet)):
                    a = acc[variant][th]
                    if gt[f] is not None:
                        a["gt_frames"] += 1
                        if d is not None:
                            a["hit"] += 1
                            a["dists"].append(fl.dist(d, gt[f]))
                            a["conf"].append(d[2])
                    else:
                        a["nogt_frames"] += 1
                        if d is not None:
                            a["fp"] += 1
                    if th != BASE_TH and d is not None and base_det[f] is not None:
                        a["drift"].append(fl.dist(d, base_det[f][:2]))
            # 基线漏检帧的回收统计（逐帧只算一次）
            if base_is_miss:
                n_base_miss_local = 1
                for th in THS:
                    if th == BASE_TH:
                        continue
                    mask = heat > th
                    if mask.any():
                        ys, xs = np.nonzero(mask)
                        ww = heat[ys, xs].astype(np.float64)
                        tot = ww.sum()
                        cx = float((xs * ww).sum() / tot) * w / 512.0
                        cy = float((ys * ww).sum() / tot) * h / 288.0
                        miss_hits["centroid"][th] += 1
                        acc["centroid"][th]["recov"] += 1
                        acc["centroid"][th]["recov_d"].append(
                            fl.dist((cx, cy), gt[f]))
                    iy, ix = np.unravel_index(int(heat.argmax()), heat.shape)
                    if hm > th:
                        miss_hits["peak"][th] += 1
                        acc["peak"][th]["recov"] += 1
                        acc["peak"][th]["recov_d"].append(
                            fl.dist((ix * w / 512.0, iy * h / 288.0), gt[f]))
                n_base_miss += n_base_miss_local
        for f in range(n):
            if gt[f] is not None and base_det[f] is not None:
                n_base_gt += 1
        hr.close_all()
        if i % 20 == 0 or i == len(vids):
            print(f"  [{i}/{len(vids)}] {vid}  {time.time()-t0:.0f}s", flush=True)

    out = {"scope": "train · 团队自测口径，非官方分",
           "thresholds": THS, "baseline_th": BASE_TH,
           "n_base_miss_frames": n_base_miss,
           "n_base_hit_frames": n_base_gt,
           "decoder_note": ("centroid = 官方规则（全图 >th 的 conf 加权质心）；"
                            "peak = 备选（全图 argmax）"),
           "variants": {}}
    for variant in ("centroid", "peak"):
        rows = []
        for th in THS:
            a = acc[variant][th]
            gt_n = a["gt_frames"]
            rows.append({
                "th": th,
                "gt_frames": gt_n, "nogt_frames": a["nogt_frames"],
                "hit_frames": a["hit"], "fp_frames": a["fp"],
                "frame_recall": round(a["hit"] / max(1, gt_n), 5),
                "frame_precision": round(a["hit"] / max(1, a["hit"] + a["fp"]), 5),
                "fp_rate_nogt": round(a["fp"] / max(1, a["nogt_frames"]), 5),
                "pos_median": pct(a["dists"], 0.5),
                "pos_p90": pct(a["dists"], 0.9),
                "pos_p99": pct(a["dists"], 0.99),
                "pos_le50_ratio": (round(sum(1 for d in a["dists"] if d <= 50)
                                         / max(1, len(a["dists"])), 4)),
                "recall_on_base_miss": round(
                    a["recov"] / max(1, n_base_miss), 5),
                "recovered_miss_pos_median": pct(a["recov_d"], 0.5),
                "recovered_miss_pos_p90": pct(a["recov_d"], 0.9),
                "drift_median_vs_base": pct(a["drift"], 0.5),
                "drift_p99_vs_base": pct(a["drift"], 0.99),
                "conf_median": pct(a["conf"], 0.5),
            })
        out["variants"][variant] = rows
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out["heat_reads"] = hr.reads
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    # 终端速览（ASCII）
    for variant in ("centroid", "peak"):
        print(f"\n=== {variant} ===", flush=True)
        print(" th   recall  precis  fp_rate  recov/miss  pos_med  drift_med", flush=True)
        for r in out["variants"][variant]:
            print(f"{r['th']:.2f}  {r['frame_recall']:.4f}  {r['frame_precision']:.4f}"
                  f"  {r['fp_rate_nogt']:.4f}  {r['recall_on_base_miss']:.4f}"
                  f"      {r['pos_median']}   {r['drift_median_vs_base']}", flush=True)
    print(f"\n[score_sweep] {out['elapsed_sec']}s reads={hr.reads} -> {args.out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
