#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/fill_cost.py —— 补点规则"上线后"的真实代价（去掉 GT 条件）。

为什么必须做这一步
────────────────────────────────────────────────────────────────────────────
`fill_lab.py` 的补点候选按任务规定带了"**f 有真实球**"这个条件，所以
它的 183 个补点全是"补对了就会变成命中"的好事。但**上线时拿不到 GT**：
只能看到"f−1、f+1 有检测、f 没有"。于是同样会出现"f 本来就没有球"的孤立空洞，
盲目补点 ⇒ **新增误检**。

本脚本把这件事量清楚：
  1. 不看 GT 的全部孤立空洞有多少（= 上线后会被补的帧数）；
  2. 其中"真有球"（=收益）与"本来没球"（=潜在误检）各多少；
  3. 用**上线时拿得到**的信号（补点处热图响应 resp_pred）做门，看能挡掉多少潜在误检、
     同时误杀多少真补点 —— 给出"热图门"的收益/代价曲线。

只读缓存，零推理。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "fill_cost.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    strong_th = float(summary["calib"]["strong_th"])
    weak_th = float(summary["calib"]["weak_th"])

    vids = fl.list_videos()
    if args.limit:
        vids = vids[:args.limit]
    hr = fl.HeatReader()
    t0 = time.time()
    rows = []
    for i, (vid, g, stem) in enumerate(vids, 1):
        head, rowsd = br.load_cache(fl.TRAIN_CACHE / g / f"{vid}.jsonl")
        w, h = int(head["w"]), int(head["h"])
        n = int(head["n_frames"])
        ann = br.train_ann_for(vid)
        det = [None] * n
        gt = [None] * n
        for f in range(n):
            d = br.detect_at(rowsd, f)
            if d:
                det[f] = d
            b = (ann.get(f) or {}).get("ball")
            if b is not None:
                gt[f] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        for f in range(1, n - 1):
            if det[f] is not None:
                continue
            if det[f - 1] is None or det[f + 1] is None:
                continue
            if not (det[f - 1][2] >= fl.CONF_TH and det[f + 1][2] >= fl.CONF_TH):
                continue
            pr = fl.predict_fill(det, f)
            if pr["x"] is None:
                continue
            heat = hr.ch1(vid, f)
            resp = None
            resp_gt = None
            if heat is not None:
                resp = fl.win_stats(heat, pr["x"], pr["y"], w, h)["win_max"]
                if gt[f] is not None:
                    resp_gt = fl.win_stats(heat, gt[f][0], gt[f][1], w, h)["win_max"]
            rows.append({
                "video_id": vid, "frame": f, "has_gt": gt[f] is not None,
                "pred": [pr["x"], pr["y"]],
                "dist_gt": None if gt[f] is None else round(fl.dist((pr["x"], pr["y"]),
                                                                    gt[f]), 2),
                "resp_pred": resp, "resp_gt": resp_gt,
                "frame_hmax": None if heat is None else round(float(heat.max()), 5),
                "gt_xy": None if gt[f] is None else [round(gt[f][0], 2), round(gt[f][1], 2)],
            })
        hr.close_all()
        if i % 30 == 0 or i == len(vids):
            print(f"  [{i}/{len(vids)}] holes={len(rows)} {time.time()-t0:.0f}s", flush=True)

    with_gt = [r for r in rows if r["has_gt"]]
    no_gt = [r for r in rows if not r["has_gt"]]

    def gate_stats(pool, th):
        kept = [r for r in pool if (r["resp_pred"] or 0) >= th]
        return len(kept)

    gates = []
    for th in (0.0, weak_th, 0.30, 0.40, 0.50, 0.60, 0.70):
        good = gate_stats(with_gt, th)
        bad = gate_stats(no_gt, th)
        gates.append({
            "resp_th": th,
            "kept_true_fills": good, "kept_true_fills_ratio":
                round(good / max(1, len(with_gt)), 4),
            "kept_false_fills": bad,
            "recall_gain_frames": good,
            "new_fp_frames": bad,
            "net_frame_gain": good - bad,
        })

    out = {
        "scope": "train · 团队自测口径，非官方分",
        "rule": ("孤立单帧空洞 = f−1 与 f+1 都有 conf≥CONF_TH 的检测、f 无检测；"
                 "**不看 GT**（这是上线时唯一拿得到的条件）"),
        "n_holes_total": len(rows),
        "n_holes_with_gt": len(with_gt),
        "n_holes_without_gt": len(no_gt),
        "dist_gt_on_true_holes": fl.dist_stats([r["dist_gt"] for r in with_gt
                                                if r["dist_gt"] is not None]),
        "gates": gates,
        "calib": summary["calib"],
        "note": ("`kept_false_fills` 就是「盲目补点」会新增的误检帧数；"
                 "热图门（resp_pred ≥ 阈值）在上线时**完全可算**（只需热图，不需要 GT），"
                 "所以它是让这条规则可部署的关键。"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"\n孤立空洞合计 {len(rows)}：真有球 {len(with_gt)} / 本来无球 {len(no_gt)}")
    print(" resp_th  kept_true  kept_false  net")
    for gg in gates:
        print(f"  {gg['resp_th']:.2f}    {gg['kept_true_fills']:>5}      "
              f"{gg['kept_false_fills']:>5}    {gg['net_frame_gain']:>5}")
    print(f"[fill_cost] {out['elapsed_sec']}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
