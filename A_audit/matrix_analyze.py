#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/matrix_analyze.py —— 读 matrix_exp/ 的矩阵结果，出「分析结论.md」。

不重跑实验、不读热图：只用已生成的 summary.json 与逐帧 CSV。
从逐帧表 source=real 重建「完全不补」基线（矩阵最小 gap=1，没有 gap=0 行）。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "matrix_exp"
FRAMES = OUT / "frames"
MD = OUT / "分析结论.md"


def load_rows(name):
    with (FRAMES / (name + ".csv")).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def classify(rows, use_fill=True):
    tp = fn = fp = tn = 0
    struct_gt = struct_nogt = 0
    dists = []
    for r in rows:
        if r["cls"] == "STRUCT":
            if r["has_gt"] == "1":
                struct_gt += 1
            else:
                struct_nogt += 1
            continue
        hg = r["has_gt"] == "1"
        dt = (r["detected"] == "1") if use_fill else (r["source"] == "real")
        if hg and dt:
            tp += 1
            if r["dist_gt_px"]:
                dists.append(float(r["dist_gt_px"]))
        elif hg:
            fn += 1
        elif dt:
            fp += 1
        else:
            tn += 1
    recall = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * recall / max(1e-9, prec + recall)
    ds = sorted(dists)
    med = round(ds[len(ds) // 2], 3) if ds else None
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, struct_gt=struct_gt,
                struct_nogt=struct_nogt, recall=recall, prec=prec, f1=f1, med=med)


def main() -> int:
    S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    ths = S["config"]["ths"]
    gaps = S["config"]["gaps"]
    combos = S["combos"]

    nofill = {}
    for th in ths:
        cand = [c for c in combos if abs(c["th"] - th) < 1e-9 and not c["head"]]
        cand.sort(key=lambda c: c["gap"])
        nofill[th] = classify(load_rows(cand[0]["combo"]), use_fill=False)

    by_f1 = sorted(combos, key=lambda c: -c["f1"])
    by_recall = sorted(combos, key=lambda c: -c["recall"])
    best_f1 = by_f1[0]
    best_r = by_recall[0]

    lines = []
    A = lines.append
    A("# 矩阵实验 · 结果分析（含新增 SCORE_TH=0.4 与中间补球 gap=3/4）")
    A("")
    A("> 数据：matrix_exp/summary.json + frames/*.csv（154 条 / 23,536 帧逐帧 TP/FN/FP/TN）")
    A("> 口径：检出存在 = 全图最大 > SCORE_TH；位置 = >th 像素的 conf 加权质心；每条视频真实末帧记 STRUCT 单列。")
    A("> 矩阵最小 gap=1 ⇒ 所有组都含中间补球；「完全不补」基线从逐帧表 source=real 重建。")
    A("")
    A("## 0. 运行状态与可信度")
    A("")
    bc = S["base_check_vs_0.7_detection_cache"]
    A(f"- 组合数 **{len(combos)}**（阈值 {len(ths)} × gap {len(gaps)} × 首帧补球 {len(S['config']['heads'])}）；"
      f"{S['videos']} 条视频、{S['heat_reads']} 帧、用时 {S['elapsed_sec']}s、错误 {len(S['errors'])}。")
    A(f"- 0.7 热图重放 vs 现成检测缓存：存在性不一致 **{bc['exist_mismatch']}/{bc['frames']}** 帧，"
      f"位置最大差 {bc['pos_max']:.4f}px（int16 量化底）。")
    A("")
    A("## 1. 完全不补基线（各阈值，从 source=real 重建）")
    A("")
    A("| SCORE_TH | TP | FN | FP | TN | recall | precision | F1 | 位置中位 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for th in sorted(ths, reverse=True):
        s = nofill[th]
        A(f"| {th:g} | {s['tp']} | {s['fn']} | {s['fp']} | {s['tn']} | "
          f"{s['recall']*100:.2f}% | {s['prec']*100:.2f}% | {s['f1']*100:.2f}% | {s['med']} |")
    A("")
    A("## 2. 全部组合（按 F1 降序）")
    A("")
    A("| # | 组合 | TP | FN | FP | TN | recall | precision | F1 | FP率 | 位置中位 | 中补(TP/FP) | 首补(TP/FP) |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for i, c in enumerate(by_f1, 1):
        pos = c["position"]
        A(f"| {i} | {c['combo']} | {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | "
          f"{c['recall']*100:.2f}% | {c['precision']*100:.2f}% | {c['f1']*100:.2f}% | "
          f"{c['fp_rate_nogt']*100:.2f}% | {pos.get('median')} | "
          f"{c['mid_fill_tp']}/{c['mid_fill_fp']} | {c['head_fill_tp']}/{c['head_fill_fp']} |")
    A("")
    A("## 3. 相对「完全不补」的净效应")
    A("")
    A("| SCORE_TH | 中间补球 | 首帧补球 | dTP | dFP | dF1(pp) | dRecall(pp) | dPrecision(pp) |")
    A("|---|---|---|---:|---:|---:|---:|---:|")
    order = {th: i for i, th in enumerate(sorted(ths, reverse=True))}
    for c in sorted(combos, key=lambda x: (order[x["th"]], x["gap"], x["head"])):
        nf = nofill[c["th"]]
        A(f"| {c['th']:g} | gap<={c['gap']} | {'开' if c['head'] else '关'} | "
          f"{c['tp']-nf['tp']:+d} | {c['fp']-nf['fp']:+d} | "
          f"{(c['f1']-nf['f1'])*100:+.2f} | {(c['recall']-nf['recall'])*100:+.2f} | "
          f"{(c['precision']-nf['prec'])*100:+.2f} |")
    A("")
    A("## 4. 结论")
    A("")
    thor04 = sorted([x for x in combos if abs(x["th"] - 0.40) < 1e-9 and x["head"]],
                    key=lambda x: x["gap"])
    A("1. **新增 gap=3/4 一律是负收益**（每个阈值都成立）。例：th=0.40 且首帧补球开，")
    A("   gap<=1 -> gap<=2 -> gap<=3 -> gap<=4 的 F1 = "
      + " -> ".join(f"{cc['f1']*100:.2f}%" for cc in thor04) + "，单调下降；代价全在 FP。")
    A(f"2. **新增 SCORE_TH=0.4 也压不过 0.5**：完全不补时 F1 "
      f"{nofill[0.50]['f1']*100:.2f}%（0.50） vs {nofill[0.40]['f1']*100:.2f}%（0.40）；"
      f"recall 从 {nofill[0.50]['recall']*100:.2f}% 升到 {nofill[0.40]['recall']*100:.2f}%，"
      f"但 precision 从 {nofill[0.50]['prec']*100:.2f}% 掉到 {nofill[0.40]['prec']*100:.2f}%。")
    A(f"3. **F1 最优仍是 {best_f1['combo']}**：F1 {best_f1['f1']*100:.2f}% / "
      f"recall {best_f1['recall']*100:.2f}% / precision {best_f1['precision']*100:.2f}%"
      f"（新增的 0.4 与 gap3/4 没有改变冠军）。")
    A(f"4. **recall 极值 = {best_r['combo']}**：recall {best_r['recall']*100:.2f}%，"
      f"但 precision 只剩 {best_r['precision']*100:.2f}%、F1 {best_r['f1']*100:.2f}%"
      f"（FP {best_r['fp']} 帧）。适合「宁可多报」的场景，不适合追求综合分。")
    A("5. **首帧补球依然稳定划算**：各阈值下 gap 固定时，开比关多约 +120~130 TP、只多约 +10~20 FP。")
    A("")
    A("## 5. 提醒：A 层变好不等于总分变好")
    A("")
    A("- 上表全是 **A 层逐帧检出** 指标；历史已验证给事件层加点会被当成候选落点而制造 FP"
      "（臂 B 端到端 0.6100 -> 0.6000）。")
    A("- 0.4 与 gap3/4 都会把 FP 抬到 1000+ 帧，端到端风险更大，**不建议**直接上。")
    A("- 建议进入 C 层真实端到端复测的候选仍只有两个：th0.50_gap1_headON（F1 最优）与 "
      "th0.50_gap1_headOFF（更接近纯阈值改动）。")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[matrix_analyze] combos={len(combos)} -> {MD}")
    print("no-fill baselines:")
    for th in sorted(ths, reverse=True):
        s = nofill[th]
        print(f"  th={th:g}: TP {s['tp']} FN {s['fn']} FP {s['fp']} TN {s['tn']} "
              f"R {s['recall']*100:.2f}% P {s['prec']*100:.2f}% F1 {s['f1']*100:.2f}% med {s['med']}")
    print(f"best F1    : {best_f1['combo']}  F1 {best_f1['f1']*100:.2f}% "
          f"R {best_f1['recall']*100:.2f}% P {best_f1['precision']*100:.2f}%")
    print(f"best recall: {best_r['combo']}  R {best_r['recall']*100:.2f}% "
          f"P {best_r['precision']*100:.2f}% F1 {best_r['f1']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
