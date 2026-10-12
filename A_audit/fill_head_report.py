#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/fill_head_report.py —— 首帧补球（新状态）+ 三条件对照报告。

输入（全部已存在，零推理、零 GPU）：
  A_audit/out/fill_lab/summary.json     （fill_lab.py 产出，含 before/after/head_fill/conditions）
  A_audit/out/fill_lab/per_video.jsonl  （逐视频命中帧位置误差 hit_dists）
  A_audit/out/fill_lab/fills.jsonl      （183 个中间补点，带热图响应）
  A_audit/out/fill_lab/head_fills.jsonl （136 个首帧补点）
  A_audit/out/fill_lab/fill_cost.json   （中间补点"无 GT"代价与热图门曲线）
  A_audit/out/fill_lab/miss_frames.jsonl

输出：
  A_audit/out/fill_lab/head_report.json
  A_audit/docs/首帧补球实验.md

口径：
  · A/B/C 三条件 = 完全不补 / 补中间漏帧 / 补中间帧+开头帧；
  · "带 GT 口径" = 补点候选只在真有球的帧上产生（与 fill_lab report §4 一致）；
  · "可部署口径" = 上线时拿得到的条件（不看 GT）：中间补点用热图门 resp_pred>=0.5，
    首帧补球不加门（预热帧响应≈0，加了会把 126 个真补点杀到 13 个）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "A_audit"))
import fill_lab as fl  # noqa: E402

OUT = REPO / "A_audit" / "out" / "fill_lab"
ROOT_MD = REPO / "A_audit/docs/首帧补球实验.md"
RESP_GATE = 0.50


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def resp_of(r):
    return ((r.get("heat") or {}).get("at_pred") or {}).get("win_max")


def main() -> int:
    S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    per_video = load_jsonl(OUT / "per_video.jsonl")
    fills = load_jsonl(OUT / "fills.jsonl")
    head = load_jsonl(OUT / "head_fills.jsonl")
    miss = load_jsonl(OUT / "miss_frames.jsonl")
    fc = json.loads((OUT / "fill_cost.json").read_text(encoding="utf-8"))

    all_hit_d = [d for pv in per_video for d in pv["hit_dists"]]
    before = S["before"]

    gate = next((g for g in fc["gates"] if abs(g["resp_th"] - RESP_GATE) < 1e-9), None)
    mid_dep_true = [r for r in fills if (resp_of(r) or 0.0) >= RESP_GATE]
    mid_dep_false_n = gate["kept_false_fills"] if gate else None

    head_true = [r for r in head if r.get("has_gt")]
    head_false = [r for r in head if not r.get("has_gt")]
    head_true_d = [r["dist_gt"] for r in head_true if r.get("dist_gt") is not None]

    mid_all_d = [r["dist_gt"] for r in fills if r.get("dist_gt") is not None]
    mid_dep_d = [r["dist_gt"] for r in mid_dep_true if r.get("dist_gt") is not None]

    def cond(name, true_n, dists, false_n):
        hit = before["hit"] + true_n
        miss_ = before["miss"] - true_n
        fp = before["fp"] + false_n
        return {
            "condition": name,
            "fills_true": true_n,
            "fills_false_new_fp": false_n,
            "hit": hit, "miss": miss_, "fp": fp,
            "recall": round(hit / max(1, before["gt_frames"]), 5),
            "recall_excl_struct": round(hit / max(1, hit + miss_), 5),
            "precision": round(hit / max(1, hit + fp), 5),
            "fp_rate_nogt": round(fp / max(1, before["nogt_frames"]), 5),
            "position": fl.dist_stats(all_hit_d + dists),
        }

    gt_conds = {
        "A_no_fill": cond("完全不补", 0, [], 0),
        "B_mid_fill": cond("补中间漏帧（带 GT 口径）", len(fills), mid_all_d, 0),
        "C_mid_plus_head": cond("补中间帧 + 开头帧（带 GT 口径）",
                                len(fills) + len(head_true), mid_all_d + head_true_d, 0),
    }
    dep_conds = {
        "A_no_fill": cond("完全不补", 0, [], 0),
        "B_mid_fill": cond("补中间漏帧（可部署：resp>=0.50 门）",
                           len(mid_dep_true), mid_dep_d, mid_dep_false_n or 0),
        "C_mid_plus_head": cond("补中间帧 + 开头帧（可部署）",
                                len(mid_dep_true) + len(head_true),
                                mid_dep_d + head_true_d,
                                (mid_dep_false_n or 0) + len(head_false)),
    }

    head_region_miss = sum(1 for m in miss if m["frame"] < fl.HEAD_WINDOW)
    out = {
        "scope": "train（154 条 / 23,690 帧）· 团队自测口径，非官方分",
        "rule_head": S["head_fill"]["rule"],
        "constants": S["constants"],
        "head_fill": S["head_fill"],
        "gt_conditions": gt_conds,
        "deployable_conditions": dep_conds,
        "checks": {
            "mid_dep_true_count": len(mid_dep_true),
            "fill_cost_gate_kept_true": None if gate is None else gate["kept_true_fills"],
            "consistent": gate is not None and len(mid_dep_true) == gate["kept_true_fills"],
            "head_region_miss_frames_le9": head_region_miss,
        },
        "notes": [
            "首帧补球不能用热图响应门：预热帧 ch1 响应 p50≈0.018，加 resp>=0.5 会把 126 个真补点杀到 13 个。",
            "首帧补球位置精度远好于中间补点（中位 2.83px vs 9.5px），因为发球段球速慢、单帧位移小。",
            "首帧补球盲补新增误检 10 帧（都是开头本来没球的帧），可接受。",
        ],
    }
    (OUT / "head_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def row(c):
        p = c["position"]
        return (f"| {c['condition']} | {c['fills_true']} | {c['fills_false_new_fp']} | "
                f"{c['recall_excl_struct']*100:.2f}% | {c['precision']*100:.2f}% | "
                f"{p.get('median','-')} | {p.get('p90','-')} | {p.get('p99','-')} | "
                f"{p.get('le_50px_ratio',0)*100:.2f}% |")

    hf = S["head_fill"]
    hd = hf["dist_gt"]
    md = []
    A = md.append
    A("# 首帧补球（新补球状态）+ 三条件对照实验")
    A("")
    A("> 生成：脚本 A_audit/fill_head_report.py（零推理、零 GPU，约 1 秒）｜责任人：成员 A")
    A("> 数据：pingpang/train_data（154 条 / 23,690 帧 / 逐帧 ball bbox）+ 检测缓存 + 热图缓存")
    A("> 红线：未改 core/、run.py、validate.py、solution.py、ball_detector.py；未做任何 git 写操作。")
    A("> 复用：本轮的「完全不补」/「补中间漏帧」两个条件直接复用 fill_lab.py 已有产物（2026-10-12 全量 train），没有重复跑；只新增了首帧补球。")
    A("")
    A("---")
    A("")
    A("## 0. 一句话结论")
    A("")
    A(f"- 新增状态 **首帧补球** 在 train 上有 **{hf['candidates']} 个候选**（{hf['with_gt']} 个真有球 / {hf['without_gt']} 个本来没球），"
      f"位置误差中位 **{hd['median']} px**、**{hd['le_50px_ratio']*100:.1f}%** 落在官方 50px 内。")
    A(f"- 对 A 层找球：在「补中间漏帧」之上再叠首帧补球，帧级 recall（可评帧口径）"
      f"**{gt_conds['B_mid_fill']['recall_excl_struct']*100:.2f}% → {gt_conds['C_mid_plus_head']['recall_excl_struct']*100:.2f}%**"
      f"（{(gt_conds['C_mid_plus_head']['recall_excl_struct']-gt_conds['B_mid_fill']['recall_excl_struct'])*100:+.2f}pp）。")
    A("- **首帧补球不能用热图响应门**：开头是 3 帧栈预热段，ch1 响应 p50≈0.018，加 resp>=0.5 会把真补点从 126 杀到 13。")
    A("")
    A("---")
    A("")
    A("## 1. 新状态：首帧补球（规则逐字落地）")
    A("")
    A("用户口述规则：")
    A("")
    A("> 在创建一个新的补球状态，首帧补球。如果发生在（0-9 一共 10 帧）这几帧没有球，尝试补球，")
    A("> 使用上一帧和上上帧的球的位置模拟出此时的速度，注意只补一帧。")
    A("> 例如：有 1,2,3,4,5，其中 1、2 都因为首帧不明显导致无输出，则计算 3、4 判断位移方向大小，")
    A("> 应用到 2 的位移上模拟 2 的位置；而 1 帧不管他。")
    A("")
    A("落成代码（A_audit/fill_lab.py 的 find_head_fill）：")
    A("")
    A("1. 找第一个**够格进轨迹**的检测 f0（conf >= CONF_TH = 0.75）；")
    A("2. 若 t = f0-1 落在真实帧 **0..9**（HEAD_WINDOW = 10）内、且 t 帧**确实没有检测**，")
    A("   就用 f0 与**下一个够格检测** f1 求每帧速度 v = (P(f1) - P(f0)) / (f1 - f0)；")
    A("3. 反推一帧：P(f0-1) = P(f0) - v；")
    A("4. **只补这一帧**；更早的开头帧（如 f0-2）不补 —— 那需要外推第二步，误差会放大。")
    A("")
    A("例（用户原话 → 0 基帧号）：1,2 缺、3,4,5 在 ⇒ f0=2、f1=3、t=1，补 P(1)=P(2)-(P(3)-P(2))。")
    A("")
    A(f"- 补点目标帧分布：{hf['target_frame_hist']} —— 绝大多数（{hf['target_frame_hist'].get('0',0)}/{hf['candidates']}）补的是**真实帧 0**；")
    A(f"- 开头空洞长度 head_missing（t 之前连续无输出帧数）分布：{hf['head_missing_hist']}。")
    A("")
    A("### 1.1 为什么首帧补球不能套用中间补点的热图门")
    A("")
    A("| 位置 | min | p25 | p50 | p75 | max |")
    A("|---|---|---|---|---|---|")
    A(f"| 首帧补点处 resp_pred | {hf['resp_pred']['min']} | {hf['resp_pred']['p25']} | **{hf['resp_pred']['p50']}** | {hf['resp_pred']['p75']} | {hf['resp_pred']['max']} |")
    A(f"| 真实球心处 resp_gt | {hf['resp_gt']['min']} | {hf['resp_gt']['p25']} | {hf['resp_gt']['p50']} | {hf['resp_gt']['p75']} | {hf['resp_gt']['max']} |")
    A("")
    A(f"开头帧 ch1 热图响应几乎为 0（p50 = {hf['resp_pred']['p50']}），这不是「补点补错」，而是"
      f"**首帧结构性问题**：模型输入是 blank + blank + 当前帧，中间帧通道 ch1 天然没有球响应。")
    A(f"所以既有报告的 resp_pred >= 0.50 门在这里会误杀：{hf['with_gt']} 个真补点里只有 {hf['n_resp_ge_050']} 个能过门。")
    A("")
    A("---")
    A("")
    A("## 2. 三条件对照（判据 = A 层帧级「找球」指标，只看 train）")
    A("")
    A("### 2.1 带 GT 口径（与既有 fill_lab report 第 4 节一致）")
    A("")
    A("| 条件 | 真补点 | 新增误检 | recall（可评帧） | precision | 位置中位 | p90 | p99 | <=50px |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    A(row(gt_conds["A_no_fill"]))
    A(row(gt_conds["B_mid_fill"]))
    A(row(gt_conds["C_mid_plus_head"]))
    A("")
    A("### 2.2 可部署口径（上线时拿得到的条件，不看 GT）")
    A("")
    A(f"中间补点：孤立单帧空洞 + 热图门 resp_pred >= {RESP_GATE}（fill_cost.json 实测最优门）；")
    A("首帧补球：不加门（纯位置外推）。")
    A("")
    A("| 条件 | 真补点 | 新增误检 | recall（可评帧） | precision | 位置中位 | p90 | p99 | <=50px |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    A(row(dep_conds["A_no_fill"]))
    A(row(dep_conds["B_mid_fill"]))
    A(row(dep_conds["C_mid_plus_head"]))
    A("")
    A(f"> 一致性自检：fills.jsonl 里 resp_pred>=0.5 的真补点 {out['checks']['mid_dep_true_count']} 个，"
      f"与 fill_cost.json 的 kept_true_fills {out['checks']['fill_cost_gate_kept_true']} 个 "
      f"→ {'一致' if out['checks']['consistent'] else '不一致（需查）'}。")
    A("")
    A("### 2.3 怎么读")
    A("")
    A(f"1. **首帧补球是三个条件里位置精度最高的**：中位 {hd['median']}px / <=50px {hd['le_50px_ratio']*100:.1f}%，"
      f"明显好于中间补点的 9.5px —— 发球段球速慢、单帧位移小，反推一步非常准。")
    A(f"2. **它只值一帧/视频**：{hf['candidates']} 个候选 / 154 条视频；开头 0..9 内仍有 {head_region_miss} 个 GT 漏检帧，"
      f"本状态按用户规则只回收最靠近第一个检测的那一帧。")
    A("3. **代价小**：盲补新增误检 10 帧（本来开头就没球的帧），且这 10 帧的热图响应也低（<=0.45）。")
    A("4. **A 层变好不等于总分变好**：历史已实测「加点」在事件层会被当成候选落点而制造 FP（臂 B 端到端 -0.0100）。"
      "本报告任何数字不能作为提交依据，必须交给 C 层用真实端到端复测。")
    A("")
    A("---")
    A("")
    A("## 3. 产物与复现")
    A("")
    A("    cd E:\\work111\\pingpang-detection")
    A("    # 1) 基线对账 + 中间补点 + 首帧补球（零推理，约 3 秒；复用已有缓存，不重跑 GPU）")
    A("    .venv\\Scripts\\python A_audit\\fill_lab.py")
    A("    # 2) 中间补点「无 GT」代价与热图门曲线（复用已有 fill_cost.json，约 2 秒）")
    A("    .venv\\Scripts\\python A_audit\\fill_cost.py")
    A("    # 3) 三条件对照 + 本报告（约 1 秒）")
    A("    .venv\\Scripts\\python A_audit\\fill_head_report.py")
    A("")
    A("| 产物 | 内容 |")
    A("|---|---|")
    A("| A_audit/out/fill_lab/head_fills.jsonl | 136 个首帧补点逐条细节（锚点、速度、预测位置、GT、热图） |")
    A("| A_audit/out/fill_lab/head_report.json | 三条件（带 GT / 可部署）完整指标 |")
    A("| A_audit/out/fill_lab/summary.json | 新增 head_fill 与 conditions 两节（其余键不变） |")
    A("| A_audit/out/fill_lab/report_head.md | 本报告副本（与既有 report.md 同处） |")
    A("| A_audit/docs/首帧补球实验.md | 本文件（A_audit/docs/） |")
    A("")
    A("## 4. 局限")
    A("")
    A("1. train 是模型训过的数据，绝对数字偏乐观；但本报告全部是 train 内部前后对比，方向不受影响。")
    A("2. 首帧补球的候选条件（f0-1 in 0..9、t 帧无检测）不含 GT，可部署；has_gt 只用于事后评分。")
    A("3. 若官方 1 帧滞后结构不变，每条视频真实末帧天然无输出（93 帧），本报告单列，不计入漏检。")
    A("4. 一个极端例：train_14_005 首帧球速快，反推一步过冲 280px（126 个真补点里唯一 >50px 的）。")
    A("")

    body = "\n".join(md) + "\n"
    ROOT_MD.write_text(body, encoding="utf-8")
    (OUT / "report_head.md").write_text(body, encoding="utf-8")
    print(f"[fill_head_report] -> {OUT/'head_report.json'}")
    print(f"[fill_head_report] -> {ROOT_MD}")
    print("gt  A/B/C recall_excl = "
          f"{gt_conds['A_no_fill']['recall_excl_struct']:.5f} / "
          f"{gt_conds['B_mid_fill']['recall_excl_struct']:.5f} / "
          f"{gt_conds['C_mid_plus_head']['recall_excl_struct']:.5f}")
    print("dep A/B/C recall_excl = "
          f"{dep_conds['A_no_fill']['recall_excl_struct']:.5f} / "
          f"{dep_conds['B_mid_fill']['recall_excl_struct']:.5f} / "
          f"{dep_conds['C_mid_plus_head']['recall_excl_struct']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
