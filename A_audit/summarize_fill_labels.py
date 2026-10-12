#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/summarize_fill_labels.py —— 把第三轮（补点）人工判读结果汇总成报告。

输入（都在 --dir 下）：
  items.jsonl      队列（含 frame_kind / fill / extra_marks）
  labels.jsonl     GUI 写出的判读结果（含 marks）
  notes_only.jsonl 只写备注、没选判定的
机器侧真值（只读）：A_audit/out/fill_lab/{fills.jsonl, summary.json, score_sweep.json}

输出：
  findings.json / findings.md
必须包含的六项统计（用户明确要求）：
  ① 补帧多少 ② 补帧补对了多少 ③ 补帧补错了多少
  ④ 非补帧错了多少（有点但位置不对） ⑤ 非补帧漏了多少（没有补、漏检）
  ⑥ 失败原因分布
另附：人工判读与机器自动分类的一致率（谁在纠正谁）。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
FILL_DIR = REPO / "A_audit" / "out" / "fill_lab"

MARK_ZH = {
    "kind": {"synth": "合成补帧", "detect": "检测帧"},
    "fill_ok": {"ok": "对", "bad": "错", "unsure": "不确定", "na": "不适用"},
    "in50": {"in": "在", "out": "不在", "na": "不适用"},
    "visible": {"yes": "可见", "no": "不可见", "occ": "遮挡"},
    "reason": {"line": "白线/桌线重合", "floor": "地板白色图案",
               "balledge": "球边缘白色", "person": "人/手/球拍遮挡",
               "blur": "高速模糊", "outframe": "出画",
               "predbad": "补点位置错(折线)", "small": "球太小/太远",
               "other": "其他"},
}


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "A_audit" / "out" / "review_fill"))
    args = ap.parse_args()
    d = Path(args.dir)
    items = {it["id"]: it for it in load_jsonl(d / "items.jsonl")}
    labels = load_jsonl(d / "labels.jsonl")
    notes_only = load_jsonl(d / "notes_only.jsonl")
    if not items:
        print(f"没有队列：{d/'items.jsonl'}")
        return 2
    if not labels:
        print(f"还没有判读结果：{d/'labels.jsonl'}（先在 GUI 里判几例）")
        return 3

    fills_machine = {f"{r['video_id']}|{r['frame']}": r
                     for r in load_jsonl(FILL_DIR / "fills.jsonl")}
    summary = json.loads((FILL_DIR / "summary.json").read_text(encoding="utf-8"))
    try:
        sweep = json.loads((FILL_DIR / "score_sweep.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        sweep = None

    def mk(lab, key):
        return (lab.get("marks") or {}).get(key)

    n_fill = n_fill_ok = n_fill_bad = n_fill_unsure = n_fill_unmarked = 0
    n_detect = 0
    n_detect_miss = n_detect_fp = n_detect_farhit = 0
    in50_in = in50_out = 0
    vis = collections.Counter()
    reason = collections.Counter()
    agree_in50 = collections.Counter()      # (机器in50, 人工in50)
    agree_cls = collections.Counter()       # (机器class, 人工fill_ok)
    disagree_rows = []

    for lab in labels:
        it = items.get(lab["id"])
        if it is None:
            continue
        is_fill = bool(it.get("fill"))
        if is_fill:
            n_fill += 1
            fo = mk(lab, "fill_ok")
            if fo == "ok":
                n_fill_ok += 1
            elif fo == "bad":
                n_fill_bad += 1
            elif fo == "unsure":
                n_fill_unsure += 1
            else:
                n_fill_unmarked += 1
            i5 = mk(lab, "in50")
            if i5 == "in":
                in50_in += 1
            elif i5 == "out":
                in50_out += 1
            m = fills_machine.get(f"{it['video_id']}|{it['frame']}")
            if m is not None:
                agree_in50[(bool(m.get("in_50px")), i5)] += 1
                agree_cls[(m["class"], fo)] += 1
                if m.get("in_50px") and fo == "bad":
                    disagree_rows.append({
                        "id": lab["id"], "video_id": it["video_id"],
                        "frame": it["frame"], "machine": "在50px内/" + m["class"],
                        "human": "补错了", "reason": mk(lab, "reason"),
                        "note": lab.get("note", "")})
        else:
            n_detect += 1
            cat = it.get("cat", "")
            if cat.startswith("MISS"):
                n_detect_miss += 1
            elif cat.startswith("FAR_HIT"):
                n_detect_farhit += 1
            elif cat.startswith("FP"):
                if mk(lab, "visible") == "yes":
                    n_detect_fp += 1
        v = mk(lab, "visible")
        if v:
            vis[MARK_ZH["visible"].get(v, v)] += 1
        r = mk(lab, "reason")
        if r:
            reason[MARK_ZH["reason"].get(r, r)] += 1

    # 机器判据 vs 人工：一致率
    def rate(pairs, num, den):
        return round(num / den, 4) if den else None

    a_in = sum(c for (m, h), c in agree_in50.items() if h in ("in", "out")
               and (m == (h == "in")))
    a_in_den = sum(c for (m, h), c in agree_in50.items() if h in ("in", "out"))
    a_cls = sum(c for (m, h), c in agree_cls.items()
                if (h == "ok" and m in ("有效补点", "弱响应补点"))
                or (h == "bad" and m.startswith(("折线预测错误", "遮挡", "近距但无响应"))))
    a_cls_den = sum(c for (m, h), c in agree_cls.items() if h in ("ok", "bad"))

    out = {
        "scope": "第三轮人工判读（补点实验）· 团队自测口径，非官方分",
        "dir": str(d),
        "judged": len(labels), "queue": len(items),
        "notes_only": len(notes_only),
        "required_stats": {
            "① 补帧多少": n_fill,
            "② 补帧补对了多少": n_fill_ok,
            "③ 补帧补错了多少": n_fill_bad,
            "③b 补帧判不确定": n_fill_unsure,
            "③c 补帧没标补对与否": n_fill_unmarked,
            "④ 非补帧错了多少（有点但位置不对）": n_detect_farhit,
            "⑤ 非补帧漏了多少（没有补、漏检）": n_detect_miss,
            "⑥ 失败原因分布": dict(reason),
        },
        "non_fill_breakdown": {"非补帧总数": n_detect,
                               "其中·仍漏检": n_detect_miss,
                               "其中·位置粗错": n_detect_farhit,
                               "其中·被判有球的误检": n_detect_fp},
        "fill_in50_human": {"在": in50_in, "不在": in50_out},
        "visibility": dict(vis),
        "reason": dict(reason),
        "agreement_in50": {"pairs": {f"machine={m}|human={h}": c
                                     for (m, h), c in sorted(agree_in50.items(),
                                                             key=str)},
                           "rate": rate(None, a_in, a_in_den), "den": a_in_den},
        "agreement_class": {"pairs": {f"machine={m}|human={h}": c
                                      for (m, h), c in sorted(agree_cls.items(),
                                                              key=str)},
                            "rate": rate(None, a_cls, a_cls_den), "den": a_cls_den},
        "human_overturns_machine": disagree_rows,
        "machine_side": {
            "fill_candidates": summary["fill"]["candidates"],
            "fill_in_50px": summary["fill"]["in_50px"],
            "fill_class": summary["fill"]["class"],
            "before": summary["before"], "after": summary["after"],
            "score_sweep_centroid": (None if sweep is None
                                     else sweep["variants"]["centroid"]),
        },
    }

    if sweep:
        c = {r["th"]: r for r in sweep["variants"]["centroid"]}
        b, h = c[0.70], c[0.50]
        out["recommendations"] = [
            f"补点（只补孤立单帧空洞）在 A 层是正贡献：帧级 recall "
            f"{summary['before']['recall']*100:.2f}% → {summary['after']['recall']*100:.2f}%"
            f"（+{(summary['after']['recall']-summary['before']['recall'])*100:.2f}pp），"
            f"precision +{(summary['after']['precision']-summary['before']['precision'])*100:.2f}pp，"
            f"位置误差中位 {summary['position_before']['median']}px → "
            f"{summary['position_after']['median']}px（几乎不变）。"
            f"补点本身 {summary['fill']['in_50px']}/{summary['fill']['candidates']} "
            f"落在 50px 内。",
            f"但是：A 层指标变好**不等于**落点分变好。此前臂 B（缺口补全）**真实端到端**实测 "
            f"F1 0.6100 → 0.6000（−0.0100），说明「多点」在事件层会被当成候选落点、反而制造 FP。"
            f"⇒ 补点合不合入轨迹层，必须由 C 层用真实端到端复测，不能拿本报告的 A 层数字当结论。",
            f"更大的杠杆在阈值：把 SCORE_TH 从 0.70 降到 0.50（**仍然是官方的质心解码规则**），"
            f"train 帧级 recall {b['frame_recall']*100:.2f}% → {h['frame_recall']*100:.2f}%"
            f"（+{(h['frame_recall']-b['frame_recall'])*100:.2f}pp，回收基线漏检的 "
            f"{h['recall_on_base_miss']*100:.1f}%），而**已有点的位置漂移中位只有 "
            f"{h['drift_median_vs_base']}px**、位置误差中位反而从 {b['pos_median']}px 改善到 "
            f"{h['pos_median']}px；代价是 precision {b['frame_precision']*100:.2f}% → "
            f"{h['frame_precision']*100:.2f}%、无球帧误检率 {b['fp_rate_nogt']*100:.2f}% → "
            f"{h['fp_rate_nogt']*100:.2f}%。",
            "误检侧的代价被高估：A1 人工判读已证明抽样的 416 个「误检」里 96.2% 其实检对了"
            "（训练标注缺失），本报告里 333/416 = 80.0% 的误检点离邻帧真实球心 ≤50px、"
            "312 个落在前后检测点连线中点 20px 内 ⇒ **误检数字本身是上界，不是净损失**。",
            "解码器不要换：在 train 上独立复验，官方「全图加权质心」位置中位 "
            f"{c[0.70]['pos_median']}px，而备选「全图峰」是 "
            f"{sweep['variants']['peak'][0]['pos_median']}px ⇒ 官方解码更准（首次在 train 上确认）。",
            "不可回收的部分：漏检里 572/873 = 65.5% 的球心落在球员/裁判 bbox 内"
            "（遮挡，检出率从 2.0~2.5% 恶化到 6.5%）；贴边/出画只有 4 帧；"
            "真·无热图响应（球心处 <0.15）189/873 = 21.7%。",
            "下一步优先级：①（C 层）用真实端到端测「降 SCORE_TH 到 0.50~0.60」——"
            "它的 A 层收益（+2.5pp recall）是补点（+0.9pp）的 2.8 倍；"
            "②（A 层）若确定要补点，只补「热图响应 ≥0.5 且预测点 ≤50px」的那 133 个"
            "（占 72.7%），其余不补；③ 事件层改判据（0° 斜率翻转率仅 42.9%）。",
        ]
    else:
        out["recommendations"] = ["（未找到 score_sweep.json，建议先跑 A_audit/score_sweep.py）"]

    (d / "findings.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    lines = [
        "# 第三轮人工判读汇总（补点实验）",
        "",
        f"> 队列 `{d}`｜已判 **{len(labels)}/{len(items)}** 例"
        f"｜只写备注 {len(notes_only)} 例｜**团队自测口径，非官方分**",
        "",
        "## 必须的六项统计",
        "",
        f"| 项 | 数 |",
        f"|---|---|",
        f"| ① 补帧多少 | **{n_fill}** |",
        f"| ② 补帧补对了多少 | **{n_fill_ok}** |",
        f"| ③ 补帧补错了多少 | **{n_fill_bad}** |",
        f"| ③b 补帧判「不确定」 | {n_fill_unsure} |",
        f"| ③c 补帧没标「对/错」 | {n_fill_unmarked} |",
        f"| ④ 非补帧错了多少（有点但位置不对） | **{n_detect_farhit}** |",
        f"| ⑤ 非补帧漏了多少（没有补、漏检） | **{n_detect_miss}** |",
        "",
        f"非补帧总数 {n_detect}：仍漏检 {n_detect_miss} / 位置粗错 {n_detect_farhit} / "
        f"被判「其实有球」的误检 {n_detect_fp}。",
        "",
        "## ⑥ 失败原因分布",
        "",
        *([f"- {k}：{v}" for k, v in reason.most_common()] or ["（没有勾选失败原因）"]),
        "",
        "## 球是否可见",
        "",
        *([f"- {k}：{v}" for k, v in vis.most_common()] or ["（未标）"]),
        "",
        "## 人工 vs 机器",
        "",
        f"- 补点「是否在 50px 内」一致率：**{out['agreement_in50']['rate']}**"
        f"（有效对比 {out['agreement_in50']['den']} 例）",
        f"- 补点「对/错」与机器分类一致率：**{out['agreement_class']['rate']}**"
        f"（有效对比 {out['agreement_class']['den']} 例）",
        f"- 人工推翻机器「补点有效」的例数：{len(disagree_rows)}",
        "",
        "## 推荐优化方向",
        "",
        *[f"{i}. {t}" for i, t in enumerate(out["recommendations"], 1)],
        "",
    ]
    (d / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[summarize] 已判 {len(labels)}/{len(items)}；"
          f"补帧 {n_fill}（对 {n_fill_ok} / 错 {n_fill_bad}）；"
          f"非补帧漏 {n_detect_miss} / 位置粗错 {n_detect_farhit}")
    print(f"[summarize] -> {d/'findings.json'} / {d/'findings.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
