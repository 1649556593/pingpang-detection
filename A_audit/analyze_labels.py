"""analyze_labels.py —— 读人工判读结果（labels.jsonl），与 A1–A6 自动审计对账。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它
═══════════════════════════════════════════════════════════════════════════════
人工判读是本轮唯一能**推翻机器结论**的证据来源。它必须：
  ① 落成可复算的文件（JSON + Markdown），不依赖对话记录；
  ② 明确标出**哪些注释可能是"沿用上一条"的**（用户反馈：注释框不会消失）；
  ③ 把"人工看到的真问题"与"机器统计"分开陈述，避免混为一谈。

用法：
    .venv\\Scripts\\python A_audit\\analyze_labels.py
    .venv\\Scripts\\python A_audit\\analyze_labels.py --dir A_audit\\out\\review_fn

`--dir` 只换"读哪个判读队列"，不改任何判定逻辑：
    · 默认 = 第一轮 `A_audit/out/review`（**行为与加参数之前逐字一致**，
      输出仍写 `human_review_findings.{json,md}`，不重命名历史产物）；
    · 其它目录 ⇒ 输出自动改名为 `<目录名>_findings.{json,md}`（放在该目录的上一级），
      **绝不覆盖第一轮的 findings**；也可用 `--out-json/--out-md` 显式指定。
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

CST = timezone(timedelta(hours=8))
REPO = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO / "A_audit" / "out" / "review"     # 第一轮队列（默认）
DEFAULT_OUT = REPO / "A_audit" / "out" / "human_review_findings"

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

CAUSE_ZH = {
    "1": "球可见但漏检", "2": "检出但位置偏", "3": "台面反光/亮斑",
    "4": "桌线/球网/台面标记", "5": "球员/球拍/身体", "6": "背景",
    "7": "被遮挡（漏检）", "8": "出球画面/不算错", "9": "球太小/太远",
    "0": "其他/不确定", "d": "已正确检出（不是错误）",
}
# 机器认定的"误检类"样本（无逐帧球标注的帧上检出了球）
FP_CATS = ("TR_FP_RUN", "TR_FP_TABLE", "TR_FP_PERSON", "TR_FP_ISOLATED", "VAL_FP_0")
# 第二轮判读队列（承接 D 报告的"检测相关漏检靶子"，见 docs/A/HISTORY_A.md §2.101）。
# 放进 MISS 组一起统计，因为它们在语义上就是"候选漏检"。
FN_CATS = ("FN_NO_DETECT", "FN_MAX_NOT_EMITTED")
MISS_CATS = ("TR_MISS_OCC", "TR_MISS_SMALL", "VAL_FN_0", "VAL_HIGH_HMEAN") + FN_CATS


def main() -> int:
    ap = argparse.ArgumentParser(description="人工判读结果 × A1–A6 自动审计对账")
    ap.add_argument("--dir", default=str(DEFAULT_DIR),
                    help="判读队列目录（含 items.jsonl / labels.jsonl）；"
                         "默认第一轮 A_audit/out/review")
    ap.add_argument("--out-json", default=None, help="覆盖输出的 JSON 路径")
    ap.add_argument("--out-md", default=None, help="覆盖输出的 Markdown 路径")
    a = ap.parse_args()

    ROOT = Path(a.dir).resolve()
    if not (ROOT / "items.jsonl").exists():
        print(f"没有队列：{ROOT / 'items.jsonl'} 不存在")
        return 2
    if ROOT == DEFAULT_DIR.resolve():
        OUT_JSON = Path(a.out_json) if a.out_json else DEFAULT_OUT.with_suffix(".json")
        OUT_MD = Path(a.out_md) if a.out_md else DEFAULT_OUT.with_suffix(".md")
    else:                                   # 非默认目录 ⇒ 另起名字，绝不覆盖第一轮产物
        base = ROOT.parent / f"{ROOT.name}_findings"
        OUT_JSON = Path(a.out_json) if a.out_json else base.with_suffix(".json")
        OUT_MD = Path(a.out_md) if a.out_md else base.with_suffix(".md")

    # labels.jsonl 不存在 = 一例都还没判（第二轮刚生成队列时就是这种状态）⇒ 按 0 例处理
    labels_path = ROOT / "labels.jsonl"
    rows = [json.loads(l) for l in
            labels_path.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if labels_path.exists() else []
    items = {json.loads(l)["id"]: json.loads(l) for l in
             (ROOT / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    audit = json.loads((REPO / "A_audit" / "out" / "det_audit.json")
                       .read_text(encoding="utf-8"))

    unjudged = sorted(set(items) - {r["id"] for r in rows})
    causes = collections.Counter(r["cause_key"] for r in rows)
    cross = collections.defaultdict(collections.Counter)
    for r in rows:
        cross[r["cat"]][r["cause_key"]] += 1

    # 可能"沿用上一条"的注释：完全相同文本出现在多个样本里
    by_note = collections.defaultdict(list)
    for r in rows:
        n = (r.get("note") or "").strip()
        if n:
            by_note[n].append(r["id"])
    dup_notes = {n: ids for n, ids in by_note.items() if len(ids) > 1}

    fp_rows = [r for r in rows if r["cat"] in FP_CATS]
    miss_rows = [r for r in rows if r["cat"] in MISS_CATS]
    fp_d = [r for r in fp_rows if r["cause_key"] == "d"]
    fp_other = [r for r in fp_rows if r["cause_key"] != "d"]
    miss_1 = [r for r in miss_rows if r["cause_key"] == "1"]

    a1 = audit["A1"]
    # 抽样外推：被判"其实检对了"的误检比例 ⇒ 修正后的精确率下界估计
    # ⚠ 外推的**前提是"这个队列完整包含第一轮那份按 10 类各 6 例设计的误检抽样"**，
    #   而不是"队列里有 FP 类样本就行"。否则会出现两种假结论：
    #   · 第二轮（纯 FN 靶子）里那 4 例 FP 是从第一轮搬来的遗留例 ⇒
    #     拿"4 例 100% 判对"去外推"精确率 100%"是错的；
    #   · 反过来，把两轮合并成一个完整队列（含第一轮全部 26 例 FP）时，外推是成立的。
    #   默认目录（第一轮）恒满足 ⇒ 行为与改造前**逐字一致**。
    primary_fp_ids: set[str] = set()
    _p = DEFAULT_DIR / "items.jsonl"
    if _p.exists():
        primary_fp_ids = {json.loads(l)["id"] for l in
                          _p.read_text(encoding="utf-8").splitlines() if l.strip()
                          and json.loads(l).get("cat") in FP_CATS}
    queue_fp_ids = {i for i, it in items.items() if it.get("cat") in FP_CATS}
    can_extrapolate = bool(primary_fp_ids) and primary_fp_ids <= queue_fp_ids
    rate = (len(fp_d) / len(fp_rows) if (fp_rows and can_extrapolate) else None)
    false_det_eff = a1["false_det"] * (1 - rate) if rate is not None else None
    prec_fix = (a1["hit"] / max(a1["hit"] + false_det_eff, 1) * 100
                if false_det_eff is not None else None)

    res = {
        "generated_at": datetime.now(CST).isoformat(timespec="seconds"),
        "n_judged": len(rows), "n_queue": len(items), "unjudged": unjudged,
        "cause_distribution": {k: {"n": v, "zh": CAUSE_ZH.get(k, k)}
                               for k, v in sorted(causes.items())},
        "reflection_flags": sum(1 for r in rows if r.get("reflection")),
        "cross_tab": {k: dict(v) for k, v in cross.items()},
        "fp_review": {
            "n_sampled": len(fp_rows), "n_judged_correct": len(fp_d),
            "n_judged_other": len(fp_other),
            "pct_correct": round(100 * rate, 1) if rate is not None else None,
            "other_cases": [{"id": r["id"], "cat": r["cat"], "cause": r["cause_key"],
                             "note": r.get("note", "")} for r in fp_other],
        },
        "miss_review": {
            "n_sampled": len(miss_rows), "n_confirmed_miss": len(miss_1),
            "by_cause": dict(collections.Counter(r["cause_key"] for r in miss_rows)),
        },
        "duplicate_notes_suspect_stale": dup_notes,
        "audit_reference": {
            "A1_false_det": a1["false_det"],
            "A1_precision_pct": a1["precision_on_detections"],
            "A1_precision_corrected_pct": round(prec_fix, 3) if prec_fix is not None else None,
            "note": ("按人工抽样比例把'无球标注帧上的检出'折算掉之后的精确率估计；"
                     "抽样偏向 FP 类样本，仅供方向性参考"),
        },
    }
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# 人工判读结果与自动审计对账（{res['generated_at']}）", "",
          f"- 已判 **{len(rows)}/{len(items)}** 例；未判：{', '.join(unjudged) or '无'}",
          f"- 标记「有反光」的样本：**{res['reflection_flags']} 例**", ""]
    md.append("## 1. 原因分布\n")
    md.append("| 代码 | 含义 | 例数 |\n|---|---|---:|")
    for k, v in sorted(causes.items(), key=lambda x: -x[1]):
        md.append(f"| {k} | {CAUSE_ZH.get(k, k)} | {v} |")
    md.append("\n## 2. 类别 × 判定（机器分类 vs 人工）\n")
    md.append("| 机器类别 | 人工判定 |\n|---|---|")
    for k in sorted(cross):
        md.append(f"| {k} | {dict(cross[k])} |")
    if rate is not None:                    # 外推成立才写这一节（判据见上面的 can_extrapolate）
        md.append(f"\n## 3. 对 A1「误检」结论的修正（最重要）\n")
        md.append(f"抽样复核的误检类样本 {len(fp_rows)} 例中，判为 **d 已正确检出** 的有 "
                  f"**{len(fp_d)} 例（{res['fp_review']['pct_correct']}%）**。")
        md.append(f"\n⇒ 机器统计的「无球帧上的 416 个误检」**主要是标注缺失**（该帧其实有球，"
                  f"只是训练标注没标），**不是检测器报错**。")
        md.append(f"\n⇒ A1 的检出精确率 {a1['precision_on_detections']}% 是**下界**；"
                  f"按本次抽样比例折算后约 **{round(prec_fix,2)}%**（抽样偏向 FP 类，仅供方向参考）。")
        if fp_other:
            md.append("\n被判为**其他原因**的误检样本（这些才可能是真误检）：\n")
            md.append("| id | 类别 | 原因 | 注释 |\n|---|---|---|---|")
            for r in fp_other:
                md.append(f"| {r['id']} | {r['cat']} | {r['cause_key']} "
                          f"{CAUSE_ZH.get(r['cause_key'],'')} | {r.get('note','')} |")
    else:
        md.append("\n## 3. 对 A1「误检」结论的修正\n")
        if fp_rows:
            md.append(f"本队列含 **{len(fp_rows)} 例**误检类样本（其中判为 d 的 {len(fp_d)} 例），"
                      f"但**未包含第一轮那份完整的误检抽样** ⇒ **不做** A1 精确率外推。"
                      f"该修正只在「含第一轮全部误检抽样」的队列上成立，"
                      f"第一轮结论见 `human_review_findings.md`。")
        else:
            md.append(f"本队列**不含**误检类样本（`{'/'.join(FP_CATS)}`）⇒ 本节不适用，"
                      f"A1 的精确率修正请以第一轮 `human_review_findings.md` 为准。")
    md.append(f"\n## 4. 漏检类样本（人工确认的真漏检）\n")
    md.append(f"漏检类 {len(miss_rows)} 例中，判为 **1 球可见但漏检** 的 **{len(miss_1)} 例**；"
              f"原因分布 {res['miss_review']['by_cause']}。")
    md.append("\n人工注释中反复出现的**真原因**（原文摘录）：\n")
    for r in rows:
        n = (r.get("note") or "").strip()
        if n and r["cat"] in MISS_CATS:
            md.append(f"- `{r['id']}` {r['video_id']} f{r['frame']}（{r['cause_key']}）：{n}")
    md.append("\n## 5. 可能是「沿用上一条」的注释（同文本出现在多例）\n")
    if dup_notes:
        for n, ids in dup_notes.items():
            md.append(f"- `{', '.join(ids)}`：{n}")
    else:
        md.append("- 无完全相同文本")
    md.append("\n> 判读界面的备注框此前不会随样本切换清空，用户已反馈；"
              "遇到上述重复文本请以第一条为准。")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print(f"队列目录 {ROOT}")
    print(f"已写入 {OUT_JSON}\n已写入 {OUT_MD}\n")
    print(f"已判 {len(rows)}/{len(items)}；未判 {unjudged}")
    print("原因分布：" + "  ".join(f"{k}={v}" for k, v in sorted(causes.items())))
    print(f"标记反光：{res['reflection_flags']} 例")
    if rate is not None:
        print(f"误检类抽样 {len(fp_rows)} 例 → 判为『已正确检出』{len(fp_d)} 例"
              f"（{res['fp_review']['pct_correct']}%）")
        print(f"⇒ A1 精确率 {a1['precision_on_detections']}% 是下界；"
              f"折算后约 {round(prec_fix,2)}%")
    elif fp_rows:
        print(f"误检类样本 {len(fp_rows)} 例（判为 d 的 {len(fp_d)} 例）"
              f"是从第一轮搬来的遗留例、**不构成抽样** ⇒ 跳过 A1 精确率外推")
    else:
        print("本队列不含误检类样本 ⇒ 跳过 A1 精确率修正（见第一轮 findings）")
    if [r for r in rows if r["cat"] in FN_CATS]:
        print("检测侧靶子（FN_CATS）判定：" +
              str({r["id"]: r["cause_key"] for r in rows if r["cat"] in FN_CATS}))
    if dup_notes:
        print("疑似沿用上一条的注释：" + str(list(dup_notes.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
