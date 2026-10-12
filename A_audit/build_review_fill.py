#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/build_review_fill.py —— 用补点实验结果生成**第三轮人工判读队列**。

数据来源（全部只读、零推理）：
  A_audit/out/fill_lab/{summary.json, fills.jsonl, miss_frames.jsonl, fp_frames.jsonl}
  A_tools/cache/pingpang_train/**                （模型检出）
  pingpang/train_data/annotations/**             （逐帧球 bbox = 真实球心）
  pingpang/train_data/rallies_videos/**          （原视频，GUI 实时读）

判读程序**沿用** `A_audit/review_gui.py`（走它已有的 `--dir`），
本脚本**只出队列数据**；GUI 端为"补帧标记"做了**向后兼容**的小扩展：
  · item 多两个可选字段：`fill`（补点信息）与 `extra_marks`（补充标记问题）；
  · 队列里没有这两个字段时，GUI 行为与第一、二轮**完全相同**（已用旧队列 selftest 复验）。

采样规则（按用户要求写死，并在 sampling.json / README.md 里如实说明）
────────────────────────────────────────────────────────────────────────────
候选池 = 补帧样本 ∪ 补点后仍漏检 ∪ 补点后仍误检 ∪ 位置误差>50px 的检出帧。
若候选池 > 100 ⇒ **固定种子分层随机抽 100**；若 ≤ 100 ⇒ **全量**。
每层再强制覆盖"必须看到的子类"（弱响应补点 / 折线预测错误 / 遮挡 / 连续多帧空洞 /
发球段 / 出画段 / 真离群误检 / 位置粗错），保证 100 例不是"随机到全是同一类"。
"""

from __future__ import annotations

import argparse
import collections
import json
import random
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

import build_review as br                      # noqa: E402
import fill_lab as fl                          # noqa: E402

FILL_DIR = REPO / "A_audit" / "out" / "fill_lab"
OUT_DIR = REPO / "A_audit" / "out" / "review_fill"

# ── 每例都要标记的项（所有 item 共用同一份，GUI 的按钮组由它生成）──────────
MARKS = [
    {"key": "kind", "q": "① 这一帧是合成补帧还是检测帧？",
     "opts": [{"key": "synth", "zh": "合成补帧"},
              {"key": "detect", "zh": "检测帧"}]},
    {"key": "fill_ok", "q": "② 如果是补帧：补对了吗？",
     "opts": [{"key": "ok", "zh": "对"}, {"key": "bad", "zh": "错"},
              {"key": "unsure", "zh": "不确定"},
              {"key": "na", "zh": "不适用(非补帧)"}]},
    {"key": "in50", "q": "③ 补点是否在官方 50px 范围内？（相对真实球心）",
     "opts": [{"key": "in", "zh": "在"}, {"key": "out", "zh": "不在"},
              {"key": "na", "zh": "不适用(非补帧)"}]},
    {"key": "visible", "q": "④ 球是否可见？",
     "opts": [{"key": "yes", "zh": "可见"}, {"key": "no", "zh": "不可见"},
              {"key": "occ", "zh": "遮挡"}]},
    {"key": "reason", "q": "⑤ 失败原因（如果错了）",
     "opts": [{"key": "line", "zh": "白线/桌线重合"},
              {"key": "floor", "zh": "地板白色图案"},
              {"key": "balledge", "zh": "球边缘白色"},
              {"key": "person", "zh": "人/手/球拍遮挡"},
              {"key": "blur", "zh": "高速模糊"},
              {"key": "outframe", "zh": "出画"},
              {"key": "predbad", "zh": "补点位置错(折线)"},
              {"key": "small", "zh": "球太小/太远"},
              {"key": "other", "zh": "其他(写备注)"}]},
]

# 本轮"总体判定"原因表（与第一轮**同键不同义**，故 has_marks=True 时按钮显示全称）
CAUSES = [
    ("1", "补对了：补点基本落在球上"),
    ("2", "补错了：补点位置明显不对"),
    ("3", "不确定"),
    ("4", "不是补帧：这一帧本来就有模型检出"),
    ("5", "这一帧仍然漏检（没补、也没检出）"),
    ("6", "这一帧是误检（有检出，但那不是球）"),
    ("0", "其他（请在备注写一句）"),
]


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p: Path, rows) -> None:
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# 逐视频重算：命中帧位置误差 / 无球帧连续段（用于"位置误差>50px"与"出画段"）
# ═══════════════════════════════════════════════════════════════════════════
def scan_videos() -> dict:
    per = {}
    for vid, g, stem in fl.list_videos():
        cpath = fl.TRAIN_CACHE / g / f"{vid}.jsonl"
        head, rows = br.load_cache(cpath)
        n = int(head["n_frames"])
        ann = br.train_ann_for(vid)
        det = [None] * n
        gt = [None] * n
        for f in range(n):
            d = br.detect_at(rows, f)
            if d:
                det[f] = d
            rec = ann.get(f) or {}
            b = rec.get("ball")
            if b is not None:
                gt[f] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        far_hits = []
        for f in range(n):
            if det[f] and gt[f]:
                d = fl.dist(det[f], gt[f])
                if d > fl.TOL_PX:
                    far_hits.append({"video_id": vid, "frame": f,
                                     "gt_xy": [round(gt[f][0], 2), round(gt[f][1], 2)],
                                     "det_xy": [round(det[f][0], 2), round(det[f][1], 2)],
                                     "dist": round(d, 2), "conf": round(det[f][2], 4)})
        # 无球帧连续段长度（"球不在画面"的代理）
        nogt_run = [0] * n
        f = 0
        while f < n:
            if gt[f] is None:
                j = f
                while j < n and gt[j] is None:
                    j += 1
                for k in range(f, j):
                    nogt_run[k] = j - f
                f = j
            else:
                f += 1
        per[vid] = {"n": n, "far_hits": far_hits, "nogt_run": nogt_run,
                    "n_gt": sum(1 for x in gt if x is not None)}
    return per


# ═══════════════════════════════════════════════════════════════════════════
# 分层随机 + 子类强制覆盖
# ═══════════════════════════════════════════════════════════════════════════
def sample_stratum(rows: list[dict], n: int, must: list[tuple[str, object]],
                   rng: random.Random) -> list[dict]:
    rows = list(rows)
    chosen: list[dict] = []
    covered: dict[str, int] = {}
    for name, pred in must:
        pool = [r for r in rows if r not in chosen and pred(r)]
        covered[name] = len(pool)
        if pool:
            chosen.append(rng.choice(pool))
    rest = [r for r in rows if r not in chosen]
    rng.shuffle(rest)
    chosen += rest[:max(0, n - len(chosen))]
    return chosen[:n], covered


def main() -> int:
    ap = argparse.ArgumentParser(description="生成第三轮人工判读队列（补点判读）")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--cap", type=int, default=100, help="人工判读总上限（超过则随机抽）")
    ap.add_argument("--seed", type=int, default=20261012)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    fills = load_jsonl(FILL_DIR / "fills.jsonl")
    misses = load_jsonl(FILL_DIR / "miss_frames.jsonl")
    fps = load_jsonl(FILL_DIR / "fp_frames.jsonl")
    summary = json.loads((FILL_DIR / "summary.json").read_text(encoding="utf-8"))
    if not fills and not misses:
        print(f"缺少 {FILL_DIR}/fills.jsonl —— 先跑 A_audit/fill_lab.py")
        return 2
    # 阈值必须与实验**同一份**（写在 summary.json 里），不能在这里另立一套
    weak_th = float(summary["calib"]["weak_th"])
    strong_th = float(summary["calib"]["strong_th"])

    print("[queue] scanning videos (hit>50px / no-ball runs) ...", flush=True)
    t0 = time.time()
    per = scan_videos()

    # ── 候选池 ──────────────────────────────────────────────────────────
    filled = {(r["video_id"], r["frame"]) for r in fills}
    bad_fills = [r for r in fills if not r.get("in_50px")]
    miss_rest = [m for m in misses if (m["video_id"], m["frame"]) not in filled]
    far_hits = [h for vid in per for h in per[vid]["far_hits"]]
    for r in fps:
        r["_nogt_run"] = per.get(r["video_id"], {}).get("nogt_run", [])
        r["nogt_run"] = (r["_nogt_run"][r["frame"]]
                         if r["frame"] < len(r["_nogt_run"]) else 0)

    pool_counts = {
        "补帧样本（孤立单帧空洞，已生成补点）": len(fills),
        "补点后仍漏检（没被补到的漏检帧）": len(miss_rest),
        "补点后仍误检（无球帧上的检出）": len(fps),
        "位置误差>50px 的检出帧（有检出但错位）": len(far_hits),
    }
    total_candidates = len(fills) + len(miss_rest) + len(fps) + len(far_hits)
    use_full = total_candidates <= args.cap
    print(f"[queue] candidates={total_candidates} cap={args.cap} "
          f"mode={'全量' if use_full else '随机抽 100'}  scan={time.time()-t0:.1f}s",
          flush=True)

    # 分层配额（合计 = cap）；全量模式下每层都取全部
    quota = ({"fills": len(fills), "miss": len(miss_rest), "fp": len(fps),
              "far": len(far_hits)} if use_full
             else {"fills": 35, "miss": 30, "fp": 25, "far": 10})
    # 候选不足的层，余量按顺序补给仍有剩余的层
    def rebalance(q):
        keys = ["fills", "miss", "fp", "far"]
        avail = {"fills": len(fills), "miss": len(miss_rest), "fp": len(fps),
                 "far": len(far_hits)}
        for k in keys:
            q[k] = min(q[k], avail[k])
        short = args.cap - sum(q.values())
        while short > 0:
            moved = False
            for k in keys:
                if short <= 0:
                    break
                if q[k] < avail[k]:
                    q[k] += 1
                    short -= 1
                    moved = True
            if not moved:
                break
        return q
    quota = rebalance(quota)

    s_fill, cov_fill = sample_stratum(
        fills, quota["fills"],
        [("有效补点", lambda r: r["class"] == "有效补点"),
         ("弱响应补点", lambda r: r["class"] == "弱响应补点"),
         ("折线预测错误", lambda r: r["class"].startswith("折线预测错误")),
         ("遮挡/无响应", lambda r: r["class"] == "遮挡/无响应"),
         ("近距但无响应", lambda r: r["class"] == "近距但无响应")], rng)
    s_miss, cov_miss = sample_stratum(
        miss_rest, quota["miss"],
        [("热图无响应(<%.2f)" % weak_th,
          lambda r: (r.get("heat") or {}).get("at_gt", {}).get("win_max", 1) < weak_th),
         ("球心落在人框内(遮挡)", lambda r: r["in_person"]),
         ("连续多帧空洞(>=2帧)", lambda r: r["run_len"] >= 2),
         ("发球段(f<15)", lambda r: r["serve"]),
         ("孤立但邻帧 conf<0.75", lambda r: r["isolated"]),
         ("贴边/疑似出画", lambda r: r["border"])], rng)
    s_fp, cov_fp = sample_stratum(
        fps, quota["fp"],
        [("真离群(附近无球标注)", lambda r: (r["nearest_gt_dist"] is None
                                          or r["nearest_gt_dist"] > 150)),
         ("疑似标注缺失(<=50px)", lambda r: (r["nearest_gt_dist"] is not None
                                          and r["nearest_gt_dist"] <= 50)),
         ("落在人框内", lambda r: r["in_person"]),
         ("落在台面框内", lambda r: r["in_table"]),
         ("出画段(连续无球>=15帧)", lambda r: r.get("nogt_run", 0) >= 15)], rng)
    s_far, cov_far = sample_stratum(far_hits, quota["far"],
                                    [("误差>100px", lambda r: r["dist"] > 100)], rng)

    # ── 组装 items ──────────────────────────────────────────────────────
    items: list[dict] = []
    nid = 2001
    for r in s_fill:
        h = r.get("heat") or {}
        pred = h.get("at_pred", {})
        gt = h.get("at_gt", {})
        fill = {
            "x": r["x"], "y": r["y"], "dist": r.get("dist_gt"),
            "in_50px": bool(r.get("in_50px")),
            "resp_pred": pred.get("win_max"), "resp_gt": gt.get("win_max"),
            "cls": r["class"], "method": r["method"],
            "nconf": f"{min(r['left_conf']) if r['left_conf'] else float('nan'):.2f}"
                     f"/{min(r['right_conf']) if r['right_conf'] else float('nan'):.2f}",
        }
        items.append({
            "id": str(nid), "cat": "FILL_" + r["class"], "cat_zh": f"补帧 · {r['class']}",
            "video_id": r["video_id"], "frame": int(r["frame"]), "angle": "训练集",
            "auto_guess": (
                f"这一帧**真实有球**（绿圈=标注球心）但模型整帧没有输出；"
                f"补点用左右各 3 帧折线**交点**（method={r['method']}）预测，"
                f"离真实球心 {r.get('dist_gt')}px（{'在' if r.get('in_50px') else '不在'}"
                f" 50px 内）。橙圈=补点。请判：① 补点是不是落在球上；"
                f"② 球在这一帧到底看不看得见（可见/不可见/被挡）；"
                f"③ 如果错了，是什么东西干扰（白线？地板图案？球边缘发白？）。"
                f"  左右邻帧 conf={fill['nconf']}，补点处热图响应={fill['resp_pred']}，"
                f"真实球心处响应={fill['resp_gt']}"),
            "center": r["gt_xy"], "det": None, "row": {},
            "frame_kind": "合成补帧", "fill": fill, "extra_marks": MARKS,
            "img_strip": None, "img_full": None, "img_full_boxes": None,
            "img_full_clean": None, "img_zoom": None, "img_zoom_boxes": None,
            "img_zoom_clean": None, "img_ball": None, "img_heat": None,
        })
        nid += 1

    for r in s_miss:
        h = (r.get("heat") or {}).get("at_gt", {})
        run = r["run_len"]
        items.append({
            "id": str(nid), "cat": "MISS_AFTER_FILL",
            "cat_zh": "补点后仍漏检" + ("（连续空洞）" if run >= 2 else "（孤立但没补）"),
            "video_id": r["video_id"], "frame": int(r["frame"]), "angle": "训练集",
            "auto_guess": (
                f"这一帧真实有球（绿圈）但模型没有输出，而且**没有被补点救到**"
                f"（{'连续 ' + str(run) + ' 帧空洞' if run >= 2 else '邻帧 conf<0.75 或孤立条件不满足'}）。"
                f"球心处热图响应={h.get('win_max')}（<0.7 就不会有检出）。"
                f"球心{'在人框内（疑似遮挡）' if r['in_person'] else '不在人框内'}；"
                f"最近检测点在 {r.get('nb6_dist')}px 外。"
                f"请判：球看不看得见？是不是被挡？还是与白线/地板图案重合？"),
            "center": r["gt_xy"], "det": None, "row": {},
            "frame_kind": "检测帧（无检出）",
            "fill": None, "extra_marks": MARKS,
            "img_strip": None, "img_full": None, "img_full_boxes": None,
            "img_full_clean": None, "img_zoom": None, "img_zoom_boxes": None,
            "img_zoom_clean": None, "img_ball": None, "img_heat": None,
        })
        nid += 1

    for r in s_fp:
        d = r["det_xy"]
        ng = r["nearest_gt_dist"]
        kind = ("疑似标注缺失（邻帧球心就在附近）" if (ng is not None and ng <= 50)
                else "真离群（附近没有球标注）")
        items.append({
            "id": str(nid), "cat": "FP_AFTER_FILL",
            "cat_zh": "补点后仍误检 · " + ("疑似标注缺失" if (ng is not None and ng <= 50)
                                     else "真离群"),
            "video_id": r["video_id"], "frame": int(r["frame"]), "angle": "训练集",
            "auto_guess": (
                f"这一帧**没有球标注**，但模型检出了红圈（conf={r['conf']}）。"
                f"红圈离最近的真实球心 {ng}px ({kind})；"
                f"离前后检测点连线的中点 {r['traj_mid_dist']}px"
                f"（<=20px 说明它落在球的运动轨迹上）。"
                f"红圈{'落在人框内' if r['in_person'] else ''}"
                f"{'，且落在台面框内' if r['in_table'] else ''}。"
                f"该帧所在的「无球段」长 {r.get('nogt_run')} 帧。"
                f"请判：红圈那里到底有没有球？（有球=标注缺失，不是检测错）"),
            "center": d, "det": None, "row": {},
            "frame_kind": "检测帧（有检出、无标注）",
            "fill": None, "extra_marks": MARKS,
            "img_strip": None, "img_full": None, "img_full_boxes": None,
            "img_full_clean": None, "img_zoom": None, "img_zoom_boxes": None,
            "img_zoom_clean": None, "img_ball": None, "img_heat": None,
        })
        nid += 1

    for r in s_far:
        items.append({
            "id": str(nid), "cat": "FAR_HIT", "cat_zh": "检出但位置粗错（>50px）",
            "video_id": r["video_id"], "frame": int(r["frame"]), "angle": "训练集",
            "auto_guess": (
                f"模型检出了（红圈 conf={r['conf']}），但红圈离真实球心（绿圈）"
                f"**{r['dist']}px**，超出官方 50px 容差。"
                f"请判：红圈到底落在什么东西上（白线？反光？人？球影？）"
                f"以及绿圈那里是不是真的是球。"),
            "center": r["gt_xy"], "det": r["det_xy"] + [r["conf"]], "row": {},
            "frame_kind": "检测帧（检出但错位）",
            "fill": None, "extra_marks": MARKS,
            "img_strip": None, "img_full": None, "img_full_boxes": None,
            "img_full_clean": None, "img_zoom": None, "img_zoom_boxes": None,
            "img_zoom_clean": None, "img_ball": None, "img_heat": None,
        })
        nid += 1

    # ── 落盘 ────────────────────────────────────────────────────────────
    write_jsonl(outdir / "items.jsonl", items)
    (outdir / "causes.json").write_text(
        json.dumps([{"key": k, "zh": v} for k, v in CAUSES], ensure_ascii=False, indent=1),
        encoding="utf-8")
    write_jsonl(outdir / "candidates_all.jsonl",
                ([{"stratum": "fills", **r} for r in fills]
                 + [{"stratum": "miss", **r} for r in miss_rest]
                 + [{"stratum": "fp", **r} for r in fps]
                 + [{"stratum": "far_hit", **r} for r in far_hits]))
    sampling = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rule": ("候选池 > 100 ⇒ 固定种子分层随机抽 100；≤ 100 ⇒ 全量。"
                 "每层再强制覆盖必须看到的子类。"),
        "seed": args.seed, "cap": args.cap,
        "total_candidates": total_candidates,
        "candidates_by_stratum": pool_counts,
        "mode": "全量" if use_full else "随机抽 100（分层 + 子类覆盖）",
        "sampled_total": len(items),
        "sampled_by_stratum": {"fills": len(s_fill), "miss": len(s_miss),
                               "fp": len(s_fp), "far_hit": len(s_far)},
        "quota": quota,
        "coverage_available": {"fills": cov_fill, "miss": cov_miss,
                               "fp": cov_fp, "far_hit": cov_far},
        "note": ("每层抽到的样本 id 见 items.jsonl；全量候选池（未抽中的也在）见 "
                 "candidates_all.jsonl，便于事后复算或扩大判读。"),
    }
    (outdir / "sampling.json").write_text(
        json.dumps(sampling, ensure_ascii=False, indent=1), encoding="utf-8")

    with (outdir / "queue.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        import csv as _csv
        w = _csv.writer(fh)
        w.writerow(["id", "类别", "视频", "帧", "自动初判",
                    "原因代码(1-6/0)", "备注"])
        for it in items:
            w.writerow([it["id"], it["cat_zh"], it["video_id"], it["frame"],
                        it["auto_guess"], "", ""])

    write_readme(outdir, sampling, summary, items)
    print(f"[queue] items={len(items)} -> {outdir}", flush=True)
    print(f"[queue] 总候选 {total_candidates}，实际抽取 {len(items)}，"
          f"方式 {sampling['mode']}", flush=True)
    return 0


def write_readme(outdir: Path, sampling: dict, summary: dict, items: list[dict]) -> None:
    cats = collections.Counter(it["cat_zh"] for it in items)
    lines = [
        "# 第三轮人工判读队列 · 补点实验（train 逐帧球 bbox 口径）",
        "",
        f"> 生成时间：{sampling['generated_at']}　**团队自测口径，非官方分**",
        "> 打开方式（双击）：`A_audit\\判读第三轮_补点.cmd`，或",
        "> `.venv\\Scripts\\python A_audit\\review_gui.py --dir A_audit\\out\\review_fill`",
        "",
        "## 采样说明（必须先看）",
        "",
        f"- **总候选：{sampling['total_candidates']}**",
        *[f"  - {k}：{v}" for k, v in sampling["candidates_by_stratum"].items()],
        f"- **实际抽取：{sampling['sampled_total']}**",
        f"- **抽取方式：{sampling['mode']}**（seed={sampling['seed']}）",
        f"- 分层配额：{sampling['quota']}",
        "- 每层的子类覆盖情况（括号内是该子类在候选池里的总数）：",
        *[f"  - {kk}：{vv}" for kk, vv in sampling["coverage_available"].items()],
        "",
        "> 没被抽中的候选**没有丢**：全量写在 `candidates_all.jsonl`（含分层标签）。",
        "",
        "## 本队列里有什么",
        "",
        f"共 {len(items)} 例。",
        "",
        *[f"- {k}：{v}" for k, v in sorted(cats.items())],
        "",
        "## 颜色约定（判读时最容易搞错的地方）",
        "",
        "| 颜色 | 含义 |",
        "|---|---|",
        "| 🟢 绿圈 | **人工标注员画的**球 bbox 中心（=真实球心） |",
        "| 🔴 红圈 | **模型 ball.onnx** 本帧检出（补帧上通常没有） |",
        "| 🟠 橙圈 | **本次实验补出来的点**（折线交点，不是模型输出）。"
        "中心有实心橙点，并有一条橙线连到 GT |",
        "| 🔵 蓝框 / 🩵 青框 | 标注员画的球员·裁判 / 球台 |",
        "",
        "**橙圈出现在 4 个地方**（2026-10-12 修）：左上角主画面（+ 到 GT 的连线与距离）、",
        "右上角放大 ROI（ROI 会自动缩放到同时容下 GT 与补点）、±3 帧连拍条的当前帧、",
        "热图面板。右上角状态块在补帧上变橙色并写明补点坐标与距球心距离。",
        "补点只在**锚点帧**上有（翻帧后不显示是正常的，按 `Home` 回锚点）。",
        "",
        "## 每例要标什么（右侧「补充标记」面板，点按钮即可）",
        "",
        "1. 这一帧是**合成补帧**还是**检测帧**",
        "2. 如果是补帧：**补对了吗**（对 / 错 / 不确定 / 不适用）",
        "3. 补点是否在**官方 50px** 范围内（在 / 不在 / 不适用）",
        "4. 球是否**可见**（可见 / 不可见 / 遮挡）",
        "5. **失败原因**（白线重合 / 地板图案 / 球边缘白色 / 人·手遮挡 / 高速模糊 /",
        "   出画 / 补点位置错 / 球太小 / 其他）",
        "6. **备注**（自由文本，按 `e` 或点输入框）",
        "",
        "标完补充标记后，再点一个**总体判定**（按钮或数字键 1-6/0）—— 两者会一起写进",
        "`labels.jsonl`。只写备注、没选判定的会写进 `notes_only.jsonl`，一个字都不会丢。",
        "",
        "## 判读完怎么出报告",
        "",
        "```powershell",
        ".venv\\Scripts\\python A_audit\\summarize_fill_labels.py "
        "--dir A_audit\\out\\review_fill",
        "```",
        "",
        f"（机器算出来的补点实验结果见 `A_audit/out/fill_lab/summary.json`："
        f"补点 {summary['fill']['candidates']} 个，"
        f"其中 {summary['fill']['in_50px']} 个落在 50px 内。）",
        "",
        "## 界面自检（都不弹窗，可随时复跑）",
        "",
        "```powershell",
        "# ① 橙圈有没有画到「屏幕上该在的位置」（全部补点例，逐像素差分 + 空间判据）",
        ".venv\\Scripts\\python A_audit\\check_fill_marks.py",
        "",
        "# ② 滚轮方向（不依赖 Tk，喂假事件断言 yview_scroll 的符号）",
        ".venv\\Scripts\\python A_audit\\check_wheel.py",
        "```",
        "",
    ]
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
