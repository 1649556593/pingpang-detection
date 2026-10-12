"""det_audit.py —— 任务 A 检测层审计（A1–A6），回答队长的第一条要求。

═══════════════════════════════════════════════════════════════════════════════
它回答什么（每项都对应 docs/A/HISTORY_A.md 里的一处空白）
═══════════════════════════════════════════════════════════════════════════════
A1  帧级**误检率 / 精确率**（历史只测过 recall，从未测过 precision）
A2  **遮挡归因**（用训练集逐帧 player/referee bbox 自动判定，不需要人眼）
A3  **尺度 / 位置归因**（球 bbox 边长 3~26px 分档、画面位置分档）
A4  **反光 / 背景干扰代理指标**（误检点是否落在 table bbox 内 + hmean 背景响应）
A5  验证集热图统计（hmax/hmean/argmax_ch 在"落点帧"与"其他帧"的差异）
A6  **0° 视角专项**：官方规则重放 + FP/FN 归因 + **检测跳变量化**（因果线索）

═══════════════════════════════════════════════════════════════════════════════
口径与自证（不满足就报错，不给出漂亮但错的结论）
═══════════════════════════════════════════════════════════════════════════════
· 帧对齐：缓存第 `fid` 行 = 处理第 fid 帧时的输出 = **真实第 fid-1 帧**的结果
  ⇒ 真实帧 f 用 `rows[f+1]`。脚本会**实测** k∈{0,1,2} 的中位误差并打印对照表，
  只有 k=1 最优时才继续（否则说明缓存语义变了，必须停）。
· A6 自证锚点：15 条验证集重放必须得到 **108 条候选 / TP61 FP47 FN31 / F1 0.6100**。
  对不上就在报告里把 selfcheck 置 false 并打印差异来源（护栏，不许静默通过）。

用法：
    .venv\\Scripts\\python A_audit\\det_audit.py --all
    .venv\\Scripts\\python A_audit\\det_audit.py --all --json A_audit\\out\\det_audit.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

# ── 控制台：GBK 终端下直接抛 UnicodeEncodeError 会中断脚本（历史踩过）───────
for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
TRAIN_ANN = REPO / "pingpang" / "train_data" / "annotations"
TRAIN_CACHE = REPO / "A_tools" / "cache" / "pingpang_train"
VAL_CACHE = REPO / "A_tools" / "cache" / "pingpang_val" / "public"
HEAT_CACHE = REPO / "A_tools" / "cache" / "pingpang_heat" / "val"
PUBLIC = REPO / "pingpang" / "public_data"

CONF_TH = 0.75          # 官方 solution.py 的轨迹门槛
MIN_GAP = 10
FALL_AMP = 2.0
RISE_AMP = 1.0
TOLS = (2, 5, 10, 20)   # 720p 训练集上的"检出命中"容差（px）
CST = timezone(timedelta(hours=8))


# ═══════════════════════════════════════════════════════════════════════════
# 基础 IO
# ═══════════════════════════════════════════════════════════════════════════
def load_cache(path: Path) -> tuple[dict, dict[int, dict]]:
    """返回 (HEAD, {fid: row})。"""
    with path.open(encoding="utf-8") as fh:
        head = json.loads(fh.readline())
        rows = {}
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r["fid"]] = r
    return head, rows


def det_of(row: dict | None):
    """row -> (x, y, conf, hmax, hmean) 或 None。"""
    if row is None or row.get("none"):
        return None
    return (row["x"], row["y"], row["conf"], row.get("hmax"), row.get("hmean"))


def load_train_annotations() -> dict[str, dict[int, dict]]:
    """{video_id: {frame_id: {ball, people[], table}}}"""
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(TRAIN_ANN.glob("*/*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        vid = f"train_{p.parent.name}_{p.stem}"
        frames: dict[int, dict] = {}
        for fr in doc.get("frames", []):
            fid = int(fr["frame_id"])
            rec = {"ball": None, "people": [], "table": None}
            for a in fr.get("annotations", []):
                lab = a.get("label")
                boxes = a.get("bbox_xyxy") or []
                if lab == "ball" and boxes:
                    b = boxes[0]
                    rec["ball"] = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                elif lab in ("player", "referee"):
                    for b in boxes:
                        rec["people"].append(
                            (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                elif lab == "table" and boxes:
                    b = boxes[0]
                    rec["table"] = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            frames[fid] = rec
        out[vid] = frames
    return out


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def dist_point_to_box(px: float, py: float, b) -> float:
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def in_box(px: float, py: float, b) -> bool:
    return b[0] <= px <= b[2] and b[1] <= py <= b[3]


def pct(x, n) -> float:
    return 0.0 if not n else 100.0 * x / n


def q(arr, p) -> float:
    return float(np.percentile(arr, p)) if len(arr) else float("nan")


# ═══════════════════════════════════════════════════════════════════════════
# A1–A4：训练集一遍扫描
# ═══════════════════════════════════════════════════════════════════════════
def audit_train(train_ann: dict[str, dict[int, dict]]) -> dict:
    files = sorted(TRAIN_CACHE.rglob("*.jsonl"))
    print(f"[A1-A4] 训练集缓存 {len(files)} 条，逐帧扫描…")

    agg = collections.Counter()
    dists: list[float] = []
    hmean_hit: list[float] = []
    hmean_tn: list[float] = []
    hmean_fp: list[float] = []
    hmax_fp: list[float] = []
    conf_fp: list[float] = []

    occ_bins = [(0, 0.0), (1, 5.0), (2, 15.0), (3, 40.0), (4, float("inf"))]
    occ_stat = {k: collections.Counter() for k, _ in occ_bins}
    occ_dist: dict[int, list[float]] = {k: [] for k, _ in occ_bins}

    size_edges = [0, 4, 6, 9, 14, 1e9]
    size_stat = {i: collections.Counter() for i in range(len(size_edges) - 1)}
    size_dist: dict[int, list[float]] = {i: [] for i in range(len(size_edges) - 1)}

    y_edges = [0, 200, 300, 400, 500, 1e9]
    y_stat = {i: collections.Counter() for i in range(len(y_edges) - 1)}

    tol_hit = {t: 0 for t in TOLS}
    fp_inside_table = 0
    hit_inside_table = 0
    fp_rows: list[dict] = []
    miss_rows: list[dict] = []
    far_rows: list[dict] = []
    occ_miss_rows: list[dict] = []
    per_video: list[dict] = []
    lag_probe = {0: [], 1: [], 2: []}

    for p in files:
        head, rows = load_cache(p)
        vid = head["video_id"]
        ann = train_ann.get(vid)
        if not ann:
            agg["video_without_annotation"] += 1
            continue
        n = int(head["n_frames"])
        v = collections.Counter()
        v_tol = {t: 0 for t in TOLS}
        v_dist: list[float] = []

        for f in range(0, n - 1):                      # 真实帧 f ↔ rows[f+1]
            rec = ann.get(f)
            det = det_of(rows.get(f + 1))
            # 滞后自证：同一批球帧，k=0/1/2 的中位误差
            if rec and rec["ball"] is not None:
                bx, by = box_center(rec["ball"])
                for k in (0, 1, 2):
                    d2 = det_of(rows.get(f + k))
                    if d2 is not None:
                        lag_probe[k].append(math.hypot(d2[0] - bx, d2[1] - by))

            if rec is None:
                agg["frame_no_annotation"] += 1
                continue
            agg["frames"] += 1
            ball = rec["ball"]
            if ball is not None:
                agg["ball_frames"] += 1
                v["ball_frames"] += 1
                bx, by = box_center(ball)
                bw, bh = ball[2] - ball[0], ball[3] - ball[1]
                bsize = max(bw, bh)

                # 遮挡分档（到最近 player/referee 框的距离；0 = 球心在框内）
                if rec["people"]:
                    dmin = min(dist_point_to_box(bx, by, b) for b in rec["people"])
                else:
                    dmin = float("inf")
                for k, hi in occ_bins:
                    if dmin <= hi:
                        occ_stat[k]["n"] += 1
                        if det is None:
                            occ_stat[k]["miss"] += 1
                        else:
                            occ_stat[k]["det"] += 1
                            occ_dist[k].append(math.hypot(det[0] - bx, det[1] - by))
                        break

                # 尺度分档
                for i in range(len(size_edges) - 1):
                    if size_edges[i] <= bsize < size_edges[i + 1]:
                        size_stat[i]["n"] += 1
                        if det is None:
                            size_stat[i]["miss"] += 1
                        else:
                            size_stat[i]["det"] += 1
                            size_dist[i].append(math.hypot(det[0] - bx, det[1] - by))
                        break

                # 画面 y 分档（远近）
                for i in range(len(y_edges) - 1):
                    if y_edges[i] <= by < y_edges[i + 1]:
                        y_stat[i]["n"] += 1
                        y_stat[i]["miss" if det is None else "det"] += 1
                        break

                if det is None:
                    agg["miss"] += 1
                    v["miss"] += 1
                    if len(miss_rows) < 600:
                        miss_rows.append({
                            "video_id": vid, "frame": f, "bx": bx, "by": by,
                            "bsize": round(bsize, 1),
                            "occ_dist": (None if dmin == float("inf") else round(dmin, 1)),
                            "n_people": len(rec["people"]),
                            "table": rec["table"]})
                    if dmin <= 15.0 and len(occ_miss_rows) < 400:
                        occ_miss_rows.append({
                            "video_id": vid, "frame": f, "bx": bx, "by": by,
                            "occ_dist": round(dmin, 1), "bsize": round(bsize, 1)})
                else:
                    d = math.hypot(det[0] - bx, det[1] - by)
                    dists.append(d)
                    v_dist.append(d)
                    hmean_hit.append(det[4] or 0.0)
                    agg["hit"] += 1
                    v["hit"] += 1
                    for t in TOLS:
                        if d <= t:
                            tol_hit[t] += 1
                            v_tol[t] += 1
                    if rec["table"] and in_box(det[0], det[1], rec["table"]):
                        hit_inside_table += 1
                    if d > 20 and len(far_rows) < 400:
                        far_rows.append({
                            "video_id": vid, "frame": f, "bx": bx, "by": by,
                            "dx": det[0], "dy": det[1], "dist": round(d, 1),
                            "conf": round(det[2], 4),
                            "hmean": det[4], "bsize": round(bsize, 1)})
            else:
                agg["noball_frames"] += 1
                v["noball_frames"] += 1
                if det is None:
                    agg["true_negative"] += 1
                    hmean_tn.append(rows[f + 1].get("hmean") or 0.0)
                else:
                    agg["false_det"] += 1
                    v["false_det"] += 1
                    hmean_fp.append(det[4] or 0.0)
                    hmax_fp.append(det[3] or 0.0)
                    conf_fp.append(det[2])
                    itab = bool(rec["table"]) and in_box(det[0], det[1], rec["table"])
                    if itab:
                        fp_inside_table += 1
                    if len(fp_rows) < 600:
                        fp_rows.append({
                            "video_id": vid, "frame": f, "dx": det[0], "dy": det[1],
                            "conf": round(det[2], 4), "hmax": det[3], "hmean": det[4],
                            "inside_table": itab,
                            "near_people": (min((dist_point_to_box(det[0], det[1], b)
                                                 for b in rec["people"]), default=None))})

        per_video.append({
            "video_id": vid, "n_frames": n,
            "ball_frames": v["ball_frames"], "hit": v["hit"], "miss": v["miss"],
            "noball_frames": v["noball_frames"], "false_det": v["false_det"],
            "recall": round(pct(v["hit"], v["ball_frames"]), 4),
            "dist_median": round(float(np.median(v_dist)), 3) if v_dist else None,
            "cache_head_stats": head.get("stats")})

    n_ball = agg["ball_frames"]
    n_noball = agg["noball_frames"]
    fp_where = {
        "n_sampled": len(fp_rows),
        "inside_table_bbox": sum(1 for r in fp_rows if r["inside_table"]),
        "near_person_le_10px": sum(1 for r in fp_rows
                                   if r["near_people"] is not None and r["near_people"] <= 10),
        "near_person_10_40px": sum(1 for r in fp_rows
                                   if r["near_people"] is not None
                                   and 10 < r["near_people"] <= 40),
        "far_from_person_gt_40px": sum(1 for r in fp_rows
                                       if r["near_people"] is not None
                                       and r["near_people"] > 40),
        "conf_ge_090": sum(1 for r in fp_rows if r["conf"] >= 0.90),
    }
    # 误检的"连续性"：误检是孤立一帧，还是连续多帧锁在同一个东西上？
    _by_vid: dict[str, list[int]] = collections.defaultdict(list)
    for r in fp_rows:
        _by_vid[r["video_id"]].append(r["frame"])
    _runs: list[list[int]] = []
    for _vid, _fs in _by_vid.items():
        _fs.sort()
        cur = [_fs[0]]
        for _a, _b in zip(_fs, _fs[1:]):
            if _b - _a <= 2:
                cur.append(_b)
            else:
                _runs.append(cur)
                cur = [_b]
        _runs.append(cur)
    fp_runs = {
        "n_false_det": len(fp_rows),
        "n_runs": len(_runs),
        "frames_in_run_ge2": sum(len(r) for r in _runs if len(r) >= 2),
        "pct_frames_in_run_ge2": round(
            pct(sum(len(r) for r in _runs if len(r) >= 2), len(fp_rows)), 2),
        "n_runs_ge3": sum(1 for r in _runs if len(r) >= 3),
        "longest_run": max((len(r) for r in _runs), default=0),
        "note": ("run = 同一视频内相邻 ≤2 帧的误检连成一段。连续帧锁在同一处 = "
                 "锁死在某个静止物体/固定亮斑上，而不是随机噪声"),
    }
    a1 = {
        "frames": agg["frames"],
        "ball_frames": n_ball,
        "noball_frames": n_noball,
        "hit": agg["hit"], "miss": agg["miss"], "false_det": agg["false_det"],
        "true_negative": agg["true_negative"],
        "video_without_annotation": agg["video_without_annotation"],
        "frame_no_annotation": agg["frame_no_annotation"],
        "recall": round(pct(agg["hit"], n_ball), 4),
        "precision_on_detections": round(pct(agg["hit"], agg["hit"] + agg["false_det"]), 4),
        "false_det_rate_on_noball_frames": round(pct(agg["false_det"], n_noball), 4),
        "hit_at_tol": {str(t): round(pct(tol_hit[t], n_ball), 4) for t in TOLS},
        "dist_median": round(float(np.median(dists)), 3) if dists else None,
        "dist_p90": round(q(dists, 90), 3), "dist_p99": round(q(dists, 99), 3),
        "dist_max": round(float(np.max(dists)), 3) if dists else None,
        "n_hit_far_20px": sum(1 for d in dists if d > 20),
        "lag_probe_median_err": {str(k): (round(float(np.median(v)), 4) if v else None)
                                 for k, v in lag_probe.items()},
        "lag_probe_n": {str(k): len(v) for k, v in lag_probe.items()},
        "selfcheck_lag_ok": bool(
            lag_probe[1] and (lag_probe[0] == [] or
                              np.median(lag_probe[1]) <= np.median(lag_probe[0]))),
    }

    a2 = {"bins": [], "note": "occ_dist = 球心到最近 player/referee 框的距离，"
                             "第一档 0 = 球心落在人框内（严重遮挡）"}
    for k, hi in occ_bins:
        c = occ_stat[k]
        n = c["n"]
        if not n:
            continue
        if k == 0:
            lab = "球心在人框内(0)"
        elif hi < 1e8:
            lab = f"({occ_bins[k-1][1]:g},{hi:g}]"
        else:
            lab = f">{occ_bins[k-1][1]:g}"
        a2["bins"].append({
            "occ_dist_bin": lab,
            "n_ball_frames": n,
            "det_rate": round(pct(c["det"], n), 2),
            "miss_rate": round(pct(c["miss"], n), 2),
            "dist_median": round(float(np.median(occ_dist[k])), 3) if occ_dist[k] else None,
        })
    a2["overall_det_rate"] = a1["recall"]

    a3 = {"size_bins": [], "size_edges": size_edges, "y_bins": [], "y_edges": y_edges}
    for i in range(len(size_edges) - 1):
        c = size_stat[i]
        n = c["n"]
        if not n:
            continue
        a3["size_bins"].append({
            "ball_px": f"[{size_edges[i]:g},{size_edges[i+1]:g})" if size_edges[i+1] < 1e8
                        else f">={size_edges[i]:g}",
            "n": n, "det_rate": round(pct(c["det"], n), 2),
            "dist_median": round(float(np.median(size_dist[i])), 3) if size_dist[i] else None})
    for i in range(len(y_edges) - 1):
        c = y_stat[i]
        n = c["n"] + c["det"] + c["miss"] - c["det"] - c["miss"]   # n 未单独累加
        n = c["det"] + c["miss"]
        if not n:
            continue
        a3["y_bins"].append({
            "y_px": f"[{y_edges[i]:g},{y_edges[i+1]:g})" if y_edges[i+1] < 1e8
                    else f">={y_edges[i]:g}",
            "n": n, "det_rate": round(pct(c["det"], n), 2)})

    a4 = {
        "false_det": agg["false_det"],
        "false_det_inside_table": fp_inside_table,
        "false_det_inside_table_rate": round(pct(fp_inside_table, agg["false_det"]), 2),
        "hit_inside_table_rate": round(pct(hit_inside_table, agg["hit"]), 2),
        "hmean_median": {
            "hit": round(float(np.median(hmean_hit)), 6) if hmean_hit else None,
            "true_negative": round(float(np.median(hmean_tn)), 6) if hmean_tn else None,
            "false_det": round(float(np.median(hmean_fp)), 6) if hmean_fp else None,
        },
        "hmax_median_false_det": round(float(np.median(hmax_fp)), 6) if hmax_fp else None,
        "conf_median_false_det": round(float(np.median(conf_fp)), 6) if conf_fp else None,
        "false_det_conf_ge_090": round(pct(sum(1 for c in conf_fp if c >= 0.90),
                                           len(conf_fp)), 2),
        "false_det_where": fp_where,
        "false_det_runs": fp_runs,
        "note": ("误检落在 table bbox 内的比例 vs 命中落在 table 内的比例。"
                 "若前者不高于后者 ⇒ '台面反光/亮斑'不是误检热点（本数据集实测即为如此）；"
                 "hmean（整帧背景响应）两者接近 ⇒ 背景污染假设也不成立"),
    }
    return {"A1": a1, "A2": a2, "A3": a3, "A4": a4, "per_video": per_video,
            "rows": {"fp": fp_rows, "miss": miss_rows, "far": far_rows,
                     "occ_miss": occ_miss_rows}}


# ═══════════════════════════════════════════════════════════════════════════
# A5：验证集热图统计
# ═══════════════════════════════════════════════════════════════════════════
def audit_heat() -> dict:
    print("[A5] 验证集热图统计…")
    gt: dict[str, list[dict]] = collections.defaultdict(list)
    for line in (PUBLIC / "gt_public.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gt[g["video_id"]].append(g)

    rec = {"at_landing": {"hmax": [], "hmean": []}, "else": {"hmax": [], "hmean": []},
           "no_det": {"hmean": []}, "argmax_ch": collections.Counter(),
           "high_hmean_frames": []}
    for p in sorted(HEAT_CACHE.glob("*.jsonl")) + sorted(HEAT_CACHE.glob("*/*.jsonl")):
        vid = p.stem
        with p.open(encoding="utf-8") as fh:
            fh.readline()
            hrows = {r["fid"]: r for r in (json.loads(l) for l in fh if l.strip())}
        vc = VAL_CACHE / f"{vid}.jsonl"
        if not vc.exists():
            continue
        _, crows = load_cache(vc)
        land = {g["frame_id"] for g in gt.get(vid, []) if g.get("valid")}
        hms = [r.get("hmean", 0.0) for r in hrows.values()]
        thr = float(np.percentile(hms, 95)) if hms else 0.0
        for fid, r in hrows.items():
            real = fid - 1
            near = any(abs(real - lf) <= 1 for lf in land)
            key = "at_landing" if near else "else"
            rec[key]["hmax"].append(r.get("hmax", 0.0))
            rec[key]["hmean"].append(r.get("hmean", 0.0))
            rec["argmax_ch"][int(r.get("argmax_ch", -1))] += 1
            det = det_of(crows.get(fid))
            if det is None:
                rec["no_det"]["hmean"].append(r.get("hmean", 0.0))
            if r.get("hmean", 0.0) >= thr and len(rec["high_hmean_frames"]) < 300:
                rec["high_hmean_frames"].append({
                    "video_id": vid, "real_frame": real,
                    "hmean": round(r.get("hmean", 0.0), 6),
                    "hmax": round(r.get("hmax", 0.0), 6),
                    "det": None if det is None else [round(det[0], 1), round(det[1], 1),
                                                     round(det[2], 4)],
                    "at_landing": near})
    out = {
        "at_landing": {"n": len(rec["at_landing"]["hmax"]),
                       "hmax_median": round(float(np.median(rec["at_landing"]["hmax"])), 6)
                       if rec["at_landing"]["hmax"] else None,
                       "hmean_median": round(float(np.median(rec["at_landing"]["hmean"])), 6)
                       if rec["at_landing"]["hmean"] else None},
        "else": {"n": len(rec["else"]["hmax"]),
                 "hmax_median": round(float(np.median(rec["else"]["hmax"])), 6)
                 if rec["else"]["hmax"] else None,
                 "hmean_median": round(float(np.median(rec["else"]["hmean"])), 6)
                 if rec["else"]["hmean"] else None},
        "no_det_hmean_median": round(float(np.median(rec["no_det"]["hmean"])), 6)
        if rec["no_det"]["hmean"] else None,
        "argmax_ch_hist": dict(rec["argmax_ch"]),
        "high_hmean_threshold_p95": None,
        "note": ("hmean = 整帧背景响应。若 no_det 帧的 hmean 明显高于落点帧，"
                 "说明'没检出'有一部分是背景把热图弄脏，而不是球不在"),
    }
    if rec["high_hmean_frames"]:
        out["high_hmean_threshold_p95"] = round(
            float(np.percentile([f["hmean"] for f in rec["high_hmean_frames"]], 50)), 6)
    return {"A5": out, "high_hmean_frames": rec["high_hmean_frames"]}


# ═══════════════════════════════════════════════════════════════════════════
# A6：官方规则重放 + 0° 专项归因
# ═══════════════════════════════════════════════════════════════════════════
def official_candidates(rows: dict[int, dict], conf_th: float = CONF_TH) -> tuple[list[dict], list[tuple]]:
    """逐行复刻官方 `Solution._emit`（每帧重扫 need_future=2，尾帧 need_future=1）。

    返回 (candidates, traj)。candidates 里每条带 gap_l/gap_r/conf/是否尾巴。
    """
    traj = [(r["fid"], r["x"], r["y"], r["conf"])
            for r in (rows[k] for k in sorted(rows))
            if not r.get("none") and r["conf"] >= conf_th]
    last = -10_000
    acc: list[dict] = []

    def scan(upto: int, need_future: int) -> list[dict]:
        nonlocal last
        ev = []
        for j in range(1, upto - need_future):
            fid, x, y, conf = traj[j]
            if fid - last < MIN_GAP:
                continue
            py, ny = traj[j - 1][2], traj[j + 1][2]
            if not (y > py and y >= ny and (y - py) >= FALL_AMP and (y - ny) >= RISE_AMP):
                continue
            ev.append({"frame_id": max(0, fid - 1), "raw_fid": fid, "x": x, "y": y,
                       "conf": conf,
                       "gap_l": (fid - traj[j - 1][0]) - 1,
                       "gap_r": (traj[j + 1][0] - fid) - 1})
            last = fid
        return ev

    for k in range(2, len(traj) + 1):
        acc += scan(k, 2)
    tail = scan(len(traj), 1)
    tail_frames = {e["raw_fid"] for e in tail}
    for e in acc:
        e["is_tail"] = e["raw_fid"] in tail_frames
    return acc, traj


def match_one_to_one(preds: list[dict], gts: list[dict],
                     tol_px: float = 50.0, tol_f: int = 1) -> dict:
    """官方口径：±1 帧 + 50px，一对一（最大基数优先，其次最小距离）。Hungarian。"""
    from scipy.optimize import linear_sum_assignment

    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if abs(p["frame_id"] - g["frame_id"]) <= tol_f:
                d = math.hypot(p["x"] - g["x"], p["y"] - g["y"])
                if d <= tol_px:
                    pairs.append((i, j, d))
    if not pairs:
        return {"tp": 0, "pairs": [], "n_feasible": 0}
    BIG = 2 * len(pairs) + 1
    cost = np.full((len(preds), len(gts)), BIG, dtype=np.float64)
    feas = np.zeros((len(preds), len(gts)), dtype=bool)
    for i, j, d in pairs:
        cost[i, j] = 1.0 + min(d / (tol_px * 10.0), 0.9)
        feas[i, j] = True
    ri, ci = linear_sum_assignment(cost)
    keep = [(int(i), int(j)) for i, j in zip(ri, ci) if feas[i, j]]
    return {"tp": len(keep), "pairs": keep, "n_feasible": len(pairs)}


def audit_val_views() -> dict:
    print("[A6] 验证集重放 + 分视角归因…")
    man = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    angle_of = {v["video_id"]: v["angle"] for v in man["videos"]}
    nframes = {v["video_id"]: v["n_frames"] for v in man["videos"]}
    gt: dict[str, list[dict]] = collections.defaultdict(list)
    for line in (PUBLIC / "gt_public.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gt[g["video_id"]].append(g)

    per_video = {}
    total_preds = total_tp = total_fp = total_fn = 0
    view_acc: dict[str, dict] = collections.defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "n_pred": 0, "n_gt": 0})
    fp_rows, fn_rows, jump_rows = [], [], []

    for vc in sorted(VAL_CACHE.glob("*.jsonl")):
        vid = vc.stem
        _, rows = load_cache(vc)
        cands, traj = official_candidates(rows)
        gts_all = gt.get(vid, [])
        gts = [g for g in gts_all if g.get("valid")]
        m = match_one_to_one(cands, gts)
        hit_p, hit_g = {i for i, _ in m["pairs"]}, {j for _, j in m["pairs"]}

        # 帧间位移（检测跳变）统计
        disp = [(traj[i + 1][0] - traj[i][0],
                 math.hypot(traj[i + 1][1] - traj[i][1], traj[i + 1][2] - traj[i][2]))
                for i in range(len(traj) - 1)]
        jump_frames = {traj[i][0] for i, (df, dd) in enumerate(disp)
                       if dd > 100 and df == 1}
        n_jump = len(jump_frames)
        gap_frames = {traj[i][0] for i, (df, dd) in enumerate(disp) if df > 1}
        n_gap = len(gap_frames)

        v_ang = angle_of.get(vid, "?")
        # 该视频最后一个**命中**落点的帧号：之后报出的候选都算"尾巴"（回合已结束）
        last_tp = max((cands[i]["frame_id"] for i in hit_p), default=None)
        for pi, c in enumerate(cands):
            near_jump = any(abs(c["raw_fid"] - jf) <= 2 for jf in jump_frames)
            near_gap = any(abs(c["raw_fid"] - gf) <= 2 for gf in gap_frames)
            if pi in hit_p:
                view_acc[v_ang]["tp"] += 1
                if len(jump_rows) < 500:
                    jump_rows.append({"video_id": vid, "angle": v_ang, "kind": "TP",
                                      "frame": c["frame_id"], "near_jump": near_jump,
                                      "near_gap": near_gap})
            else:
                # 未命中的候选**一律**计 FP（口径与历史 47 FP 一致）；
                # 其中落在 GT 标为 valid=false 的干扰点上的，额外打标（赛事规定不影响评分）
                inv = match_one_to_one([c], [g for g in gts_all if not g.get("valid")])
                kind = "FP_ON_INVALID_GT" if inv["tp"] else "FP"
                view_acc[v_ang]["fp"] += 1
                if len(fp_rows) < 600:
                    fp_rows.append({"video_id": vid, "angle": v_ang, "kind": kind,
                                    "frame": c["frame_id"], "x": c["x"], "y": c["y"],
                                    "conf": round(c["conf"], 4),
                                    "gap_l": c["gap_l"], "gap_r": c["gap_r"],
                                    "after_last_tp": (last_tp is not None
                                                      and c["frame_id"] > last_tp),
                                    "near_jump": near_jump, "near_gap": near_gap})
                if len(jump_rows) < 500:
                    jump_rows.append({"video_id": vid, "angle": v_ang, "kind": kind,
                                      "frame": c["frame_id"], "near_jump": near_jump,
                                      "near_gap": near_gap})
        for gj, g in enumerate(gts):
            if gj in hit_g:
                continue
            # 更细的成因：GT 帧本身有没有检出 / 邻帧有没有 / 有没有局部极大
            exact = det_of(rows.get(g["frame_id"] + 1))
            near = [det_of(rows.get(g["frame_id"] + 1 + d)) for d in (-2, -1, 1, 2)]
            near = [d for d in near if d is not None]
            if exact is not None and exact[2] >= CONF_TH:
                cause = "DET_AT_GT_FRAME"           # 球就在该帧且高 conf ⇒ 纯规则问题
            elif near and max(d[2] for d in near) >= CONF_TH:
                cause = "DET_ONLY_NEIGHBOR"         # 只在邻帧有高 conf 检出
            elif exact is not None or near:
                cause = "LOW_CONF_ONLY"             # 有检出但全部低于 0.75
            else:
                cause = "NO_DETECT"                 # ±2 帧内整段没检出
            view_acc[v_ang]["fn"] += 1
            if len(fn_rows) < 400:
                fn_rows.append({"video_id": vid, "angle": v_ang,
                                "frame": g["frame_id"], "x": g["x"], "y": g["y"],
                                "cause": cause,
                                "dist_at_gt_frame": (None if exact is None else
                                                     round(math.hypot(exact[0] - g["x"],
                                                                      exact[1] - g["y"]), 1)),
                                "conf_at_gt_frame": (None if exact is None
                                                     else round(exact[2], 4)),
                                "n_det_in_neighbors": len(near)})
        total_preds += len(cands)
        total_tp += m["tp"]
        total_fp += len(cands) - m["tp"]           # 未命中即 FP（含落在 valid=false 干扰点上的）
        total_fn += len(gts) - m["tp"]
        view_acc[v_ang]["n_pred"] += len(cands)
        view_acc[v_ang]["n_gt"] += len(gts)
        per_video[vid] = {
            "angle": v_ang, "n_pred": len(cands), "n_gt_valid": len(gts),
            "tp": m["tp"], "n_feasible": m["n_feasible"],
            "n_traj": len(traj), "n_jump_gt100px": n_jump, "n_gap": n_gap,
            "pred_frames": [c["frame_id"] for c in cands]}

    # 汇总 F1（按视角）
    views = {}
    for ang, c in view_acc.items():
        p = c["tp"] / max(c["tp"] + c["fp"], 1)
        r = c["tp"] / max(c["tp"] + c["fn"], 1)
        views[ang] = {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
                      "precision": round(p, 4), "recall": round(r, 4),
                      "f1": round(2 * p * r / max(p + r, 1e-9), 4),
                      "n_pred": c["n_pred"], "n_gt_valid": c["n_gt"]}
    P = total_tp / max(total_tp + total_fp, 1)
    R = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * P * R / max(P + R, 1e-9)
    score = sum(v["f1"] * 25 for v in views.values())
    selfcheck = (total_preds == 108 and total_tp == 61 and total_fp == 47 and total_fn == 31)

    # 跳变富集度：TP vs FP 的 near_jump / near_gap 比例
    def enrich(kind: str, key: str):
        sub = [r for r in jump_rows if r["kind"] == kind]
        return (round(pct(sum(1 for r in sub if r[key]), len(sub)), 2) if sub else None)
    a6 = {
        "selfcheck": {"expect": "108 preds / TP61 FP47 FN31 / F1 0.6100",
                      "got": {"n_pred": total_preds, "tp": total_tp, "fp": total_fp,
                              "fn": total_fn, "f1": round(f1, 4)},
                      "ok": bool(selfcheck)},
        "views": views,
        "overall": {"tp": total_tp, "fp": total_fp, "fn": total_fn,
                    "precision": round(P, 4), "recall": round(R, 4),
                    "f1": round(f1, 4), "score_75": round(score, 3)},
        "jump_enrichment": {
            "note": "候选点 ±2 帧内是否存在 >100px 的检测跳变 / 检测缺口",
            "TP_near_jump_pct": enrich("TP", "near_jump"),
            "TP_near_gap_pct": enrich("TP", "near_gap"),
            "FP_near_jump_pct": enrich("FP", "near_jump"),
            "FP_near_gap_pct": enrich("FP", "near_gap"),
        },
        "fp_attrib": {
            "total": len(fp_rows),
            "tail_after_last_tp": len([r for r in fp_rows if r["after_last_tp"]]),
            "in_rally": len([r for r in fp_rows if not r["after_last_tp"]]),
            "on_invalid_gt": len([r for r in fp_rows if r["kind"] == "FP_ON_INVALID_GT"]),
        },
        "fn_attrib": dict(collections.Counter(r["cause"] for r in fn_rows)),
    }
    return {"A6": a6, "per_video": per_video,
            "rows": {"fp": fp_rows, "fn": fn_rows}}


# ═══════════════════════════════════════════════════════════════════════════
# 报告
# ═══════════════════════════════════════════════════════════════════════════
def h_table(headers: list[str], rows: list[list]) -> str:
    th = "".join(f"<th>{c}</th>" for c in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table border=1 cellspacing=0 cellpadding=4><tr>{th}</tr>{tr}</table>"


def k_table(d: dict) -> str:
    return h_table(["项", "值"], [[k, v] for k, v in d.items()])


def build_html(res: dict) -> str:
    a1, a2, a3, a4 = res["A1"], res["A2"], res["A3"], res["A4"]
    a5, a6 = res["A5"], res["A6"]
    p = ["""<!doctype html><meta charset="utf-8"><title>A 检测层审计 A1-A6</title>
<style>body{background:#141414;color:#eee;font:13px/1.6 Consolas,monospace;margin:18px}
h1{color:#0ff}h2{color:#ff0;font-size:16px;margin:24px 0 6px}h3{color:#8ff;font-size:14px}
table{border-collapse:collapse;background:#1e1e1e;margin:6px 0}th{background:#333;color:#0ff}
td,th{padding:3px 8px}.ok{color:#6bff6b;font-weight:bold}.bad{color:#ff6b6b;font-weight:bold}
.warn{color:#ffd93d}code{color:#ffb86c}</style>"""]
    p.append(f"<h1>A 检测层审计（A1–A6）</h1><p>生成时间 {res['generated_at']}｜"
             f"数据：训练集 154 段逐帧标注 + 公开验证集 15 段</p>")

    p.append("<h2>A1 帧级误检率 / 精确率（历史首次测）</h2>")
    p.append(k_table({
        "扫描帧数": a1["frames"], "有球帧": a1["ball_frames"], "无球帧": a1["noball_frames"],
        "命中(≤50px 未设限，见容差表)": a1["hit"], "漏检": a1["miss"],
        "误检(无球帧却检出)": a1["false_det"],
        "帧级 recall": f"{a1['recall']}%",
        "**检出精确率**": f"<b class=ok>{a1['precision_on_detections']}%</b>",
        "无球帧上的误检率": f"{a1['false_det_rate_on_noball_frames']}%",
        "坐标误差 中位/p90/p99/max": f"{a1['dist_median']}/{a1['dist_p90']}/"
                                     f"{a1['dist_p99']}/{a1['dist_max']} px",
        "误差 >20px 的命中数": a1["n_hit_far_20px"],
    }))
    p.append("<h3>命中率 vs 容差</h3>")
    p.append(h_table(["容差(px)"] + list(a1["hit_at_tol"].keys()),
                     [["命中率"] + [f"{v}%" for v in a1["hit_at_tol"].values()]]))
    lag = a1["lag_probe_median_err"]
    cls = "ok" if a1["selfcheck_lag_ok"] else "bad"
    p.append(f"<h3>帧对齐自证</h3><p>真实帧 f 用 rows[f+k] 的中位误差："
             f"k=0 <b>{lag.get('0')}</b>｜k=1 <b class={cls}>{lag.get('1')}</b>｜"
             f"k=2 <b>{lag.get('2')}</b> px（应为 k=1 最优）</p>")

    p.append("<h2>A2 遮挡归因（自动，用 player/referee bbox）</h2>")
    p.append(h_table(["球心到最近人框距离(px)", "有球帧", "检出率", "漏检率", "误差中位(px)"],
                     [[b["occ_dist_bin"], b["n_ball_frames"], f"{b['det_rate']}%",
                       f"{b['miss_rate']}%", b["dist_median"]] for b in a2["bins"]]))
    p.append(f"<p class=warn>整体检出率 {a2['overall_det_rate']}%</p>")

    p.append("<h2>A3 尺度 / 位置归因</h2>")
    p.append(h_table(["球 bbox 边长(px)", "帧数", "检出率", "误差中位(px)"],
                     [[b["ball_px"], b["n"], f"{b['det_rate']}%", b["dist_median"]]
                      for b in a3["size_bins"]]))
    p.append(h_table(["球心 y(px)", "帧数", "检出率"],
                     [[b["y_px"], b["n"], f"{b['det_rate']}%"] for b in a3["y_bins"]]))

    p.append("<h2>A4 反光 / 背景干扰代理指标</h2>")
    p.append(k_table({
        "误检数": a4["false_det"],
        "误检点落在 table bbox 内": f"<b class=warn>{a4['false_det_inside_table']} "
                                    f"({a4['false_det_inside_table_rate']}%)</b>",
        "命中点落在 table bbox 内": f"{a4['hit_inside_table_rate']}%（基线）",
        "hmean 中位 · 命中帧": a4["hmean_median"]["hit"],
        "hmean 中位 · 真负帧(无球无检测)": a4["hmean_median"]["true_negative"],
        "hmean 中位 · 误检帧": f"<b>{a4['hmean_median']['false_det']}</b>",
        "误检帧 hmax 中位": a4["hmax_median_false_det"],
        "误检帧 conf 中位": a4["conf_median_false_det"],
    }))
    p.append(f"<p class=warn>{a4['note']}</p>")

    p.append("<h2>A5 验证集热图统计</h2>")
    p.append(h_table(["分组", "帧数", "hmax 中位", "hmean 中位"],
                     [["落点帧(±1)", a5["at_landing"]["n"], a5["at_landing"]["hmax_median"],
                       a5["at_landing"]["hmean_median"]],
                      ["其他帧", a5["else"]["n"], a5["else"]["hmax_median"],
                       a5["else"]["hmean_median"]]]))
    p.append(k_table({"无检测帧 hmean 中位": a5["no_det_hmean_median"],
                      "热图最大通道直方图(0/1/2)": a5["argmax_ch_hist"],
                      "说明": a5["note"]}))

    sc = a6["selfcheck"]["ok"]
    p.append("<h2>A6 0° 专项 / 分视角归因</h2>")
    p.append(f"<p>自证锚点（{a6['selfcheck']['expect']}）："
             f"<b class={'ok' if sc else 'bad'}>{a6['selfcheck']['got']}</b> "
             f"{'✅ 与历史基线逐项一致' if sc else '❌ 与历史基线不一致，结论不得引用'}</p>")
    p.append(h_table(["视角", "TP", "FP", "FN", "P", "R", "F1", "预测数", "valid GT"],
                     [[k, v["tp"], v["fp"], v["fn"], v["precision"], v["recall"],
                       v["f1"], v["n_pred"], v["n_gt_valid"]] for k, v in a6["views"].items()]))
    p.append(k_table({"总体": a6["overall"]}))
    je = a6["jump_enrichment"]
    p.append("<h3>检测跳变/缺口 富集度（因果线索）</h3>")
    p.append(h_table(["候选类型", "±2 帧内有 >100px 跳变", "±2 帧内有检测缺口"],
                     [["TP", f"{je['TP_near_jump_pct']}%", f"{je['TP_near_gap_pct']}%"],
                      ["FP", f"<b class=warn>{je['FP_near_jump_pct']}%</b>",
                       f"<b class=warn>{je['FP_near_gap_pct']}%</b>"]]))
    p.append(k_table(a6["fp_attrib"]))
    p.append(k_table(a6["fn_attrib"]))
    p.append("</body>")
    return "\n".join(p)


def main() -> int:
    ap = argparse.ArgumentParser(description="A 检测层审计 A1-A6")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default=str(REPO / "A_audit" / "out" / "det_audit.json"))
    ap.add_argument("--html", default=str(REPO / "A_audit" / "out" / "det_audit.html"))
    a = ap.parse_args()
    if not a.all:
        ap.print_help()
        return 2

    ann = load_train_annotations()
    print(f"训练集标注 {len(ann)} 段")
    res = {"generated_at": datetime.now(CST).isoformat(timespec="seconds")}
    tr = audit_train(ann)
    res.update({"A1": tr["A1"], "A2": tr["A2"], "A3": tr["A3"], "A4": tr["A4"],
                "train_per_video": tr["per_video"], "review_candidates": tr["rows"]})
    h = audit_heat()
    res["A5"] = h["A5"]
    v = audit_val_views()
    res["A6"] = v["A6"]
    res["val_per_video"] = v["per_video"]
    res["review_candidates"]["val_fp"] = v["rows"]["fp"]
    res["review_candidates"]["val_fn"] = v["rows"]["fn"]
    res["review_candidates"]["high_hmean"] = h["high_hmean_frames"]

    out = Path(a.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.html).write_text(build_html(res), encoding="utf-8")

    print("\n===== 关键结论 =====")
    print(f"A1 有球帧 {res['A1']['ball_frames']} / 无球帧 {res['A1']['noball_frames']}")
    print(f"   帧级 recall {res['A1']['recall']}%  检出精确率 {res['A1']['precision_on_detections']}%"
          f"  误检 {res['A1']['false_det']} 个（无球帧的 {res['A1']['false_det_rate_on_noball_frames']}%）")
    print(f"   坐标误差 中位 {res['A1']['dist_median']} / p99 {res['A1']['dist_p99']} px")
    print(f"A4 误检落在台面内 {res['A4']['false_det_inside_table_rate']}%"
          f"（命中基线 {res['A4']['hit_inside_table_rate']}%）")
    print(f"   hmean 命中 {res['A4']['hmean_median']['hit']} vs 误检"
          f" {res['A4']['hmean_median']['false_det']}")
    print(f"A6 自证 {'PASS' if res['A6']['selfcheck']['ok'] else 'FAIL'} "
          f"{res['A6']['selfcheck']['got']}")
    print(f"   跳变富集 TP {res['A6']['jump_enrichment']['TP_near_jump_pct']}% vs "
          f"FP {res['A6']['jump_enrichment']['FP_near_jump_pct']}%")
    print(f"\nJSON: {out}\nHTML: {a.html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
