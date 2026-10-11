"""A 的检测层/落点层离线评测：GT 目标画像 + 官方口径 F1 + 逐帧检测日志。

为什么需要这个文件（背景，别删）：
    1. `out/local_cpu/predictions.jsonl` 跑完后，**没有任何工具能告诉我它好不好**——
       官方 `validate.py` 只查"合法性"（字段/越界/近邻重复），不查准确率；
       官方 runner 也不输出 F1。没有这个文件，A/B/C 的所有改动都无法对照。
    2. 团队文档把"自建指标脚本"归给 D，但 A 的每一次检测层改动**必须**有同条件
       对照数据（团队文档 4.2 验收标准），不能干等 D。故 A 侧先做一份自用口径，
       结论一律标注"团队自测、非官方分"。
    3. 团队文档 §1.2 的评测口径：帧号 ±1、坐标 50px、一对一匹配、分视角 F1。
       本文件按此实现；匹配策略在 `match_events` 里写明，**默认最优一对一（Hungarian）**，
       --match greedy 可切回旧口径复现历史数字。除 F1 外还报告帧号误差与坐标误差的分布，F1 只是结果，A 要的是
       "错在漏检、错在帧号、还是错在坐标"。

三种模式（互相独立）：

    # ① 目标画像：只读 GT，不做任何推理，秒级完成
    .venv\\Scripts\\python -m A_tools.eval_detection --profile

    # ② 评测预测文件（其他 AI 跑完后直接对着 out/local_cpu 用）
    .venv\\Scripts\\python -m A_tools.eval_detection ^
        --pred out/local_cpu/predictions.jsonl --json A_tools/out/eval_local_cpu.json

    # ③ 逐帧检测日志（真实视频，CPU 推理；等后台任务跑完再用，避免抢 CPU）
    .venv\\Scripts\\python -m A_tools.eval_detection --log ^
        --videos v000001 --max-frames 125 --json A_tools/out/detframe_v000001.json

合规声明：
    - 只读 public_data 与 core/，不写不改官方任何文件；
    - 不写死任何 video_id/frame_id 映射，不查表；
    - 本地 CPU 数字不得作为官方 FPS / 官方成绩依据。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PUBLIC = REPO / "pingpang" / "public_data"
MANIFEST = PUBLIC / "manifest.json"
GT = PUBLIC / "gt_public.jsonl"
IN_H, IN_W = 288, 512

# 官方评测口径（团队文档 §1.2）
FRAME_TOL = 1      # 帧号容差 ±1
DIST_TOL = 50.0    # 坐标容差 50 px


# ── 读取 ────────────────────────────────────────────────────────────────────
def load_gt(path: Path = GT) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return doc["videos"]


def read_pred(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d["video_id"]].append(
                {"frame_id": int(d["frame_id"]), "x": float(d["x"]), "y": float(d["y"])})
    for v in out.values():
        v.sort(key=lambda r: r["frame_id"])
    return out


# ── 匹配（官方口径的一对一）─────────────────────────────────────────────────
DEFAULT_MATCH = "hungarian"

# Hungarian 的两级代价参数（见 _pair_cost 注释）。仅影响"同为最优配对时选哪一个"，
# 不影响 TP 个数，因此不改变 P/R/F1 的期望值。
_MATCH_COST_FRAME_W = 1.0     # 帧差项权重（硬约束，优先）
_MATCH_COST_DIST_W = 0.5      # 距离项权重（软约束，次之）


def _pair_cost(df: int, dist: float) -> float:
    """单个可行配对的代价，值域 [0, 1]，越小越好。

    lexicographic 的连续化（为什么不是 df*1000+dist 这类做法）：
        先按 |Δf| 归一（0 或 1/(FRAME_TOL+1)），再按距离归一（0~1）乘一个小权重，
        于是 **帧差更准的配对一定比帧差更差的配对代价低**（帧差项最大 0.5 < 1），
        在帧差相同时再比距离。这与原贪心排序键 `(|Δf|, 距离)` 的优先级完全一致，
        只是把它从"逐个占用的顺序"变成"全局最优的目标函数"。
    """
    return (float(df) / (FRAME_TOL + 1)) * _MATCH_COST_FRAME_W \
        + (float(dist) / DIST_TOL) * _MATCH_COST_DIST_W


def _pairs(preds: list[dict], gts: list[dict]) -> list[dict]:
    """枚举所有满足 |Δf| <= FRAME_TOL 且 dist <= DIST_TOL 的可行配对。"""
    out = []
    for gi, g in enumerate(gts):
        for pi, p in enumerate(preds):
            df = abs(p["frame_id"] - g["frame_id"])
            if df > FRAME_TOL:
                continue
            d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
            if d > DIST_TOL:
                continue
            out.append({"gt": gi, "pred": pi, "df": df, "dist": d})
    return out


def _greedy_one_to_one(pairs: list[dict]) -> list[dict]:
    """基准（旧口径）：按 (|Δf|, 距离) 排序后逐个占用，先到先得。

    保留它有两个用途：① 与历史结论（F1=0.610 那一批）复现对照；
    ② 量化"贪心 != 最优"在本数据集上到底差多少 —— 不量化就永远只是猜。
    """
    used_g: set[int] = set()
    used_p: set[int] = set()
    matches = []
    for pr in sorted(pairs, key=lambda x: (x["df"], x["dist"])):
        if pr["gt"] in used_g or pr["pred"] in used_p:
            continue
        used_g.add(pr["gt"])
        used_p.add(pr["pred"])
        matches.append(dict(pr))
    return matches


def _hungarian_one_to_one(pairs: list[dict], n_pred: int, n_gt: int) -> list[dict]:
    """最优一对一：Hungarian（`scipy.optimize.linear_sum_assignment`）。

    严格对齐官方"每个 GT 只能被匹配一次、每个预测也只能被匹配一次，通过一对一匹配
    确定最终的 TP 集合"（《赛题详情.md》初赛主赛题段）。

    代价矩阵构造（两级目标，且**先最大化 TP 个数**）：
        可行对 (gi,pi) 代价 = _FEASIBLE_BASE + _pair_cost(df, dist)   ∈ [1, 2)
        不可行对            代价 = _INFEASIBLE_COST（远大于任何可行代价之和）
    于是"多配一对"（省下一个 _INFEASIBLE_COST）永远比"把所有距离都换成最差"更划算，
    所以先在**最大基数**（TP 个数上限）上取最优，再在最大基数内最小化总代价。
    最后按可行对掩码过滤，绝不放行任何违反 ±1 帧 / 50px 的配对。

    为什么不用 `cost=1e6` 这种"看起来很大"的常数、也不用 inf：
        inf 在 scipy 里需要显式处理（版本行为有差异），而常数只要**严格大于
        全部可行代价的上界**就等价于"禁止"——本函数按可行对个数动态计算上界，
        故不会出现"为了少报一个 TP 而硬凑非法配对"的退化。
    """
    from scipy.optimize import linear_sum_assignment  # 本地 1.14.1；官方云端清单也含 scipy

    n_rows, n_cols = n_gt, n_pred
    if not pairs or n_rows == 0 or n_cols == 0:
        return []
    # 可行代价上界：单对 < 2，故 2*n 严格大于任意 n 对之和
    infeasible = 2.0 * len(pairs) + 1.0
    cost = np.full((n_rows, n_cols), infeasible, dtype=np.float64)
    for pr in pairs:
        cost[pr["gt"], pr["pred"]] = 1.0 + _pair_cost(pr["df"], pr["dist"])
    rows, cols = linear_sum_assignment(cost)
    idx = {(pr["gt"], pr["pred"]): pr for pr in pairs}
    matches = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        pr = idx.get((r, c))
        if pr is not None:                      # 不可行对被自动丢弃
            matches.append(dict(pr))
    matches.sort(key=lambda x: (x["gt"], x["pred"]))
    return matches


def match_events(preds: list[dict], gts: list[dict], method: str = DEFAULT_MATCH) -> dict:
    """一对一匹配 → P/R/F1 + 命中列表。

    两种实现（`--match` 可选）：
        "hungarian"（默认）: 全局最优一对一，见 _hungarian_one_to_one；
        "greedy"           : 旧口径，见 _greedy_one_to_one（仅用于对照/复现）。

    口径边界（必须随结论一起声明）：官方主赛题只写了"一对一"，**没有**公开匹配实现
    细节或代价函数；"Hungarian" 一词只出现在附加题（帧内 Hungarian 分配）里。
    所以这里给的是"官方文字的最优一对一实现"，仍是**团队自测口径，非官方分数**。
    """
    if method not in ("hungarian", "greedy"):
        raise ValueError(f"unknown match method: {method!r}")
    pairs = _pairs(preds, gts)
    matches = (_hungarian_one_to_one(pairs, len(preds), len(gts))
               if method == "hungarian" else _greedy_one_to_one(pairs))

    tp = len(matches)
    fp = len(preds) - tp
    fn = len(gts) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1,
            "matches": matches, "method": method,
            "n_feasible_pairs": len(pairs)}


def _f1_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


# ── ② 评测 ──────────────────────────────────────────────────────────────────
def evaluate(pred_path: Path, method: str = DEFAULT_MATCH,
             compare: bool = True) -> dict:
    """`method` 决定主口径；`compare=True` 时**同一次读盘**再算一遍另一种口径，
    便于直接回答"换匹配算法到底改变了什么"（避免两次跑盘、两次读文件的口径漂移）。
    """
    videos = load_manifest()
    gt = load_gt()
    preds = read_pred(pred_path)

    gt_by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gt:
        gt_by_v[r["video_id"]].append(r)
    for v in gt_by_v.values():
        v.sort(key=lambda r: r["frame_id"])

    per_video = []
    n_feasible_total = 0
    all_df: list[int] = []          # 命中对的帧差（用于误差形态）
    all_dist: list[float] = []      # 命中对的坐标误差
    # 对照口径的逐视频命中集合（用于精确列出"哪些配对变了"）
    other = "greedy" if method == "hungarian" else "hungarian"
    flipped: list[dict] = []
    acc: dict[str, dict] = {method: _new_acc()}
    if compare:
        acc[other] = _new_acc()

    for meta in videos:
        vid = meta["video_id"]
        gts_all = gt_by_v.get(vid, [])
        # 只有 valid=True 的 GT 是可得分目标；valid=False 是官方明确标注的
        # "不算落点"（用于惩罚误报），因此既不进 recall 分母，也不做匹配目标。
        gts = [g for g in gts_all if g.get("valid", True)]
        ps = preds.get(vid, [])
        m = match_events(ps, gts, method)
        n_feasible_total += m["n_feasible_pairs"]
        ag = meta["angle"]
        _accumulate(acc[method], ag, m)
        for mm in m["matches"]:
            all_df.append(mm["df"])
            all_dist.append(mm["dist"])
        row = {
            "video_id": vid, "angle": ag,
            "n_gt_valid": len(gts), "n_gt_total": len(gts_all), "n_pred": len(ps),
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "n_feasible_pairs": m["n_feasible_pairs"],
        }
        if compare:
            mo = match_events(ps, gts, other)
            _accumulate(acc[other], ag, mo)
            row[f"tp_{other}"] = mo["tp"]
            # 逐配对 diff：pred 索引 + 匹配到的 gt，集合不同才记录
            sa = {(x["pred"], x["gt"]) for x in m["matches"]}
            sb = {(x["pred"], x["gt"]) for x in mo["matches"]}
            if sa != sb or m["tp"] != mo["tp"]:
                flipped.append({
                    "video_id": vid, "angle": ag,
                    "tp": m["tp"], f"tp_{other}": mo["tp"],
                    "only_in_" + method: sorted(sa - sb),
                    "only_in_" + other: sorted(sb - sa),
                })
        per_video.append(row)

    _fin = _finalize(acc[method])
    overall = _fin.pop("_overall")
    per_angle = _fin
    # 官方"精度分"= 25*F1_0 + 25*F1_45 + 25*F1_90（最高 75），仅用于自我对照
    precision_score = round(25 * sum(per_angle.get(a, {"f1": 0.0})["f1"]
                                     for a in ("0度", "45度", "90度")), 3)

    df_hist = {str(k): int(all_df.count(k)) for k in sorted(set(all_df))}
    doc = {
        "pred": str(pred_path),
        "rule": {"frame_tol": FRAME_TOL, "dist_tol_px": DIST_TOL,
                 "gt_filter": "valid==True", "matching": _rule_text(method)},
        "overall": overall,
        "per_angle": per_angle,
        "per_video": per_video,
        "team_precision_score_out_of_75": precision_score,
        "error_shape": {
            "match_df_hist": df_hist,
            "match_dist_px": {
                "median": round(float(np.median(all_dist)), 2) if all_dist else None,
                "p90": round(float(np.percentile(all_dist, 90)), 2) if all_dist else None,
                "max": round(max(all_dist), 2) if all_dist else None,
            },
            "note": "dist>50 的 FN 说明坐标偏；df=1 偏多说明帧对齐有系统偏移",
        },
        "matching_detail": {
            "method": method,
            "n_feasible_pairs": n_feasible_total,
            "matched_pairs": len(all_df),
            "impl": ("scipy.optimize.linear_sum_assignment on a cost matrix with "
                     "cardinality-dominant infeasible penalty"
                     if method == "hungarian" else
                     "sort by (|df|, dist) then first-come-first-served"),
        },
        "disclaimer": "团队自测口径，非官方分数；官方匹配实现未公开，细节可能不同。",
    }
    if compare:
        detail = _finalize(acc[other])
        oth_overall = detail.pop("_overall")
        f1_other = round(25 * sum(
            detail.get(a, {"f1": 0.0})["f1"] for a in ("0度", "45度", "90度")), 3)
        doc["matching_detail"].update({
            "compare_with": other,
            "overall_" + other: oth_overall,
            "per_angle_" + other: detail,
            "team_precision_score_out_of_75_" + other: f1_other,
            "pairs_changed_videos": flipped,
            "compare_note": (
                "同一次读盘、同一份 GT 下的两口径对照；pairs_changed_videos 为空表示"
                "两种匹配在本预测上得到**完全相同**的命中集合"),
        })
    return doc


def _new_acc() -> dict:
    return {"tp": defaultdict(int), "fp": defaultdict(int), "fn": defaultdict(int)}


def _accumulate(a: dict, angle: str, m: dict) -> None:
    a["tp"][angle] += m["tp"]
    a["fp"][angle] += m["fp"]
    a["fn"][angle] += m["fn"]


def _finalize(a: dict) -> dict:
    """把分视角计数汇成 {angle: metrics} + {"_overall": metrics}。"""
    out = {}
    for ag in sorted(a["tp"].keys() | a["fp"].keys() | a["fn"].keys()):
        tp, fp, fn = a["tp"][ag], a["fp"][ag], a["fn"][ag]
        p, r, f = _f1_from_counts(tp, fp, fn)
        out[ag] = {"tp": tp, "fp": fp, "fn": fn,
                   "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
    tp = sum(a["tp"].values()); fp = sum(a["fp"].values()); fn = sum(a["fn"].values())
    p, r, f = _f1_from_counts(tp, fp, fn)
    out["_overall"] = {"tp": tp, "fp": fp, "fn": fn,
                       "precision": round(p, 4), "recall": round(r, 4),
                       "f1": round(f, 4)}
    return out


def _rule_text(method: str) -> str:
    return ("optimal one-to-one (Hungarian / linear_sum_assignment, cost = frame-first)"
            if method == "hungarian" else "greedy on (|df|, dist)")


# ── ① 目标画像（零推理）─────────────────────────────────────────────────────
def profile() -> dict:
    videos = load_manifest()
    gt = load_gt()
    by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gt:
        by_v[r["video_id"]].append(r)

    rows = []
    all_x, all_y, all_int = [], [], []
    for meta in videos:
        vid = meta["video_id"]
        rows_v = sorted(by_v.get(vid, []), key=lambda r: r["frame_id"])
        valid = [r for r in rows_v if r.get("valid", True)]
        invalid = [r for r in rows_v if not r.get("valid", True)]
        frames = [r["frame_id"] for r in valid]
        ints = [b - a for a, b in zip(frames, frames[1:])]
        all_int += ints
        all_x += [r["x"] for r in valid]
        all_y += [r["y"] for r in valid]
        rows.append({
            "video_id": vid, "angle": meta["angle"], "n_frames": meta["n_frames"],
            "fps": meta["fps"], "w": meta["width"], "h": meta["height"],
            "gt_valid": len(valid), "gt_invalid": len(invalid),
            "declared_valid": meta["n_valid_landings"],
            "valid_per_100f": round(100.0 * len(valid) / meta["n_frames"], 2),
            "min_interval_frames": min(ints) if ints else None,
            "mean_interval_frames": round(float(np.mean(ints)), 1) if ints else None,
            "x_range": [min((r["x"] for r in valid), default=None),
                        max((r["x"] for r in valid), default=None)],
            "y_range": [min((r["y"] for r in valid), default=None),
                        max((r["y"] for r in valid), default=None)],
        })

    per_angle = defaultdict(lambda: {"videos": 0, "gt_valid": 0, "frames": 0})
    for r in rows:
        a = per_angle[r["angle"]]
        a["videos"] += 1
        a["gt_valid"] += r["gt_valid"]
        a["frames"] += r["n_frames"]
    for a in per_angle.values():
        a["gt_per_100f"] = round(100.0 * a["gt_valid"] / a["frames"], 2)
        a["share_of_gt"] = None
    total_valid = sum(r["gt_valid"] for r in rows)
    for a in per_angle.values():
        a["share_of_gt"] = round(a["gt_valid"] / total_valid, 4)

    return {
        "n_videos": len(videos), "n_frames_total": sum(r["n_frames"] for r in rows),
        "n_gt_rows": len(gt), "n_gt_valid": total_valid,
        "n_gt_invalid": len(gt) - total_valid,
        "per_angle": dict(per_angle),
        "per_video": rows,
        "gt_geometry": {
            "x": {"min": min(all_x, default=None), "max": max(all_x, default=None),
                  "mean": round(float(np.mean(all_x)), 1) if all_x else None},
            "y": {"min": min(all_y, default=None), "max": max(all_y, default=None),
                  "mean": round(float(np.mean(all_y)), 1) if all_y else None},
            "min_landing_interval_frames": min(all_int) if all_int else None,
            "median_landing_interval_frames":
                round(float(np.median(all_int)), 1) if all_int else None,
        },
        "min_gap_check": {
            "solution_MIN_GAP": 10,
            "gt_min_interval": min(all_int) if all_int else None,
            "conclusion": (
                "GT 最小落点间隔 >= MIN_GAP，官方 MIN_GAP=10 不会误抑制真实落点"
                if all_int and min(all_int) >= 10 else
                "⚠ 存在间隔 < MIN_GAP 的 GT 落点：MIN_GAP=10 会**物理上无法**报出这些点"),
        },
        "budget": {
            "note": "帧号 ±1 + 50px 是本层唯一的评分容差；本表是 A 的误差预算基线",
            "heatmap_quantization_px": 1920 / IN_W,
            "implication": "热图解码本身的量化下界约 3.75px，占 50px 容差的 7.5%",
        },
        "disclaimer": "团队自测口径，非官方分数。",
    }


# ── ③ 逐帧检测日志（真实视频）───────────────────────────────────────────────
def detframe_log(video_ids: list[str], max_frames: int, score_th: float,
                 out_json: Path | None) -> dict:
    """逐帧记录 检测点/conf/命中 GT 球心误差，用于定位"漏检 or 位置偏"。

    为什么必须直接调 BallDetector 而不是看 predictions.jsonl：
        predictions.jsonl 只有最终落点，没有任何"球在哪"的信息；
        A 的问题（团队文档 4.2）是"每帧能否正确找到球"，只能逐帧量。
    本函数**不加任何算法改动**，只旁路记录，因此可与官方实现同条件对照。
    """
    import av  # PyAV，仅 CPU 解码

    sys.path.insert(0, str(REPO / "pingpang"))
    from participant import ball_detector as bd  # noqa: E402

    from .verify_detector import make_session  # 复用已验证的 ORT 加载

    onnx = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"
    sess, providers = make_session(onnx)
    det = bd.BallDetector(
        lambda x: sess.run(None, {sess.get_inputs()[0].name: x})[0], onnx)
    # ⚠ SCORE_TH 是**模块级**常量（detect() 里直接读全局），实例属性不生效；
    # 必须改模块属性。这也是本次唯一被改动的变量（团队文档要求一次只改一个）。
    bd.SCORE_TH = score_th

    videos = {v["video_id"]: v for v in load_manifest()}
    gt = load_gt()
    gt_ball: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    # 训练集标注里有逐帧球 bbox；公开验证集没有，这里退化为"只记检测结果"，
    # 若以后有逐帧球心 GT（train_data/annotations）可传入以计算真实帧级误差。
    for r in gt:
        gt_ball[r["video_id"]][r["frame_id"]] = (r["x"], r["y"])

    reports = []
    for vid in video_ids:
        meta = videos[vid]
        path = PUBLIC / meta["path"]
        container = av.open(str(path))
        stream = container.streams.video[0]
        det.reset()
        frames = []
        n_none = 0
        n_below = 0
        for fid, frame in enumerate(container.decode(stream)):
            if fid >= max_frames:
                break
            rgb = frame.to_ndarray(format="rgb24")
            d = det.detect(rgb, meta["width"], meta["height"])
            rec = {"fid": fid}
            if d is None:
                n_none += 1
                rec["conf"] = None
            else:
                rec.update({"x": round(d["x"], 2), "y": round(d["y"], 2),
                            "conf": round(d["conf"], 4)})
                if d["conf"] < 0.75:      # solution.CONF_TH
                    n_below += 1
                g = gt_ball[vid].get(fid)
                if g:                      # 该帧恰好是 GT 落点帧：看误差量级
                    rec["gt_x"], rec["gt_y"] = g
                    rec["gt_dist"] = round(float(np.hypot(d["x"] - g[0], d["y"] - g[1])), 2)
            frames.append(rec)
        container.close()
        confs = [f["conf"] for f in frames if f.get("conf") is not None]
        reports.append({
            "video_id": vid, "angle": meta["angle"], "n_frames": len(frames),
            "decoded": len(frames),
            "none": n_none,
            "decoded_but_under_CONF_TH_0.75": n_below,
            "conf_median": round(float(np.median(confs)), 4) if confs else None,
            "conf_p10": round(float(np.percentile(confs, 10)), 4) if confs else None,
            "decode_rate": round(1.0 - n_none / max(len(frames), 1), 4),
            "frames": frames,
        })

    doc = {"score_th": score_th, "conf_th_used_for_count": 0.75,
           "providers": providers, "max_frames": max_frames, "videos": reports,
           "note": "本地 CPU 旁路记录，未改动算法；仅用于 A 的漏检/位置偏差定位。"}
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"逐帧日志已写入 {out_json}")
    return doc


# ── CLI ────────────────────────────────────────────────────────────────────
def _print_profile(doc: dict) -> None:
    print("══ A 的目标画像（只读 GT，零推理）═══════════════════════")
    print(f"视频 {doc['n_videos']} 条 / 总帧 {doc['n_frames_total']} / "
          f"GT 行 {doc['n_gt_rows']}（valid {doc['n_gt_valid']}，"
          f"invalid {doc['n_gt_invalid']}）")
    print(f"\n{'视角':<8}{'视频':>4}{'帧数':>7}{'GT(valid)':>10}{'每百帧':>9}{'占比':>8}")
    for a, s in doc["per_angle"].items():
        print(f"{a:<8}{s['videos']:>4}{s['frames']:>7}{s['gt_valid']:>10}"
              f"{s['gt_per_100f']:>9}{s['share_of_gt']:>8}")
    print(f"\nGT 坐标: x∈[{doc['gt_geometry']['x']['min']}, "
          f"{doc['gt_geometry']['x']['max']}]  "
          f"y∈[{doc['gt_geometry']['y']['min']}, {doc['gt_geometry']['y']['max']}]")
    print(f"落点间隔: 最小 {doc['gt_geometry']['min_landing_interval_frames']} 帧, "
          f"中位 {doc['gt_geometry']['median_landing_interval_frames']} 帧"
          f"（25fps → {doc['gt_geometry']['median_landing_interval_frames']/25:.2f}s）")
    print(f"MIN_GAP=10 检查: {doc['min_gap_check']['conclusion']}")


def _print_eval(doc: dict) -> None:
    o = doc["overall"]
    md = doc.get("matching_detail", {})
    method = md.get("method", "?")
    name = {"hungarian": "最优一对一 Hungarian", "greedy": "贪心占用"}.get(method, method)
    print(f"══ 团队自测评测（口径：±{doc['rule']['frame_tol']} 帧 / "
          f"{doc['rule']['dist_tol_px']}px / {name}）══════")
    print(f"\n{'视角':<8}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>9}{'R':>9}{'F1':>9}")
    for a, s in doc["per_angle"].items():
        print(f"{a:<8}{s['tp']:>5}{s['fp']:>5}{s['fn']:>5}"
              f"{s['precision']:>9.4f}{s['recall']:>9.4f}{s['f1']:>9.4f}")
    print(f"{'总体':<8}{o['tp']:>5}{o['fp']:>5}{o['fn']:>5}"
          f"{o['precision']:>9.4f}{o['recall']:>9.4f}{o['f1']:>9.4f}")
    print(f"\n精度分（25×F1_0+25×F1_45+25×F1_90）= "
          f"{doc['team_precision_score_out_of_75']} / 75  ← 团队自测，非官方分")
    es = doc["error_shape"]
    print(f"命中对的帧差分布 {es['match_df_hist']}；坐标误差 "
          f"中位 {es['match_dist_px']['median']}px p90 {es['match_dist_px']['p90']}px")

    # ── 匹配口径对照（这是本次改造要回答的问题：换匹配算法改变了什么）──────
    other = md.get("compare_with")
    if other:
        oo = md.get(f"overall_{other}")
        print(f"\n── 匹配口径对照（同一份预测、同一份 GT）──")
        print(f"  可行配对总数（两口径共用）: {md.get('n_feasible_pairs')}；"
              f"实际命中: {md.get('matched_pairs')}")
        print(f"  {name:<10} TP={o['tp']:>3}  F1={o['f1']:.4f}  "
              f"精度分={doc['team_precision_score_out_of_75']}")
        print(f"  {other:<10} TP={oo['tp']:>3}  F1={oo['f1']:.4f}  "
              f"精度分={md.get('team_precision_score_out_of_75_' + other)}")
        diff = md.get("pairs_changed_videos") or []
        if diff:
            print(f"  ⚠ 两口径命中集合不同的视频 {len(diff)} 条：")
            for d in diff:
                print(f"     {d['video_id']} {d['angle']} TP {d['tp']} vs "
                      f"{d['tp_' + other]}")
        else:
            print("  ✅ 两口径命中集合**完全相同**（TP 逐视频一致）⇒ "
                  "0.610 这批数字不受匹配算法影响")

    print(f"\n{'video':<9}{'视角':<7}{'GT':>4}{'pred':>6}{'TP':>4}{'FP':>4}{'FN':>4}{'F1':>8}")
    for r in doc["per_video"]:
        print(f"{r['video_id']:<9}{r['angle']:<7}{r['n_gt_valid']:>4}{r['n_pred']:>6}"
              f"{r['tp']:>4}{r['fp']:>4}{r['fn']:>4}{r['f1']:>8.4f}")
    print("\n⚠ 团队自测口径，非官方分数（官方匹配实现未公开；"
          "主赛题原文只写“一对一”，未指定代价函数）。")


def main() -> int:
    ap = argparse.ArgumentParser(description="A 的检测层/落点层离线评测")
    ap.add_argument("--profile", action="store_true", help="① 只读 GT 的目标画像")
    ap.add_argument("--pred", default=None, help="② predictions.jsonl 路径")
    ap.add_argument("--log", action="store_true", help="③ 逐帧检测日志（需真实视频）")
    ap.add_argument("--videos", default=None, help="③ 逗号分隔的 video_id")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--score-th", type=float, default=0.7,
                    help="③ 解码阈值；只改这一个变量")
    ap.add_argument("--match", choices=("hungarian", "greedy"), default=DEFAULT_MATCH,
                    help="② 一对一匹配算法；默认 hungarian（最优），greedy 仅供复现旧口径")
    ap.add_argument("--no-compare", action="store_true",
                    help="② 不算对照口径（默认两种都算，便于直接看差异）")
    ap.add_argument("--json", default=None, help="结果落盘路径")
    a = ap.parse_args()

    if not (a.profile or a.pred or a.log):
        ap.print_help()
        return 2

    if a.profile:
        doc = profile()
        _print_profile(doc)
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
            print(f"\n已写入 {a.json}")

    if a.pred:
        p = Path(a.pred)
        if not p.exists():
            print(f"预测文件不存在：{p}")
            return 1
        doc = evaluate(p, method=a.match, compare=not a.no_compare)
        _print_eval(doc)
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
            print(f"\n已写入 {a.json}")

    if a.log:
        vids = [v.strip() for v in (a.videos or "").split(",") if v.strip()]
        if not vids:
            print("③ 需要 --videos v000001[,v000002]")
            return 2
        detframe_log(vids, a.max_frames, a.score_th,
                     Path(a.json) if a.json else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
