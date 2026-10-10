"""C 层规则（落点判定）的零推理复现器：只吃检测缓存，量化 MIN_GAP 压掉了什么。

═══════════════════════════════════════════════════════════════════════════════
为什么需要它（这一节是结论的依据，别删）
═══════════════════════════════════════════════════════════════════════════════
`A_tools/eval_at_gt.py` 已经证明：**在 GT 落点帧处，检测层可用率 95.2%、坐标误差
中位 10px（容差 50px）** ⇒ "A 看不见球"不是主要矛盾。

那么剩下的损失只可能来自 C 的规则，而台账早就点名了唯一的元凶：
    `solution.py: MIN_GAP = 10` —— `fid - last_emit < 10` 直接 `continue`，
    而 GT 里存在 **间隔 8~9 帧** 的真实落点（7/92 = 7.6%）⇒ 这些点**物理上报不出来**。

本脚本把 C 的规则**在缓存上重放**，于是可以：
  1. 验证"复现器"与官方端到端产物一致（口径自证）；
  2. 量化 `MIN_GAP` 从 10 降到 0/6/8 时，**端到端 TP 增加多少**（上限）；
  3. 检查那些"被压掉的落点"在缓存里**是否本来就有可用检测**——
     有 ⇒ 纯粹是规则丢的，改规则即可回收；无 ⇒ 改了也没用。

⚠ 为什么"重放"是合法的离线实验，而不是"猜测官方实现"：
    规则全部来自 `pingpang/participant/solution.py` 的常量与 `_emit` 逻辑，
    本脚本逐行照抄（MIN_GAP / CONF_TH / FALL_AMP / RISE_AMP / 局部极大 / fid-1 补偿）。
    它是**参数扫描器**，不是新算法 ⇒ 不改变任何提交物行为。

用法：
    .venv\\Scripts\\python -m A_tools.replay_c_rules --cache A_tools/cache/pingpang_val
    .venv\\Scripts\\python -m A_tools.replay_c_rules --cache A_tools/cache/pingpang_val ^
        --min-gaps 0,4,6,8,9,10,12 --json A_tools/out/min_gap_sweep.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"

# ── 逐行照抄自 pingpang/participant/solution.py ──────────────────────────────
CONF_TH = 0.75
FALL_AMP = 2.0
RISE_AMP = 1.0
MIN_GAP_OFFICIAL = 10
# 官方口径（团队文档 §1.2 / 《赛题详情.md》）
FRAME_TOL = 1
DIST_TOL = 50.0


def load_cache(cache_dir: Path) -> dict[str, dict[int, dict]]:
    """缓存第 fid 条记录对应真实第 fid-1 帧（ch1=3帧栈中间帧）。"""
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            out[head["video_id"]] = {
                r["fid"]: r for r in (json.loads(l) for l in f if l.strip())}
    return out


def replay(traj: list[tuple[int, float, float, float]], min_gap: int,
           frame_offset: int = -1) -> list[dict]:
    """逐帧照抄 `Solution.process_frame` + `finish_video` 的调用时序。

    参数（**一次只动一个**）：
        min_gap       : 两次落点最小帧间隔（官方 10）
        frame_offset  : 上报帧号相对轨迹点的偏移（官方 -1，即 ch1 滞后 1 帧的补偿）

    ⚠ 为什么必须复刻"两阶段 need_future"，而不能只做一遍 need_future=1：
        官方是**每帧调一次 `_emit(need_future=2)`**（尾 2 点不判），
        视频结束再调一次 `_emit(need_future=1)` 补尾（尾 1 点不判）。
        `last_emit` 在这两次调用之间**持续保留** ⇒ 尾帧那次会重扫全表。
        若只用 need_future=1 跑一遍，局部极大点会**提前 1 帧**被判定，
        报出的 frame_id 与 last_emit 时序都会与官方不同，MIN_GAP 的比较就失去意义。
    """
    out: list[dict] = []
    state = {"last_emit": -10_000}

    def emit(sub: list[tuple[int, float, float, float]], need_future: int) -> None:
        n = len(sub)
        for j in range(1, n - need_future):   # 保证 sub[j+1..j+need_future] 存在
            fid, x, y, conf = sub[j]
            if fid - state["last_emit"] < min_gap:
                continue
            prev_y = sub[j - 1][2]
            next_y = sub[j + 1][2]
            if (y > prev_y and y >= next_y
                    and (y - prev_y) >= FALL_AMP
                    and (y - next_y) >= RISE_AMP):
                out.append({"frame_id": max(0, fid + frame_offset), "x": x, "y": y})
                state["last_emit"] = fid

    for end in range(3, len(traj) + 1):       # 逐点到达 → process_frame 每帧 _emit(2)
        emit(traj[:end], 2)
    emit(traj, 1)                             # finish_video 尾帧降级
    return out


def match_counts(preds: list[dict], gts: list[dict]) -> tuple[int, int, int]:
    """官方口径一对一（复用 eval_detection 的 Hungarian 实现，避免两套口径）。"""
    from .eval_detection import match_events
    m = match_events(preds, gts, "hungarian")
    return m["tp"], m["fp"], m["fn"]


def verify_replay_against_official(cache_dir: Path,
                                   pred_path: Path) -> dict:
    """自证口径：把重放结果与**官方端到端产物**逐条比对。

    这是本脚本所有结论的前提。若不一致，说明重放没有忠实复刻 C，
    那么基于它做的一切参数扫描都无效 —— 必须先修重放器，再看结论。
    """
    cache = load_cache(cache_dir)
    off: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    with pred_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            off[d["video_id"]].append(
                (int(d["frame_id"]), round(float(d["x"]), 3), round(float(d["y"]), 3)))

    per_video = []
    n_same = 0
    for vid, frames in sorted(cache.items()):
        traj = [(fid, r["x"], r["y"], r["conf"])
                for fid, r in sorted(frames.items())
                if not r.get("none") and r.get("conf", 0) >= CONF_TH]
        mine = sorted((p["frame_id"], round(p["x"], 3), round(p["y"], 3))
                      for p in replay(traj, MIN_GAP_OFFICIAL))
        official = sorted(off.get(vid, []))
        same = mine == official
        n_same += same
        per_video.append({
            "video_id": vid, "n_replay": len(mine), "n_official": len(official),
            "identical": same,
            "only_replay": [t for t in mine if t not in official][:5],
            "only_official": [t for t in official if t not in mine][:5],
        })
    return {"n_cached_videos": len(cache), "n_identical": n_same,
            "all_identical": n_same == len(cache), "per_video": per_video}


def local_maxima_debug(traj: list[tuple[int, float, float, float]],
                       min_gap: int, frame_offset: int = -1) -> list[dict]:
    """记录**每一个**局部极大点的处置结果：上报 / 被 MIN_GAP 跳过。

    为什么需要它：`MIN_GAP` 是**有状态**的（`last_emit` 一旦推进，后续点就被压），
    所以"某个落点没被上报"有两种完全不同的成因：
        ① 规则本来就没在这里形成局部极大（→ 检测轨迹形状问题）
        ② 形成了，但恰好落在上一次上报后的抑制窗口内（→ MIN_GAP 问题）
    只有把两者分开，才知道该动检测层还是该动抑制窗口。
    """
    out: list[dict] = []
    state = {"last_emit": -10_000}

    def emit(sub: list[tuple[int, float, float, float]], need_future: int) -> None:
        n = len(sub)
        for j in range(1, n - need_future):
            fid, x, y, conf = sub[j]
            prev_y = sub[j - 1][2]
            next_y = sub[j + 1][2]
            is_max = (y > prev_y and y >= next_y
                      and (y - prev_y) >= FALL_AMP and (y - next_y) >= RISE_AMP)
            if not is_max:
                continue
            gap = fid - state["last_emit"]
            rec = {"fid": fid, "frame_id": max(0, fid + frame_offset),
                   "y": y, "gap_from_last_emit": gap,
                   "skipped_by_min_gap": gap < min_gap}
            if gap >= min_gap:
                state["last_emit"] = fid
            out.append(rec)

    for end in range(3, len(traj) + 1):
        emit(traj[:end], 2)
    emit(traj, 1)

    # ⚠ 去重：模拟是"逐帧增量"的，同一个局部极大点会被 rescan 反复访问
    # （这正是官方 O(n²) 重扫的代价）。做统计时必须按 fid 折叠，
    # 否则会把"访问次数"当成"局部极大点个数"，量级会虚高几十倍。
    seen: dict[int, dict] = {}
    for r in out:
        if r["fid"] not in seen:
            seen[r["fid"]] = dict(r)
    return [seen[k] for k in sorted(seen)]


def sweep(cache_dir: Path, min_gaps: list[int], conf_th: float,
          frame_offsets: list[int] | None = None) -> dict:
    gt_rows = [json.loads(l) for l in
               GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt_by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gt_rows:
        gt_by_v[r["video_id"]].append(r)
    for v in gt_by_v.values():
        v.sort(key=lambda x: x["frame_id"])

    cache = load_cache(cache_dir)
    results = []
    for mg in min_gaps:
        TP = FP = FN = 0
        per_v = []
        for vid, frames in sorted(cache.items()):
            gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
            traj = [(fid, rec["x"], rec["y"], rec["conf"])
                    for fid, rec in sorted(frames.items())
                    if not rec.get("none") and rec.get("conf", 0) >= conf_th]
            preds = replay(traj, mg)
            tp, fp, fn = match_counts(preds, gts)
            TP += tp; FP += fp; FN += fn
            per_v.append({"video_id": vid, "n_gt": len(gts), "n_pred": len(preds),
                          "tp": tp, "fp": fp, "fn": fn})
        prec = TP / (TP + FP) if TP + FP else 0.0
        rec = TP / (TP + FN) if TP + FN else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        results.append({
            "min_gap": mg, "tp": TP, "fp": FP, "fn": FN,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "per_video": per_v,
        })

    # ── 局部极大点的处置统计（区分"没形成极大"与"被 MIN_GAP 压"）────────────
    skipped: list[dict] = []
    n_local_max = 0
    for vid, frames in sorted(cache.items()):
        traj = [(fid, r["x"], r["y"], r["conf"])
                for fid, r in sorted(frames.items())
                if not r.get("none") and r.get("conf", 0) >= conf_th]
        dbg = local_maxima_debug(traj, MIN_GAP_OFFICIAL)
        n_local_max += len(dbg)
        for d in dbg:
            if d["skipped_by_min_gap"]:
                skipped.append({"video_id": vid, **d})

    # ── frame_offset 扫描（一次只动这一个变量；MIN_GAP 固定为官方值）──────────
    offset_results = []
    if frame_offsets:
        for off in frame_offsets:
            TP = FP = FN = 0
            for vid, frames in sorted(cache.items()):
                gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
                traj = [(fid, rec["x"], rec["y"], rec["conf"])
                        for fid, rec in sorted(frames.items())
                        if not rec.get("none") and rec.get("conf", 0) >= conf_th]
                preds = replay(traj, MIN_GAP_OFFICIAL, frame_offset=off)
                tp, fp, fn = match_counts(preds, gts)
                TP += tp; FP += fp; FN += fn
            prec = TP / (TP + FP) if TP + FP else 0.0
            rec = TP / (TP + FN) if TP + FN else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            offset_results.append({
                "frame_offset": off, "tp": TP, "fp": FP, "fn": FN,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(f1, 4)})

    base = next((r for r in results if r["min_gap"] == MIN_GAP_OFFICIAL), None)
    # 被 MIN_GAP 压掉的 GT：官方 MIN_GAP 下未命中、但 min_gap=0 下命中的
    saved = []
    if base is not None:
        zero = next((r for r in results if r["min_gap"] == 0), None)
        if zero:
            for vid, frames in sorted(cache.items()):
                gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
                traj = [(fid, rec["x"], rec["y"], rec["conf"])
                        for fid, rec in sorted(frames.items())
                        if not rec.get("none") and rec.get("conf", 0) >= conf_th]
                p10 = replay(traj, MIN_GAP_OFFICIAL)
                p0 = replay(traj, 0)
                for g in gts:
                    hit10 = any(abs(p["frame_id"] - g["frame_id"]) <= FRAME_TOL
                                and float(np.hypot(p["x"] - g["x"], p["y"] - g["y"])) <= DIST_TOL
                                for p in p10)
                    hit0 = any(abs(p["frame_id"] - g["frame_id"]) <= FRAME_TOL
                               and float(np.hypot(p["x"] - g["x"], p["y"] - g["y"])) <= DIST_TOL
                               for p in p0)
                    if hit0 and not hit10:
                        saved.append({"video_id": vid, "frame_id": g["frame_id"],
                                      "gt_x": g["x"], "gt_y": g["y"]})

    return {
        "cache_dir": str(cache_dir),
        "videos": len(cache), "conf_th": conf_th,
        "frame_tol": FRAME_TOL, "dist_tol_px": DIST_TOL,
        "matching": "hungarian (same impl as eval_detection)",
        "min_gap_official": MIN_GAP_OFFICIAL,
        "sweep": results,
        "frame_offset_sweep": offset_results,
        "local_max_dispatch": {
            "n_local_max_formed": n_local_max,
            "n_emitted": n_local_max - len(skipped),
            "n_skipped_by_min_gap": len(skipped),
            "skipped": skipped,
        },
        "recoverable_by_relaxing_min_gap": saved,
        "n_recoverable": len(saved),
        "caveat": ("只在**已缓存**的视频上成立；随缓存补齐应重跑。"
                   "重放口径来自 solution.py 常量，未改动任何官方文件。"),
    }


def main() -> int:
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="C 层规则零推理复现器 / MIN_GAP 扫描")
    ap.add_argument("--cache", default=str(REPO / "A_tools" / "cache" / "pingpang_val"))
    ap.add_argument("--min-gaps", default="0,4,6,8,9,10,12")
    ap.add_argument("--frame-offsets", default="-3,-2,-1,0,1,2",
                    help="上报帧号相对轨迹局部极大的偏移扫描（官方 -1）；空字符串跳过")
    ap.add_argument("--conf-th", type=float, default=CONF_TH)
    ap.add_argument("--verify", action="store_true",
                    help="先把重放结果与 out/local_cpu/predictions.jsonl 逐条比对（自证口径）")
    ap.add_argument("--pred", default=str(REPO / "out" / "local_cpu" / "predictions.jsonl"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.verify:
        pred = Path(a.pred)
        if not pred.exists():
            print(f"官方产物不存在：{pred}")
            return 1
        v = verify_replay_against_official(Path(a.cache), pred)
        print("══ 重放器自证：与官方端到端产物逐条比对 ══════════════")
        print(f"已缓存视频 {v['n_cached_videos']} 条，逐条完全一致的 {v['n_identical']} 条")
        print(f"{'video':<10}{'重放':>6}{'官方':>6}{'一致':>6}")
        for pv in v["per_video"]:
            print(f"{pv['video_id']:<10}{pv['n_replay']:>6}{pv['n_official']:>6}"
                  f"{('是' if pv['identical'] else '否'):>6}")
            if not pv["identical"]:
                print(f"    仅重放有: {pv['only_replay']}")
                print(f"    仅官方有: {pv['only_official']}")
        print(f"\n{'✅ 重放口径可信' if v['all_identical'] else '❌ 重放与官方不一致 → 结论无效，先修重放器'}")
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(json.dumps(v, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
            print(f"已写入 {a.json}")
        return 0 if v["all_identical"] else 3

    gaps = [int(x) for x in a.min_gaps.split(",") if x.strip()]
    offs = [int(x) for x in a.frame_offsets.split(",") if x.strip()]
    doc = sweep(Path(a.cache), gaps, a.conf_th, offs)
    if doc["videos"] == 0:
        print("缓存为空——先跑 cache_detections")
        return 2

    print(f"══ C 层规则复现 / MIN_GAP 扫描（吃缓存，零推理）══════════════")
    print(f"已缓存视频 {doc['videos']} 条；GT 口径 ±{FRAME_TOL} 帧 / {DIST_TOL:.0f}px / "
          f"Hungarian；conf_th={a.conf_th}")
    print(f"\n{'MIN_GAP':>8}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>9}{'R':>9}{'F1':>9}")
    for r in doc["sweep"]:
        mark = "  ← 官方" if r["min_gap"] == MIN_GAP_OFFICIAL else ""
        print(f"{r['min_gap']:>8}{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}"
              f"{r['precision']:>9.4f}{r['recall']:>9.4f}{r['f1']:>9.4f}{mark}")

    if doc["frame_offset_sweep"]:
        print(f"\n── frame_offset 扫描（MIN_GAP 固定 = {MIN_GAP_OFFICIAL}）──")
        print(f"{'offset':>8}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>9}{'R':>9}{'F1':>9}")
        for r in doc["frame_offset_sweep"]:
            mark = "  ← 官方" if r["frame_offset"] == -1 else ""
            print(f"{r['frame_offset']:>8}{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}"
                  f"{r['precision']:>9.4f}{r['recall']:>9.4f}{r['f1']:>9.4f}{mark}")

    lm = doc["local_max_dispatch"]
    print(f"\n── 局部极大点处置（MIN_GAP={MIN_GAP_OFFICIAL}）──")
    print(f"形成的合格局部极大 {lm['n_local_max_formed']} 个："
          f"上报 {lm['n_emitted']} 个 / 被 MIN_GAP 压掉 {lm['n_skipped_by_min_gap']} 个")
    for s in lm["skipped"][:15]:
        print(f"    {s['video_id']} 局部极大 fid={s['fid']} → 上报帧 {s['frame_id']}"
              f"（距上次上报 {s['gap_from_last_emit']} 帧 < {MIN_GAP_OFFICIAL}）")

    print(f"\n被 MIN_GAP={MIN_GAP_OFFICIAL} 压掉、但放宽后可命中的 GT 落点: "
          f"{doc['n_recoverable']} 个")
    for s in doc["recoverable_by_relaxing_min_gap"]:
        print(f"  {s['video_id']}  帧 {s['frame_id']}  GT=({s['gt_x']}, {s['gt_y']})")
    print(f"\n⚠ {doc['caveat']}")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
