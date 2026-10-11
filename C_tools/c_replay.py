"""C 层离线复现器 + 候选算法评估台（零推理，只吃检测缓存）。

目的
----
1. 把 `pingpang/participant/solution.py` 里的触台规则在缓存上**逐行复现**，
   并与官方端到端产物 `out/local_cpu/predictions.jsonl` 逐条比对，证明本工具口径可信；
2. 在同一份缓存上跑**新的候选规则**，量化它相对基线的变化。

关键事实（必须遵守，来自缓存 HEAD 与 A 的实测）
----------------------------------------------
- 缓存第 fid 条记录对应**真实第 fid-1 帧**（模型解码取 3 帧栈中间帧）。
  所以 `solution.py` 里 `Landing(frame_id=fid-1)` 是在补偿这 1 帧滞后。
- 缓存里 `{"fid":k,"none":1}` 表示该次推理没有输出（热图 mask 为空）。
- 每条缓存行 = 一次 `process_frame` 调用，**逐行顺序**就是官方调用时序。

官方规则（`solution.py` 逐行照抄）
---------------------------------
    MIN_GAP=10, CONF_TH=0.75, FALL_AMP=2.0, RISE_AMP=1.0
    traj 只收 conf>=CONF_TH 的点
    每帧后调 _emit(need_future=2)，视频结束再调 _emit(need_future=1)
    _emit: j 从 1 到 n-need_future-1，若 fid-last_emit<MIN_GAP 则跳过；
           要求 y>prev_y 且 y>=next_y 且 (y-prev_y)>=FALL_AMP 且 (y-next_y)>=RISE_AMP；
           命中则输出 frame_id=max(0,fid-1)，并更新 last_emit=fid

用法
----
    python tools/c_replay.py verify            # 复现官方规则并与基线产物比对
    python tools/c_replay.py sweep             # 跑候选规则并与基线对比
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# 缓存目录可用环境变量覆盖（云端 TRT 复核用）：
#   $env:C_CACHE_DIR = "A_tools\cache\pingpang_val_trt"
# 设了它之后，本目录下所有实验脚本都会自动改用新缓存。
CACHE_DIR = Path(os.environ.get("C_CACHE_DIR") or (REPO / "A_tools" / "cache" / "pingpang_val"))
if not CACHE_DIR.is_absolute():
    CACHE_DIR = REPO / CACHE_DIR
BASELINE_PRED = REPO / "out" / "local_cpu" / "predictions.jsonl"
FN_DIAG = REPO / "A_tools" / "out" / "fn_diag.json"
GT_PROFILE = REPO / "A_tools" / "out" / "gt_profile.json"

# ── 官方常量（照抄 solution.py，不要改这里，改了就不是官方口径了）────────────
CONF_TH = 0.75
FALL_AMP = 2.0
RISE_AMP = 1.0
MIN_GAP = 10

# ── 评分口径（团队文档 §1.2）──────────────────────────────────────────────
FRAME_TOL = 1
DIST_TOL = 50.0


# ══════════════════════════════════════════════════════════════════════ 数据

def load_cache(cache_dir: Path = CACHE_DIR) -> dict[str, dict]:
    """读缓存。返回 {video_id: {"head":..., "recs":[{fid,x,y,conf}|{fid,none}]}}，
    recs 按 fid 升序 = 官方 process_frame 的调用顺序。"""
    out: dict[str, dict] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        # utf-8-sig：兼容带 BOM 的文件（PowerShell 5.1 的 Set-Content 会加 BOM）
        with p.open(encoding="utf-8-sig") as f:
            head = json.loads(f.readline())
            recs = [json.loads(line) for line in f if line.strip()]
        recs.sort(key=lambda r: r["fid"])
        out[head["video_id"]] = {"head": head, "recs": recs}
    return out


def load_baseline_pred(path: Path = BASELINE_PRED) -> dict[str, list[dict]]:
    """读官方端到端产物 predictions.jsonl。"""
    out: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            out[e["video_id"]].append(
                {"frame_id": int(e["frame_id"]), "x": float(e["x"]), "y": float(e["y"])}
            )
    return out


def load_known_gt() -> dict[str, dict]:
    """从 fn_diag.json / gt_profile.json 抽出**已知的** GT 信息。

    注意：公开验证集的完整 GT（gt_public.jsonl）不在本地，本函数只能给出
    「31 个被漏掉的 GT 落点坐标」+「每视频 GT 数量/间隔/范围」，
    足够做**召回侧**的对照，但**不足以**算出完整 F1。完整口径见 eval_full()。
    """
    diag = json.loads(FN_DIAG.read_text(encoding="utf-8-sig"))
    prof = json.loads(GT_PROFILE.read_text(encoding="utf-8-sig"))
    known: dict[str, dict] = {}
    for v in prof["per_video"]:
        known[v["video_id"]] = {
            "angle": v["angle"],
            "n_gt_valid": v["gt_valid"],
            "min_interval": v["min_interval_frames"],
            "mean_interval": v["mean_interval_frames"],
            "x_range": v["x_range"],
            "y_range": v["y_range"],
            "fn_events": [],           # 已知的漏检 GT 坐标
        }
    for row in diag["rows"]:
        vid = row["video_id"]
        if vid in known:
            known[vid]["fn_events"].append(
                {"frame_id": int(row["gt_frame"]),
                 "x": float(row["gt_xy"][0]), "y": float(row["gt_xy"][1]),
                 "cause": row["cause"]}
            )
    return known


# ══════════════════════════════════════════════════════════════ 官方规则复现

def official_rule(recs: list[dict]) -> list[dict]:
    """逐行复现 solution.py 的 process_frame + finish_video 时序。"""
    traj: list[tuple[int, float, float, float]] = []
    out: list[dict] = []
    last_emit = -10_000

    def emit(need_future: int) -> None:
        nonlocal last_emit
        n = len(traj)
        for j in range(1, n - need_future):
            fid, x, y, _conf = traj[j]
            if fid - last_emit < MIN_GAP:
                continue
            prev_y = traj[j - 1][2]
            next_y = traj[j + 1][2]
            if (y > prev_y and y >= next_y
                    and (y - prev_y) >= FALL_AMP and (y - next_y) >= RISE_AMP):
                out.append({"frame_id": max(0, fid - 1), "x": x, "y": y, "fid": fid})
                last_emit = fid

    for r in recs:
        if not r.get("none") and float(r.get("conf", 0.0)) >= CONF_TH:
            traj.append((int(r["fid"]), float(r["x"]), float(r["y"]), float(r["conf"])))
        emit(need_future=2)
    emit(need_future=1)
    return out


def match_counts(preds: list[dict], gts: list[dict]) -> tuple[int, list[tuple[int, int]]]:
    """官方口径一对一匹配（帧号优先、匈牙利最优）。"""
    import numpy as np
    if not preds or not gts:
        return 0, []
    BIG = 1e9
    cost = np.full((len(preds), len(gts)), BIG, dtype=float)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            df = abs(p["frame_id"] - g["frame_id"])
            if df <= FRAME_TOL:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= DIST_TOL:
                    # 帧号优先：帧差权重远大于像素距离
                    cost[i, j] = df * 1000.0 + d
    try:
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(cost)
        pairs = [(int(i), int(j)) for i, j in zip(ri, ci) if cost[i, j] < BIG]
    except ImportError:      # 没有 scipy 就退化为贪心
        used_p, used_g, pairs = set(), set(), []
        for c, i, j in sorted((cost[i, j], i, j)
                              for i in range(len(preds)) for j in range(len(gts))
                              if cost[i, j] < BIG):
            if i in used_p or j in used_g:
                continue
            pairs.append((i, j)); used_p.add(i); used_g.add(j)
            _ = c
    return len(pairs), pairs


# ═══════════════════════════════════════════════════════════════════ 命令

def cmd_verify(_args) -> int:
    cache = load_cache()
    base = load_baseline_pred()
    print("══ 自证：离线复现 vs 官方端到端产物 ══════════════════════════════")
    print(f"{'video':<10}{'复现':>6}{'官方':>6}{'完全一致':>10}")
    n_ok = 0
    all_same = True
    for vid in sorted(cache):
        mine = official_rule(cache[vid]["recs"])
        theirs = base.get(vid, [])
        mine_key = sorted((e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in mine)
        their_key = sorted((e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in theirs)
        same = mine_key == their_key
        n_ok += same
        all_same &= same
        print(f"{vid:<10}{len(mine):>6}{len(theirs):>6}{'是' if same else '否':>10}")
        if not same:
            only_mine = [k for k in mine_key if k not in their_key]
            only_theirs = [k for k in their_key if k not in mine_key]
            print(f"    仅我有: {only_mine}")
            print(f"    仅官方有: {only_theirs}")
    print(f"\n逐条完全一致 {n_ok}/{len(cache)} 条")
    print("[OK] 复现口径可信" if all_same else "[FAIL] 不一致 -> 先修复现器，别急着改算法")
    return 0 if all_same else 1


def cmd_sweep(args) -> int:
    from c_candidates import RULES          # 候选规则都在这里

    cache = load_cache()
    known = load_known_gt()
    base = load_baseline_pred()

    print("══ 基线（官方规则）在已知漏检 GT 上的表现 ══════════════════════")
    n_fn_total = sum(len(v["fn_events"]) for v in known.values())
    print(f"已知漏检 GT 落点共 {n_fn_total} 个（来自 A 的 fn_diag.json）\n")

    rows = []
    for name, fn in RULES.items():
        hit_fn = 0
        hit_fn_detail = []
        n_pred_total = 0
        kept_total = lost_total = added_total = 0
        per_video = {}
        for vid in sorted(cache):
            preds = fn(cache[vid]["recs"], cache[vid]["head"])
            n_pred_total += len(preds)
            fns = known.get(vid, {}).get("fn_events", [])
            h, _ = match_counts(preds, fns)
            hit_fn += h
            if h:
                hit_fn_detail.append(f"{vid}:{h}/{len(fns)}")
            # 与基线预测对比：保留 / 丢失 / 新增（同一处 = 帧差<=1 且距离<=30px）
            b = base.get(vid, [])
            if b:
                _n, pairs = match_counts(preds, b)
                kept = len(pairs)
                kept_total += kept
                lost_total += len(b) - kept
                added_total += len(preds) - kept
            per_video[vid] = len(preds)
        rows.append((name, hit_fn, n_pred_total, per_video, kept_total, lost_total, added_total))
        # 若候选集合是基线的**超集**（一条不丢），则 TP 与 F1 可以精确算出来：
        #   GT 总数 92 = 基线 TP 61 + 基线 FN 31；超集的匹配基数只增不减
        #   ⇒ TP = 61 + (找回的漏检数)，FN = 31 - 找回数，FP = 预测总数 - TP
        if lost_total == 0 and name != "official(基线)":
            tp = 61 + hit_fn
            fn_c = 31 - hit_fn
            fp = n_pred_total - tp
            p = tp / (tp + fp)
            r = tp / (tp + fn_c)
            f1 = 2 * p * r / (p + r)
            print(f"{name:<16} 找回漏检 {hit_fn:>3}/{n_fn_total}  预测 {n_pred_total:>4}"
                  f"  =>  TP {tp:>3} FP {fp:>3} FN {fn_c:>3}  P {p:.3f} R {r:.3f} "
                  f"F1 {f1:.4f}  (基线 F1 0.6100)")
        else:
            print(f"{name:<16} 找回漏检 {hit_fn:>3}/{n_fn_total}  预测 {n_pred_total:>4}"
                  f"  vs基线: 保留 {kept_total:>3} / 丢 {lost_total:>3} / 新增 {added_total:>3}"
                  f"   [非超集，F1 需完整 GT]")

    print("\n── 每视频预测数对照（基线 / 候选）──")
    header = f"{'video':<10}{'GT数':>6}{'基线':>6}" + "".join(f"{n[:11]:>13}" for n, *_ in rows)
    print(header)
    for vid in sorted(cache):
        line = f"{vid:<10}{known.get(vid, {}).get('n_gt_valid', 0):>6}{len(base.get(vid, [])):>6}"
        for r in rows:
            line += f"{r[3][vid]:>13}"
        print(line)

    if args.json:
        Path(args.json).write_text(json.dumps(
            [{"rule": r[0], "recovered_fn": r[1], "n_pred_total": r[2],
              "kept_vs_baseline": r[4], "lost_vs_baseline": r[5],
              "added_vs_baseline": r[6], "per_video": r[3]} for r in rows],
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {args.json}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="复现官方规则并与基线产物比对")
    p = sub.add_parser("sweep", help="跑候选规则并对比")
    p.add_argument("--json", default=None)
    args = ap.parse_args()
    return {"verify": cmd_verify, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
