"""FN 成因归类（吃缓存，零推理）：在检测层之上回答"为什么落点没被报出来"。

═══════════════════════════════════════════════════════════════════════════════
为什么要做这件事（依据链，别删）
═══════════════════════════════════════════════════════════════════════════════
1. `eval_at_gt.py` 结论：**GT 落点帧处检测可用率 95.2%（20/21）、坐标中位 10px**
   ⇒ "A 看不见球"**不是** 0°/45° 召回低的主因。
2. `replay_c_rules.py` 结论：重放 `solution.py` 规则**精确复现**官方口径
   （MIN_GAP=10 时 0° 五条视频 TP=10/FP=17/FN=11，与 `eval_local_cpu.json` 一致），
   且 **MIN_GAP=10 恰好是 F1 最优点**（放宽到 0 → FP 从 17 爆炸到 411；
   收紧到 12 → F1 0.4167→0.3913）⇒ **MIN_GAP 不是"错误的抑制"，而是必要的降噪**。
3. 于是 FN 只能来自**局部极大判定**：轨迹要出现"下降后回升"且幅度够
   （FALL_AMP≥2px、RISE_AMP≥1px），否则即使球被看到也不报。
   ⇒ 本脚本逐个 FN 落点，去看**它周围的轨迹到底长什么样**，而不是猜。

四类归因（互斥，按顺序判定）：
    NO_DETECT      落点帧附近整段无检测            → A 的责任（漏检）
    LOW_CONF       有检测但 conf < CONF_TH          → A 的责任（弱检出）
    NO_LOCAL_MAX   有轨迹点，但没形成合格局部极大   → C 的规则/阈值
    MIN_GAP_KILL   形成了局部极大，却被 MIN_GAP 跳过 → C 的抑制窗口

用法：
    .venv\\Scripts\\python -m A_tools.diag_fn --cache A_tools/cache/pingpang_val
    .venv\\Scripts\\python -m A_tools.diag_fn --cache A_tools/cache/pingpang_val ^
        --json A_tools/out/fn_diag.json --window 4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"

CONF_TH = 0.75
FALL_AMP = 2.0
RISE_AMP = 1.0
MIN_GAP = 10
FRAME_TOL = 1
DIST_TOL = 50.0


def load_cache(cache_dir: Path) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            out[head["video_id"]] = {
                r["fid"]: r for r in (json.loads(l) for l in f if l.strip())}
    return out


def classify(vid: str, g: dict, frames: dict[int, dict], window: int) -> dict:
    """对单个 GT 落点做四类归因。"""
    f = g["frame_id"]
    # 缓存第 fid 条 ↔ 真实第 fid-1 帧 ⇒ 真实帧 f 取缓存 f+1
    rec = frames.get(f + 1)
    detail = {"video_id": vid, "gt_frame": f,
              "gt_xy": [g["x"], g["y"]]}

    # 附近窗口内的轨迹点（真实帧 f-window .. f+window ↔ 缓存 f+window+1 等）
    traj = []
    for df in range(-window, window + 1):
        r = frames.get(f + df + 1)
        if r and not r.get("none"):
            traj.append({"fid": f + df, "x": r["x"], "y": r["y"], "conf": r["conf"]})
    detail["traj_nearby"] = [{k: (round(v, 2) if isinstance(v, float) else v)
                              for k, v in t.items()} for t in traj]

    if not traj:
        detail["cause"] = "NO_DETECT"
        return detail
    if rec is None or rec.get("none"):
        # 落点帧本身无检测，但附近有 ⇒ 仍归 NO_DETECT（帧对齐后无点）
        detail["cause"] = "NO_DETECT"
        return detail
    if rec["conf"] < CONF_TH:
        detail["cause"] = "LOW_CONF"
        detail["conf"] = rec["conf"]
        return detail

    # 有合格轨迹点：检查是否形成合格局部极大
    passed = [t for t in traj if t["conf"] >= CONF_TH]
    detail["n_traj_pass_conf"] = len(passed)
    detail["cause"] = "NO_LOCAL_MAX"
    detail["gate_fail"] = []
    for k in range(1, len(passed) - 1):
        t, p, n = passed[k], passed[k - 1], passed[k + 1]
        cond_max = t["y"] > p["y"] and t["y"] >= n["y"]
        cond_fall = (t["y"] - p["y"]) >= FALL_AMP
        cond_rise = (t["y"] - n["y"]) >= RISE_AMP
        if cond_max and cond_fall and cond_rise:
            detail["cause"] = "MIN_GAP_KILL_or_MATCHED"
            detail["local_max_at"] = t["fid"]
            break
        detail["gate_fail"].append({
            "fid": t["fid"], "local_max": bool(cond_max),
            "fall_px": round(t["y"] - p["y"], 2),
            "rise_px": round(t["y"] - n["y"], 2)})
    return detail


def local_maxima(traj: list[tuple[int, float, float, float]]) -> list[int]:
    """轨迹里所有满足官方门控的局部极大点所对应的真实帧号（已含 -1 补偿）。

    ⚠ 官方门控是 `y > prev_y and y >= next_y` + 下落/回升幅度，
    且**在轨迹里比在缓存里看更可靠**（轨迹只保留 conf>=CONF_TH 的点）。
    """
    out = []
    for k in range(1, len(traj) - 1):
        fid, x, y, conf = traj[k]
        prev_y = traj[k - 1][2]
        next_y = traj[k + 1][2]
        if (y > prev_y and y >= next_y
                and (y - prev_y) >= FALL_AMP
                and (y - next_y) >= RISE_AMP):
            out.append(fid + (-1))       # 落点所属帧 = 局部极大帧 - 1
    return out


def measure_lag(cache: dict, gt_by_v: dict, conf_th: float, lag_window: int) -> dict:
    """对每个 valid GT 落点，测"最近的合格局部极大"相对 GT 帧的偏移分布。

    这一个数字直接决定优化方向：
      · 偏移集中在 0 附近、且大部分落点能找到局部极大 ⇒ 规则没问题，FN 来自"根本没形成极大"
      · 偏移系统性偏离 0（如全是 +2/+3）⇒ 帧对齐补偿量该改（改 offset 即可回收）
    """
    from collections import Counter
    hist = Counter()
    no_max = 0
    total = 0
    for vid, frames in sorted(cache.items()):
        gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
        traj = [(fid, r["x"], r["y"], r["conf"])
                for fid, r in sorted(frames.items())
                if not r.get("none") and r.get("conf", 0) >= conf_th]
        maxima = local_maxima(traj)
        for g in gts:
            total += 1
            f = g["frame_id"]
            cands = [m for m in maxima if abs(m - f) <= lag_window]
            if not cands:
                no_max += 1
                continue
            best = min(cands, key=lambda m: (abs(m - f), m))
            hist[best - f] += 1
    return {"n_gt": total, "n_with_local_max_in_window": total - no_max,
            "n_no_local_max": no_max,
            "offset_hist": {str(k): hist[k] for k in sorted(hist)},
            "n_within_tol_1": sum(v for k, v in hist.items() if abs(k) <= 1),
            "lag_window": lag_window}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="FN 成因归类（吃缓存，零推理）")
    ap.add_argument("--cache", default=str(REPO / "A_tools" / "cache" / "pingpang_val"))
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--lag-window", type=int, default=12,
                    help="额外测量：在 ±lag_window 内找最近的合格局部极大，测其相对 GT 帧偏移")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    gt_rows = [json.loads(l) for l in
               GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    cache = load_cache(Path(a.cache))
    if not cache:
        print("缓存为空——先跑 cache_detections")
        return 2

    # 先算"哪些 valid 落点被端到端命中了"（用重放器，口径与官方一致）
    from .replay_c_rules import replay
    gt_by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gt_rows:
        gt_by_v[r["video_id"]].append(r)
    for v in gt_by_v.values():
        v.sort(key=lambda x: x["frame_id"])

    causes = Counter()
    rows = []
    for vid, frames in sorted(cache.items()):
        gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
        traj = [(fid, r["x"], r["y"], r["conf"])
                for fid, r in sorted(frames.items())
                if not r.get("none") and r.get("conf", 0) >= CONF_TH]
        preds = replay(traj, MIN_GAP)
        for g in gts:
            hit = any(abs(p["frame_id"] - g["frame_id"]) <= FRAME_TOL
                      and float(np.hypot(p["x"] - g["x"], p["y"] - g["y"])) <= DIST_TOL
                      for p in preds)
            if hit:
                continue                     # TP 不分析
            d = classify(vid, g, frames, a.window)
            # 如果重放里根本没有该落点的局部极大 → 确认不是 MIN_GAP 杀的
            if d["cause"] == "MIN_GAP_KILL_or_MATCHED":
                d["cause"] = "LOCAL_MAX_BUT_NOT_EMITTED"
            causes[d["cause"]] += 1
            rows.append(d)

    print("══ FN 成因归类（A 层 vs C 层，吃缓存零推理）══════════════")
    print(f"已缓存视频 {len(cache)} 条；未命中(TP 之外)的 valid 落点 {len(rows)} 个")
    print(f"\n{'成因':<28}{'个数':>6}")
    for k, v in causes.most_common():
        print(f"{k:<28}{v:>6}")
    print("\n逐条明细：")
    for d in rows:
        print(f"  {d['video_id']} 帧 {d['gt_frame']:>4}  GT=({d['gt_xy'][0]:.0f},"
              f"{d['gt_xy'][1]:.0f})  → {d['cause']}"
              + (f"  conf={d.get('conf'):.3f}" if "conf" in d else "")
              + (f"  附近轨迹点={d.get('n_traj_pass_conf')}" if "n_traj_pass_conf" in d else ""))
        if d["cause"] == "NO_LOCAL_MAX":
            for gf in d.get("gate_fail", [])[:4]:
                print(f"        fid={gf['fid']} 局部极大={gf['local_max']} "
                      f"下落={gf['fall_px']}px 回升={gf['rise_px']}px")

    lag = measure_lag(cache, gt_by_v, CONF_TH, a.lag_window)
    print(f"\n── 局部极大相对 GT 帧的偏移分布（±{a.lag_window} 窗口，含 -1 补偿）──")
    print(f"valid GT {lag['n_gt']} 个；窗口内**找不到任何合格局部极大**的 "
          f"{lag['n_no_local_max']} 个（{lag['n_no_local_max']/max(lag['n_gt'],1):.1%}）")
    print(f"偏移直方图 {lag['offset_hist']}")
    print(f"落在 ±1 帧容差内的 {lag['n_within_tol_1']}/{lag['n_gt']} "
          f"({lag['n_within_tol_1']/max(lag['n_gt'],1):.1%})")
    if lag["n_no_local_max"] > lag["n_within_tol_1"]:
        print("  ⇒ 多数落点**根本形不成合格局部极大**：问题在检测轨迹形状，"
              "不是帧对齐；改 offset / MIN_GAP 都救不回来")
    else:
        print("  ⇒ 多数落点能形成局部极大：应优先检查帧对齐与抑制窗口")

    doc = {"cache": str(a.cache), "window": a.window, "n_fn": len(rows),
           "causes": dict(causes), "rows": rows, "lag": lag,
           "caveat": "只在已缓存视频上成立；样本 <20 时不要下结论。"}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
