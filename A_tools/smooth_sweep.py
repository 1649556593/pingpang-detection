"""检测后处理对照实验：质心时间平滑（吃缓存，零推理，一次只动一个变量）。

═══════════════════════════════════════════════════════════════════════════════
为什么做这个实验（依据链，每一环都有实测支撑）
═══════════════════════════════════════════════════════════════════════════════
1. `eval_at_gt.py`：GT 落点帧处**检测可用率 95.2%**、坐标中位 10px（容差 50px）
   ⇒ A 层"看不见球"不是主因。
2. `replay_c_rules.py --verify`：重放 `solution.py` 规则与官方产物 **15/15 逐条一致**，
   且全量缓存上 F1=0.6100 与 `eval_local_cpu.json` 完全吻合 ⇒ 口径可信。
3. `replay_c_rules` 扫描：`MIN_GAP=10` 与 `frame_offset=-1` **都已是最优**
   （放宽 MIN_GAP→TP 只多 2 个却多 23 个 FP；offset 改 0 或 -2 都显著变差）
   ⇒ **不是口径参数的问题，不能再调它们**。
4. `diag_fn.py`：31 个 FN 里 **22 个是 NO_LOCAL_MAX** —— 有轨迹点，但 y 的
   "下落→回升"局部极大**形不成**。而 y 的逐帧跳动量级是 ±20~55px，
   远大于门控要求的 FALL_AMP=2px / RISE_AMP=1px ⇒ **噪声正在淹没触台信号**。

于是唯一有依据的假设：**质心抖动是主因，做时间平滑应当能救回局部极大**。
本脚本就是对这个假设做单变量对照（平滑窗口 k ∈ {1,3,5,7}，k=1 即现状基线）。

⚠ 重要边界：
  · 平滑后的 x/y 仍是**同一套** `solution._emit` 规则判定，只改输入序列，
    **不引入新算法**，因此这是一个"改前 vs 改后"的干净对照；
  · 全部基于缓存重放，**不占 GPU、不解码视频**；
  · 结论只在公开验证集上成立；测试集不可见，不得外推为官方分。

用法：
    .venv\\Scripts\\python -m A_tools.smooth_sweep --cache A_tools/cache/pingpang_val
    .venv\\Scripts\\python -m A_tools.smooth_sweep --windows 1,3,5,7,9 ^
        --json A_tools/out/smooth_sweep.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"

from .replay_c_rules import (CONF_TH, MIN_GAP_OFFICIAL, load_cache, match_counts,
                             replay)


def smooth_traj(traj: list[tuple[int, float, float, float]], k: int
                ) -> list[tuple[int, float, float, float]]:
    """对轨迹的 x/y 做**居中滑动平均**（窗口 k，k=1 恒等）。

    为什么居中而不是因果（只用过去帧）：
        离线对照实验可以用未来帧；若最终要上线上，因果平滑只需把窗口改成
        "过去 k 帧"并接受 k/2 帧额外滞后，代价可算（见输出里的 lag 提示）。
        本实验先回答"平滑这件事有没有用"，再谈实现形态。
    ⚠ frame_id 与 conf **不平滑**：帧号平滑会破坏帧对齐口径，conf 平滑会
       改变 CONF_TH 的语义，两者都会让"单变量"不成立。
    """
    if k <= 1 or len(traj) < 2:
        return traj
    half = k // 2
    xs = np.array([t[1] for t in traj], dtype=np.float64)
    ys = np.array([t[2] for t in traj], dtype=np.float64)
    n = len(traj)
    sx = np.empty(n); sy = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        sx[i] = xs[lo:hi].mean()
        sy[i] = ys[lo:hi].mean()
    return [(traj[i][0], float(sx[i]), float(sy[i]), traj[i][3]) for i in range(n)]


def run(cache: dict, gt_by_v: dict, windows: list[int],
        min_gap: int = MIN_GAP_OFFICIAL) -> list[dict]:
    out = []
    for k in windows:
        TP = FP = FN = 0
        n_pred = 0
        per_v = []
        for vid, frames in sorted(cache.items()):
            gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
            traj = [(fid, r["x"], r["y"], r["conf"])
                    for fid, r in sorted(frames.items())
                    if not r.get("none") and r.get("conf", 0) >= CONF_TH]
            preds = replay(smooth_traj(traj, k), min_gap)
            tp, fp, fn = match_counts(preds, gts)
            TP += tp; FP += fp; FN += fn
            n_pred += len(preds)
            per_v.append({"video_id": vid, "tp": tp, "fp": fp, "fn": fn,
                          "n_pred": len(preds)})
        prec = TP / (TP + FP) if TP + FP else 0.0
        rec = TP / (TP + FN) if TP + FN else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append({"smooth_k": k, "min_gap": min_gap, "tp": TP, "fp": FP, "fn": FN,
                    "n_pred": n_pred,
                    "precision": round(prec, 4), "recall": round(rec, 4),
                    "f1": round(f1, 4), "per_video": per_v})
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="质心时间平滑对照实验（吃缓存，零推理）")
    ap.add_argument("--cache", default=str(REPO / "A_tools" / "cache" / "pingpang_val"))
    ap.add_argument("--windows", default="1,3,5,7,9")
    ap.add_argument("--min-gaps", default=str(MIN_GAP_OFFICIAL),
                    help="可给多个，如 10,8,6（平滑后也许能安全收紧）")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    gt_rows = [json.loads(l) for l in
               GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt_by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gt_rows:
        gt_by_v[r["video_id"]].append(r)
    for v in gt_by_v.values():
        v.sort(key=lambda x: x["frame_id"])

    cache = load_cache(Path(a.cache))
    if not cache:
        print("缓存为空——先跑 cache_detections")
        return 2

    wins = [int(x) for x in a.windows.split(",") if x.strip()]
    gaps = [int(x) for x in a.min_gaps.split(",") if x.strip()]

    print("══ 质心时间平滑对照（吃缓存，零推理；一次只动一个变量）══════════")
    print(f"已缓存视频 {len(cache)} 条；口径 ±1 帧 / 50px / Hungarian")
    all_results = {}
    for mg in gaps:
        res = run(cache, gt_by_v, wins, mg)
        all_results[f"min_gap={mg}"] = res
        print(f"\n── MIN_GAP = {mg} ──")
        print(f"{'平滑窗口k':>10}{'TP':>6}{'FP':>6}{'FN':>6}{'pred':>6}"
              f"{'P':>9}{'R':>9}{'F1':>9}")
        for r in res:
            mark = "  ← 现状基线" if (r["smooth_k"] == 1 and mg == MIN_GAP_OFFICIAL) else ""
            print(f"{r['smooth_k']:>10}{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}"
                  f"{r['n_pred']:>6}{r['precision']:>9.4f}{r['recall']:>9.4f}"
                  f"{r['f1']:>9.4f}{mark}")

    base = next((r for r in all_results[f"min_gap={MIN_GAP_OFFICIAL}"]
                 if r["smooth_k"] == 1), None)
    best = max(all_results[f"min_gap={MIN_GAP_OFFICIAL}"], key=lambda r: r["f1"])
    if base and best:
        print(f"\n基线 F1={base['f1']:.4f}（TP={base['tp']}）→ "
              f"最优 F1={best['f1']:.4f}（k={best['smooth_k']}, TP={best['tp']}）"
              f"，ΔF1={best['f1'] - base['f1']:+.4f}")
        if best["f1"] <= base["f1"]:
            print("⇒ 平滑**没有带来提升**：这个假设被证伪，不要据此改 solution.py")
        else:
            print("⇒ 平滑有效：可作为 solution.py 的单变量改动候选（需在云上复核端到端）")

    doc = {"cache": str(a.cache), "windows": wins, "min_gaps": gaps,
           "results": all_results,
           "caveat": "公开验证集上的离线重放；测试集不可见，不得外推为官方分。"}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
