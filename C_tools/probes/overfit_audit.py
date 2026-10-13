"""过拟合审计：
1) 每条规则"只影响哪个视频、影响几个点"——证明它的证据量
2) 留一法**重调**：留出 1 条，用其余 14 条重新挑那几个"窗口窄"的参数，再评留出那条
   → 这才是对隐藏集的诚实估计
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import sys
from pathlib import Path

import numpy as np

REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO / "C_tools"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

import eval_off as E                                    # noqa: E402
from c_replay import load_baseline_pred, load_cache      # noqa: E402
from bounce_detector import BounceDetector               # noqa: E402

CACHE = load_cache()
BASE = load_baseline_pred()
ALLV = sorted(CACHE)


def preds_for(cfg=None, vids=None):
    """复刻 solution.py 的完整收尾（含球台框边距）。"""
    det = BounceDetector(cfg)
    out = {}
    for vid in (vids or ALLV):
        a = E.ANGLE[vid]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in CACHE[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det.extra_events(traj, BASE.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=a, image_width=1920)
        boxes = E.BOXES[vid]["boxes"]
        by = {p[0]: i for i, p in enumerate(traj)}
        final = []
        for e in kept:
            fid = int(e["frame_id"])
            j = by.get(fid + 1)
            if j is not None and 0 < j < len(traj) - 1:
                prev, cur, nxt = traj[j - 1], traj[j], traj[j + 1]
                ga = nxt[0] - cur[0]
                if ga > 1:
                    sb = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / (cur[0] - prev[0])
                    sa = math.hypot(nxt[1] - cur[1], nxt[2] - cur[2]) / ga
                    if min(sb, sa) > 0.5 and max(sb, sa) / min(sb, sa) > 4.0:
                        continue
            b = boxes[fid] if 0 <= fid < len(boxes) else None
            if b is not None and not (b[0] - 50 <= e["x"] <= b[2]
                                      and b[1] - 50 <= e["y"] <= b[3]):
                continue
            final.append({"frame_id": fid, "x": e["x"], "y": e["y"]})
        out[vid] = final
    return out


def score(vids, cfg=None):
    r = E.evaluate(preds=preds_for(cfg, vids))
    return r["score"]


def stats(vids, cfg=None):
    return E.evaluate(preds=preds_for(cfg, vids))


BASE_CFG = {"kink_min0": 7.5, "env_kink_mult": 3.0, "fold_gap_after": 3,
            "speed_cap_frac": 0.13, "max_fold_gap": 8, "dedup": True}


def build_cfg(knobs):
    by0 = {"dx_max": 200.0, "env_max": 5.0, "env_span": 8,
           "env_kink_mult": knobs["env_kink_mult"], "fold_gap_after": knobs["fold_gap_after"]}
    return {
        "kink_min": 5.0,
        "kink_min_by_angle": {"0": knobs["kink_min0"]},
        "speed_cap_frac": knobs["speed_cap_frac"],
        "max_fold_gap": knobs["max_fold_gap"],
        "dedup_keep_late": {"enabled": knobs["dedup"], "dt": 2, "dist": 100.0},
        "filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                    "by_angle": {"0": by0, "45": {}, "90": {}}},
    }


GRID = {
    "kink_min0": [5.0, 6.0, 7.0, 7.5, 8.0, 9.0],
    "env_kink_mult": [0.0, 1.5, 2.0, 2.5, 3.0, 4.0],
    "fold_gap_after": [0, 3, 5, 8],
    "speed_cap_frac": [0.0, 0.08, 0.11, 0.13, 0.18, 0.25],
    "max_fold_gap": [0, 6, 8, 10, 15],
    "dedup": [False, True],
}


def main() -> int:
    full = build_cfg(BASE_CFG)
    r = stats(ALLV, full)
    print(f"全量 15 条（现行配置）：score={r['score']:.3f}  "
          f"TP/FP/FN={r['total']['tp']}/{r['total']['fp']}/{r['total']['fn']}")

    # ---- 1) 每条规则影响到哪些视频、几个点 ----
    print("\n=== 1) 逐条规则的影响面（关掉它，逐个视频看变化）===")
    toggles = {
        "kink_min_by_angle(0°=7.5)": {"kink_min_by_angle": {}},
        "env_kink_mult=3.0": {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                                          "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0,
                                                             "env_span": 8, "env_kink_mult": 0.0,
                                                             "fold_gap_after": 3}, "45": {}, "90": {}}}},
        "fold_gap_after(0°)=3": {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                                             "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0,
                                                                "env_span": 8, "env_kink_mult": 3.0,
                                                                "fold_gap_after": 0}, "45": {}, "90": {}}}},
        "speed_cap_frac=0.13": {"speed_cap_frac": 0.0},
        "max_fold_gap=8": {"max_fold_gap": 0},
        "dedup_keep_late": {"dedup_keep_late": {"enabled": False}},
    }
    for name, off in toggles.items():
        cfg_off = {**full}
        for k, v in off.items():
            if k == "filters":
                cfg_off["filters"] = v
            else:
                cfg_off[k] = v
        on = preds_for(full)
        of = preds_for(cfg_off)
        touched = []
        for vid in ALLV:
            a = {(e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in on[vid]}
            b = {(e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in of[vid]}
            if a != b:
                touched.append((vid, len(a), len(b), len(a - b), len(b - a)))
        print(f"  {name:<26} 只影响 {len(touched)} 条视频：", touched)

    # ---- 2) 留一法**重调** ----
    print("\n=== 2) 留一法重调（每次留出 1 条，用其余 14 条重新挑 6 个参数）===")
    total_honest = 0.0
    picks: dict = {}
    for hold in ALLV:
        tr = [v for v in ALLV if v != hold]
        cur = dict(BASE_CFG)
        for knob in GRID:
            best, best_v = None, cur[knob]
            for val in GRID[knob]:
                trial = dict(cur)
                trial[knob] = val
                s = score(tr, build_cfg(trial))
                if best is None or s > best + 1e-9:
                    best, best_v = s, val
            cur[knob] = best_v
            picks.setdefault(knob, {}).setdefault(best_v, 0)
            picks[knob][best_v] += 1
        honest = E.evaluate(preds=preds_for(build_cfg(cur), [hold]))["score"]
        total_honest += honest
    print(f"  各参数在 15 折里被选中的分布：")
    for k, v in picks.items():
        print(f"     {k:<16} {v}")
    print(f"  留出条合计（诚实估计，按 15 条相加）：{total_honest:.2f}")
    ins = sum(E.evaluate(preds=preds_for(full, [v]))["score"] for v in ALLV)
    print(f"  同样 15 条的 样本内 合计：          {ins:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
