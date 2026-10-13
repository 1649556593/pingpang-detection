"""稳健性调参：不追求"本机最高分"，而追求"坐标有小扰动时最不掉的配置"。

背景：官方评测跑 GPU+TensorRT（fp16），本机是 CPU fp32，坐标会有未知的小差异。
云端实例暂时开不起来，所以改为**主动对冲**：
给缓存坐标注入噪声 σ，比较各候选阈值配置在多个噪声水平下的平均/最差得分，
选最稳的那个 —— 也就是"平台区中心"而不是"最高点"。

用法：python tools/c_robust_tune.py
"""

from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_conf_filter import build, match_count, prf        # noqa: E402
from c_replay import load_baseline_pred, load_cache       # noqa: E402
from bounce_detector import BounceDetector, _speed_ratio  # noqa: E402

# 官方规则的复现（带可调门限）
from c_gate import replay                                 # noqa: E402

SIGMAS = [0.0, 0.3, 0.5, 1.0, 2.0]
TRIALS = 3


def run_once(cache, base_pred, gt, angle_of, det, rng, sigma):
    per = {}
    for vid in sorted(cache):
        a = angle_of[vid]
        recs = []
        for r in cache[vid]["recs"]:
            if r.get("none"):
                recs.append(r); continue
            r2 = dict(r)
            if sigma > 0:
                r2["x"] = float(r["x"]) + rng.normal(0, sigma)
                r2["y"] = float(r["y"]) + rng.normal(0, sigma)
            recs.append(r2)
        # 官方规则也在扰动后的缓存上重放（与端到端一致）
        baseline = replay(recs, 2.0, 1.0)
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det.extra_events(traj, baseline, angle=a, image_height=1080)
        merged = sorted(list(baseline) + list(ex), key=lambda e: e["frame_id"])
        final = det.filter_events(merged, traj, angle=a, image_width=1920)
        t = match_count(final, gt.get(vid, []))
        d = per.setdefault(re.findall(r"\d+", a)[0], {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t; d["fp"] += len(final) - t; d["fn"] += len(gt.get(vid, [])) - t
    return 25 * sum(prf(d["tp"], d["fp"], d["fn"])[2] for d in per.values())


def evaluate_config(cache, base_pred, gt, angle_of, cfg, sigmas=SIGMAS, trials=TRIALS):
    det = BounceDetector(cfg)
    out = {}
    for s in sigmas:
        vals = []
        for t in range(trials if s > 0 else 1):
            rng = np.random.default_rng(7000 + t)
            vals.append(run_once(cache, base_pred, gt, angle_of, det, rng, s))
        out[s] = (float(np.mean(vals)), float(np.min(vals)))
    return out


def main() -> int:
    _d, gt, angle_of = build()
    cache, base_pred = load_cache(), load_baseline_pred()

    print("候选配置在多个噪声水平下的得分（每格 = 平均分）")
    print(f"{'配置':<34}" + "".join(f"{'σ=' + str(s):>10}" for s in SIGMAS) + f"{'最差':>9}")
    cands = []
    for k0 in (4.0, 5.0, 6.0, 7.0):
        cfg = {"kink_threshold_by_angle": {"0": k0, "45": 18.0, "90": 16.0}}
        res = evaluate_config(cache, base_pred, gt, angle_of, cfg)
        cands.append((f"0° K={k0}", res))
    # 顺带看 45°/90° 的 K 是否稳健
    for k45 in (16.0, 18.0, 20.0):
        cfg = {"kink_threshold_by_angle": {"0": 5.0, "45": k45, "90": 16.0}}
        res = evaluate_config(cache, base_pred, gt, angle_of, cfg)
        cands.append((f"K0=5, 45°K={k45}", res))
    for k90 in (14.0, 16.0, 18.0):
        cfg = {"kink_threshold_by_angle": {"0": 5.0, "45": 18.0, "90": k90}}
        res = evaluate_config(cache, base_pred, gt, angle_of, cfg)
        cands.append((f"K0=5, 90°K={k90}", res))

    best = None
    for name, res in cands:
        worst = min(v[1] for v in res.values())
        mean_all = float(np.mean([v[0] for v in res.values()]))
        print(f"{name:<34}" + "".join(f"{res[s][0]:>10.2f}" for s in SIGMAS) + f"{worst:>9.2f}")
        if best is None or mean_all > best[0]:
            best = (mean_all, worst, name)
    print(f"\n按『各噪声水平平均分』最优：{best[2]}（平均 {best[0]:.2f}，最差 {best[1]:.2f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
