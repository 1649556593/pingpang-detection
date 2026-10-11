"""放松官方规则的幅度门限 FALL_AMP / RISE_AMP（此前只试过收紧，从未试过放松）。

官方判据：y > prev 且 y >= next 且 (y-prev) >= 2.0 且 (y-next) >= 1.0。
这两个门限把很多"平缓的峰"挡在外面——而当检测有缺口时，相邻轨迹点可能隔好几帧，
幅度会被稀释。现在过滤器（反号显著性 / 速度连续性 / 去重）比当初强得多，
放松门限带来的额外候选也许能被清掉，而多出来的真点留下。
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
from bounce_detector import BounceDetector               # noqa: E402

CONF_TH = 0.75


def replay(recs, fall, rise, min_gap=10):
    """按自定义门限复现官方 _emit。"""
    traj, out, last = [], [], -10_000

    def emit(nf):
        nonlocal last
        for j in range(1, len(traj) - nf):
            fid, x, y, _c = traj[j]
            if fid - last < min_gap:
                continue
            py, ny = traj[j - 1][2], traj[j + 1][2]
            if y > py and y >= ny and (y - py) >= fall and (y - ny) >= rise:
                out.append({"frame_id": max(0, fid - 1), "x": x, "y": y})
                last = fid

    for r in recs:
        if not r.get("none") and float(r.get("conf", 0.0)) >= CONF_TH:
            traj.append((int(r["fid"]), float(r["x"]), float(r["y"]), float(r["conf"])))
        emit(2)
    emit(1)
    return out


def evaluate(cache, gt, angle_of, det, fall, rise, min_gap=10, videos=None):
    per = {}
    for vid in sorted(cache):
        if videos is not None and vid not in videos:
            continue
        a = angle_of[vid]
        recs = cache[vid]["recs"]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= CONF_TH]
        base = replay(recs, fall, rise, min_gap)
        ex = det.extra_events(traj, base, angle=a, image_height=1080)
        merged = sorted(base + list(ex), key=lambda e: e["frame_id"])
        final = det.filter_events(merged, traj, angle=a, image_width=1920)
        t = match_count(final, gt.get(vid, []))
        d = per.setdefault(a, {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t; d["fp"] += len(final) - t; d["fn"] += len(gt.get(vid, [])) - t
    tp = sum(d["tp"] for d in per.values()); fp = sum(d["fp"] for d in per.values())
    fn = sum(d["fn"] for d in per.values())
    return tp, fp, fn, prf(tp, fp, fn)[2], 25 * sum(
        prf(d["tp"], d["fp"], d["fn"])[2] for d in per.values()), per


def main() -> int:
    _d, gt, angle_of = build()
    cache = load_cache()
    det = BounceDetector()
    fall_grid = [2.0, 1.5, 1.0, 0.5, 0.2]
    rise_grid = [1.0, 0.5, 0.2, 0.0]
    print("放松官方幅度门限（其余配置固定为现定稿）")
    print(f"{'fall':>6}{'rise':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'F1':>9}{'精度分':>9}")
    rows = []
    for f, r in itertools.product(fall_grid, rise_grid):
        tp, fp, fn, f1, sc, per = evaluate(cache, gt, angle_of, det, f, r)
        rows.append((sc, f, r, tp, fp, fn, f1, per))
        print(f"{f:>6.1f}{r:>6.1f}{tp:>5}{fp:>5}{fn:>5}{f1:>9.4f}{sc:>9.2f}")
    rows.sort(key=lambda x: -x[0])
    print(f"\n最优：fall={rows[0][1]} rise={rows[0][2]} → 分数 {rows[0][0]:.2f} "
          f"(TP{rows[0][3]} FP{rows[0][4]} FN{rows[0][5]})")
    d = rows[0][7]
    print("  分视角: " + "  ".join(
        f"{a}={prf(x['tp'],x['fp'],x['fn'])[2]:.4f}" for a, x in sorted(d.items())))
    print(f"  对照：官方默认(2.0/1.0) 分数 "
          f"{[x[0] for x in rows if x[1]==2.0 and x[2]==1.0][0]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
