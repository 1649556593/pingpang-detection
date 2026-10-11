"""把某个视角的最终预测逐条列出（含 TP/FP 标记与特征），用于人工找规律。

用法：python tools/c_angle_list.py --angle 45度
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_conf_filter import build, match_count           # noqa: E402
from c_replay import load_baseline_pred, load_cache     # noqa: E402
from bounce_detector import BounceDetector, kink_value  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", required=True)
    ap.add_argument("--only-fp", action="store_true")
    args = ap.parse_args()

    _d, gt, angle_of = build()
    cache, base = load_cache(), load_baseline_pred()
    det = BounceDetector()

    print(f"{'video':<9}{'帧':>5}{'源':>6}{'x':>7}{'y':>6}{'conf':>7}{'akink':>7}"
          f"{'spd':>7}{'vxb':>7}{'vxa':>7}{'env':>6}{'判定':>5}")
    ntp = nfp = 0
    for vid in sorted(cache):
        if angle_of[vid] != args.angle:
            continue
        recs = cache[vid]["recs"]
        byfid = {r["fid"]: r for r in recs if not r.get("none")}
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        idx = {t[0]: i for i, t in enumerate(traj)}
        ys = [t[2] for t in traj]
        ex = det.extra_events(traj, base.get(vid, []), angle=args.angle, image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        final = det.filter_events(merged, traj, angle=args.angle, image_width=1920)
        # 逐条判 TP/FP（一对一）
        gts = gt.get(vid, [])
        used = set()
        labels = []
        for e in final:
            hit = False
            for j, g in enumerate(gts):
                if j in used:
                    continue
                if abs(e["frame_id"] - g["frame_id"]) <= 1 and \
                   np.hypot(e["x"] - g["x"], e["y"] - g["y"]) <= 50:
                    used.add(j); hit = True; break
            labels.append(hit)
        for e, hit in zip(final, labels):
            k = idx.get(e["frame_id"] + 1)
            vxb = vxa = ak = spd = float("nan")
            env = float("nan")
            if k is not None and 1 <= k < len(traj) - 1:
                ak = abs(kink_value(traj, k))
                dt = max(1.0, traj[k + 1][0] - traj[k - 1][0])
                spd = float(np.hypot(traj[k + 1][1] - traj[k - 1][1],
                                     traj[k + 1][2] - traj[k - 1][2]) / dt)
            if k is not None and k >= 2 and k + 2 < len(traj):
                dtb = max(1.0, traj[k][0] - traj[k - 2][0])
                dta = max(1.0, traj[k + 2][0] - traj[k][0])
                vxb = (traj[k][1] - traj[k - 2][1]) / dtb
                vxa = (traj[k + 2][1] - traj[k][1]) / dta
            if k is not None:
                lo, hi = max(0, k - 12), min(len(traj), k + 13)
                env = float(max(t[2] for t in traj[lo:hi]) - e["y"])
            if hit:
                ntp += 1
            else:
                nfp += 1
            if args.only_fp and hit:
                continue
            src = "base" if any(e is b for b in base.get(vid, [])) else "extra"
            # y 在全视频轨迹里的百分位（越高=越靠画面下方）
            pct = 100.0 * float(np.mean([v <= e["y"] for v in ys])) if ys else float("nan")
            print(f"{vid:<9}{e['frame_id']:>5}{src:>6}{e['x']:>7.0f}{e['y']:>6.0f}"
                  f"{(byfid.get(e['frame_id']+1) or {}).get('conf', float('nan')):>7.3f}"
                  f"{ak:>7.1f}{spd:>7.1f}{vxb:>7.1f}{vxa:>7.1f}{env:>6.0f}"
                  f"{'TP' if hit else 'FP':>5}   y百分位{pct:.0f}")
    print(f"\n合计 TP {ntp}  FP {nfp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
