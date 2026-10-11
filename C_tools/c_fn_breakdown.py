"""剩余漏检（FN）成因拆解：是被我们自己的过滤器删了，还是根本没报出来？

分类：
  NO_DETECT   该 GT 帧附近（±1）检测缓存里没有点 ⇒ C 无能为力（属 A）
  FILTERED_*  我们报出来过，但被某条后置规则删掉了（rev/dx/env）
  LOST_GAP    过滤器未触及，但最终预测里没有 ⇒ 补丁没生成候选（拐折不成立/被 MIN_GAP 挤掉）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_conf_filter import build, match_count       # noqa: E402
from c_replay import load_baseline_pred, load_cache  # noqa: E402
from bounce_detector import BounceDetector         # noqa: E402

A0 = "\u0030\u5ea6"


def main() -> int:
    _d, gt, angle_of = build()
    cache, base = load_cache(), load_baseline_pred()
    det = BounceDetector()
    tally = {}
    rows = []
    for vid in sorted(cache):
        a = angle_of[vid]
        recs = cache[vid]["recs"]
        byfid = {r["fid"]: r for r in recs if not r.get("none")}
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        idx = {t[0]: i for i, t in enumerate(traj)}
        ex = det.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        final = det.filter_events(merged, traj, angle=a, image_width=1920)
        t = match_count(final, gt.get(vid, []))
        if t == len(gt.get(vid, [])):
            continue
        # 找出未匹配的 GT
        fkeys = {(e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in final}
        for g in gt.get(vid, []):
            near_final = [e for e in final if abs(e["frame_id"] - g["frame_id"]) <= 1
                          and np.hypot(e["x"] - g["x"], e["y"] - g["y"]) <= 50]
            if near_final:
                continue                     # 已命中
            # 分类
            near_merged = [e for e in merged if abs(e["frame_id"] - g["frame_id"]) <= 1
                           and np.hypot(e["x"] - g["x"], e["y"] - g["y"]) <= 50]
            det_near = any(abs(r["fid"] - 1 - g["frame_id"]) <= 1 for r in recs if not r.get("none"))
            if near_merged:
                why = "FILTERED"
            elif not det_near:
                why = "NO_DETECT"
            else:
                why = "LOST_GAP"
            tally[(a, why)] = tally.get((a, why), 0) + 1
            rows.append((vid, a, g["frame_id"], why))

    print("剩余漏检成因（按视角）：")
    angles = sorted({k[0] for k in tally})
    whys = ["NO_DETECT", "FILTERED", "LOST_GAP"]
    print(f"{'视角':<8}" + "".join(f"{w:>12}" for w in whys) + f"{'合计':>8}")
    for a in angles:
        tot = sum(tally.get((a, w), 0) for w in whys)
        print(f"{a:<8}" + "".join(f"{tally.get((a,w),0):>12}" for w in whys) + f"{tot:>8}")
    print(f"{'全部':<8}" + "".join(f"{sum(tally.get((a,w),0) for a in angles):>12}" for w in whys)
          + f"{sum(tally.values()):>8}")
    print("\n明细：")
    for r in rows:
        print(f"  {r[0]} {r[1]} 帧{r[2]:>4}  {r[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
