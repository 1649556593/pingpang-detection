"""结构性候选：把"过滤器"的作用单位从**点**改成**事件**。

同一次触台经常被两个来源各报一次（官方规则 + 补丁），两者只差 1~2 帧、几十像素。
现在的流程是：先把官方点过一遍过滤器（删掉它），补丁的孪生点却留了下来 ——
于是同一个物理事件，一个被删、一个被保留。

一致性规则：**过滤器删掉某个点后，与它互为孪生（Δ帧≤2 且 ≤100px）的点也一并删掉。**
"""
from __future__ import annotations
from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = _HERE.parent.parent
sys.path.insert(0, str(REPO / "C_tools"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

import eval_off as E                                       # noqa: E402
from c_replay import load_baseline_pred, load_cache         # noqa: E402
from bounce_detector import BounceDetector, _g, kink_value, _drop_table_outliers   # noqa: E402

CACHE = load_cache()
BASE = load_baseline_pred()
ALLV = sorted(CACHE)


def filter_events_twin(det, events, traj, angle, image_width=1920, dt=2, dist=100.0):
    """先按模块的原规则过滤；再对"被删点"的孪生点做一次一致性删除。"""
    ev = list(events)
    kept = det.filter_events(ev, traj, angle=angle, image_width=image_width)
    ks = {(int(_g(e, "frame_id")), round(float(_g(e, "x")), 3), round(float(_g(e, "y")), 3))
          for e in kept}
    dropped = [e for e in ev
               if (int(_g(e, "frame_id")), round(float(_g(e, "x")), 3), round(float(_g(e, "y")), 3))
               not in ks]
    if not dropped:
        return kept
    out = []
    for e in kept:
        f0, x0, y0 = float(_g(e, "frame_id")), float(_g(e, "x")), float(_g(e, "y"))
        if any(abs(float(_g(d, "frame_id")) - f0) <= dt
               and math.hypot(float(_g(d, "x")) - x0, float(_g(d, "y")) - y0) <= dist
               for d in dropped):
            continue
        out.append(e)
    return out


def preds_for(cfg=None, vids=None, twin=False):
    det = BounceDetector(cfg)
    out = {}
    for vid in (vids or ALLV):
        a = E.ANGLE[vid]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in CACHE[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det.extra_events(traj, BASE.get(vid, []), angle=a, image_height=1080)
        merged = sorted(list(BASE.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        kept = (filter_events_twin(det, merged, traj, a) if twin
                else det.filter_events(merged, traj, angle=a, image_width=1920))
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


def main() -> int:
    r0 = E.evaluate(preds=preds_for(twin=False))
    r1 = E.evaluate(preds=preds_for(twin=True))
    print(f"现行           : {r0['score']:.3f}  {r0['total']}")
    print(f"+ 孪生一致性   : {r1['score']:.3f}  {r1['total']}")
    print("\n影响面（逐视频）：")
    p0, p1 = preds_for(), preds_for(twin=True)
    n = 0
    for vid in ALLV:
        a = {(e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in p0[vid]}
        b = {(e["frame_id"], round(e["x"], 3), round(e["y"], 3)) for e in p1[vid]}
        if a != b:
            n += 1
            print(f"   {E.ANGLE[vid]} {vid}: 少了 {sorted(b - a) if False else sorted(a - b)}")
    print(f"   ⇒ 影响 {n} 条视频")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
