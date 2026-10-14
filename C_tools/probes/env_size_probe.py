# -*- coding: utf-8 -*-
"""env 第三条候选判据：**球的成像尺寸**。

env 想表达的物理含义是"球越过了台面远端、跑远了/落到地上"。这件事在图像上最直接的
表现不是"y 是不是最低点"，而是**球变小了**（离相机远了）——而 A 的球尺寸缓存里正好有
逐帧的 `r_orig`（球的成像半径）。

本脚本量：0° 视频里
  · 真点（对上的 GT）在事件帧的 r / 该视频中位 r
  · env 删掉的点（公开集上全是误报）的同口径比值
看"变小"能不能把它们分开。
"""
from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_HERE = _Path(__file__).resolve().parent          # C_tools/probes

import json
import statistics
import sys
from pathlib import Path

REPO = _HERE.parent.parent

sys.path.insert(0, str(REPO / "C_tools"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector, kink_value           # noqa: E402

SCALE_DIR = REPO / "A_tools" / "cache" / "pingpang_val_scale"


def load_scale():
    out = {}
    for p in sorted(SCALE_DIR.glob("*.jsonl")):
        with p.open(encoding="utf-8-sig") as f:
            head = json.loads(f.readline())
            recs = [json.loads(l) for l in f if l.strip()]
        out[head["video_id"]] = {r["fid"]: r for r in recs}
    return out


SCALE = load_scale()


def radius_ratio(vid, frame):
    """事件帧的球半径 / 该视频的中位半径（缓存的 fid = 真实帧 + 1）。"""
    recs = SCALE.get(vid, {})
    rs = [r.get("r_orig") for r in recs.values() if r.get("r_orig")]
    if not rs:
        return None
    med = statistics.median(rs)
    r = recs.get(int(frame) + 1, {}).get("r_orig")
    return None if not r or not med else r / med


def is_tp(vid, e):
    for g in E.GT.get(vid, []):
        if abs(g["frame_id"] - int(e["frame_id"])) <= 1 and \
                ((g["x"] - e["x"]) ** 2 + (g["y"] - e["y"]) ** 2) ** 0.5 <= 50:
            return True
    return False


def main():
    preds = E.predict()
    base = E.load_baseline_pred()
    off = BounceDetector({"filters": {
        "reject_vx_reversal": True, "vx_reversal_min": 2.0, "zigzag": {"enabled": True},
        "by_angle": {"0": {"dx_max": 200.0, "env_span": 8, "env_kink_mult": 3.0,
                           "fold_gap_after": 3}, "45": {}, "90": {}}}})
    tp, env_deleted = [], []
    for vid in sorted(E.load_cache()):
        a = E.ANGLE[vid]
        if not str(a).startswith("0"):
            continue
        for e in preds.get(vid, []):
            if is_tp(vid, e):
                r = radius_ratio(vid, e["frame_id"])
                if r is not None:
                    tp.append((vid, int(e["frame_id"]), r))
        traj = E._traj(vid)
        ex = off.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        kept = off.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                        key=lambda e: e["frame_id"]),
                                 traj, angle=a, image_width=1920, image_height=1080)
        key_on = {(int(e["frame_id"]), round(float(e["x"]), 1)) for e in preds.get(vid, [])}
        for e in kept:
            if (int(e["frame_id"]), round(float(e["x"]), 1)) not in key_on:
                r = radius_ratio(vid, e["frame_id"])
                env_deleted.append((vid, int(e["frame_id"]), r))

    def show(name, rows):
        v = sorted(r for _, _, r in rows if r is not None)
        if not v:
            print("  %-12s 无数据" % name)
            return v
        print("  %-12s n=%2d  r/中位  最小 %.2f / 中位 %.2f / 最大 %.2f"
              % (name, len(v), v[0], v[len(v) // 2], v[-1]))
        return v

    print("0° 事件帧的「球半径 / 该视频中位半径」")
    tv = show("真点", tp)
    ev = show("env 删掉的点", env_deleted)
    print()
    for _, f, r in env_deleted:
        print("    env 删掉: f=%d  r/中位 = %s" % (f, "%.2f" % r if r else "n/a"))
    if tv and ev:
        e_ok = [r for r in (x[2] for x in env_deleted) if r is not None]
        print()
        print("判据候选：删「r/中位 < t」的点")
        for t in (0.85, 0.90, 0.95, 1.00):
            hit = sum(1 for r in e_ok if r < t)
            hurt = sum(1 for r in tv if r < t)
            print("    t=%.2f → 命中 %d/%d，误伤真点 %d/%d" % (t, hit, len(e_ok), hurt, len(tv)))


if __name__ == "__main__":
    main()
