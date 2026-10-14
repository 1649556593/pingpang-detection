# -*- coding: utf-8 -*-
"""`reject_vx_reversal` 的 vx 可分性探针（2026-10-14 晚）。

背景
----
公开集 0° 只剩 2 个漏报，其中 `v000001 f58`（真 GT、全视频最强折变 42.47）
被 `reject_vx_reversal` 删掉。规则语义（`bounce_detector.py:654-658`）：

    vx_b = 拐点前 2 帧的水平速度（帧号差做分母）
    vx_a = 拐点后 2 帧的水平速度
    if vx_b * vx_a < 0 and min(|vx_b|, |vx_a|) >= vx_min:   continue   # 删

物理动机：球撞**球拍**会反转水平速度方向；球撞**台面**主要反转垂直速度。
但 0° 视角球主要沿深度方向走，|vx| 天然很小 ⇒ 这条容易误伤真落点。

已知（旧探针 `rev_diag.py`）：这条规则删掉的 27 个事件里 3 真 24 假，
而**折变值分不开**（假的 691/240/202/105 比真的 18.6/24.6/49.4 还大）。

本脚本回答一个没查过的问题：**vx 本身能不能分开？**
若能（真点的 min(|vx|) 系统性小于假点），只要把 `vx_reversal_min` 调到两者之间
就能 3 真全留、24 假全删 ⇒ 免费 +3 TP。

用法：D:\\python\\python.exe C_tools\\probes\\rev_vx_probe.py
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402
from bounce_detector import BounceDetector, kink_value  # noqa: E402


def is_real(vid, e) -> bool:
    """±1 帧 / 50px 一对一（这里只看"有没有对上"，不介意多对一）"""
    for g in eval_off.GT.get(vid, []):
        if abs(int(e["frame_id"]) - int(g["frame_id"])) <= 1:
            if math.hypot(float(e["x"]) - float(g["x"]),
                          float(e["y"]) - float(g["y"])) <= 50:
                return True
    return False


def main() -> int:
    cache = eval_off.load_cache()
    base = eval_off.load_baseline_pred()
    det = BounceDetector(None)
    filt = det.cfg["filters"]
    vx_min = float(filt.get("vx_reversal_min") or 0.0)
    shift = int(det.cfg["frame_offset"])
    print("vx_reversal_min = %.2f, frame_offset = %d" % (vx_min, shift))

    rows = []
    for vid in sorted(cache):
        angle = eval_off.ANGLE[vid]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det.extra_events(traj, base.get(vid, []), angle=angle, image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(ex), key=lambda e: e["frame_id"])
        idx = {t[0]: i for i, t in enumerate(traj)}
        for e in merged:
            k = idx.get(int(e["frame_id"]) - shift)
            if k is None or not (k >= 2 and k + 2 < len(traj)):
                continue
            dt_b = max(1.0, traj[k][0] - traj[k - 2][0])
            dt_a = max(1.0, traj[k + 2][0] - traj[k][0])
            vx_b = (traj[k][1] - traj[k - 2][1]) / dt_b
            vx_a = (traj[k + 2][1] - traj[k][1]) / dt_a
            if not (vx_b * vx_a < 0):
                continue
            mn = min(abs(vx_b), abs(vx_a))
            if mn < vx_min:
                continue                      # 规则不触发 ⇒ 这个点不会被 rev 删
            rows.append({
                "vid": vid, "fid": int(e["frame_id"]), "angle": angle,
                "kink": abs(kink_value(traj, k)),
                "vx_b": vx_b, "vx_a": vx_a, "vx_min_abs": mn,
                "ratio": max(abs(vx_b), abs(vx_a)) / max(1e-9, mn),
                "real": is_real(vid, e),
            })

    real = [r for r in rows if r["real"]]
    fake = [r for r in rows if not r["real"]]
    print()
    print("被 rev 删掉的事件 %d 个（真 %d / 假 %d）" % (len(rows), len(real), len(fake)))
    by_angle = collections.Counter((r["angle"], r["real"]) for r in rows)
    for a in ("0度", "45度", "90度"):
        print("  %-4s 真 %d / 假 %d" % (a, by_angle[(a, True)], by_angle[(a, False)]))

    def show(name, key):
        if not rows:
            return
        rs = sorted(r[key] for r in real)
        fs = sorted(r[key] for r in fake)
        print()
        print("== %s ==" % name)
        print("  真点: %s" % (" ".join("%.2f" % v for v in rs) or "（无）"))
        print("  假点: %s" % (" ".join("%.2f" % v for v in fs) or "（无）"))
        if rs and fs:
            lo, hi = min(fs), max(rs)
            edge = "可分" if hi < lo else "重叠"
            print("  真最大值 %.2f  vs  假最小值 %.2f  ⇒ %s" % (hi, lo, edge))

    show("min(|vx_b|,|vx_a|)", "vx_min_abs")
    show("|vx_a|/|vx_b| 比值", "ratio")
    show("\\|kink\\|", "kink")

    print()
    print("== 逐事件（真点在前）==")
    for r in sorted(rows, key=lambda r: (not r["real"], r["vx_min_abs"])):
        print("  %-4s %-9s f%-4d kink=%7.2f vx_b=%+8.2f vx_a=%+9.2f min=%7.2f ratio=%7.2f %s"
              % (r["angle"], r["vid"], r["fid"], r["kink"],
                 r["vx_b"], r["vx_a"], r["vx_min_abs"], r["ratio"],
                 "真" if r["real"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
