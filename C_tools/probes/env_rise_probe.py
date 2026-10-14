# -*- coding: utf-8 -*-
"""env 规则能不能加一条"触台后球必须回升"的物理条件？——**否**，本脚本是证据。

背景：A 在 720p 训练集上发现 env 规则的前提不成立——
train_01_002 的 f41 是真 GT 点、折变全视频最强（31.43），却恰好是 ±8 帧里的图像最低点，
被 env 当成"落地/出界"删掉了。于是想给它加一条物理条件：
**真触台后球会回升（离台），出界不会**——如果成立，就能把 f41 这类真点救回来。

实测（公开验证集）：env 当前删掉 4 个点，**全部是误报、真点 0 个**；而这 4 个误报
后面的球**同样回升**（回升量 -230.9 / -72.0 / -36.8 / -29.1 px）。
⇒ "回升"这个特征**分不开**真触台与这批误报，该想法作废。

结论：env 规则的前提是**机位相关**的，公开集上它净赚（删 4 个误报、0 个真点），
但在另一套机位（A 的 720p 训练集）上会删真点。本地没有能分开两者的信号，
所以它只能靠"有真实落点 GT 的数据"来判定取舍——属于 A/D 待办，不是本地调参能解决的。

Run:  D:\\python\\python.exe C_tools\\probes\\env_rise_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector, kink_value           # noqa: E402

N_AFTER = 8


def hit_gt(vid, e):
    for g in E.GT.get(vid, []):
        if abs(g["frame_id"] - int(e["frame_id"])) <= 1 and \
                ((g["x"] - e["x"]) ** 2 + (g["y"] - e["y"]) ** 2) ** 0.5 <= 50:
            return True
    return False


def main() -> int:
    cache = E.load_cache()
    base = E.load_baseline_pred()
    on = BounceDetector()
    off = BounceDetector({"filters": {
        "reject_vx_reversal": True, "vx_reversal_min": 2.0,
        "zigzag": {"enabled": True},
        "by_angle": {"0": {"dx_max": 200.0, "env_span": 8, "env_kink_mult": 3.0,
                           "fold_gap_after": 3},           # 去掉 env_max
                     "45": {}, "90": {}}}})
    rows = []
    for vid in sorted(cache):
        a = E.ANGLE[vid]
        traj = E._traj(vid)
        ex_on = on.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        ex_off = off.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        k_on = on.filter_events(sorted(list(base.get(vid, [])) + list(ex_on),
                                       key=lambda e: e["frame_id"]),
                                traj, angle=a, image_width=1920, image_height=1080)
        k_off = off.filter_events(sorted(list(base.get(vid, [])) + list(ex_off),
                                         key=lambda e: e["frame_id"]),
                                  traj, angle=a, image_width=1920, image_height=1080)
        key = lambda e: (int(e["frame_id"]), round(float(e["x"]), 1))
        kept = {key(e) for e in k_on}
        idx = {t[0]: i for i, t in enumerate(traj)}
        for e in k_off:
            if key(e) in kept:
                continue
            k = idx.get(int(e["frame_id"]) + 1)
            kv = kink_value(traj, k) if (k is not None and 0 < k < len(traj) - 1) else float("nan")
            rise = None
            if k is not None:
                after = [t[2] for t in traj[k + 1:k + 1 + N_AFTER]]
                if after:
                    rise = min(after) - float(e["y"])
            rows.append((vid, int(e["frame_id"]), hit_gt(vid, e), abs(kv), rise))

    print("%-9s %-6s %-5s %-9s %s" % ("video", "frame", "GT?", "|kink|", "触台后回升(px)"))
    for vid, f, gt, kv, rise in sorted(rows, key=lambda r: -(r[4] or -999)):
        print("%-9s %-6d %-5s %-9.2f %s"
              % (vid, f, "GT" if gt else "FP", kv,
                 "%.1f（回升了）" % rise if rise is not None and rise < 0
                 else ("%.1f" % rise if rise is not None else "n/a")))
    gt_rows = [r for r in rows if r[2]]
    print()
    print("env 删掉：真点 %d 个 / 误报 %d 个 —— 误报的后段同样回升 ⇒ 该条件分不开两者"
          % (len(gt_rows), len(rows) - len(gt_rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
