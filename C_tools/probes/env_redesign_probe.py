# -*- coding: utf-8 -*-
"""env 规则能不能"重新设计"成一个物理判据？—— 试了两个，**都不成立**。

为什么必须换判据：A 的证据显示，720p 训练集里 env 删掉的真触台（train_01_002 的 f41）
**正好**是 ±8 帧窗口里的图像最低点（env 值 = 0.0）⇒ 任何"调 env_max 阈值"都救不回来，
只能把"是不是图像最低点"这个前提换掉。

判据候选 1：**触台后球必须回升**（出界不会回升）
  → 实测（env_rise_probe.py）：公开集 env 删掉的 4 个点**全是误报**，而它们后面的球
    **同样回升**（-29 ~ -231px）。分不开 ⇒ 否。

判据候选 2：**球越过了球台的近端边**（用球台框内的相对纵坐标 (y-y1)/框高 表示，
  1 = 贴近近端边）—— 这才是"出界/落地"在图像上的正确表述。
  → 实测（本脚本）：env 删掉的 4 个点相对位置 0.34 / 0.79 / 0.80 / 0.83（横跨整个台面），
    而 19 个真点的相对位置是 -0.04 ~ 0.89（中位 0.13，其中 2 个 ≥ 0.80）。

    | 阈值 t（删 ≥t） | 命中 env 目标 | 误伤真点 |
    |---:|---:|---:|
    | 0.80 | 1/4 | **2/19** |
    | 0.85 | 0/4 | 2/19 |
    | 0.90 | 0/4 | 0/19 |

  ⇒ 阈值放到能删误报的位置就会误伤真点，放到不误伤的位置就一个误报也删不掉。**否。**

结论：env **没有可用的物理形式**，它现在是一条纯统计规则（只在公开集那 15 条上有效）。
它的成本/收益是明确的：公开集上净赚（删 4 个误报、0 个真点，值约 +1.8 分；
关掉后 70.51 → 68.71），但在另一套机位（A 的 720p）上删真点。
**取舍只能靠有真实落点 GT 的数据判定**，属于 A/D 的待办。

Run:  D:\\python\\python.exe C_tools\\probes\\env_redesign_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector                      # noqa: E402

BOXES = json.loads((_HERE / "table_boxes.json").read_text(encoding="utf-8"))


def rel_pos(vid, frame, y):
    """球台框内的相对纵坐标：0 = 远端边（框上边），1 = 近端边（框下边）。"""
    b = BOXES[vid]["boxes"]
    i = min(max(int(frame), 0), len(b) - 1)
    box = None
    for k in (i, i - 1, i + 1):
        if 0 <= k < len(b) and b[k]:
            box = b[k]
            break
    if box is None:
        return None
    x1, y1, x2, y2 = box[:4]                 # 缓存里的框是 [x1,y1,x2,y2,conf]
    return None if (y2 - y1) <= 0 else (y - y1) / (y2 - y1)


def is_tp(vid, e):
    for g in E.GT.get(vid, []):
        if abs(g["frame_id"] - int(e["frame_id"])) <= 1 and \
                ((g["x"] - e["x"]) ** 2 + (g["y"] - e["y"]) ** 2) ** 0.5 <= 50:
            return True
    return False


def main() -> int:
    preds = E.predict()
    base = E.load_baseline_pred()
    off = BounceDetector({"filters": {
        "reject_vx_reversal": True, "vx_reversal_min": 2.0, "zigzag": {"enabled": True},
        "by_angle": {"0": {"dx_max": 200.0, "env_span": 8, "env_kink_mult": 3.0,
                           "fold_gap_after": 3}, "45": {}, "90": {}}}})
    tp_rel, fp_rel, env_rel = [], [], []
    for vid in sorted(E.load_cache()):
        a = E.ANGLE[vid]
        if not str(a).startswith("0"):
            continue
        for e in preds.get(vid, []):
            r = rel_pos(vid, e["frame_id"], e["y"])
            if r is not None:
                (tp_rel if is_tp(vid, e) else fp_rel).append(r)
        traj = E._traj(vid)
        ex = off.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        kept = off.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                        key=lambda e: e["frame_id"]),
                                 traj, angle=a, image_width=1920, image_height=1080)
        key_on = {(int(e["frame_id"]), round(float(e["x"]), 1)) for e in preds.get(vid, [])}
        for e in kept:
            if (int(e["frame_id"]), round(float(e["x"]), 1)) not in key_on:
                r = rel_pos(vid, e["frame_id"], e["y"])
                if r is not None:
                    env_rel.append(r)

    def show(name, v):
        if not v:
            print("  %-12s 无" % name)
            return
        v = sorted(v)
        print("  %-12s n=%2d  相对位置 最小 %.2f / 中位 %.2f / 最大 %.2f"
              % (name, len(v), v[0], v[len(v) // 2], v[-1]))

    print("球台框内相对纵坐标（0=远端边，1=近端边），只统计 0° 视频")
    show("真点", tp_rel)
    show("误报", fp_rel)
    show("env 删掉的", env_rel)
    print()
    print("判据候选 2（只删 相对位置 >= t 的点）:")
    for t in (0.80, 0.85, 0.90, 0.95):
        print("    t=%.2f → 命中 env 目标 %d/%d，误伤真点 %d/%d"
              % (t, sum(1 for r in env_rel if r >= t), len(env_rel),
                 sum(1 for r in tp_rel if r >= t), len(tp_rel)))
    print()
    print("⇒ 能删误报的阈值会误伤真点，不误伤的阈值删不掉误报 ⇒ 该判据否。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
