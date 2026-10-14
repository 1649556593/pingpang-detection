# -*- coding: utf-8 -*-
"""为什么把 0° 的 `dx_max` 默认关掉（2026-10-14）。

`dx_max` 是 0° 专用规则："落点必须落在球台的图像投影带内，半宽 200px（按 1920 归一）"。
A 的 720p 训练集归因表里它删掉了 **6 个真落点**。本地能做的三条测量：

  ① **端到端（=真正提交的那条链）上它零作用**
       现行 83/2/9 = 70.513  →  关掉 dx_max  83/2/9 = 70.513   （完全不变）
  ② 它在**补丁层**（台面核验之前）确实删了 3 个误报：12 → 15；
     但那 3 个在下游的台面核验里本来就会被删 ⇒ 端到端才会"零作用"，即**冗余**。
  ③ 换成"按球台框宽归一"（系数取公开集 0° 的实测中位 0.592）：
     公开集 **69.84（−0.67）**，反而多删 1 个真点 —— 因为固定 200px 在各视频上
     相当于框宽的 0.555~0.667，取中位会让"框更宽"的视频带子变紧。
     系数放到 0.70 及以上才对公开集无影响（但那时它比验证过的带子更松，等于没有验证）。

⇒ 结论：一条"在唯一能测的数据上零贡献、在另一套机位上删 6 个真点"的规则，
期望贡献为负 ⇒ **默认关闭**（`filters.by_angle["0"]["dx_max"] = 0.0`，代码路径保留）。
顺带量到：同属 0° 的 `fold_gap_after` **不能关**（70.51 → 69.93，值 0.58 分）。

Run:  D:\\python\\python.exe C_tools\\probes\\dxmax_ablation.py
"""
from __future__ import annotations

import copy
import json
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off as E                                            # noqa: E402
from bounce_detector import BounceDetector                      # noqa: E402

BOXES = json.loads((_HERE / "table_boxes.json").read_text(encoding="utf-8"))


def cfg(spec_over=None):
    c = copy.deepcopy(BounceDetector().cfg)
    spec = dict(c["filters"]["by_angle"]["0"] or {})
    if spec_over:
        spec.update(spec_over)
    c["filters"]["by_angle"]["0"] = spec
    return c


def rep(label, c):
    r = E.evaluate(preds=E.predict(bounce_cfg=c))
    print("%-34s 总分%6.2f  TP/FP/FN=%2d/%d/%2d  %s"
          % (label, r["score"], r["total"]["tp"], r["total"]["fp"], r["total"]["fn"],
             " ".join("%s:%.4f" % (a, r["per"][a]["f1"]) for a in sorted(r["per"]))))


def main() -> int:
    print("== ① 端到端（现行默认已关闭 dx_max）==")
    rep("现行（dx_max 默认 0）", None)
    rep("把 dx_max 重新打开为 200", cfg({"dx_max": 200.0}))
    print()
    print("== ② 同属 0° 的另两条：谁不能关 ==")
    rep("关掉 fold_gap_after", cfg({"fold_gap_after": 0}))
    rep("关掉 env_max", {**cfg(), "filters": {**cfg()["filters"],
                                             "by_angle": {**cfg()["filters"]["by_angle"],
                                                          "0": {k: v for k, v in
                                                                cfg()["filters"]["by_angle"]["0"].items()
                                                                if k != "env_max"}}}})
    print()
    print("== ③ 球台框宽 vs 固定 200px（公开集 0° 五条）==")
    for vid in sorted(BOXES):
        if not str(E.ANGLE[vid]).startswith("0"):
            continue
        ws = sorted(b[2] - b[0] for b in BOXES[vid]["boxes"] if b)
        if ws:
            w = statistics.median(ws)
            print("   %-9s 框宽 %6.1f px  →  200px = 框宽的 %.3f" % (vid, w, 200.0 / w))
    print("   ⇒ 系数取中位 0.592 会让“框更宽”的视频带子变紧，公开集反而掉 0.67 分")
    return 0


if __name__ == "__main__":
    sys.exit(main())
