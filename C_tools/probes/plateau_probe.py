# -*- coding: utf-8 -*-
"""免费方向搜索：0° 参数的公开集平台图 + 每个改动的"断点概率"。

目标（用户 2026-10-14）：**尽量让"陌生数据"上的分数高**。

方法
----
把这件事写成期望值问题。设
    p = P(隐藏集更像公开集)               （公开集模式：1080p + 官方 GT）
    Δp = 该改动在**公开集**上的分数变化
    Δt = 该改动在**训练集**上的分数变化   （720p + 人工 GT，来自 A 的臂/队长的回放）

    期望分的变化 = p·Δp + (1−p)·Δt
    ⇒ 采纳该改动当且仅当  p < Δt / (Δt − Δp)

所以每个改动都能算出一个**断点概率**：只要"隐藏集更像公开集"的把握高于它，就不该采纳。
另外，凡是 **Δp ≈ 0 且 Δt ≥ 0** 的改动都是**无条件采纳**（严格占优），与本脚本的扫描无关。

本脚本做两件事：
  1. 对每个 0° 参数做一维扫描，画出公开集的"平台图"（哪里是平台、哪里是悬崖）；
  2. 打印每个候选改动的 Δp（公开集实测）与断点概率（Δ_t 用已核实的训练集数字）。

前 1s 级，吃 `eval_off` 的缓存。

用法：D:\\python\\python.exe C_tools\\probes\\plateau_probe.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402
from bounce_detector import DEFAULT_CFG  # noqa: E402

BASE = eval_off.evaluate()["score"]


def probe(setter, values, label):
    print()
    print("== %s ==" % label)
    print("%-10s %10s %9s   %s" % ("值", "总分", "Δ", "0° TP/FP/FN"))
    for v in values:
        cfg = copy.deepcopy(DEFAULT_CFG)
        setter(cfg, v)
        r = eval_off.evaluate(cfg)
        d = r["per"].get("0\u5ea6", {})
        mark = "  <= 现行" if v is None else ""
        print("%-10s %10.3f %+9.3f   %d/%d/%d%s"
              % (v, r["score"], r["score"] - BASE,
                 d.get("tp", 0), d.get("fp", 0), d.get("fn", 0), mark))


def delta_public(setter):
    cfg = copy.deepcopy(DEFAULT_CFG)
    setter(cfg)
    return eval_off.evaluate(cfg)["score"] - BASE


def main() -> int:
    print("公开集基线 = %.3f（现行 HEAD 配置）" % BASE)

    probe(lambda c, v: c["filters"]["by_angle"]["0"].__setitem__("env_max", v),
          [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0],
          "0° env_max（现行 5.0）")
    probe(lambda c, v: c["filters"]["by_angle"]["0"].__setitem__("env_span", int(v)),
          [5, 6, 7, 8, 9, 10, 12, 14],
          "0° env_span（现行 8）")
    probe(lambda c, v: c["filters"]["by_angle"]["0"].__setitem__("env_kink_mult", v),
          [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0],
          "0° env_kink_mult（现行 3.0）")
    probe(lambda c, v: c["filters"]["by_angle"]["0"].__setitem__("fold_gap_after", int(v)),
          [0, 1, 2, 3, 4, 6, 8],
          "0° fold_gap_after（现行 3）")
    probe(lambda c, v: c["filters"]["by_angle"]["0"].__setitem__("dx_max", v),
          [0.0, 50.0, 100.0, 200.0, 400.0],
          "0° dx_max（现行 0 = 关）")
    probe(lambda c, v: c["kink_threshold_by_angle"].__setitem__("0", v),
          [3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 10.0, 16.0],
          "0° 拐折候选阈值（现行 5.0）")
    probe(lambda c, v: c["kink_min_by_angle"].__setitem__("0", v),
          [3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
          "0° 折变下限 kink_min（现行 7.0）")
    probe(lambda c, v: c["conf_min_by_angle"].__setitem__("0", v),
          [0.0, 0.4, 0.6, 0.7, 0.75, 0.8, 0.86],
          "0° 置信度门槛（现行 0.0）")
    probe(lambda c, v: c["filters"]["zigzag"].__setitem__("min_step", v),
          [20.0, 30.0, 40.0, 60.0, 100.0],
          "zigzag.min_step（现行 40）")

    print()
    print("== 断点概率：Δp = 公开集代价，Δt = 训练集收益（来自 A 的臂 / 队长的回放）==")
    print("%-34s %9s %9s %10s   %s" % ("改动", "Δ公开", "Δ训练", "断点 p", "解读"))
    levers = [
        ("关闭 0° dx_max", lambda c: c["filters"]["by_angle"]["0"].__setitem__("dx_max", 0.0),
         0.715, "无条件采纳（已采纳）"),
        ("0° conf_min 0.0 -> 0.86",
         lambda c: c["conf_min_by_angle"].__setitem__("0", 0.86), 0.181, ""),
        ("0° kink_min 7.0 -> 5.0",
         lambda c: c["kink_min_by_angle"].__setitem__("0", 5.0), 1.268, ""),
        ("0° 候选阈值 5.0 -> 16.0",
         lambda c: c["kink_threshold_by_angle"].__setitem__("0", 16.0), 3.416, ""),
        ("关闭 0° env_max（=删 env）",
         lambda c: c["filters"]["by_angle"]["0"].__setitem__("env_max", 0.0), 2.525, ""),
    ]
    for name, fn, dt, note in levers:
        dp = delta_public(fn)
        if dt <= 0:
            bp = "—"
        elif dp >= 0:
            bp = "无条件采纳"
        else:
            bp = "p < %.1f%%" % (100.0 * dt / (dt - dp))
        print("%-34s %+9.3f %+9.3f %10s   %s" % (name, dp, dt, bp, note))
    print()
    print("（p = P(隐藏集更像公开集)。断点 p 越小 = 越不该采纳该改动。）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
