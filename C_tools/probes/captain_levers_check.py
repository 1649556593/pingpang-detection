# -*- coding: utf-8 -*-
"""队长云端 0° 消融的**公开集反证**（2026-10-14 晚）。

背景
----
队长在云端用训练集（154 条 / 23,690 帧 / 720p / 人工 GT 805 点）做了 9 项 0° 逐项消融，
发现"放松 0° 过滤"在**训练集**上普遍涨分（最大一项 +3.416 分）。

本脚本把其中 5 个杠杆在**公开验证集**（15 条 / 1920×1080 / 官方 GT，团队自测口径
±1 帧 / 50px / 一对一 Hungarian）上逐个重跑，回答"这些改动是不是免费的"。

结论（2026-10-14）：

    杠杆                                  训练集      公开集      判定
    去掉 0° 拐折候选阈值特例(5→16)        +3.416      -3.237     不免费
    关闭 0° env_max                        +2.525      -1.799     不免费
    去掉 0° 折变下限特例(7→5)              +1.268      -0.579     不免费
    关闭 0° dx_max                         +0.715      ±0.000     免费(已采纳)
    去掉 0° 置信度门槛例外(0→0.86)         +0.181      -1.382     不免费

⇒ **5 个杠杆里 4 个是"训练集涨、公开集跌"，方向完全一致**；唯一免费的已经被 `5c8f4fd` 采纳。
机制解释见报告 §12.4（50px 匹配口径在 720p 上相对宽 1.5 倍）。

用法：D:\\python\\python.exe C_tools\\probes\\captain_levers_check.py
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

ZERO = "0\u5ea6"


def run(name: str, mutate, train_gain: str) -> dict:
    cfg = copy.deepcopy(DEFAULT_CFG)
    mutate(cfg)
    r = eval_off.evaluate(cfg)
    d = r["per"].get(ZERO, {})
    return {"name": name, "score": r["score"], "total": r["total"], "a0": d,
            "train_gain": train_gain}


def levers():
    return [
        ("基线（现行 HEAD）", lambda c: None, "—"),
        ("去掉 0° 拐折候选阈值特例（5.0 → 全局 16.0）",
         lambda c: c["kink_threshold_by_angle"].__setitem__("0", 16.0),
         "0° F1 +0.1366（总分 +3.416）"),
        ("关闭 0° env_max",
         lambda c: c["filters"]["by_angle"]["0"].__setitem__("env_max", 0.0),
         "0° F1 +0.1010（总分 +2.525）"),
        ("去掉 0° 折变下限特例（7.0 → 全局 5.0）",
         lambda c: c["kink_min_by_angle"].__setitem__("0", 5.0),
         "0° F1 +0.0507（总分 +1.268）"),
        ("关闭 0° dx_max（**HEAD 里已经是关的**）",
         lambda c: c["filters"]["by_angle"]["0"].__setitem__("dx_max", 0.0),
         "0° F1 +0.0286（总分 +0.715）"),
        ("打开 0° dx_max（回退到队长基线的样子）",
         lambda c: c["filters"]["by_angle"]["0"].__setitem__("dx_max", 200.0),
         "（反向对照）"),
        ("去掉 0° 置信度门槛例外（0.0 → 0.86）",
         lambda c: c["conf_min_by_angle"].__setitem__("0", 0.86),
         "0° F1 +0.0072（总分 +0.181）"),
    ]


def sweep_threshold():
    print()
    print("== 0° 拐折候选阈值的公开集扫描（5.0 是最优点）==")
    print("%-10s %10s   %s" % ("阈值", "总分", "0° TP/FP/FN"))
    for t in (3.0, 4.0, 5.0, 7.0, 9.0, 12.0, 16.0):
        cfg = copy.deepcopy(DEFAULT_CFG)
        cfg["kink_threshold_by_angle"]["0"] = t
        r = eval_off.evaluate(cfg)
        d = r["per"].get(ZERO, {})
        mark = "  <= 现行" if t == 5.0 else ""
        print("%-10.1f %10.3f   %d/%d/%d%s"
              % (t, r["score"], d.get("tp", 0), d.get("fp", 0), d.get("fn", 0), mark))


if __name__ == "__main__":
    base = eval_off.evaluate()
    print("公开验证集（15 条 / 1920x1080 / 官方 GT / 团队自测口径）")
    print("%-46s %9s %8s   %s" % ("配置", "总分", "Δ", "队长在训练集看到的收益"))
    for name, fn, gain in levers():
        r = run(name, fn, gain)
        print("%-46s %9.3f %+8.3f   %s"
              % (name, r["score"], r["score"] - base["score"], gain))
    sweep_threshold()
