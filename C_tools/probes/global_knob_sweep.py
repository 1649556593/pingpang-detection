# -*- coding: utf-8 -*-
"""全局参数系统扫描：0° 还有没有没试过的方向（2026-10-15）。

背景：0° 的角度专属参数（候选阈值/env/dx/kink_min/conf）已经被反复扫过，
公开集上 **5.0 / 5.0 / 0 / 7.0 / 0.0 就是最优点**（见 `plateau_probe.py`）。
但**全局**那一层（对所有视角生效、我们不常动的那些）**从来没有系统扫过**。

本脚本把 12 组全局参数逐个单变量扫一遍，回答"有没有一格能超过现行 70.513"。
全部吃 `eval_off` 缓存，秒级。

⚠ 读数纪律：**在公开集上挑出来的更优值，一律需要训练集/留出集交叉验证才能采纳**
（这一周已经出现过多次"训练集涨、公开集跌"）。本脚本只用来**排除**"还有明显漏掉的方向"。

用法：D:\\python\\python.exe C_tools\\probes\\global_knob_sweep.py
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


def one(setter, value):
    cfg = copy.deepcopy(DEFAULT_CFG)
    setter(cfg, value)
    try:
        return eval_off.evaluate(cfg)["score"]
    except Exception as exc:               # 某些取值会让流程报错，明确标出来
        return float("nan")


KNOBS = [
    ("min_gap（帧）", lambda c, v: c.__setitem__("min_gap", v), [5, 8, 10, 12, 14, 16, 20]),
    ("merge_dist（px）", lambda c, v: c.__setitem__("merge_dist", v), [30.0, 45.0, 60.0, 80.0, 100.0, 120.0]),
    ("merge_dt（帧）", lambda c, v: c.__setitem__("merge_dt", v), [0, 1, 2, 3]),
    ("kink_min 全局兜底", lambda c, v: c.__setitem__("kink_min", v), [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
    ("outlier_max_resid（px）", lambda c, v: c.__setitem__("outlier_max_resid", v), [100.0, 150.0, 200.0, 300.0, 400.0]),
    ("outlier_min_points", lambda c, v: c.__setitem__("outlier_min_points", v), [3, 5, 8, 12, 20]),
    ("max_fold_gap（帧）", lambda c, v: c.__setitem__("max_fold_gap", v), [4, 6, 8, 10, 12, 16]),
    ("second_pass_frac", lambda c, v: c.__setitem__("second_pass_frac", v), [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
    ("second_pass_gap（帧）", lambda c, v: c.__setitem__("second_pass_gap", v), [3, 4, 6, 8, 10, 14]),
    ("second_pass_views", lambda c, v: c.__setitem__("second_pass_views", v),
     [None, ["0"], ["45"], ["90"], ["0", "45"], ["0", "45", "90"]]),
    ("gap_on_survive_only", lambda c, v: c.__setitem__("gap_on_survive_only", v), [False, True]),
    ("second_pass_contiguous", lambda c, v: c.__setitem__("second_pass_contiguous", v), [False, True]),
    ("speed_cap_frac", lambda c, v: c.__setitem__("speed_cap_frac", v), [0.0, 0.08, 0.12, 0.2]),
    ("relaxed_peak_fall_min（px）", lambda c, v: c.__setitem__("relaxed_peak_fall_min", v), [1.0, 1.5, 2.0, 3.0]),
    ("relaxed_peak_rise_min（px）", lambda c, v: c.__setitem__("relaxed_peak_rise_min", v), [0.5, 1.0, 1.5, 2.0]),
    ("relaxed_peak_views", lambda c, v: c.__setitem__("relaxed_peak_views", v),
     [None, [], ["0"], ["0", "45"], ["0", "45", "90"]]),
    ("dedup.dt（帧）", lambda c, v: c["dedup_keep_late"].__setitem__("dt", v), [1, 2, 3, 4]),
    ("dedup.dist（px）", lambda c, v: c["dedup_keep_late"].__setitem__("dist", v), [50.0, 75.0, 100.0, 150.0, 200.0]),
    ("dedup.enabled", lambda c, v: c["dedup_keep_late"].__setitem__("enabled", v), [True, False]),
    ("zigzag.window（帧）", lambda c, v: c["filters"]["zigzag"].__setitem__("window", v), [4, 6, 8, 10]),
    ("zigzag.max_reversals", lambda c, v: c["filters"]["zigzag"].__setitem__("max_reversals", v), [2, 3, 4, 5]),
    ("vx_reversal_min", lambda c, v: c["filters"].__setitem__("vx_reversal_min", v), [1.0, 2.0, 3.0, 4.0, 6.0]),
]


def main() -> int:
    print("公开集基线 = %.3f（现行 HEAD）" % BASE)
    print("%-30s %9s %s" % ("参数", "最好值", "各取值 → 总分"))
    winners = []
    for name, setter, values in KNOBS:
        rows = [(v, one(setter, v)) for v in values]
        valid = [(v, s) for v, s in rows if s == s]
        best_v, best_s = max(valid, key=lambda t: t[1]) if valid else (None, float("nan"))
        txt = "  ".join("%s:%.3f" % (v, s) for v, s in rows)
        flag = ""
        if valid and best_s > BASE + 1e-9:
            flag = "  <= 超过基线!"
            winners.append((name, best_v, best_s, txt))
        print("%-30s %9s %s%s" % (name, best_v, txt, flag))
    print()
    if winners:
        print("== 有超过基线的格子（需要交叉验证才能采纳）==")
        for name, v, s, txt in winners:
            print("  %-28s 取值 %-8s 总分 %.3f（%+.3f）" % (name, v, s, s - BASE))
    else:
        print("== 22 组全局参数里没有任何一格超过基线 70.513 ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
