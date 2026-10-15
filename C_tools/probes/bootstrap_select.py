# -*- coding: utf-8 -*-
"""Bootstrap 模型选择：为"未知数据"选参数，而不是为这 15 条选（2026-10-15）。

为什么要它
----------
我们过去所有扫描都是取**在这 15 条上的最大值**。但用户要的是"**未知数据**上分高" ——
真正的目标是 `E[分 | 从同一分布重新抽一批视频]`。这两个东西**不是一回事**：

- 15 条上的 argmax 会被 1~2 条视频主导（我们有 3 个"刀锋参数"就是这么挑出来的）；
- 新样本上，刀锋值可能直接掉下悬崖。

方法
----
**按视角分层 bootstrap**：每个视角内的视频**有放回重抽**（0°抽 5 条、45°抽 7 条、90°抽 3 条，
与公开集同构成），重算三个视角的 F1 与总分，重复 N 次。

对每个候选取值给出：
  - `E[总分]`：新样本上的期望分（**这才是"未知数据"的指标**）
  - `P5`：最差 5% 情形（下侧风险）
  - `P(最优)`：在该参数的候选集合里，它成为最优的概率
  - `当前15条`：在这 15 条上的实际分（我们过去用来挑值的那个数）

判据：**选 `E[总分]` 最高、且 `P(最优)` 不靠 1 个点撑着的取值**。

用法：D:\\python\\python.exe C_tools\\probes\\bootstrap_select.py [N]
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_off  # noqa: E402
from bounce_detector import DEFAULT_CFG  # noqa: E402

GT = eval_off.GT
ANGLE = {v: str(a)[0] for v, a in eval_off.ANGLE.items()}
VIDS = sorted(GT)
BY_ANGLE = {a: [v for v in VIDS if ANGLE[v] == a] for a in ("0", "4", "9")}


def per_video_counts(cfg):
    """跑一遍配置，返回 {vid: (tp, fp, fn)}（一对一 Hungarian，±1 帧 / 50px）。"""
    preds = eval_off.predict(cfg)
    out = {}
    for vid in VIDS:
        p = preds.get(vid, [])
        g = GT.get(vid, [])
        t = eval_off.match_count(p, g)
        out[vid] = (t, len(p) - t, len(g) - t)
    return out


def score_of(counts, sample):
    total = 0.0
    for a, vids in BY_ANGLE.items():
        tp = fp = fn = 0
        for v in sample[a]:
            t, f_, n_ = counts[v]
            tp += t
            fp += f_
            fn += n_
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        total += 25 * (0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return total


def with_value(path, value):
    c = copy.deepcopy(DEFAULT_CFG)
    node = c
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    return c


def bootstrap(name, values, rng, n_boot):
    counts = {label: per_video_counts(cfg) for label, cfg in values}
    samples = [{a: list(rng.choice(BY_ANGLE[a], size=len(BY_ANGLE[a]), replace=True))
                for a in BY_ANGLE} for _ in range(n_boot)]
    scores = {}
    for label, _ in values:
        c = counts[label]
        scores[label] = np.array([score_of(c, s) for s in samples])
    order = np.vstack([scores[l] for l, _ in values])
    best = order.argmax(axis=0)
    base = {l: score_of(counts[l], {a: BY_ANGLE[a] for a in BY_ANGLE}) for l, _ in values}
    print()
    print("== %s ==" % name)
    print("%-10s %10s %10s %10s %11s" % ("取值", "E[总分]", "P5", "P(最优)", "当前15条"))
    for i, (label, _) in enumerate(values):
        s = scores[label]
        print("%-10s %10.3f %10.3f %9.1f%% %11.3f"
              % (label, s.mean(), np.percentile(s, 5), 100.0 * (best == i).mean(), base[label]))
    return base


def main() -> int:
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    rng = np.random.default_rng(20261015)
    print("公开集构成：0° %d 条 / 45° %d 条 / 90° %d 条；bootstrap %d 次（按视角分层重抽）"
          % (len(BY_ANGLE["0"]), len(BY_ANGLE["4"]), len(BY_ANGLE["9"]), n_boot))

    bootstrap("0° 拐折候选阈值（刀锋参数）",
              [("%.1f" % v, with_value(["kink_threshold_by_angle", "0"], v))
               for v in (4.5, 5.0, 5.5, 7.0)], rng, n_boot)
    bootstrap("0° env_kink_mult（刀锋参数）",
              [("%.1f" % v, with_value(["filters", "by_angle", "0", "env_kink_mult"], v))
               for v in (2.5, 3.0, 3.5, 4.0)], rng, n_boot)
    bootstrap("0° env_max",
              [("%.1f" % v, with_value(["filters", "by_angle", "0", "env_max"], v))
               for v in (2.0, 3.0, 5.0, 8.0)], rng, n_boot)
    bootstrap("0° env_span",
              [("%d" % v, with_value(["filters", "by_angle", "0", "env_span"], v))
               for v in (7, 8, 9, 10)], rng, n_boot)
    bootstrap("0° fold_gap_after",
              [("%d" % v, with_value(["filters", "by_angle", "0", "fold_gap_after"], v))
               for v in (2, 3, 4)], rng, n_boot)
    bootstrap("0° 折变下限 kink_min",
              [("%.1f" % v, with_value(["kink_min_by_angle", "0"], v))
               for v in (6.0, 7.0, 8.0)], rng, n_boot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
