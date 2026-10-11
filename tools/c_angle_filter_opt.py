"""任意视角的物理规则过滤实验 + 留一法定稿。

可用规则（每条可单独开关、阈值可扫）：
  dx     预测点离轨迹 x 中位超过阈值 -> 不在球台投影带内
  dx_rel 同上，按轨迹 x 跨度归一化（跨机位更稳）
  env    与局部下包络距离 <= 阈值 -> 是球的图像最低点（落地/出界）
  bigk   kink 幅度 > 阈值 -> 巨大拐折（球拍猛击/检测跳变）
  rev    水平速度在拐点处反号 -> 球拍击球

留一法：每次留 1 条视频，规则与阈值在其余视频上选，只在留出视频上计分。

用法：python tools/c_angle_filter_opt.py --angle 45度
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from c_angle_opt import extract                 # noqa: E402
from c_conf_filter import build, match_count, prf   # noqa: E402

DX_GRID = [1e9, 250.0, 200.0, 150.0, 120.0]
DXREL_GRID = [1e9, 0.55, 0.45, 0.40, 0.35]
ENV_GRID = [-1.0, 2.0, 5.0, 10.0, 20.0]
BIGK_GRID = [1e9, 120.0, 90.0, 70.0, 55.0]
REV_CHOICES = [False, True]


def apply_rules(rows, cfg):
    dx, dx_rel, env, bigk, use_rev = cfg
    keep = []
    for r in rows:
        if r["dx"] > dx or r["dx_rel"] > dx_rel:
            continue
        if env >= 0 and not np.isnan(r["env"]) and r["env"] <= env:
            continue
        if not np.isnan(r["akink"]) and r["akink"] > bigk:
            continue
        if use_rev and r["rev"] > 0:
            continue
        keep.append(r)
    return keep


def score(rows_by_vid, vids, cfg, gt):
    tp = fp = fn = 0
    for vid in vids:
        keep = apply_rules(rows_by_vid[vid], cfg)
        preds = [{"frame_id": r["frame_id"], "x": r["x"], "y": r["y"]} for r in keep]
        t = match_count(preds, gt.get(vid, []))
        tp += t
        fp += len(preds) - t
        fn += len(gt.get(vid, [])) - t
    return tp, fp, fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", required=True)
    args = ap.parse_args()

    _data, gt, _angle_of = build()
    rows_by_vid = extract(args.angle)
    vids = sorted(rows_by_vid)
    print(f"视角 {args.angle}: {len(vids)} 条视频, GT {sum(len(gt.get(v, [])) for v in vids)} 个\n")

    base = (1e9, 1e9, -1.0, 1e9, False)
    tp, fp, fn = score(rows_by_vid, vids, base, gt)
    p, r, f1 = prf(tp, fp, fn)
    print(f"不过滤: TP {tp} FP {fp} FN {fn} P {p:.3f} R {r:.3f} F1 {f1:.4f}\n")

    print(f"{'单规则最优':<14}{'TP':>5}{'FP':>5}{'FN':>5}{'F1':>9}")
    for name, cfgs in (
        ("dx", [(v, 1e9, -1.0, 1e9, False) for v in DX_GRID]),
        ("dx_rel", [(1e9, v, -1.0, 1e9, False) for v in DXREL_GRID]),
        ("env", [(1e9, 1e9, v, 1e9, False) for v in ENV_GRID]),
        ("bigk", [(1e9, 1e9, -1.0, v, False) for v in BIGK_GRID]),
        ("rev", [(1e9, 1e9, -1.0, 1e9, True)]),
    ):
        best = None
        for cfg in cfgs:
            t, f, n = score(rows_by_vid, vids, cfg, gt)
            f1x = prf(t, f, n)[2]
            if best is None or f1x > best[0]:
                best = (f1x, t, f, n, cfg)
        _, t, f, n, cfg = best
        print(f"{name:<14}{t:>5}{f:>5}{n:>5}{best[0]:>9.4f}   "
              f"阈值={cfg[0] if name=='dx' else cfg[1] if name=='dx_rel' else cfg[2] if name=='env' else cfg[3]}")

    print("\n组合搜索（样本内上界，含过拟合）")
    best_all = None
    for cfg in itertools.product(DX_GRID, DXREL_GRID, ENV_GRID, BIGK_GRID, REV_CHOICES):
        t, f, n = score(rows_by_vid, vids, cfg, gt)
        f1x = prf(t, f, n)[2]
        if best_all is None or f1x > best_all[0]:
            best_all = (f1x, t, f, n, cfg)
    f1x, t, f, n, cfg = best_all
    print(f"  最优: TP {t} FP {f} FN {n} F1 {f1x:.4f}")
    print(f"  配置: dx={cfg[0]:.0f} dx_rel={cfg[1]:.2f} env={cfg[2]} bigk={cfg[3]:.0f} rev={cfg[4]}")

    tot = [0, 0, 0]
    picks = []
    for vid in vids:
        pool = [v for v in vids if v != vid]
        best = None
        for cfg in itertools.product(DX_GRID, DXREL_GRID, ENV_GRID, BIGK_GRID, REV_CHOICES):
            t, f, n = score(rows_by_vid, pool, cfg, gt)
            f1p = prf(t, f, n)[2]
            if best is None or f1p > best[0]:
                best = (f1p, cfg)
        cfg = best[1]
        picks.append((vid, cfg))
        t, f, n = score(rows_by_vid, [vid], cfg, gt)
        tot[0] += t
        tot[1] += f
        tot[2] += n
    p, r, f1x = prf(*tot)
    print(f"\n留一法: TP {tot[0]} FP {tot[1]} FN {tot[2]} P {p:.3f} R {r:.3f} F1 {f1x:.4f}")
    for vid, cfg in picks:
        print(f"  {vid}: dx={cfg[0]:.0f} dx_rel={cfg[1]:.2f} env={cfg[2]} bigk={cfg[3]:.0f} rev={cfg[4]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
