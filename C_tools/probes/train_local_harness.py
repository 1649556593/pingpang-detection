# -*- coding: utf-8 -*-
"""在本地复跑**训练集 154 条**：用云端导出的轨迹，不碰视频（2026-10-15）。

为什么需要它
------------
之前所有"参数搜索"都只能在 15 条公开集上做（本机没有训练视频）。
队长导出了 `ball_detections.jsonl`（154 条 / 23,690 帧的逐帧球检测）+ 人工核对的角度
`manifest.json` 之后，训练集也能在本地跑 —— **而且不用解码、不用跑模型**。

管线（与 solution.py 一致，除最后一步台面核验）
-----------------------------------------------
    轨迹(conf>=0.75) -> 官方 _emit（直接调用真实的 Solution._emit）
                     -> BounceDetector.extra_events（补点）
                     -> BounceDetector.filter_events（后置过滤）
                     -> [台面核验：本地没有 154 条的球台框帧，跳过；见 --with-table 说明]

> ⚠⚠ **当前状态（2026-10-17）：复现**失败**，不可用于任何决策。**
> 用队长导出的 `ball_detections.jsonl` 重跑，与 A 的 `base` 逐视频比对**只有 1/150 条相同**，
> 误报明显偏多（0° fp 102 vs 66；45° 105 vs 66；90° 28 vs 11）。
> **缺的是最后一步"台面核验"要用的球台框**（现有导出只覆盖扫描的 1,181 个候选帧，
> 不是全部 23,690 帧；而不同配置的候选帧不同）。
> ⇒ 在拿到**全帧球台框**、并且复现过关之前，这个脚本产出的任何"更优参数"都**不算数**。

⚠ **本脚本必须先通过"复现 A 的 base"这一关**才有资格用来搜参数：
   `--check` 会把我算出来的每个视频 TP/FP/FN 与 A 侧
   `07_当前代码重跑_20261015/训练集0度/base/predictions.jsonl` 逐条比对。

用法：
    python C_tools\\probes\\train_local_harness.py --check      # 复现校验
    python C_tools\\probes\\train_local_harness.py              # 打印总表
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang",
           _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bounce_detector import BounceDetector, DEFAULT_CFG  # noqa: E402
from core.types import VideoMeta  # noqa: E402
from participant.solution import Solution  # noqa: E402

DEFAULT_CLOUD = r"D:\code\_c_run\cloud_1015"
DEFAULT_GT = r"D:\code\_c_run\A_cur_ablate_stage\landings_gt.jsonl"
DEFAULT_ARMS = r"D:\code\_c_run\A_cur_ablate_stage"


class _DummyDet:
    def reset(self) -> None:
        pass


def load_cloud(cloud_dir):
    man = json.loads(Path(cloud_dir, "manifest.json").read_text(encoding="utf-8"))
    meta = {v["video_id"]: v for v in man["videos"]}
    trajs = collections.defaultdict(list)
    for line in Path(cloud_dir, "ball_detections.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if "x" not in e or float(e.get("conf", 0)) < 0.75:
            continue
        trajs[e["video_id"]].append((int(e["frame_id"]), float(e["x"]), float(e["y"]), float(e["conf"])))
    for v in trajs:
        trajs[v].sort()
    return meta, trajs


def load_gt(gt_file):
    gt = collections.defaultdict(list)
    for line in Path(gt_file).read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            gt[e["video_id"][6:]].append(e)      # train_00_001 -> 00_001
    return gt


def official_emit(traj, meta_row):
    """直接驱动真实的 Solution._emit（官方落点规则），逐帧推进。"""
    sol = Solution()
    sol.det = _DummyDet()
    sol.reset(VideoMeta(video_id=meta_row["video_id"], path=meta_row.get("path", ""),
                        angle=meta_row["angle"], fps=int(meta_row["fps"]),
                        width=int(meta_row["width"]), height=int(meta_row["height"]),
                        n_frames=int(meta_row["n_frames"])))
    out = []
    for i in range(1, len(traj) + 1):
        sol.traj = traj[:i]
        out.extend(sol._emit(need_future=2))
    sol.traj = traj
    out.extend(sol._emit(need_future=1))
    return [{"frame_id": int(e.frame_id), "x": float(e.x), "y": float(e.y)} for e in out]


def run(meta, trajs, cfg=None):
    preds = {}
    for vid, row in meta.items():
        traj = trajs.get(vid, [])
        if len(traj) < 3:
            preds[vid] = []
            continue
        base = official_emit(traj, row)
        det = BounceDetector(cfg)
        H, W = int(row["height"]), int(row["width"])
        ex = det.extra_events(traj, base, angle=row["angle"], image_height=H)
        merged = sorted(list(base) + list(ex), key=lambda e: e["frame_id"])
        kept = det.filter_events(merged, traj, angle=row["angle"], image_width=W, image_height=H)
        preds[vid] = kept
    return preds


def match_count(ps, gs, tol=50.0):
    if not ps or not gs:
        return 0
    BIG = 1e9
    C = np.full((len(ps), len(gs)), BIG)
    for i, p in enumerate(ps):
        for j, g in enumerate(gs):
            if abs(int(p["frame_id"]) - int(g["frame_id"])) <= 1:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= tol:
                    C[i, j] = d
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(C)
    return int(sum(1 for i, j in zip(ri, ci) if C[i, j] < BIG))


def score(preds, gt, meta):
    per = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for vid, gs in gt.items():
        ps = preds.get(vid, [])
        t = match_count(ps, gs)
        d = per[str(meta[vid]["angle"])[0]]
        d["tp"] += t
        d["fp"] += len(ps) - t
        d["fn"] += len(gs) - t
    total = 0.0
    for a, d in per.items():
        p = d["tp"] / max(1, d["tp"] + d["fp"])
        r = d["tp"] / max(1, d["tp"] + d["fn"])
        d["f1"] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
        total += 25 * d["f1"]
    return total, per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", default=DEFAULT_CLOUD)
    ap.add_argument("--gt", default=DEFAULT_GT)
    ap.add_argument("--check", action="store_true", help="与 A 侧 base 逐视频比对")
    ap.add_argument("--arms", default=DEFAULT_ARMS, help="A 侧当前代码逐组预测的目录")
    a = ap.parse_args()

    meta, trajs = load_cloud(a.cloud)
    gt = load_gt(a.gt)
    print("训练集：%d 条视频 / %d 条有轨迹 / 帧数 %d；有落点 GT 的视频 %d 条"
          % (len(meta), len(trajs), sum(len(t) for t in trajs.values()), len(gt)))

    preds = run(meta, trajs)
    total, per = score(preds, gt, meta)
    print("本地复跑（无台面核验）：总分 %.3f" % total)
    for ang in sorted(per):
        d = per[ang]
        print("  %s度  tp=%d fp=%d fn=%d  F1=%.4f  (%.2f/25)"
              % (ang, d["tp"], d["fp"], d["fn"], d["f1"], 25 * d["f1"]))

    if a.check:
        arm = Path(a.arms) / "base" / "predictions.jsonl"
        if not arm.exists():
            print("找不到 A 的 base 预测：%s" % arm)
            return 1
        mine = collections.defaultdict(list)
        for vid, ps in preds.items():
            for p in ps:
                mine[vid].append((int(p["frame_id"]), round(float(p["x"]), 3), round(float(p["y"]), 3)))
        theirs = collections.defaultdict(list)
        for line in arm.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                theirs[e["video_id"][6:]].append((int(e["frame_id"]), round(float(e["x"]), 3), round(float(e["y"]), 3)))
        same = sum(1 for v in set(mine) | set(theirs) if sorted(mine[v]) == sorted(theirs[v]))
        print()
        print("复现校验（与 A 的 base 逐视频比事件集合）：完全相同的视频 %d / %d"
              % (same, len(set(mine) | set(theirs))))
        diffs = [v for v in sorted(set(mine) | set(theirs)) if sorted(mine[v]) != sorted(theirs[v])]
        print("有差异的视频 %d 条，前 8 条：%s" % (len(diffs), diffs[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
