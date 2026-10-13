"""任意视角的误报诊断 + 物理规则过滤 + 留一法定稿（把 0° 那套打法通用化）。

用法：
    python tools/c_angle_opt.py --angle 45度
    python tools/c_angle_opt.py --angle 90度

特征（全部只依赖轨迹与预测本身，测试时可得）：
    dx      预测点 x 与该视频轨迹 x 中位的距离（px）—— 落点应在球台投影带内
    dx_rel  同上，但除以轨迹 x 的 (p90-p10)，用于跨机位迁移
    rev     拐点处水平速度是否反号（1=反号）—— 球拍击球才反号
    env     候选点与"局部下包络"的距离（px，<=0 表示它就是局部最低点）
            窗口 = 候选点前后各 env_span 帧（与 bounce_detector 定稿的 8 一致）
    conf    检测置信度
    akink   |kink| 幅度
    spd     候选点处的图像速度（px/帧）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_conf_filter import build, match_count, prf      # noqa: E402
from c_angle0_filter import build as _b0               # noqa: F401,E402
from bounce_detector import kink_value                 # noqa: E402


def extract(angle_want: str):
    """返回 {vid: [ {…特征…, tp: bool} ]}，包含基线预测与补丁新增点。"""
    data, gt, angle_of = build()          # data[vid] = (base_list, extra_list_with_conf)
    from c_replay import load_cache
    cache = load_cache()
    out = {}
    for vid in sorted(cache):
        if angle_of[vid] != angle_want:
            continue
        recs = cache[vid]["recs"]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        idx = {t[0]: i for i, t in enumerate(traj)}
        xs = [t[1] for t in traj]
        med = float(np.median(xs))
        spread = float(np.percentile(xs, 90) - np.percentile(xs, 10)) + 1e-6
        b, e = data[vid]
        preds = [{"frame_id": p["frame_id"], "x": p["x"], "y": p["y"],
                  "conf": p.get("conf", 1.0), "src": "base"} for p in b]
        preds += [{"frame_id": p["frame_id"], "x": p["x"], "y": p["y"],
                   "conf": p.get("conf", 1.0), "src": "extra"} for p in e]
        preds.sort(key=lambda p: p["frame_id"])
        gts = gt.get(vid, [])
        # 标 TP/FP：整体一对一匹配（含基线+补丁）
        if preds and gts:
            BIG = 1e9
            C = np.full((len(preds), len(gts)), BIG)
            for i, p in enumerate(preds):
                for j, g in enumerate(gts):
                    if abs(p["frame_id"] - g["frame_id"]) <= 1:
                        d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                        if d <= 50:
                            C[i, j] = abs(p["frame_id"] - g["frame_id"]) * 1000 + d
            from scipy.optimize import linear_sum_assignment
            ri, ci = linear_sum_assignment(C)
            tpset = {int(i) for i, j in zip(ri, ci) if C[i, j] < BIG}
        else:
            tpset = set()
        rows = []
        for i, p in enumerate(preds):
            k = idx.get(p["frame_id"] + 1)
            f = {"dx": abs(p["x"] - med), "dx_rel": abs(p["x"] - med) / spread,
                 "rev": 0.0, "env": np.nan, "conf": float(p["conf"]),
                 "akink": np.nan, "spd": np.nan, "src": p["src"],
                 "vxb": np.nan, "vxa": np.nan,
                 "frame_id": p["frame_id"], "x": p["x"], "y": p["y"],
                 "tp": i in tpset}
            if k is not None and 1 <= k < len(traj) - 1:
                f["akink"] = abs(kink_value(traj, k))
                dt = max(1.0, traj[k + 1][0] - traj[k - 1][0])
                f["spd"] = float(np.hypot(traj[k + 1][1] - traj[k - 1][1],
                                          traj[k + 1][2] - traj[k - 1][2]) / dt)
            if k is not None and k >= 2 and k + 2 < len(traj):
                vx_b = (traj[k][1] - traj[k - 2][1]) / max(1.0, traj[k][0] - traj[k - 2][0])
                vx_a = (traj[k + 2][1] - traj[k][1]) / max(1.0, traj[k + 2][0] - traj[k][0])
                f["rev"] = 1.0 if vx_b * vx_a < 0 else 0.0
                f["vxb"], f["vxa"] = float(vx_b), float(vx_a)
            if k is not None:
                # env_span 与 bounce_detector.py 的定稿默认值保持一致（8，见其注释）
                lo, hi = max(0, k - 8), min(len(traj), k + 9)
                f["env"] = float(max(t[2] for t in traj[lo:hi]) - traj[k][2])
            rows.append(f)
        out[vid] = rows
    return out


def stats(rows_by_vid) -> None:
    allr = [r for v in rows_by_vid.values() for r in v]
    tp = [r for r in allr if r["tp"]]
    fp = [r for r in allr if not r["tp"]]
    print(f"预测 {len(allr)} 个：TP {len(tp)}  FP {len(fp)}")
    print(f"\n{'特征':<10}{'TP 中位':>12}{'FP 中位':>12}{'标准化差':>10}   分布(TP) / (FP)")
    for key in ("dx", "dx_rel", "rev", "env", "conf", "akink", "spd"):
        a = np.array([r[key] for r in tp], float)
        b = np.array([r[key] for r in fp], float)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if not len(a) or not len(b):
            continue
        spread = (np.mean(a) - np.mean(b)) / (np.std(np.r_[a, b]) + 1e-9)
        print(f"{key:<10}{np.median(a):>12.2f}{np.median(b):>12.2f}{spread:>10.2f}   "
              f"{np.percentile(a, 90):.1f} / {np.percentile(b, 90):.1f}  (p90)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", required=True)
    args = ap.parse_args()
    rows = extract(args.angle)
    print(f"=== 视角 {args.angle}（{len(rows)} 条视频）===")
    stats(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
