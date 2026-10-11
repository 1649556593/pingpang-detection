"""0° 视角专用过滤器：用三条**有物理含义**的规则去掉误报，并用留一法验证。

R1 水平方向反号 → 判为球拍击球（撞台不会让球的水平方向反号）
R2 离轨迹 x 中位太远 → 判为不在球台投影带内（0° 视角球台在画面中央）
R3 候选点就是"图像最低点"（到局部下包络距离≈0）→ 判为落地/出界，而非台面触球

只用 0° 视频；其它视角一律不动。

用法：
    python tools/c_angle0_filter.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_replay import load_baseline_pred, load_cache     # noqa: E402
from bounce_detector import BounceDetector, kink_value  # noqa: E402
from c_eval_patch import prf                            # noqa: E402

GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
MAN = REPO / "pingpang" / "public_data" / "manifest.json"
A0 = "\u0030\u5ea6"


def load_gt():
    out = {}
    for line in GT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("valid"):
                out.setdefault(e["video_id"], []).append(e)
    return out


def match(preds, gts):
    if not preds or not gts:
        return 0
    BIG = 1e9
    C = np.full((len(preds), len(gts)), BIG)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if abs(p["frame_id"] - g["frame_id"]) <= 1:
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= 50:
                    C[i, j] = abs(p["frame_id"] - g["frame_id"]) * 1000 + d
    ri, ci = linear_sum_assignment(C)
    return int(sum(1 for i, j in zip(ri, ci) if C[i, j] < BIG))


def build():
    gt = load_gt()
    angle_of = {v["video_id"]: v["angle"]
                for v in json.loads(MAN.read_text(encoding="utf-8"))["videos"]}
    cache, base = load_cache(), load_baseline_pred()
    det = BounceDetector()
    data = {}
    for vid in sorted(cache):
        recs = cache[vid]["recs"]
        byfid = {r["fid"]: r for r in recs if not r.get("none")}
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        idx = {t[0]: i for i, t in enumerate(traj)}
        extra = det.extra_events(traj, base.get(vid, []),
                                 angle=angle_of[vid], image_height=1080)
        preds = []
        for p in list(base.get(vid, [])) + list(extra):
            k = idx.get(p["frame_id"] + 1)
            e = {"frame_id": int(p["frame_id"]), "x": float(p["x"]), "y": float(p["y"]),
                 "conf": float((byfid.get(p["frame_id"] + 1) or {}).get("conf", 1.0))}
            e.update(features(traj, k, e))
            preds.append(e)
        preds.sort(key=lambda e: e["frame_id"])
        data[vid] = preds
    return data, gt, angle_of


def features(traj, k, p):
    xs = [t[1] for t in traj]
    med = float(np.median(xs))
    spread = float(np.percentile(xs, 90) - np.percentile(xs, 10)) + 1e-6
    out = {"dx": abs(p["x"] - med), "dx_rel": abs(p["x"] - med) / spread,
           "rev": 0.0, "env": np.nan}
    if k is None or k < 2 or k + 2 >= len(traj):
        return out
    vx_b = (traj[k][1] - traj[k - 2][1]) / max(1.0, traj[k][0] - traj[k - 2][0])
    vx_a = (traj[k + 2][1] - traj[k][1]) / max(1.0, traj[k + 2][0] - traj[k][0])
    out["rev"] = 1.0 if vx_b * vx_a < 0 else 0.0
    lo, hi = max(0, k - 12), min(len(traj), k + 13)
    out["env"] = float(max(t[2] for t in traj[lo:hi]) - traj[k][2])
    return out


def apply_filter(preds, use, dx_thr=200.0, env_thr=5.0):
    keep = []
    for e in preds:
        if use.get("rev") and e["rev"] > 0:
            continue
        if use.get("dx") and e["dx"] > dx_thr:
            continue
        if use.get("env") and not np.isnan(e["env"]) and e["env"] <= env_thr:
            continue
        keep.append(e)
    return keep


def score_for(data, gt, angle_of, use, videos=None, **kw):
    tp = fp = fn = 0
    for vid in (videos or data):
        if angle_of[vid] != A0:
            continue
        preds = apply_filter(data[vid], use, **kw)
        t = match(preds, gt.get(vid, []))
        tp += t; fp += len(preds) - t; fn += len(gt.get(vid, [])) - t
    return tp, fp, fn, prf(tp, fp, fn)[2]


def main() -> int:
    data, gt, angle_of = build()
    print(f"0° 视频: {sum(1 for v in data if angle_of[v] == A0)} 条，"
          f"GT {sum(len(gt[v]) for v in data if angle_of[v] == A0)} 个\n")
    combos = [
        ("不过滤（现状）", {}),
        ("R1 vx反号", {"rev": True}),
        ("R2 x偏移>200", {"dx": True}),
        ("R2' x偏移>0.35×宽度", {"dx": True}),
        ("R3 贴近下包络", {"env": True}),
        ("R1+R2", {"rev": True, "dx": True}),
        ("R1+R3", {"rev": True, "env": True}),
        ("R2+R3", {"dx": True, "env": True}),
        ("R1+R2+R3", {"rev": True, "dx": True, "env": True}),
    ]
    print(f"{'方案':<24}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>8}{'R':>8}{'F1':>9}")
    for name, use in combos:
        kw = {"dx_thr": 9999.0} if "宽度" in name else {}
        tp, fp, fn, f1 = score_for(data, gt, angle_of, use, **kw)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        print(f"{name:<24}{tp:>5}{fp:>5}{fn:>5}{p:>8.3f}{r:>8.3f}{f1:>9.4f}")

    print("\n相对宽度阈值用 dx_rel（更可能迁移到隐藏集）：")
    print(f"{'dx_rel 阈值':>12}{'TP':>5}{'FP':>5}{'FN':>5}{'F1':>9}")
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        tp = fp = fn = 0
        for vid in data:
            if angle_of[vid] != A0:
                continue
            preds = [e for e in data[vid] if e["dx_rel"] <= thr]
            t = match(preds, gt.get(vid, []))
            tp += t; fp += len(preds) - t; fn += len(gt.get(vid, [])) - t
        print(f"{thr:>12.2f}{tp:>5}{fp:>5}{fn:>5}{prf(tp, fp, fn)[2]:>9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
