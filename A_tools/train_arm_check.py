"""train_arm_check.py —— 把"臂 A 判据"从 **val-derived** 洗成 **train-verified**。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它（用户 2026-10-11 方针 2/3）
═══════════════════════════════════════════════════════════════════════════════
臂 A（跳变中性化）在**公开验证集**上 +0.0194 F1，但：
    · 增益 **82% 来自 v000117**，而它正是 D 报告点名的视频 ⇒ 属 **val-derived**；
    · 按新方针，**参数/判据必须在训练集上验**，val 只作冻结后的验收。
训练集有**逐帧球 bbox**（公开验证集没有）⇒ 可以直接检验：

    "被判为『孤立跳变』的那些点，**到底是不是离真球很远**？"
      · 通过（中位距离 ≥ 5× 未标点的中位距离）⇒ 判据在识别**假检测**，不是 val 拟合；
      · 不通过（被标点离 GT 球心很近）⇒ 那些点是**快球真检**，臂 A 属 val-fit，**必须撤掉**。

同时顺带两件事：
  ① **臂 C 的 hmean 假说**：按"到 GT 球心的距离"分箱，看 `hmean` 能否分开"远点(>50px)"与"近点(≤5px)"。
     若分不开，则臂 C 在 val 上的 +0.0131 更可能是噪声/val 拟合。
  ② **一处语义自查**：我注入器当时用"**所有有检测的行**"判跳变，而规则只用
     `conf >= 0.75` 的行进轨迹（缓存里有 0.70~0.75 的边界点）⇒ 两者**可能不是同一批点**。
     这里对 val 与 train 都算两种口径，量化这个差异。

用法：
    .venv\\Scripts\\python -m A_tools.train_arm_check --json A_audit\\out\\train_arm_check.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TRAIN_CACHE = REPO / "A_tools" / "cache" / "pingpang_train"
TRAIN_ANN = REPO / "pingpang" / "train_data" / "annotations"
VAL_CACHE = REPO / "A_tools" / "cache" / "pingpang_val" / "public"

CONF_TH = 0.75          # 官方进轨迹的门槛
JUMP_PX = 100.0         # 臂 A：单帧跳变阈值
JUMP_RATIO = 2.0        # 臂 A：三角形检验阈值
DIST_TOL = 50.0         # 官方坐标容差


def load_rows(p: Path) -> tuple[dict, list[dict]]:
    with p.open(encoding="utf-8") as fh:
        head = json.loads(fh.readline())
        rows = [json.loads(l) for l in fh if l.strip()]
    return head, rows


def ball_centers(ann_path: Path) -> dict[int, tuple[float, float]]:
    """逐帧球心：{frame_id: (cx, cy)}。取该帧第一个 label=='ball' 的 bbox 中心。"""
    if not ann_path.exists():
        return {}
    doc = json.loads(ann_path.read_text(encoding="utf-8"))
    out: dict[int, tuple[float, float]] = {}
    for fr in doc.get("frames", []):
        for a in fr.get("annotations", []):
            if a.get("label") != "ball":
                continue
            boxes = a.get("bbox_xyxy") or []
            if not boxes:
                continue
            x1, y1, x2, y2 = boxes[0]
            out[int(fr["frame_id"])] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            break
    return out


def traj_of(rows: list[dict], conf_th: float | None) -> list[tuple[int, float, float, float]]:
    """conf_th=None ⇒ 用"所有有检测的行"（我注入器的口径）；否则用规则口径。"""
    t = []
    for r in rows:
        if r.get("none"):
            continue
        if conf_th is not None and float(r["conf"]) < conf_th:
            continue
        t.append((int(r["fid"]), float(r["x"]), float(r["y"]), float(r["conf"])))
    return t


def flag_indices(traj: list[tuple]) -> list[int]:
    """臂 A 判据：两侧距离都 > JUMP_PX 且三角形比值 > JUMP_RATIO。"""
    out = []
    for i in range(1, len(traj) - 1):
        x0, y0 = traj[i - 1][1], traj[i - 1][2]
        x1, y1 = traj[i][1], traj[i][2]
        x2, y2 = traj[i + 1][1], traj[i + 1][2]
        d_prev = float(np.hypot(x1 - x0, y1 - y0))
        d_next = float(np.hypot(x2 - x1, y2 - y1))
        d_pn = max(float(np.hypot(x2 - x0, y2 - y0)), 1e-6)
        if d_prev > JUMP_PX and d_next > JUMP_PX and (d_prev + d_next) / d_pn > JUMP_RATIO:
            out.append(i)
    return out


def dist_to_gt(traj, i, gt: dict):
    """轨迹点 i 到该帧真实球心的距离（缓存第 fid 行 = 真实第 fid-1 帧）。"""
    g = gt.get(traj[i][0] - 1)
    if g is None:
        return None
    return float(np.hypot(traj[i][1] - g[0], traj[i][2] - g[1]))


def main() -> int:
    ap = argparse.ArgumentParser(description="训练集侧检验：臂 A 判据是否识别真假检测")
    ap.add_argument("--json", default=str(REPO / "A_audit" / "out" / "train_arm_check.json"))
    a = ap.parse_args()

    res: dict = {"params": {"conf_th": CONF_TH, "jump_px": JUMP_PX,
                            "jump_ratio": JUMP_RATIO, "dist_tol": DIST_TOL}}

    # ── 1. 训练集：臂 A 判据是否真的指向"坏检测" ──────────────────────────
    flag_d, ok_d, lost, n_traj, n_flag = [], [], 0, 0, 0
    hm_far, hm_near, hm_mid = [], [], []
    per_video = []
    files = sorted(TRAIN_CACHE.rglob("*.jsonl"))
    for p in files:
        head, rows = load_rows(p)
        vid = head["video_id"]
        g, n = vid.split("_")[1], vid.split("_")[2]
        gt = ball_centers(TRAIN_ANN / g / f"{n}.json")
        traj = traj_of(rows, CONF_TH)
        n_traj += len(traj)
        fl = set(flag_indices(traj))
        n_flag += len(fl)
        for i in range(1, len(traj) - 1):
            d = dist_to_gt(traj, i, gt)
            if d is None:
                lost += 1
                continue
            (flag_d if i in fl else ok_d).append(d)
        # hmean 分箱（单独遍历一次，拿 hmean）
        rowmap = {int(r["fid"]): r for r in rows if not r.get("none")}
        for i, t in enumerate(traj):
            if i == 0 or i == len(traj) - 1:
                continue
            d = dist_to_gt(traj, i, gt)
            if d is None:
                continue
            hm = float(rowmap.get(t[0], {}).get("hmean", 0.0))
            if d > DIST_TOL:
                hm_far.append(hm)
            elif d <= 5.0:
                hm_near.append(hm)
            else:
                hm_mid.append(hm)
        per_video.append({"video_id": vid, "n_traj": len(traj), "n_flag": len(fl)})
    res["train"] = {
        "n_videos": len(files), "n_traj_points": n_traj, "n_flagged": n_flag,
        "flag_rate_pct": round(100 * n_flag / max(n_traj, 1), 3),
        "n_points_without_gt_ball": lost,
        "flagged": {"n": len(flag_d),
                    "median_px": round(st.median(flag_d), 3) if flag_d else None,
                    "mean_px": round(st.fmean(flag_d), 3) if flag_d else None,
                    "p90_px": round(float(np.percentile(flag_d, 90)), 3) if flag_d else None,
                    "pct_over_tol": round(100 * sum(d > DIST_TOL for d in flag_d) / len(flag_d), 1)
                    if flag_d else None},
        "unflagged": {"n": len(ok_d),
                      "median_px": round(st.median(ok_d), 3) if ok_d else None,
                      "mean_px": round(st.fmean(ok_d), 3) if ok_d else None,
                      "p90_px": round(float(np.percentile(ok_d, 90)), 3) if ok_d else None,
                      "pct_over_tol": round(100 * sum(d > DIST_TOL for d in ok_d) / len(ok_d), 1)
                      if ok_d else None},
    }
    if flag_d and ok_d:
        res["train"]["median_ratio_flagged_over_unflagged"] = round(
            st.median(flag_d) / max(st.median(ok_d), 1e-9), 2)

    res["train_hmean_by_dist"] = {
        "far_gt_gt_50px": {"n": len(hm_far),
                           "median": round(st.median(hm_far), 6) if hm_far else None},
        "mid_5_to_50px": {"n": len(hm_mid),
                          "median": round(st.median(hm_mid), 6) if hm_mid else None},
        "near_gt_le_5px": {"n": len(hm_near),
                           "median": round(st.median(hm_near), 6) if hm_near else None},
    }

    # ── 2. 口径自查：判据用在"规则轨迹(conf>=0.75)" vs "所有检测行" ─────────
    sem = {}
    for name, root, conf_list in (("train", TRAIN_CACHE, (CONF_TH, None)),
                                  ("val", VAL_CACHE, (CONF_TH, None))):
        got = {}
        for ct in conf_list:
            nf = nt = 0
            for p in sorted(root.rglob("*.jsonl")):
                _, rows = load_rows(p)
                t = traj_of(rows, ct)
                nt += len(t)
                nf += len(flag_indices(t))
            got["traj_conf>=0.75" if ct is not None else "all_detections"] = {
                "n_points": nt, "n_flagged": nf,
                "rate_pct": round(100 * nf / max(nt, 1), 3)}
        sem[name] = got
    res["semantics_check"] = sem

    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    for _s in ("stdout", "stderr"):
        try:
            getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    raise SystemExit(main())
