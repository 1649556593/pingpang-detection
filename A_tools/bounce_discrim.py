"""触台信号判别力分析（验证集，有真值）：在 92 个真实触台上量"哪个信号最会挑出触台帧"。

═══════════════════════════════════════════════════════════════════════════════
与 bounce_signal.py（训练集）的分工
═══════════════════════════════════════════════════════════════════════════════
    bounce_signal.py  : 训练集、无事件标注，只能看**信号形状**（发现 y 局部极大点
                        的 dy 中位是 **+0.20** ⇒ 它并不在真正的转折处，这是官方规则
                        产生 1~2 帧帧号误差的根因）；
    本文件            : 验证集、有 92 个真实触台帧 ⇒ 可以算**判别力**（真触台 vs 非触台）。

═══════════════════════════════════════════════════════════════════════════════
被检验的物理假设
═══════════════════════════════════════════════════════════════════════════════
触台不是"y 的抛物线顶点"，而是**速度折角（kink）**：
    · 触台前：球在竖直方向下落，dy/dt < 0（图像 y 向下，下落 = y 增大 ⇒ 注意符号约定见下）；
    · 触台瞬间：竖直速度反向并被恢复系数衰减；
    · 触台后：球上升，dy/d 变号。
⇒ 所以正确的判据统计量是**该点两侧的斜率差**，而不是"该点是否比左右都大"。

⚠ 符号约定（本仓库最易搞错的地方，写死在这里）：
    图像坐标 y 向下为正 ⇒ **下落时 y 增大、dy > 0；上升时 dy < 0**。
    因此"下落转上升"= dy 由 **正转负**。官方 `solution.py` 的局部极大
    （`y > prev_y and y >= next_y`）与之等价，但因为是整数比较，在平台区会偏移 1~2 帧。

═══════════════════════════════════════════════════════════════════════════════
判据（每个都独立可验收）
═══════════════════════════════════════════════════════════════════════════════
    flip      : 两侧斜率符号翻转（sign(sl_left) > 0 > sign(sl_right)，即下落转上升）
    kink      : |sl_right - sl_left|（折角幅度，两符号都对时才有物理意义）
    fall_norm : 用左侧斜率把候选点"回推"到拐点的**亚帧定位** t* = 两直线交点横坐标

用法：
    .venv\\Scripts\\python -m A_tools.bounce_discrim --json A_tools/out/bounce_discrim.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
CACHE_VAL = REPO / "A_tools" / "cache" / "pingpang_val"
CONF_TH = 0.75
HALF = 3          # 两侧各取 3 个点做直线拟合


def load_gt() -> list[dict]:
    return [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_traj(cache_dir: Path, conf_th: float = CONF_TH) -> dict[str, list[tuple[int, float, float]]]:
    """{video_id: [(real_frame, x, y), ...]}；real = fid - 1（见 event_lab 说明）。"""
    out: dict[str, list[tuple[int, float, float]]] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            rows = [json.loads(l) for l in f if l.strip()]
        out[head["video_id"]] = [(r["fid"] - 1, r["x"], r["y"]) for r in rows
                                 if not r.get("none") and r["conf"] >= conf_th]
    return out


def signals_at(traj: list[tuple[int, float, float]], i: int) -> dict | None:
    """在第 i 个轨迹点处算各判据。要求左右各有 HALF 个**帧号连续**的邻点。"""
    n = len(traj)
    if i - HALF < 0 or i + HALF >= n:
        return None
    seg = traj[i - HALF:i + HALF + 1]
    f = np.array([s[0] for s in seg], dtype=np.float64)
    if np.ptp(np.diff(f)) > 1:            # 有缺口 ⇒ 差分/拟合都不可信
        return None
    x = np.array([s[1] for s in seg], dtype=np.float64)
    y = np.array([s[2] for s in seg], dtype=np.float64)
    t = f - f[HALF]
    L = slice(0, HALF + 1)
    R = slice(HALF, HALF * 2 + 1)
    sl_l, il = np.polyfit(t[L], y[L], 1)
    sl_r, ir = np.polyfit(t[R], y[R], 1)
    vx_l = np.polyfit(t[L], x[L], 1)[0]
    vx_r = np.polyfit(t[R], x[R], 1)[0]
    spd_l = float(np.hypot(vx_l, sl_l))
    spd_r = float(np.hypot(vx_r, sl_r))
    # 两条直线的交点 = 折角时刻（亚帧）
    dt = np.inf
    if abs(sl_r - sl_l) > 1e-9:
        dt = (il - ir) / (sl_r - sl_l)
    return {
        "frame": float(f[HALF]), "x": float(x[HALF]), "y": float(y[HALF]),
        "sl_l": float(sl_l), "sl_r": float(sl_r),
        "kink": float(abs(sl_r - sl_l)),
        "flip": bool(sl_l > 0 > sl_r),          # 图像 y 向下：下落(dy>0) → 上升(dy<0)
        "spd_l": spd_l, "spd_r": spd_r,
        "spd_ratio": float(spd_r / spd_l) if spd_l > 1e-6 else np.nan,
        "xspd_jump": float(abs(vx_r - vx_l)),
        "dt": float(dt),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="触台信号判别力分析（验证集，有真值）")
    ap.add_argument("--cache", default=str(CACHE_VAL))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    gt = load_gt()
    traj = load_traj(Path(a.cache))
    valid = [g for g in gt if g.get("valid", True)]
    print(f"验证集轨迹 {len(traj)} 条 / GT 有效触台 {len(valid)} 个 / 两侧拟合各取 {HALF} 点\n")

    pos: list[dict] = []      # 真触台所在轨迹点
    neg: list[dict] = []      # 其它轨迹点
    skipped = 0
    for g in valid:
        tr = traj.get(g["video_id"])
        if not tr:
            continue
        idx = [i for i, p in enumerate(tr) if p[0] == g["frame_id"]]
        if not idx:
            # ±1 帧内找最近点（触台帧本身可能没检出）
            cand = [(abs(p[0] - g["frame_id"]), i) for i, p in enumerate(tr)
                    if abs(p[0] - g["frame_id"]) <= 1]
            if not cand:
                skipped += 1
                continue
            i = min(cand)[1]
        else:
            i = idx[0]
        s = signals_at(tr, i)
        if s is None:
            skipped += 1
            continue
        s["video_id"] = g["video_id"]
        s["gt_frame"] = g["frame_id"]
        s["offset"] = tr[i][0] - g["frame_id"]
        pos.append(s)

        for j in range(len(tr)):
            if abs(tr[j][0] - g["frame_id"]) <= 3:      # 真触台 ±3 帧内不算负样本
                continue
            s2 = signals_at(tr, j)
            if s2 is not None:
                s2["video_id"] = g["video_id"]
                neg.append(s2)

    # 负样本去重（同一轨迹点可能被多个 GT 判为负）
    seen = set()
    neg_u = []
    for s in neg:
        k = (s["video_id"], s["frame"])
        if k not in seen:
            seen.add(k)
            neg_u.append(s)
    neg = neg_u

    print(f"正样本（真触台）{len(pos)} 个 / 负样本（非触台轨迹点）{len(neg)} 个"
          f" / 因缺口或缺检跳过 {skipped} 个\n")

    def auc(sig: str, positive_is_large: bool = True) -> float:
        p = np.array([s[sig] for s in pos], dtype=np.float64)
        q = np.array([s[sig] for s in neg], dtype=np.float64)
        p = p[np.isfinite(p)]; q = q[np.isfinite(q)]
        if len(p) == 0 or len(q) == 0:
            return float("nan")
        # Mann-Whitney U / (n*m)
        allv = np.concatenate([p, q])
        r = allv.argsort().argsort() + 1
        rp = r[:len(p)].sum()
        u = rp - len(p) * (len(p) + 1) / 2
        a = u / (len(p) * len(q))
        return a if positive_is_large else 1 - a

    print(f"{'信号':>12s}{'AUC':>9s}{'真触台中位':>13s}{'非触台中位':>13s}{'方向':>8s}")
    rows = [
        ("kink", True), ("flip", True), ("sl_l", False), ("sl_r", True),
        ("spd_ratio", False), ("xspd_jump", True),
    ]
    out = {}
    for sig, big in rows:
        p = np.array([s[sig] for s in pos], dtype=np.float64)
        q = np.array([s[sig] for s in neg], dtype=np.float64)
        A = auc(sig, big)
        out[sig] = {"auc": round(float(A), 4),
                    "pos_median": round(float(np.nanmedian(p)), 3),
                    "neg_median": round(float(np.nanmedian(q)), 3),
                    "direction": "越大越像" if big else "越小越像"}
        print(f"{sig:>12s}{A:>9.3f}{np.nanmedian(p):>13.2f}{np.nanmedian(q):>13.2f}"
              f"{out[sig]['direction']:>8s}")

    print("\n关键判读：")
    fl = np.array([s["flip"] for s in pos])
    print(f"  · 真触台中『两侧斜率翻转』占 {100*fl.mean():.1f}%  "
          f"⇒ 这是判据的**召回上限**（不翻转的点，任何基于斜率的规则都判不出）")
    dt = np.array([s["dt"] for s in pos])
    dt = dt[np.isfinite(dt)]
    off = np.array([s["offset"] for s in pos])
    print(f"  · 折角亚帧定位 dt 中位 {np.median(dt):+.2f} 帧（|dt|>1.5 视为不可信："
          f"{100*np.mean(np.abs(dt)>1.5):.0f}%）")
    print(f"  · 真触台所用轨迹点相对 GT 的帧偏移分布: "
          f"{dict(zip(*np.unique(off, return_counts=True)))}")
    kp = np.array([s["kink"] for s in pos])
    kn = np.array([s["kink"] for s in neg])
    print(f"  · kink 真触台 p10 {np.percentile(kp,10):.1f} / 非触台 p90 {np.percentile(kn,90):.1f} px/帧")
    # 简单阈值下的可分性（不是最终 F1，只看信号本身多干净）
    for th in (5, 10, 15, 20, 30):
        tpr = float(np.mean(kp > th)); fpr = float(np.mean(kn > th))
        print(f"    kink>{th:>2d}: 真触台命中 {100*tpr:5.1f}%  非触台误触 {100*fpr:5.1f}%")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(
            {"n_pos": len(pos), "n_neg": len(neg), "auc": out,
             "pos": pos, "neg_n": len(neg)}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
