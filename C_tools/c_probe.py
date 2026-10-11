"""特征探测：为什么官方规则漏掉这 31 个真实落点？

做法：对每个**已知的漏检 GT 落点**（来自 A 的 fn_diag.json），
在检测缓存里取它附近的轨迹窗口，算几个候选特征，看哪一个的峰值
真正落在 GT 帧上。

候选特征（都要在**真实帧号**上算，缓存 fid = 真实帧 + 1）：
  y       球心纵坐标（官方规则用的特征）
  dy      y 的一阶差分（速度）
  ddy     y 的二阶差分（加速度/拐点强度）
  |dv|    速度矢量的变化幅度（二维拐点强度）

输出：每个特征「峰值帧 - GT 帧」的偏移分布。偏移为 0 的越多，说明该特征越准。

用法：python tools/c_probe.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

from c_replay import load_cache, load_known_gt      # noqa: E402


def build_series(recs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把缓存记录变成按**真实帧号**索引的序列。

    缓存第 fid 条记录描述的是真实第 fid-1 帧 ⇒ 真实帧 f 用 fid=f+1 的那条。
    """
    fid = np.array([r["fid"] for r in recs], dtype=float)
    ok = np.array([not r.get("none") for r in recs], dtype=bool)
    x = np.array([r.get("x", np.nan) for r in recs], dtype=float)
    y = np.array([r.get("y", np.nan) for r in recs], dtype=float)
    conf = np.array([r.get("conf", np.nan) for r in recs], dtype=float)
    # 真实帧号 = fid - 1
    frame = fid - 1.0
    return frame[ok], x[ok], y[ok], conf[ok]


def diff_at(frame: np.ndarray, val: np.ndarray, k: int) -> float:
    """val 在索引 k 处的一阶导数（按真实帧号间隔算，非等间隔也安全）。"""
    t0, t1, t2 = frame[k - 1], frame[k], frame[k + 1]
    if t1 == t0 or t2 == t1:
        return 0.0
    return 0.5 * ((val[k] - val[k - 1]) / (t1 - t0) + (val[k + 1] - val[k]) / (t2 - t1))


def main() -> None:
    cache = load_cache()
    known = load_known_gt()

    # 每个特征的「峰值相对 GT 帧的偏移」
    offsets: dict[str, list[int]] = {"y_max": [], "ddy_max": [], "vmag_min": [], "vmag_max": []}
    detail: list[dict] = []
    win = 4

    for vid, info in known.items():
        if vid not in cache:
            continue
        frame, x, y, conf = build_series(cache[vid]["recs"])
        for ev in info["fn_events"]:
            g = ev["frame_id"]
            idx = int(np.argmin(np.abs(frame - g)))
            lo, hi = max(1, idx - win), min(len(frame) - 1, idx + win + 1)
            if hi - lo < 3:
                continue

            seg_y = y[lo:hi]
            # 特征 1：y 的局部最大
            k_ymax = lo + int(np.argmax(seg_y))
            # 特征 2：y 的二阶差分绝对值最大（拐点最尖锐处）
            ddy = np.array([
                abs(y[k - 1] - 2 * y[k] + y[k + 1]) if lo <= k < hi else -np.inf
                for k in range(len(y))
            ])
            k_ddy = lo + int(np.argmax(ddy[lo:hi]))
            # 特征 3：二维速度大小的极小/极大（球转向 → 速度可能局部极小）
            vmag = np.zeros(len(frame))
            for k in range(1, len(frame) - 1):
                vx = diff_at(frame, x, k)
                vy = diff_at(frame, y, k)
                vmag[k] = float(np.hypot(vx, vy))
            k_vmin = lo + int(np.argmin(vmag[lo:hi]))
            k_vmax = lo + int(np.argmax(vmag[lo:hi]))

            for name, k in (("y_max", k_ymax), ("ddy_max", k_ddy),
                            ("vmag_min", k_vmin), ("vmag_max", k_vmax)):
                offsets[name].append(int(round(frame[k] - g)))

            detail.append({
                "video": vid, "gt_frame": g, "cause": ev["cause"],
                "y_max_df": int(round(frame[k_ymax] - g)),
                "ddy_max_df": int(round(frame[k_ddy] - g)),
                "vmag_min_df": int(round(frame[k_vmin] - g)),
                "vmag_max_df": int(round(frame[k_vmax] - g)),
                "y_span": float(np.nanmax(seg_y) - np.nanmin(seg_y)),
            })

    print(f"参与统计的漏检 GT: {len(detail)} 个（窗口 ±{win} 帧）\n")
    print("── 各特征峰值相对 GT 帧的偏移分布（|偏移|<=1 才算命中）──")
    print(f"{'特征':<12}{'命中(<=1帧)':>12}{'命中率':>10}   偏移直方图")
    for name, offs in offsets.items():
        hit = sum(1 for o in offs if abs(o) <= 1)
        hist = Counter(offs)
        hist_s = " ".join(f"{k}:{hist[k]}" for k in sorted(hist))
        print(f"{name:<12}{hit:>9}/{len(offs):<3}{hit / max(1, len(offs)):>10.1%}   {hist_s}")

    Path(REPO / "A_tools" / "out" / "c_probe.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n明细已写入 A_tools/out/c_probe.json")


if __name__ == "__main__":
    main()
