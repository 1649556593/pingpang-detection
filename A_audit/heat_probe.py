#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/heat_probe.py —— 热图原图诊断：球心处的响应**到底长什么样**。

用户反馈"热图仍然是一条线"，我必须先量清楚"一条线"是**模型的响应本身**还是**我的显示**，
不能再靠猜。本脚本对同一批帧做三件事：

  1. **三通道都看**：热图缓存是 [old, mid, new] 三通道，官方只用 ch1（=真实帧 f）。
     但模型对"球"的响应未必在 ch1 最强 —— 如果球在 ch0/ch2 上，而 ch1 上只有桌线响应，
     那"一条线"就是**我只看 ch1** 造成的。
  2. **量形状**：在球心 ±25px 窗口内取 >50% 局部峰 的像素，算 面积 / 外接框 / 长宽比，
     区分"圆点状"与"条状"。用**命中帧**（阈值以上、确实检出球的帧）做对照基线。
  3. **量位置**：窗口内峰离真实球心多远。

用法：
  .venv\\Scripts\\python A_audit\\heat_probe.py --n 25
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_review as br      # noqa: E402
import fill_lab as fl          # noqa: E402

FILL_DIR = REPO / "A_audit" / "out" / "fill_lab"
H, W = 288, 512


class VolReader:
    """一次读整帧三通道（ch0/ch1/ch2）。"""

    def __init__(self):
        self.hr = fl.HeatReader()

    def vol(self, vid, f):
        bp = self.hr.bin_path(vid, "train")
        if bp is None:
            return None
        raw = None
        try:
            with open(bp, "rb") as fh:
                fh.seek((f + 1) * fl.HEAT_BYTES)
                raw = fh.read(fl.HEAT_BYTES)
        except OSError:
            return None
        if raw is None or len(raw) < fl.HEAT_BYTES:
            return None
        v = np.frombuffer(raw, dtype=np.int16).reshape(3, H, W).astype(np.float32)
        return v / fl.HEAT_Q


def shape_stats(heat2d, cx, cy, w, h, r_img=25.0, frac=0.5):
    """在 (cx,cy) 的 ±r_img 窗口里，量 >frac*窗内峰 的像素形状。"""
    sx, sy = w / float(W), h / float(H)
    hx, hy = cx / sx, cy / sy
    rx, ry = max(1, int(round(r_img / sx))), max(1, int(round(r_img / sy)))
    x0 = max(0, int(round(hx)) - rx); x1 = min(W, int(round(hx)) + rx + 1)
    y0 = max(0, int(round(hy)) - ry); y1 = min(H, int(round(hy)) + ry + 1)
    sub = heat2d[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    mx = float(sub.max())
    if mx <= 1e-6:
        return {"wmax": 0.0, "npx": 0, "bw": 0, "bh": 0, "elong": 0.0, "peak_d": None}
    iy, ix = np.unravel_index(int(sub.argmax()), sub.shape)
    px, py = (x0 + ix) * sx, (y0 + iy) * sy
    mask = sub > frac * mx
    ys, xs = np.nonzero(mask)
    bw = (xs.max() - xs.min() + 1) if len(xs) else 0
    bh = (ys.max() - ys.min() + 1) if len(ys) else 0
    return {"wmax": round(mx, 4), "npx": int(mask.sum()), "bw": int(bw), "bh": int(bh),
            "elong": round(max(bw, bh) / max(1, min(bw, bh)), 2),
            "peak_d": round(math.hypot(px - cx, py - cy), 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--out", default=str(FILL_DIR / "heat_probe.json"))
    args = ap.parse_args()

    vids = fl.list_videos()
    # 取前 N 条补点（按 fill_lab 顺序）与前 N 个命中帧做对照
    fills = [json.loads(l) for l in
             (FILL_DIR / "fills.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()][:args.n]
    vr = VolReader()
    rows = []
    for i, r in enumerate(fills, 1):
        vid = r["video_id"]
        f = int(r["frame"])
        g, stem = vid.split("_")[1], vid.split("_")[2]
        head, _rows = br.load_cache(fl.TRAIN_CACHE / g / f"{vid}.jsonl")
        w, h = int(head["w"]), int(head["h"])
        v = vr.vol(vid, f)
        if v is None:
            continue
        gx, gy = r["gt_xy"]
        per = {}
        for ch in range(3):
            per[f"ch{ch}"] = {
                "frame_hmax": round(float(v[ch].max()), 4),
                "at_gt": shape_stats(v[ch], gx, gy, w, h),
            }
        # 命中帧对照：同一视频里找一个有检测的帧
        hit_ref = None
        ann = br.train_ann_for(vid)
        for ff in range(max(0, f - 40), min(head["n_frames"], f + 40)):
            d = br.detect_at(_rows, ff)
            b = (ann.get(ff) or {}).get("ball")
            if d and b:
                vv = vr.vol(vid, ff)
                if vv is None:
                    continue
                hx = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                hit_ref = {"frame": ff,
                           **{f"ch{c}": {"frame_hmax": round(float(vv[c].max()), 4),
                                         "at_gt": shape_stats(vv[c], hx[0], hx[1], w, h)}
                              for c in range(3)}}
                break
        best = max(range(3), key=lambda c: (per[f"ch{c}"]["at_gt"]["wmax"] or 0))
        rows.append({"video_id": vid, "frame": f, "cls": r["class"],
                     "dist_gt": r.get("dist_gt"), "gt_xy": [gx, gy],
                     "ch": per, "best_ch_at_gt": best,
                     "ch1_pick": (r.get("heat") or {}).get("at_gt", {}).get("win_max"),
                     "hit_ref": hit_ref})
        print(f"  [{i}/{len(fills)}] {vid} f{f} {r['class']}: "
              f"at_gt wmax ch0={per['ch0']['at_gt']['wmax']:.3f}"
              f" ch1={per['ch1']['at_gt']['wmax']:.3f}"
              f" ch2={per['ch2']['at_gt']['wmax']:.3f} -> best=ch{best}", flush=True)

    # ── 汇总 ────────────────────────────────────────────────────────────
    def agg(which, key, field):
        vals = [x[which][key]["at_gt"][field] for x in rows
                if x.get(which) and x[which].get(key) and x[which][key]["at_gt"]]
        return vals

    summary = {"n": len(rows)}
    for c in range(3):
        k = f"ch{c}"
        wm = agg("ch", k, "wmax")
        el = [e for e in agg("ch", k, "elong") if e]
        np_ = agg("ch", k, "npx")
        summary[k] = {
            "gt_wmax_median": round(float(np.median(wm)), 4) if wm else None,
            "gt_wmax_max": round(float(np.max(wm)), 4) if wm else None,
            "n_gt_wmax_ge_050": sum(1 for x in wm if x >= 0.5),
            "n_gt_wmax_ge_070": sum(1 for x in wm if x >= 0.7),
            "elong_median": round(float(np.median(el)), 2) if el else None,
            "npx_median": float(np.median(np_)) if np_ else None,
        }
    summary["best_ch_counts"] = {f"ch{c}": sum(1 for x in rows if x["best_ch_at_gt"] == c)
                                 for c in range(3)}
    # 命中帧对照（只看 ch1 与"最佳通道"）
    hr_wm = [x["hit_ref"]["ch1"]["at_gt"]["wmax"] for x in rows
             if x.get("hit_ref") and x["hit_ref"]["ch1"]["at_gt"]]
    hr_el = [x["hit_ref"]["ch1"]["at_gt"]["elong"] for x in rows
             if x.get("hit_ref") and x["hit_ref"]["ch1"]["at_gt"]]
    hr_np = [x["hit_ref"]["ch1"]["at_gt"]["npx"] for x in rows
             if x.get("hit_ref") and x["hit_ref"]["ch1"]["at_gt"]]
    summary["hit_ref_ch1"] = {
        "n": len(hr_wm),
        "gt_wmax_median": round(float(np.median(hr_wm)), 4) if hr_wm else None,
        "elong_median": round(float(np.median(hr_el)), 2) if hr_el else None,
        "npx_median": float(np.median(hr_np)) if hr_np else None,
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n=== 汇总（窗口 = 球心 ±25px）===")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\n[heat_probe] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
