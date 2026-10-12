#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/fill_preview.py —— 把补点实验结果渲染成图（给人眼看 + 报告配图）。

只读缓存/标注/视频，零推理。每例出两张图：
  <id>_frame.jpg  原帧 + 绿圈(标注球心) + 橙圈(补点) + 白圈(热图峰)
  <id>_heat.jpg   热图 panel（整帧叠加 + ROI 放大 + 峰特写），红叉=补点

用法：
  .venv\\Scripts\\python A_audit\\fill_preview.py --n-per-class 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import av                                      # noqa: E402
import build_review as br                      # noqa: E402
import fill_lab as fl                          # noqa: E402
from review_gui import draw_fill_marker        # noqa: E402

FILL_DIR = REPO / "A_audit" / "out" / "fill_lab"
OUT = FILL_DIR / "preview"


def read_frame(vid: str, g: str, stem: str, frame: int):
    p = br.TRAIN_ROOT / "rallies_videos" / g / f"{stem}.mp4"
    if not p.exists():
        return None
    cont = av.open(str(p))
    try:
        st = cont.streams.video[0]
        for i, fr in enumerate(cont.decode(st)):
            if i == frame:
                return cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
            if i > frame:
                break
    finally:
        cont.close()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fills = [json.loads(l) for l in
             (FILL_DIR / "fills.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    picks: dict[str, list] = {}
    for r in sorted(fills, key=lambda r: r.get("dist_gt", 9e9)):
        picks.setdefault(r["class"], []).append(r)
    chosen = []
    for cls, rows in picks.items():
        chosen += rows[:args.n_per_class]
    print(f"[preview] classes={list(picks)} chosen={len(chosen)}", flush=True)

    manifest = []
    for i, r in enumerate(chosen, 1):
        vid = r["video_id"]
        g, stem = vid.split("_")[1], vid.split("_")[2]
        img = read_frame(vid, g, stem, r["frame"])
        if img is None:
            print(f"  !! {vid} f{r['frame']}: 取帧失败", flush=True)
            continue
        h, w = img.shape[:2]
        head, rows = br.load_cache(br.TRAIN_CACHE / g / f"{vid}.jsonl")
        rec = br.train_ann_for(vid).get(r["frame"]) or {}
        ball = rec.get("ball")
        gt_pt = (((ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0) if ball
                 else tuple(r["gt_xy"]))
        shot = br.draw_full(img, ball=ball, people=rec.get("people", []),
                            table=rec.get("table"), det=None,
                            label=f"{vid} f{r['frame']}  {r['class']}  "
                                  f"dist={r.get('dist_gt')}px "
                                  f"({'IN' if r.get('in_50px') else 'OUT'} 50px)")
        draw_fill_marker(shot, (r["x"], r["y"]), 1.0,
                         f"FILL d={r.get('dist_gt')}px "
                         f"{'IN' if r.get('in_50px') else 'OUT'}", gt_pt=gt_pt)
        p1 = out / f"{i:02d}_{vid}_f{r['frame']}_frame.jpg"
        br.write_jpg(p1, shot)

        heat = fl.HeatReader().ch1(vid, r["frame"])
        p2 = None
        if heat is not None:
            hm, _full = br.heat_panel_poi(img, heat, gt_pt[0], gt_pt[1], box=(1280, 620),
                                          det=None, poi=gt_pt, fill=(r["x"], r["y"]),
                                          poi_tag="GT",
                                          label=f"HEAT ch1 f{r['frame']}")
            p2 = out / f"{i:02d}_{vid}_f{r['frame']}_heat.jpg"
            br.write_jpg(p2, hm)
        manifest.append({"video_id": vid, "frame": r["frame"], "class": r["class"],
                         "dist_gt": r.get("dist_gt"), "in_50px": r.get("in_50px"),
                         "fill_xy": [r["x"], r["y"]], "gt_xy": r["gt_xy"],
                         "frame_jpg": p1.name, "heat_jpg": None if p2 is None else p2.name,
                         "resp_pred": (r.get("heat") or {}).get("at_pred", {}).get("win_max"),
                         "resp_gt": (r.get("heat") or {}).get("at_gt", {}).get("win_max")})
        print(f"  [{i}/{len(chosen)}] {vid} f{r['frame']} {r['class']} "
              f"d={r.get('dist_gt')}px", flush=True)

    (out / "index.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[preview] {len(manifest)} 例 -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
