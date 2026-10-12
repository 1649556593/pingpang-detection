#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/check_strip_follows_ball.py —— **不弹窗**的离线校验：连拍条到底有没有"追着球"。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它（用户 2026-10-12 反馈 1）
═══════════════════════════════════════════════════════════════════════════════
用户原话："你为什么会改左边下方的连续帧的情况？之前的连续帧一直在追着 GT，或者追着
我们自己标定的点。现在你最下面能看到的连续帧，永远是窗口的同一个位置，但是球不在里面。"

真因（已定位）：旧 `show()` 把 **锚点帧**的 ROI 中心 `it["center"]` 当成 ±3 帧**所有** tile
的中心 ⇒ 球在 6 帧里早就飞出 220×220 的小窗口了。

本脚本**复用 GUI 的同一条取点路径**（`review_gui.strip_known_pt` +
`build_review.strip_centers`），逐帧量三件事：
  · `d_new` = 该帧**人工标注球心**离"新做法给出的 tile 中心"多远（像素）
  · `d_old` = 同一个球心离"旧做法（锚点中心）"多远 —— 用来证明旧 bug 是真的
  · tile 半径 r=110 ⇒ `d > r` 表示**球完全不在窗口里**（用户看到的就是这个）

判据（任一例失败 ⇒ 退出码 1）：
  ① 每一帧只要有 GT 球心，`d_new ≤ 0.35·r`（球基本居中）；
  ② 不存在"GT 球心跑出窗口"（`d_new > r`）的帧；
  ③ 插值/回退路径给出的中心必须落在画面内。
⚠ 与 `check_fill_marks.py` 一样：**能在离线做的校验，绝不放进 GUI 自检**
（GUI 自检里循环跑多例会把 Tk 主循环阻塞、窗口看起来卡死，已踩过一次）。

用法：
  .venv\\Scripts\\python A_audit\\check_strip_follows_ball.py                 # 默认查第三轮（补点）
  .venv\\Scripts\\python A_audit\\check_strip_follows_ball.py --dir A_audit\\out\\review_fn
  .venv\\Scripts\\python A_audit\\check_strip_follows_ball.py --limit 15 --r 110
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_review as br                                  # noqa: E402
from review_gui import strip_known_pt                     # noqa: E402
import av                                                 # noqa: E402

SPAN = 3          # 与 review_gui.show() 一致：左右各 3 帧
TILE_R = 110      # 与 review_gui.show() 一致：每格半径（原图像素）


def check_concat() -> list[str]:
    """⑤ `strip_concat` 的合成单元测试（**不读视频**，秒级）。

    为什么要它：各格高度可能不同（裁剪被画面上下边缘夹住），旧写法
    `hconcat([s[:hh] for s in tiles])` 会**把球切掉**。这里用三块高度不同、
    "球点行"位置不同的假 tile，断言拼完之后：
      · 三格的球点落在**同一条水平线**上（对齐）；
      · 每一格的那一行都还在（内容没被切掉）。
    """
    fails = []
    tiles, pts = [], []
    for h, py in ((120, 10), (200, 150), (90, 88)):
        t = np.zeros((h, 40, 3), np.uint8)
        t[py, :, :] = (0, 0, 255)          # 用一行"红"表示球点所在行
        tiles.append(t)
        pts.append((20.0, float(py)))
    out = br.strip_concat(tiles, pts)
    rows = []
    for i in range(3):
        idx = np.nonzero(out[:, i * 40 + 20, 2] > 200)[0]
        rows.append(int(idx[0]) if len(idx) else -1)
    ok = len(set(rows)) == 1 and rows[0] >= 0
    print(f"[check] strip_concat 合成用例：三格球点行={rows}，拼图 {out.shape[1]}x{out.shape[0]}"
          f"  {'OK（对齐且未切掉）' if ok else '❌ FAIL'}")
    if not ok:
        fails.append(f"strip_concat 未对齐或切掉了内容：rows={rows}")
    return fails


def load_gts() -> dict:
    """验证集 GT 落点（按 video_id 分组），与 GUI 读的是同一个文件。"""
    out: dict[str, list] = defaultdict(list)
    p = br.PUBLIC / "gt_public.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                out[g["video_id"]].append(g)
    return out


def paths_for(vid: str, manifest: dict):
    """与 review_gui.App.item_paths 同一套规则（不依赖 Tk）。"""
    if vid.startswith("train_"):
        g, i = vid.split("_")[1], vid.split("_")[2]
        return (br.TRAIN_ROOT / "rallies_videos" / g / f"{i}.mp4",
                br.TRAIN_CACHE / g / f"{vid}.jsonl", True)
    return (br.PUBLIC / manifest[vid]["path"], br.VAL_CACHE / f"{vid}.jsonl", False)


def frames_of(vpath: Path, want: set[int]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    if not vpath.exists() or not want:
        return out
    cont = av.open(str(vpath))
    try:
        st = cont.streams.video[0]
        mx = max(want)
        for i, fr in enumerate(cont.decode(st)):
            if i in want:
                out[i] = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
            if i >= mx:
                break
    finally:
        cont.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "A_audit" / "out" / "review_fill"))
    ap.add_argument("--limit", type=int, default=0, help="只查前 N 例（0=全查）")
    ap.add_argument("--r", type=int, default=TILE_R, help="每格半径（必须与 GUI 一致）")
    ap.add_argument("--out", default="", help="明细 JSON（默认按队列名自动命名）")
    args = ap.parse_args()

    d = Path(args.dir)
    items = [json.loads(l) for l in (d / "items.jsonl").read_text(encoding="utf-8")
             .splitlines() if l.strip()]
    if args.limit:
        items = items[:args.limit]
    if not items:
        print(f"队列为空：{d / 'items.jsonl'}")
        return 2

    man = json.loads((br.PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    manifest = {v["video_id"]: v for v in man["videos"]}
    gts = load_gts()
    r = int(args.r)

    by_vid: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_vid[it["video_id"]].append(it)

    rows = []
    tag_count: dict[str, int] = defaultdict(int)
    for vi, (vid, its) in enumerate(sorted(by_vid.items()), 1):
        vpath, cpath, is_train = paths_for(vid, manifest)
        if not vpath.exists():
            print(f"  [{vi}/{len(by_vid)}] {vid}: ⚠ 视频不存在 {vpath}")
            continue
        _head, drows = br.load_cache(cpath) if cpath.exists() else ({}, {})
        ann = br.train_ann_for(vid) if is_train else {}
        want = set()
        for it in its:
            fa = int(it["frame"])
            want.update(range(max(0, fa - SPAN), fa + SPAN + 1))
        frames = frames_of(vpath, want)
        for it in its:
            fa = int(it["frame"])
            win = list(range(max(0, fa - SPAN), fa + SPAN + 1))
            cx, cy = it["center"]

            def pt(ff, _vid=vid, _tr=is_train, _ann=ann, _rows=drows):
                return strip_known_pt(ff, vid=_vid, is_train=_tr, ann=_ann,
                                      rows=_rows, gts=gts)

            cents = br.strip_centers(win, pt, (cx, cy))
            n_gt = n_out_new = n_out_old = 0
            dnew, dold = [], []
            for ff in win:
                b2 = (ann.get(ff) or {}).get("ball") if is_train else None
                if b2 is None:
                    continue
                gx, gy = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
                tx, ty, _tag = cents[ff]
                dn = float(np.hypot(gx - tx, gy - ty))
                do = float(np.hypot(gx - cx, gy - cy))
                dnew.append(dn)
                dold.append(do)
                n_gt += 1
                n_out_new += int(dn > r)
                n_out_old += int(do > r)
            # ④ 插值/回退点必须落在画面内（用该帧真实尺寸判，取不到帧就用锚点帧尺寸）
            bad_c = 0
            for ff in win:
                im = frames.get(ff)
                if im is None:
                    continue
                tx, ty, _t = cents[ff]
                if not (0 <= tx < im.shape[1] and 0 <= ty < im.shape[0]):
                    bad_c += 1
            rows.append({
                "id": it["id"], "video_id": vid, "frame": fa,
                "n_gt_frames": n_gt,
                "median_d_new": round(statistics.median(dnew), 2) if dnew else None,
                "max_d_new": round(max(dnew), 2) if dnew else None,
                "median_d_old": round(statistics.median(dold), 2) if dold else None,
                "max_d_old": round(max(dold), 2) if dold else None,
                "out_new": n_out_new, "out_old": n_out_old,
                "center_out_of_frame": bad_c,
                "tags": [cents[ff][2] for ff in win],
            })
            for ff in win:
                tag_count[cents[ff][2]] += 1
        print(f"  [{vi}/{len(by_vid)}] {vid}  {len(its)} 例", flush=True)

    dn = [x["median_d_new"] for x in rows if x["median_d_new"] is not None]
    do = [x["median_d_old"] for x in rows if x["median_d_old"] is not None]
    mx = [x["max_d_new"] for x in rows if x["max_d_new"] is not None]
    out_new = sum(x["out_new"] for x in rows)
    out_old = sum(x["out_old"] for x in rows)
    bad_c = sum(x["center_out_of_frame"] for x in rows)
    n_gt = sum(x["n_gt_frames"] for x in rows)
    fails = [x for x in rows
             if (x["max_d_new"] is not None and x["max_d_new"] > 0.35 * r)
             or x["out_new"] or x["center_out_of_frame"]]

    print(f"\n[check] 队列 {d.name}：{len(rows)} 例 / {n_gt} 个「有 GT 球心」的连拍帧；"
          f"tile 半径 r={r}px（窗口 {2*r}×{2*r}）")
    print(f"[check] 球心到**新做法**的 tile 中心：中位 "
          f"{statistics.median(dn) if dn else -1:.2f}px  max {max(mx) if mx else -1:.2f}px")
    print(f"[check] 同一批球心到**旧做法**（锚点中心）：中位 "
          f"{statistics.median(do) if do else -1:.2f}px")
    print(f"[check] 球**完全跑出窗口**（d > r）的帧：新做法 {out_new} 帧，"
          f"旧做法 {out_old} 帧  ⇒ "
          f"{'✅ 修好了' if out_new == 0 and out_old > 0 else ('✅ 本来就全在窗口内' if out_new == 0 else '❌ 仍有跑出窗口的')}")
    print(f"[check] 插值/回退中心落在画面外：{bad_c} 帧（必须为 0）")
    print(f"[check] 每格中心的来源分布：{dict(sorted(tag_count.items()))}")
    if fails:
        print(f"[check] ❌ {len(fails)} 例不达标：")
        for x in fails[:15]:
            print(f"        {x}")
    else:
        print("[check] ✅ 每一例的每一格都在追那一帧自己的球点（球不会飞出窗口）")

    outp = Path(args.out) if args.out else (
        REPO / "A_audit" / "out" / f"strip_follow_check_{d.name}.json")
    outp.write_text(json.dumps(
        {"dir": str(d), "r": r, "span": SPAN, "n_items": len(rows), "n_gt_frames": n_gt,
         "out_new": out_new, "out_old": out_old, "center_out_of_frame": bad_c,
         "tag_count": dict(tag_count), "rows": rows},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[check] 明细：{outp}")
    fails += check_concat()
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
