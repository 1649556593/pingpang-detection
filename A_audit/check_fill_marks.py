#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/check_fill_marks.py —— **不弹窗**的离线校验：橙圈到底有没有画到画面上。

为什么要有它（2026-10-12 用户两次反馈"找不到橙圈/有些帧没有"）：
  第一次我改了画法，但只在 GUI 的 `--selftest` 里验；而那个自检**必须开窗口**，
  又在里面循环跑 35 例 ⇒ Tk 主循环被阻塞、窗口看起来"卡死"，用户只能强行关掉。
  教训：**能在离线做的校验，绝不放进 GUI 自检**。

本脚本复现 `review_gui.show()` 的**同一套绘制路径与几何**（同一个 `draw_fill_marker`
与 `roi_geometry`，同样的 `thumbnail(box)` 缩放），然后逐像素数"橙色"：
  · 左上角主画面（整帧）
  · 右上角放大 ROI
  · 热图面板（heat_panel_poi，含 GT/FILL 标记）
任一例的主画面或放大 ROI 数不到橙色 ⇒ 退出码 1。

用法：
  .venv\\Scripts\\python A_audit\\check_fill_marks.py            # 默认查第三轮队列
  .venv\\Scripts\\python A_audit\\check_fill_marks.py --limit 5
"""

from __future__ import annotations

import argparse
import json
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

import av                                          # noqa: E402
import build_review as br                          # noqa: E402
import fill_lab as fl                              # noqa: E402
from review_gui import (fill_on_tile, roi_geometry, compute_boxes,  # noqa: E402
                        heat_render_box)

# 热图面板"没有被压扁"的绝对宽度下限（历史故障：面板被打回 221×156 的细带）
HEAT_MIN_W = 480


def tight_mask(a_rgb: np.ndarray) -> np.ndarray:
    """**紧**橙色判据：接近 (255,140,0)。

    为什么要紧：有些帧背景本身偏暖（地板/木色/皮肤），松判据会把一半画面算成"橙色"，
    差分就失去意义（实测有帧松判据下 187k 像素命中，而整图只有 371k）。
    紧判据下背景≈0，命中的只可能是我们画的橙圈/橙色文字（或画面里真的橙色物体）。
    """
    r = a_rgb[..., 0].astype(np.int16)
    g = a_rgb[..., 1].astype(np.int16)
    b = a_rgb[..., 2].astype(np.int16)
    return (np.abs(r - 255) <= 65) & (np.abs(g - 140) <= 75) & (b <= 95)


def near_orange(bgr: np.ndarray, box: tuple[int, int], pt_orig, origin=(0.0, 0.0),
                tile_scale: float = 1.0, rad: float | None = None):
    """按 GUI 的 `thumbnail(box)` 缩到显示尺寸后，数**补点应该在的位置附近**的紧橙色像素。

    返回 `(命中数, 显示坐标, 半径, 显示尺寸)`。
    位置换算是三段：原图坐标 → 减去 tile 原点 → 乘 tile 放大倍数 → 乘"tile→显示"的缩小比。
    这三段里漏掉任何一段，就是"橙圈跑掉/消失"的成因（本轮已踩过）。
    """
    from PIL import Image
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    im.thumbnail((int(box[0]), int(box[1])), Image.LANCZOS)
    a = np.asarray(im.convert("RGB")).astype(np.int16)
    m = tight_mask(a)
    th, tw = bgr.shape[:2]
    px = (float(pt_orig[0]) - origin[0]) * tile_scale * (im.size[0] / float(tw))
    py = (float(pt_orig[1]) - origin[1]) * tile_scale * (im.size[1] / float(th))
    if rad is None:
        rad = max(10.0, 20.0 * tile_scale * (im.size[0] / float(tw)) + 10.0)
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    disc = (xx - px) ** 2 + (yy - py) ** 2 <= rad * rad
    return int((m & disc).sum()), (int(round(px)), int(round(py))), float(rad), im.size


def shrink_count(bgr: np.ndarray, box: tuple[int, int]) -> tuple[int, tuple[int, int]]:
    """按 GUI 的 `Image.thumbnail(box)` 缩到显示尺寸，再数橙色像素。

    **必须走这一步**：屏幕上看到的是缩放后的图，直接在原图上数会高估
    （细线/小点可能被缩放抹掉 —— 这正是"看起来没有"的典型来源）。
    """
    from PIL import Image
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    im.thumbnail((int(box[0]), int(box[1])), Image.LANCZOS)
    a = np.asarray(im.convert("RGB"))
    return int(tight_mask(a).sum()), (im.size[0], im.size[1])


def frames_of(vid: str, g: str, stem: str, want: set[int]) -> dict[int, np.ndarray]:
    """一次解码把需要的帧全取出来（按视频分组，避免每例重解一遍）。"""
    p = br.TRAIN_ROOT / "rallies_videos" / g / f"{stem}.mp4"
    out: dict[int, np.ndarray] = {}
    if not p.exists() or not want:
        return out
    cont = av.open(str(p))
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
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "A_audit" / "out" / "fill_marks_check.json"))
    args = ap.parse_args()

    items = [json.loads(l) for l in
             (Path(args.dir) / "items.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    fills = [it for it in items if it.get("fill")]
    if args.limit:
        fills = fills[:args.limit]
    if not fills:
        print("队列里没有补帧样本")
        return 2

    # 显示框按实际 GUI 尺寸算（1419x868 窗口下的真实布局）
    boxes = compute_boxes(1419, 868)
    print(f"[check] 补帧例 {len(fills)} 个；显示框 主画面={boxes['main_w']}x{boxes['main_h']} "
          f"ROI={boxes['zoom']}（热图渲染框**逐帧**按原帧宽度取，见 heat_render_box；"
          f"上限 {boxes['heat']}）", flush=True)

    # 按视频分组取帧
    by_vid: dict[str, list[dict]] = defaultdict(list)
    for it in fills:
        by_vid[it["video_id"]].append(it)

    rows = []
    for vi, (vid, its) in enumerate(sorted(by_vid.items()), 1):
        g, stem = vid.split("_")[1], vid.split("_")[2]
        want = {int(x["frame"]) for x in its}
        got = frames_of(vid, g, stem, want)
        ann = br.train_ann_for(vid)
        for it in its:
            f = int(it["frame"])
            base = got.get(f)
            if base is None:
                rows.append({"id": it["id"], "video_id": vid, "frame": f,
                             "error": "取帧失败"})
                continue
            rec = ann.get(f) or {}
            ball = rec.get("ball")
            # 热图渲染框**跟原帧宽度走**（720p→1280 / 1080p→1920），与 GUI 共用同一个函数
            hbox = heat_render_box(base.shape[1])
            gt_pt = (((ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0)
                     if ball else tuple(it["center"]))
            fl_ = it["fill"]
            fill_pt = (float(fl_["x"]), float(fl_["y"]))
            lbl = (f"FILL d={fl_.get('dist', float('nan')):.0f}px "
                   f"{'IN' if fl_.get('in_50px') else 'OUT'}")

            # ① 主画面（与 show() 同序：**先画后 put**）
            #    判据用**差分**：同一帧"画补点"与"不画补点"各数一次橙色，只算橙圈自己贡献的
            #    （背景本身偏暖的帧会让绝对计数虚高，差分才是硬证据）
            main0 = br.draw_full(base, ball=ball, people=rec.get("people", []),
                                 table=rec.get("table"), det=None,
                                 label=f"{it['id']} {vid}  frame {f}", mode="all")
            n_main0, sz_main = shrink_count(main0, (boxes["main_w"], boxes["main_h"]))
            main = main0.copy()
            fill_on_tile(main, fill_pt, 1.0, label=lbl, gt_pt=gt_pt, origin=(0.0, 0.0))
            n_main, _ = shrink_count(main, (boxes["main_w"], boxes["main_h"]))
            nm, nmp, nmr, nmsz = near_orange(main, (boxes["main_w"], boxes["main_h"]),
                                             fill_pt, (0.0, 0.0), 1.0)
            nm0, _, _, _ = near_orange(main0, (boxes["main_w"], boxes["main_h"]),
                                       fill_pt, (0.0, 0.0), 1.0)

            # ② 放大 ROI（几何与 GUI 共用 roi_geometry；坐标换算共用 fill_on_tile）
            zcx, zcy, zr, zs = roi_geometry(it["center"], gt_pt, None, fill_pt,
                                            float(boxes["zoom"][0]))
            zoom0 = br.crop_zoom(base, zcx, zcy, ball=ball, people=rec.get("people", []),
                                 table=rec.get("table"), mode="all", r=zr, scale=zs,
                                 label=f"f{f}  ROI x{zs:.2f}")
            n_zoom0, sz_zoom = shrink_count(zoom0, boxes["zoom"])
            zoom = zoom0.copy()
            zx0, zy0, _zx1, _zy1 = br.crop_rect(zcx, zcy, base.shape[1], base.shape[0], zr)
            drawn_in_tile = fill_on_tile(zoom, fill_pt, zs, gt_pt=gt_pt, origin=(zx0, zy0))
            n_zoom, _ = shrink_count(zoom, boxes["zoom"])
            nz, nzp, nzr, nzsz = near_orange(zoom, boxes["zoom"], fill_pt,
                                             (zx0, zy0), zs)
            nz0, _, _, _ = near_orange(zoom0, boxes["zoom"], fill_pt, (zx0, zy0), zs)
            in_roi = (abs(fill_pt[0] - zcx) <= zr + 2 and abs(fill_pt[1] - zcy) <= zr + 2)

            # ③ 热图面板
            h3 = br.heat_vol_at(vid, f, "train")
            n_heat, sz_heat = (-1, None)
            d_heat = -1
            diag: dict = {}
            if h3 is not None:
                p1, _f1 = br.heat_panel_poi(base, h3[1], it["center"][0], it["center"][1],
                                            box=hbox, det=None,
                                            poi=tuple(it["center"]), fill=fill_pt,
                                            poi_tag="GT", label=f"HEAT f{f}",
                                            heat3=h3, diag=diag)
                # ⚠ 2026-10-12 晚起 GUI **不再 thumbnail 缩图**（原尺寸放进热图查看器），
                #   所以这里量的是"面板本身有多宽"（原尺寸）——只要够宽就说明没被压扁。
                n_heat, sz_heat = shrink_count(p1, hbox)
                p0, _f0 = br.heat_panel_poi(base, h3[1], it["center"][0], it["center"][1],
                                            box=hbox, det=None,
                                            poi=tuple(it["center"]), fill=None,
                                            poi_tag="GT", label=f"HEAT f{f}",
                                            heat3=h3)
                n0, _s0 = shrink_count(p0, hbox)
                d_heat = n_heat - n0

            rows.append({
                "id": it["id"], "video_id": vid, "frame": f, "dist": fl_.get("dist"),
                "in_50px": fl_.get("in_50px"), "cls": fl_.get("cls"),
                "orange_main": n_main, "orange_main_base": n_main0,
                "delta_main": n_main - n_main0,
                "near_main": nm, "near_main_base": nm0, "near_main_delta": nm - nm0,
                "near_main_disp": nmp, "near_main_rad": nmr, "near_main_size": nmsz,
                "orange_zoom": n_zoom, "orange_zoom_base": n_zoom0,
                "delta_zoom": n_zoom - n_zoom0,
                "near_zoom": nz, "near_zoom_base": nz0, "near_zoom_delta": nz - nz0,
                "near_zoom_disp": nzp, "near_zoom_rad": nzr, "near_zoom_size": nzsz,
                "orange_heat": n_heat, "delta_heat": d_heat,
                "heat_ref": round(diag.get("ref", -1), 4),
                "heat_roi_hm": round(diag.get("roi_hm", -1), 4),
                "heat_lo": round(diag.get("lo", -1), 4),
                "norm_at_poi": round(diag.get("norm_at_poi", -1), 4),
                "old_norm_at_poi": round(diag.get("old_norm_at_poi", -1), 4),
                "blob": diag.get("blob"),
                "size_main": sz_main, "size_zoom": sz_zoom, "size_heat": sz_heat,
                "roi_r": zr, "roi_scale": round(zs, 3), "fill_in_roi": bool(in_roi),
                "drawn_in_tile": bool(drawn_in_tile),
                # 2026-10-12：GUI 的热图面板改成**原尺寸**放进带滑动条的画布（不再 thumbnail），
                # 所以这里判"面板没有被压扁"用的是**绝对宽度下限**（历史故障值是 221px）。
                "heat_ok": bool(sz_heat and sz_heat[0] >= HEAT_MIN_W),
                # 关注点归一化后必须"亮"；但**真没响应**的帧（ref<0.15，本队列里就是
                # "近距但无响应"那一类）本来就该是黑的 —— 那种情况不算失败。
                "poi_visible": bool(diag.get("ref", 0) < 0.15
                                    or diag.get("norm_at_poi", 0) >= 0.35),
                "spot_ok": bool(diag.get("strong_outside_spot", 1) == 0),
                "strong_outside_spot": diag.get("strong_outside_spot"),
                "ok": bool(nm - nm0 > 0 and nz - nz0 > 0 and in_roi
                           and (diag.get("ref", 0) < 0.15
                                or diag.get("norm_at_poi", 0) >= 0.35)
                           and diag.get("strong_outside_spot", 1) == 0),
            })
        print(f"  [{vi}/{len(by_vid)}] {vid}  {len(its)} 例", flush=True)

    bad = [r for r in rows if not r.get("ok")]
    print("\n id    video            f    dist  in50  近主图 近ROI  近Δ主 近ΔROI  Δheat  disp主图   dispROI")
    for r in sorted(rows, key=lambda r: -(r.get("dist") or 0)):
        print(f"{r['id']}  {r['video_id']:<15} {r['frame']:>4}  "
              f"{(r.get('dist') or -1):>5.1f}  {str(r.get('in_50px'))[:5]:<5} "
              f"{r.get('near_main', -1):>5} {r.get('near_zoom', -1):>5}  "
              f"{r.get('near_main_delta', -1):>5} {r.get('near_zoom_delta', -1):>6}  "
              f"{r.get('delta_heat', -1):>5}  {str(r.get('near_main_disp')):<10} "
              f"{str(r.get('near_zoom_disp'))}")

    print("\n── 热图：关注点(GT)亮不亮 + 加浓是否只发生在关注点周围 ──────────")
    print(" id    video            f    resp@GT  窗内max  新norm  旧norm  环外加浓  形状")
    for r in sorted(rows, key=lambda r: (r.get("norm_at_poi") or 0)):
        b = r.get("blob") or {}
        print(f"{r['id']}  {r['video_id']:<15} {r['frame']:>4}  "
              f"{r.get('heat_ref', -1):>7.3f}  {r.get('heat_roi_hm', -1):>7.3f}  "
              f"{r.get('norm_at_poi', -1):>6.3f}  {r.get('old_norm_at_poi', -1):>6.3f}  "
              f"{str(r.get('strong_outside_spot')):>8}  "
              f"{b.get('npx', '?')}px {b.get('bw', '?')}x{b.get('bh', '?')} "
              f"{b.get('elong', '?')}:1 {b.get('kind', '')}")
    nv = [r["norm_at_poi"] for r in rows if "norm_at_poi" in r]
    ov = [r["old_norm_at_poi"] for r in rows if "old_norm_at_poi" in r]
    sc = [r["strong_outside_spot"] for r in rows if r.get("strong_outside_spot") is not None]
    print(f"\n[check] 关注点归一化亮度（±12px 窗口最大）：新版 min={min(nv, default=-1):.3f}"
          f"  旧版 min={min(ov, default=-1):.3f}")
    print(f"[check] 加浓是否只在关注点 ±22px 内（环外加浓像素数，必须全为 0）："
          f"max={max(sc, default=-1)}"
          f"  ⇒ {'✅ 桌线不再被加浓' if max(sc, default=1) == 0 else '❌ 仍有环外加浓'}")
    print(f"[check] 关注点响应形状（>50%·ref 的像素）："
          f"圆点状 {sum(1 for r in rows if (r.get('blob') or {}).get('kind') == '圆点状')}"
          f"/{len(rows)}，条状 {sum(1 for r in rows if (r.get('blob') or {}).get('kind') == '条状')}"
          f"/{len(rows)}")
    nmd = [r["near_main_delta"] for r in rows if "near_main_delta" in r]
    nzd = [r["near_zoom_delta"] for r in rows if "near_zoom_delta" in r]
    dh = [r["delta_heat"] for r in rows if r.get("delta_heat", -1) >= 0]
    print(f"\n[check] {len(rows)} 例（判据 = 补点在屏幕上应在的位置附近，"
          f"紧橙色像素相对「不画补点」的**增量** > 0）：")
    print(f"        主画面「补点位置附近」紧橙色增量 min={min(nmd, default=-1)}"
          f" / max={max(nmd, default=-1)}")
    print(f"        放大ROI「补点位置附近」紧橙色增量 min={min(nzd, default=-1)}"
          f" / max={max(nzd, default=-1)}")
    print(f"        热图面板橙圈增量 min={min(dh, default=-1)}")
    print(f"[check] 补点全部落在放大 ROI 内："
          f"{sum(1 for r in rows if r.get('fill_in_roi'))}/{len(rows)}")
    print(f"[check] 热图面板宽度 ≥{HEAT_MIN_W}px（原尺寸显示，未被压扁；历史故障值 221px）："
          f"{sum(1 for r in rows if r.get('heat_ok'))}/{len(rows)}")
    if bad:
        print(f"[check] ❌ 仍有 {len(bad)} 例看不到橙圈：")
        for r in bad:
            print(f"        {r}")
    else:
        print("[check] ✅ 每一例的主画面与放大 ROI 都能数到橙色像素")
    Path(args.out).write_text(json.dumps(
        {"boxes": {k: list(v) for k, v in boxes.items() if isinstance(v, tuple)},
         "rows": rows, "bad": bad}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
