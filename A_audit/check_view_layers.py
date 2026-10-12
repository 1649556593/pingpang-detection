#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/check_view_layers.py —— **不弹窗、不需要视频**的视图图层单元测试。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它（用户 2026-10-12 反馈 3）
═══════════════════════════════════════════════════════════════════════════════
用户原话："视角你为什么会莫名其妙地把它改掉？我们之前按 V 改变视角，它是非常灵活的 ——
你可以只看 GT，也可以看 GT 加上我们的检测，你还可以去掉裁判、运动员等的方框。"

本脚本用**合成画面**（不读视频、不开窗口、秒级）验证 `build_review.draw_full` /
`crop_zoom` 的图层语义：
  ① 每一个图层都能**单独**开关（gt / model / pred / people / table）；
  ② 关掉的图层**一个像素都不许留**（不是"淡一点"，是完全不画）；
  ③ 旧三档 `all` / `boxes` / `clean` 与展开后的图层集合**逐像素相同**（`boxes` 除外，
     见下），保证旧脚本/旧预渲染图的行为不被这次重构改掉。

⚠ 唯一有意差异：旧 `boxes` 只清 `det`、仍会画 `pred`（黄框），与它自己的文档"只标注"
矛盾；新实现按图层语义真的不画。本脚本把这条差异**显式断言**出来，防止它被误改回去。

用法：.venv\\Scripts\\python A_audit\\check_view_layers.py
"""

from __future__ import annotations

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

import build_review as br  # noqa: E402

BALL = (300.0, 160.0, 316.0, 176.0)        # 绿圈（人工标注球）
PEOPLE = [(40.0, 40.0, 140.0, 300.0), (500.0, 30.0, 600.0, 320.0)]
TABLE = (100.0, 150.0, 520.0, 300.0)
DET = (352.0, 205.0, 0.912)                # 红圈（模型检出）
PRED = (430.0, 240.0)                      # 黄框（预测落点）
GTL = (256.0, 132.0)                       # 绿圈（GT 落点）

# 与 build_review 里实际用的颜色一致（BGR）
COL = {"gt": (0, 255, 0), "model": (0, 0, 255), "people": (255, 120, 0),
       "table": (255, 255, 0), "pred": (0, 220, 255)}


def frame() -> np.ndarray:
    img = np.full((360, 640, 3), 90, np.uint8)
    img[::16] = 110                        # 一点纹理，避免"全同色"让差分失去意义
    return img


def count(img: np.ndarray, key: str, tol: int = 60) -> int:
    """宽容计数：`LINE_AA` 会让边缘像素混色，所以按通道差 ≤ tol 数（核心像素数得准）。"""
    b, g, r = (img[..., 0].astype(np.int16), img[..., 1].astype(np.int16),
               img[..., 2].astype(np.int16))
    cb, cg, cr = COL[key]
    return int(((np.abs(b - cb) <= tol) & (np.abs(g - cg) <= tol)
                & (np.abs(r - cr) <= tol)).sum())


def render(mode="all", layers=None):
    return br.draw_full(frame(), ball=BALL, people=PEOPLE, table=TABLE, det=DET,
                        pred=PRED, gt_landing=GTL, label="layer-test",
                        mode=mode, layers=layers)


def main() -> int:
    fails: list[str] = []
    print("① 单层开关：开着的必须有该颜色，关着的必须**一个像素都没有**")
    cases = [
        ("只有 gt", {"gt"}, ("gt",), ("model", "people", "table", "pred")),
        ("只有 model", {"model"}, ("model",), ("gt", "people", "table", "pred")),
        ("只有 people", {"people"}, ("people",), ("gt", "model", "table", "pred")),
        ("只有 table", {"table"}, ("table",), ("gt", "model", "people", "pred")),
        ("只有 pred", {"pred"}, ("pred",), ("gt", "model", "people", "table")),
        ("gt+model（用户点名要看这个）", {"gt", "model"}, ("gt", "model"),
         ("people", "table", "pred")),
        ("gt+people+table（旧 boxes）", {"gt", "people", "table"},
         ("gt", "people", "table"), ("model", "pred")),
        ("干净（空集合）", set(), (), ("gt", "model", "people", "table", "pred")),
    ]
    for name, L, on, off in cases:
        img = render(layers=L)
        counts = {k: count(img, k) for k in COL}
        ok_on = all(counts[k] > 0 for k in on)
        ok_off = all(counts[k] == 0 for k in off)
        flag = "OK" if (ok_on and ok_off) else "❌ FAIL"
        print(f"  {name:<28} {flag}   " + "  ".join(f"{k}={counts[k]}" for k in COL))
        if not (ok_on and ok_off):
            fails.append(f"{name}: on={on} off={off} counts={counts}")

    print("\n② 旧预设 == 展开后的图层集合（逐像素相同）")
    same = [("all", br.MODE_LAYERS["all"]), ("clean", br.MODE_LAYERS["clean"]),
            ("gt", br.MODE_LAYERS["gt"]), ("gt_model", br.MODE_LAYERS["gt_model"])]
    for mode, L in same:
        a, b = render(mode=mode), render(layers=set(L))
        d = int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
        print(f"  mode={mode:<9} vs layers={sorted(L)} -> max|Δ|={d}  "
              f"{'OK' if d == 0 else '❌ FAIL'}")
        if d:
            fails.append(f"mode={mode} != layers={L} (max|Δ|={d})")

    print("\n③ 唯一有意差异：旧 boxes 会画 pred（黄框），现在按图层语义不画")
    # 旧 `boxes` = "all 去掉 det"，所以它的等价图层集合是 all − model（**含 pred**）
    old_boxes = br.draw_full(frame(), ball=BALL, people=PEOPLE, table=TABLE, det=None,
                             pred=PRED, gt_landing=GTL, label="layer-test",
                             mode="all", layers={"gt", "people", "table", "pred"})
    new_boxes = render(mode="boxes")
    n_pred_oldstyle = count(old_boxes, "pred")
    n_pred_new = count(new_boxes, "pred")
    n_model_new = count(new_boxes, "model")
    print(f"  旧语义(保留 pred) pred={n_pred_oldstyle}；新 boxes pred={n_pred_new} "
          f"model={n_model_new}  "
          f"{'OK' if n_pred_oldstyle > 0 and n_pred_new == 0 and n_model_new == 0 else '❌ FAIL'}")
    if not (n_pred_oldstyle > 0 and n_pred_new == 0 and n_model_new == 0):
        fails.append("boxes 语义差异与预期不符")

    print("\n④ crop_zoom 也吃同一套图层（放大图里同样不能有被关掉的图层）")
    z = br.crop_zoom(frame(), 300, 180, ball=BALL, people=PEOPLE, table=TABLE, det=DET,
                     pred=PRED, gt_landing=GTL, label="z", r=170, scale=2.0,
                     layers={"gt"})
    cz = {k: count(z, k) for k in COL}
    okz = cz["gt"] > 0 and cz["model"] == 0 and cz["people"] == 0 and cz["table"] == 0
    print(f"  crop_zoom(layers={{gt}}) {('OK' if okz else '❌ FAIL')}   "
          + "  ".join(f"{k}={cz[k]}" for k in COL))
    if not okz:
        fails.append(f"crop_zoom layers=gt counts={cz}")

    if fails:
        print(f"\n❌ {len(fails)} 项失败：")
        for f in fails:
            print(f"   - {f}")
        return 1
    print("\n✅ 图层可单独开关、关掉的图层零残留；旧预设 all/gt/gt_model/clean 逐像素不变"
          "（boxes 按文档语义修正，见 ③）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
