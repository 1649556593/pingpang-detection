#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/heat_view_shots.py —— 把**判读界面里那几张图**原样落成 JPEG（不开窗口、不写标签）。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它
═══════════════════════════════════════════════════════════════════════════════
用户 2026-10-12 的要求是"我要看①完整的热力图 ②相关地方放大的热力图"。
GUI 里现在确实是这两张（+纯热图），但**我看不见屏幕**，光靠"代码里写了"不足以交付
（历史教训：改了三版显示、用户三次说"看不到"）。

所以本脚本**直接构造真正的 `App`**（窗口 `withdraw()`，不弹窗），切到指定样本，
把 `App.heat_view` 实际收到的三张图 + 主画面 + 连拍条**原样写盘** ⇒
"用户屏幕上的那张图"与"这里的这张 JPEG"**必然是同一份数据**（不是另写一条渲染路径）。

用法：
  .venv\\Scripts\\python A_audit\\heat_view_shots.py                       # 默认第 1 例
  .venv\\Scripts\\python A_audit\\heat_view_shots.py --ids 2001,2003,2004
  .venv\\Scripts\\python A_audit\\heat_view_shots.py --dir A_audit\\out\\review_fn --limit 3
⚠ 只读队列与视频，**不会**写 labels.jsonl / notes_only.jsonl。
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

import review_gui as rg  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "A_audit" / "out" / "review_fill"))
    ap.add_argument("--ids", default="", help="要落盘的样本 id（逗号分隔；默认前 --limit 个）")
    ap.add_argument("--limit", type=int, default=1)
    ap.add_argument("--out", default=str(REPO / "A_audit" / "out" / "heat_shots"))
    args = ap.parse_args()

    d = Path(args.dir)
    items = rg.load_jsonl(d / "items.jsonl")
    if not items:
        print(f"没有队列：{d / 'items.jsonl'}")
        return 2
    wants = [s.strip() for s in args.ids.split(",") if s.strip()]
    if wants:
        idxs = [i for i, it in enumerate(items) if str(it["id"]) in wants]
    else:
        idxs = list(range(min(args.limit, len(items))))
    if not idxs:
        print(f"队列里没有这些 id：{wants}")
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    causes = [(c["key"], c["zh"]) for c in
              json.loads((d / "causes.json").read_text(encoding="utf-8"))]

    import tkinter as tk
    root = tk.Tk()
    app = rg.App(root, items, causes, d, d / "labels.jsonl", False)
    root.withdraw()                      # **永不弹窗**（上次把窗口卡死过一次）
    root.update_idletasks()

    written = []
    for i in idxs:
        app._set_item(i)
        root.update_idletasks()
        it = app.items[i]
        base = f"{it['id']}_{it['video_id']}_f{int(it['frame'])}"
        shots = {
            "main": app.last_main,
            "heat_full": app.heat_view._src.get("full"),
            "heat_zoom": app.heat_view._src.get("zoom"),
            "heat_pure": app.heat_view._src.get("pure"),
            # 连拍条直接用 App 里**已经拼好、已经显示**的那张（含按球点行对齐的补边），
            # 不在这里另拼一遍 —— 否则"落盘的图"和"屏幕上的图"就有分叉的可能。
            "strip": getattr(app, "_strip_img", None),
        }
        got = {}
        for k, img in shots.items():
            if img is None:
                continue
            p = out / f"{base}_{k}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            got[k] = {"file": p.name, "w": int(img.shape[1]), "h": int(img.shape[0])}
            written.append(p)
        print(f"[shots] id={it['id']} {it['video_id']} f{it['frame']}  视图={app.mode} "
              f"图层={sorted(app.layers)}")
        for k, v in got.items():
            print(f"        {k:<10} {v['w']}x{v['h']}  {v['file']}")
        print(f"        连拍条格中心来源：{getattr(app, '_strip_tags', [])}")
        # 热图查看器**实际显示**的尺寸（证明不是被 thumbnail 缩过的）
        print(f"        热图查看器实际显示："
              f"{ {k: (v.size if v else None) for k, v in app.heat_view.pil.items()} }")

    root.destroy()
    (out / "index.json").write_text(json.dumps(
        {"dir": str(d), "items": [items[i]["id"] for i in idxs],
         "files": [p.name for p in written]}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n[shots] {len(written)} 张 -> {out}")
    print("[shots] OK（窗口已隐藏；**未写入任何标签**）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
