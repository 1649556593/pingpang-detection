#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/gap_candidates_angle0.py —— 给 C 的「**缺口帧候选点**」清单（0°）。

═══════════════════════════════════════════════════════════════════════════════
C 的需求（第二轮报告 §7 第 2 条 / §8 第 2 条）
═══════════════════════════════════════════════════════════════════════════════
"上游没候选 18 个（0°）…… 需要 A 层：缺口帧给候选点（ch0/ch2 里有 0.80~0.95 的响应）"，
并且明确 **"不要直接当预测输出"**。

⚠ 口径更正（2026-10-15）：C 引的 **18** 是**首批 50 条的 0° 子集（113 点）**的 replay 口径；
本工具跑的是**全量 0° 75 条 / 323 点**，实测 **44** 个「上游一个候选都没生成」
（`gap_points.jsonl` 44 行 / 31 条视频，`GAP_报告.md` 同数）。两个数窗口不同，不是矛盾 ——
详见 `A_audit/README.md` §5.6.2 的「统计窗口」注。

所以本工具只做一件事：找出 0° 人工 GT 里**上游根本没生成候选**的那些点，
把**三个热图通道**在该点的响应（窗口内最大值 + 全场最大值 + 峰值位置）摊开给他，
让 C 判断能不能在 A 层补一条候选判据。**不写任何预测文件。**

做法：直接复用 `diag_landing_video.funnel_for()` —— 它 `import` C 的 `Solution._emit` 与
`BounceDetector`，逐级重放整条链路，所以"这里说没候选"与"跑出来没候选"是同一套代码。

产物（`A_audit/out/gap_candidates/`）：
  gap_points.jsonl   一行 = 一个"上游没候选"的 GT 点（含三通道响应）
  gap_points.csv     表格版
  GAP_报告.md        汇总：多少点、响应分布、有几条视频、给 C 的建议
  gap_sheet_*.jpg    缺口帧接触表（原帧 + GT 点 + 三通道峰值位置 + 三个响应值）供人眼核

用法：
  .venv\\Scripts\\python A_audit\\gap_candidates_angle0.py                 # 0° 全部
  .venv\\Scripts\\python A_audit\\gap_candidates_angle0.py --angle 0度 --limit 5
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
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
sys.path.insert(0, str(REPO / "A_audit"))

import diag_landing_video as dg          # noqa: E402  复用漏斗（它 import C 的真代码）
from landing_gui import load_jsonl       # noqa: E402

GT_DIR = REPO / "A_audit" / "out" / "landing_all"
OUT = REPO / "A_audit" / "out" / "gap_candidates"
WIN = 8            # 热图网格上的窗口半径（288x512 网格；8 格 ≈ 原图 20px@1280）
TILE_W, TILE_H, BAR = 560, 315, 24


def heat_stack(hp: Path, k: int):
    """该帧的三通道 (3, 288, 512) float32（ch1 = 当前帧，ch0/ch2 = 前后帧）。"""
    with open(hp, "rb") as fh:
        fh.seek(k * dg.FRAME_BYTES)
        raw = fh.read(dg.FRAME_BYTES)
    if len(raw) < dg.FRAME_BYTES:
        return None
    return (np.frombuffer(raw, dtype=np.int16).reshape(3, dg.IN_H, dg.IN_W)
            .astype(np.float32) / dg.HEAT_Q)


def chan_stats(stack, hx: float, hy: float, W: int, H: int) -> dict:
    """围绕 (hx,hy) 的窗口最大值 + 全场最大值（都换算成响应值与原图像素位置）。"""
    out = {}
    for ci, name in enumerate(("ch0", "ch1", "ch2")):
        ch = stack[ci]
        gmax = float(ch.max())
        gy, gx = np.unravel_index(int(ch.argmax()), ch.shape)
        x0 = max(0, int(hx) - WIN)
        x1 = min(dg.IN_W, int(hx) + WIN + 1)
        y0 = max(0, int(hy) - WIN)
        y1 = min(dg.IN_H, int(hy) + WIN + 1)
        sub = ch[y0:y1, x0:x1]
        if sub.size:
            wmax = float(sub.max())
            wy, wx = np.unravel_index(int(sub.argmax()), sub.shape)
            wx, wy = wx + x0, wy + y0
        else:
            wmax, wx, wy = 0.0, gx, gy
        sx, sy = W / dg.IN_W, H / dg.IN_H
        out[name] = {"win_max": round(wmax, 3), "win_x": round(wx * sx, 1),
                     "win_y": round(wy * sy, 1),
                     "all_max": round(gmax, 3), "all_x": round(gx * sx, 1),
                     "all_y": round(gy * sy, 1)}
    return out


def tile(vid: str, frame: int, path: Path, gt, st: dict):
    cap = cv2.VideoCapture(str(path))
    img = None
    for _ in range(frame + 1):
        ok, f = cap.read()
        if not ok:
            break
        img = f
    cap.release()
    if img is None:
        return None
    h, w = img.shape[:2]
    s = min(TILE_W / w, TILE_H / h)
    im = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    y0, x0 = (TILE_H - im.shape[0]) // 2, (TILE_W - im.shape[1]) // 2
    canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    T = lambda p: (int(round(p[0] * s + x0)), int(round(p[1] * s + y0)))
    cv2.drawMarker(canvas, T(gt), (255, 0, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    cv2.circle(canvas, T(gt), 8, (255, 0, 255), 1, cv2.LINE_AA)
    for ci, name in enumerate(("ch0", "ch1", "ch2")):
        col = ((0, 200, 255), (0, 255, 0), (255, 200, 0))[ci]
        if st[name]["win_max"] >= 0.3:
            cv2.drawMarker(canvas, T((st[name]["win_x"], st[name]["win_y"])), col,
                           cv2.MARKER_TILTED_CROSS, 14, 1, cv2.LINE_AA)
    bar = np.zeros((BAR, TILE_W, 3), np.uint8)
    txt = (f"{vid} f{frame}  GT({gt[0]:.0f},{gt[1]:.0f})  "
           f"ch0 {st['ch0']['win_max']:.2f} ch1 {st['ch1']['win_max']:.2f} "
           f"ch2 {st['ch2']['win_max']:.2f}")
    cv2.putText(bar, txt, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.vconcat([bar, canvas])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angle", default="0度")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条视频（调试用）")
    ap.add_argument("--gt-dir", default=str(GT_DIR))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from participant.bounce_detector import BounceDetector, kink_value   # noqa: E402
    from participant.solution import Solution                            # noqa: E402

    gt_dir = Path(a.gt_dir)
    man = {v["video_id"]: v for v in
           json.loads((REPO / "A_tools" / "out" / "train_input" / "manifest.json")
                      .read_text(encoding="utf-8"))["videos"]}
    labels = {r["video_id"]: r for r in load_jsonl(gt_dir / "labels_landing.jsonl")}
    items = [it for it in load_jsonl(gt_dir / "items.jsonl")
             if (labels.get(it["video_id"], {}).get("angle") or it["angle"]) == a.angle]
    if a.limit:
        items = items[:a.limit]
    gt = dg.load_gt_points(gt_dir)
    bd = BounceDetector()
    print(f"[gap] {a.angle} 视频 {len(items)} 条，GT 点 {sum(len(gt.get(it['video_id'], [])) for it in items)} 个")

    rows, no_heat, n_pts = [], [], 0
    for i, it in enumerate(items, 1):
        vid = it["video_id"]
        hp = dg.find_heat(vid)
        if hp is None:
            no_heat.append(vid)
            continue
        W, H, nf = int(it["width"]), int(it["height"]), int(it["n_frames"])
        r = dg.funnel_for(vid, man.get(vid, {}), it["angle"], 0.7, 0.75,
                          bd, Solution, dg.gfid, kink_value, H, W, nf, hp)
        allcand = sorted(set(r["official"]) | set(r["extra"]))
        traj = r["traj"]
        tf = [t[0] for t in traj]
        for (gf, gx, gy) in gt.get(vid, []):
            n_pts += 1
            if any(abs(e - gf) <= 1 for e in allcand):
                continue
            st = {"ch0": {}, "ch1": {}, "ch2": {}}
            stack = heat_stack(hp, min(gf, nf - 1))
            if stack is not None:
                st = chan_stats(stack, gx * dg.IN_W / W, gy * dg.IN_H / H, W, H)
            near = [f for f in tf if abs(f - gf) <= 6]
            rows.append({"video_id": vid, "frame_id": gf, "gt_x": gx, "gt_y": gy,
                         "angle": it["angle"], "n_frames": nf,
                         "traj_nearest_gap": (min(abs(f - gf) for f in tf) if tf else -1),
                         "traj_near6": len(near), "n_cand_all": len(allcand),
                         "official": len(r["official"]), "extra": len(r["extra"]),
                         "kept": len(r["kept"]), **{f"{k}_{kk}": vv
                                                    for k, v in st.items() for kk, vv in v.items()}})
        if i % 10 == 0:
            print(f"[gap] …{i}/{len(items)} 条，已累计缺口点 {len(rows)}", flush=True)

    # ── 落盘 ────────────────────────────────────────────────────────────────
    (OUT / "gap_points.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8")
    if rows:
        with (OUT / "gap_points.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # ── 接触表（供人眼核：球到底在不在那一帧）────────────────────────────────
    tiles = []
    for r in rows:
        t = tile(r["video_id"], r["frame_id"],
                 Path(man[r["video_id"]]["path"]), (r["gt_x"], r["gt_y"]),
                 {k: {kk: r[f"{k}_{kk}"] for kk in ("win_max", "win_x", "win_y")}
                  for k in ("ch0", "ch1", "ch2")})
        if t is not None:
            tiles.append(t)
    sheets = 0
    for i in range(0, len(tiles), 9):
        chunk = tiles[i:i + 9]
        while len(chunk) % 3:
            chunk.append(np.zeros_like(chunk[0]))
        sheets += 1
        cv2.imwrite(str(OUT / f"gap_sheet_{sheets:02d}.jpg"),
                    np.vstack([np.hstack(chunk[j:j + 3]) for j in range(0, len(chunk), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    best = [max(r["ch0_win_max"], r["ch1_win_max"], r["ch2_win_max"]) for r in rows]
    strong = sum(1 for b in best if b >= 0.80)
    mid = sum(1 for b in best if 0.50 <= b < 0.80)
    weak = sum(1 for b in best if b < 0.50)
    by_vid = collections.Counter(r["video_id"] for r in rows)
    L = ["# 0° 「上游没候选」的 GT 点 + 三个热图通道的响应（给 C）", "",
         f"> 口径：`{a.angle}` 共 **{len(items)}** 条视频 / **{n_pts}** 个 GT 点；",
         f"> 其中**上游一个候选都没生成**的是 **{len(rows)}** 个点（占 {100.0*len(rows)/max(1,n_pts):.1f}%）。",
         "> 判定方式：复用 `diag_landing_video.funnel_for()`（它 import C 的 `Solution._emit` 与",
         "> `BounceDetector` 逐级重放），GT 帧 ±1 内既没有官方候选、也没有补丁候选。", "",
         "## 1. 这些点上「球到底有没有被看到」", "",
         "| 三通道（±8 格窗口内）最大值 | 点数 | 含义 |", "|---|---:|---|",
         f"| ≥ 0.80 | **{strong}** | 热图里明确有响应 ⇒ 是**候选判据**没收进来，不是没检出 |",
         f"| 0.50 ~ 0.80 | {mid} | 有弱响应 |",
         f"| < 0.50 | {weak} | 热图里也看不到 ⇒ 属于检测/角度问题 |", "",
         "> ⚠ 按 C 的要求：**这些不是预测**，只是「缺口帧有没有可用的热图证据」的清单。", "",
         "## 2. 逐点清单", "",
         "| video_id | 帧 | GT(x,y) | ch0 | ch1 | ch2 | 轨迹最近点(帧) | 候选总数 | 最终保留 |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda x: -max(x["ch0_win_max"], x["ch1_win_max"], x["ch2_win_max"])):
        L.append(f"| `{r['video_id']}` | {r['frame_id']} | ({r['gt_x']:.0f},{r['gt_y']:.0f}) | "
                 f"{r['ch0_win_max']:.2f} | {r['ch1_win_max']:.2f} | {r['ch2_win_max']:.2f} | "
                 f"{r['traj_nearest_gap']} | {r['n_cand_all']} | {r['kept']} |")
    L += ["", "## 3. 按视频分布", "",
          "| video_id | 缺口点数 |", "|---|---:|"]
    for v, c in by_vid.most_common():
        L.append(f"| `{v}` | {c} |")
    if no_heat:
        L += ["", f"⚠ 没有热图缓存而跳过的视频：{no_heat}"]
    L += ["", "## 4. 人眼核验", "",
          f"`gap_sheet_*.jpg`（共 {sheets} 张）每格 = 一个缺口帧：",
          "品红十字 = 人工 GT 点；三个小叉 = ch0/ch1/ch2 在窗口内的峰值位置"
          "（黄=ch0 前帧、绿=ch1 当前帧、青=ch2 后帧）；标题条上是三个响应值。",
          "**看什么**：球到底在不在这一帧/邻帧、GT 点是不是标在球上。"]
    (OUT / "GAP_报告.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print(f"[gap] 缺口点 {len(rows)} 个（{a.angle} 共 {n_pts} 个 GT）"
          f"：响应 ≥0.80 {strong} / 0.5~0.8 {mid} / <0.5 {weak}")
    print(f"[gap] -> {OUT / 'gap_points.jsonl'}")
    print(f"[gap] -> {OUT / 'GAP_报告.md'}")
    print(f"[gap] -> {OUT}（接触表 {sheets} 张）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
