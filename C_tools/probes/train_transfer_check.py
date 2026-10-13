# -*- coding: utf-8 -*-
"""训练集迁移体检：检查算法"换个机位还成立吗"。

背景
----
公开验证集只有 15 条视频，三条细调规则各自只影响 1~2 个事件，所以对隐藏集只能给
68~70 的诚实区间。训练集（154 条 / 23,690 帧 / 720p / 另一套机位）**没有落点 GT**，
因此给不出分数，但它有**逐帧人工标注（球框 + 球台框）**，于是可以检查三件事：

  ① 预测点 到 人工标注球心 的距离（±1 帧内取最近）
     → 换机位后，报出来的坐标还落在球上吗？
  ② 预测点 是否落在 人工标注的球台框内（以及框外点离框多远）
     → 台面几何还成立吗？
  ③ 预测帧 是否 = 人工球轨迹 y 的局部极大（以及到最近极值帧的偏移）
     → "触台 = 图像 y 反折"这条判据在新机位还成立吗？

输入（两个都不在仓库里，需自备）
--------------------------------
  --pred  A 跑出来的产物 JSONL，格式 {"video_id": "train_00_001", "frame_id", "x", "y"}
  --ann   训练集人工标注目录（内含 00/001.json ... 24/00x.json，共 154 份）。
          可从 A 的分支取出，**不要并入本分支**：
              git archive origin/feat/detection pingpang/train_data/annotations > ann.tar

参考输出（2026-10-13 实测）
--------------------------
  ① 距离：n=825 中位 1.4 px、均值 2.0、p90 3.1、最大 66.4（画面宽 1280，即 0.11% 宽）
  ② 台面框内 706/791 = 89.3%；框外 85 个**全部**在 50px 以内（中位 5.5、最大 49.1），
     正好落在算法自带的"上边 50px 余量"设计范围内
  ③ 与人工 y 极值：完全重合 568/742 = 76.5%，±1 帧内 630/742 = 84.9%；
     对照验证集同口径 72/92 = 78.3% ⇒ 判据在新机位没有退化

结论：**换机位后行为一致**（坐标锚在球上、没有离谱的框外点、判据命中率不降）。
但训练集没有落点 GT，这三项**不能换算成分数**，只能作为稳定性证据，
不能用来收紧 68~70 的诚实区间。

Run:
    D:\\python\\python.exe C_tools\\probes\\train_transfer_check.py ^
        --pred D:\\code\\_c_run\\A_train_pred.jsonl ^
        --ann  D:\\code\\_c_run\\train_ann\\pingpang\\train_data\\annotations
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path


def load_ann(root: Path, video_id: str):
    """train_00_001 -> <root>/00/001.json"""
    short = video_id.replace("train_", "")
    d, f = short.split("_")
    p = root / d / (f + ".json")
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    balls: dict[int, tuple[float, float, float]] = {}
    tables: dict[int, tuple[float, float, float, float]] = {}
    for fr in doc["frames"]:
        fid = fr["frame_id"]
        for a in fr.get("annotations", []):
            bb = a.get("bbox_xyxy")
            if not bb:
                continue
            box = bb[0] if isinstance(bb[0], (list, tuple)) else bb
            if a.get("label") == "ball":
                x1, y1, x2, y2 = box
                balls[fid] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0,
                              max(x2 - x1, y2 - y1) / 2.0)
            elif a.get("label") == "table":
                tables[fid] = tuple(box)
    return {"balls": balls, "tables": tables,
            "w": doc.get("frame_width"), "h": doc.get("frame_height")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()

    pred_path, ann_root = Path(a.pred), Path(a.ann)
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_vid: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_vid[r["video_id"]].append(r)

    dists, flags_in, extreme_flags, outside, ext_off = [], [], [], [], []
    missing_ball = 0
    no_ann = []
    for vid, rs in sorted(by_vid.items()):
        ann = load_ann(ann_root, vid)
        if ann is None:
            no_ann.append(vid)
            continue
        balls, tables = ann["balls"], ann["tables"]
        exts = [g for g in balls
                if (g - 1) in balls and (g + 1) in balls
                and balls[g][1] >= balls[g - 1][1] and balls[g][1] >= balls[g + 1][1]]
        for r in rs:
            f = int(r["frame_id"])
            best = None
            for g in (f - 1, f, f + 1):
                if g in balls:
                    dd = ((balls[g][0] - r["x"]) ** 2 + (balls[g][1] - r["y"]) ** 2) ** 0.5
                    best = dd if best is None else min(best, dd)
            if best is None:
                missing_ball += 1
            else:
                dists.append(best)
            box = tables.get(f) or tables.get(f - 1) or tables.get(f + 1)
            if box:
                x1, y1, x2, y2 = box
                inside = x1 <= r["x"] <= x2 and y1 <= r["y"] <= y2
                flags_in.append(1 if inside else 0)
                if not inside:
                    dx = max(x1 - r["x"], 0.0, r["x"] - x2)
                    dy = max(y1 - r["y"], 0.0, r["y"] - y2)
                    outside.append((dx * dx + dy * dy) ** 0.5)
            if all(g in balls for g in (f - 1, f, f + 1)):
                y0, y1_, y2_ = balls[f - 1][1], balls[f][1], balls[f + 1][1]
                extreme_flags.append(1 if (y1_ >= y0 and y1_ >= y2_) else 0)
                # same denominator as extreme_flags, so the two numbers compare
                if exts:
                    ext_off.append(min(abs(g - f) for g in exts))

    def line(name, v):
        if not v:
            print("  %s: 无数据" % name)
            return
        v = sorted(v)
        print("  %s: n=%d 中位=%.1f 均值=%.1f p90=%.1f 最大=%.1f"
              % (name, len(v), v[len(v) // 2], sum(v) / len(v),
                 v[int(0.9 * len(v))], v[-1]))

    print("预测条数 %d，覆盖视频 %d，缺标注的视频 %s"
          % (len(rows), len(by_vid), no_ann or "无"))
    print("① 预测点 到 人工标注球心（±1 帧）的距离，单位 px")
    line("距离", dists)
    print("    ±1 帧内没有人工球标的预测: %d" % missing_ball)
    print("② 落在人工标注球台框内: %d/%d = %.1f%%"
          % (sum(flags_in), len(flags_in),
             100.0 * sum(flags_in) / max(1, len(flags_in))))
    line("框外点离框距离", outside)
    if outside:
        print("    框外点里 <=50px 的: %d/%d = %.1f%%"
              % (sum(1 for x in outside if x <= 50), len(outside),
                 100.0 * sum(1 for x in outside if x <= 50) / len(outside)))
    print("③ 预测帧是人工球轨迹 y 局部极大: %d/%d = %.1f%%"
          % (sum(extreme_flags), len(extreme_flags),
             100.0 * sum(extreme_flags) / max(1, len(extreme_flags))))
    if ext_off:
        c = collections.Counter(ext_off)
        within1 = c[0] + c[1]
        print("    到最近人工 y 极值的帧偏移: 完全重合 %d，±1 帧 %d"
              "（合计 %.1f%%，验证集同口径 78.3%%）"
              % (c[0], c[1], 100.0 * within1 / len(ext_off)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
