# -*- coding: utf-8 -*-
"""核对"两批 0° 视频视角不同"这条判断：球台框宽高比到底能不能当视角判据？

结论（2026-10-14 实测）
----------------------
1. **数字本身对得上，但口径不同**：公开集的比值来自 **YOLO 逐帧检测框**，
   训练集来自**人工标注框**（两者对"球台"的定义可能不同：是否含台侧/台腿/被遮挡部分）。
   而且公开集**不是单一 2.19** —— 5 条 0° 视频的逐视频中位比值是
   **1.90 / 1.92 / 2.18 / 2.24 / 2.89**（跨 4 个赛事），本身就有 ±0.5 的散布。

2. **更关键：这个比值根本不是可靠的视角判据**。公开集里
   - 0°：1.90 ~ 2.89
   - 45°：2.38 ~ 6.57（其中 v000094 只有 **2.38**，落在 0° 区间内部）
   - 90°：3.80 ~ 4.41
   ⇒ 0° 与 45° 的区间**重叠**，所以"按球台框比例做机位门禁"这条路走不通，
   "训练集的 0° 是不是另一个机位"也不能只靠这个比值判定 —— 必须人眼看视频
   （这正是队里第 1 项待办要求 A 做的事）。

3. 训练集 153 条视频的人工框比值：中位 3.20、p25 1.99、p75 6.72；
   落在公开 0° 比值带 [1.8, 2.6] 内的有 **57/153**。
   我方量到的 6 条被判为 0° 的训练视频比值是 0.98 ~ 1.80，确实比公开 0° 那一批小。

**这不改变结论**：不管机位同不同，A 的取证已经证明"球检测到了、轨迹也在，
0° 后置过滤把真 GT 点删掉"（train_01_002：9 个候选全删、其中 4 个是 GT）。
机位不同只解释"为什么这些规则在那里失效"，**不能说明规则是安全的**。

Run:
    D:\\python\\python.exe C_tools\\probes\\view_ratio_check.py ^
        --ann D:\\code\\_c_run\\train_ann\\pingpang\\train_data\\annotations
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # C_tools/probes
REPO = _HERE.parent.parent
BOXES = _HERE / "table_boxes.json"               # 公开集逐帧 YOLO 框


def public_ratios():
    boxes = json.loads(BOXES.read_text(encoding="utf-8"))
    man = json.loads((REPO / "pingpang/public_data/manifest.json").read_text(encoding="utf-8"))["videos"]
    ang = {v["video_id"]: v["angle"] for v in man}
    print("== 公开验证集：YOLO 球台框 宽/高（逐视频中位）==")
    out = {}
    for vid, d in sorted(boxes.items()):
        rs = sorted((b[2] - b[0]) / (b[3] - b[1]) for b in d["boxes"] if b and b[3] > b[1])
        if rs:
            out.setdefault(ang[vid], []).append((vid, statistics.median(rs)))
    for a in sorted(out):
        v = sorted(x[1] for x in out[a])
        print("  %-4s %s → %.2f ~ %.2f" % (a, ["%.2f" % x for x in v], v[0], v[-1]))
    z = [x[1] for x in out.get("0度", [])]
    f = [x[1] for x in out.get("45度", [])]
    if z and f:
        print("  ⇒ 0° 上界 %.2f vs 45° 下界 %.2f：%s"
              % (max(z), min(f), "区间重叠，比值不能当视角判据"
                 if max(z) >= min(f) else "不重叠"))
    print()


def train_ratios(root: Path):
    vals = []
    for p in sorted(root.glob("*/*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        rs = []
        for fr in doc["frames"]:
            for a in fr.get("annotations", []):
                if a.get("label") != "table":
                    continue
                bb = a.get("bbox_xyxy")
                if not bb:
                    continue
                b = bb[0] if isinstance(bb[0], (list, tuple)) else bb
                x1, y1, x2, y2 = b
                if x2 > x1 and y2 > y1:
                    rs.append((x2 - x1) / (y2 - y1))
        if rs:
            vals.append(statistics.median(rs))
    vals.sort()
    band = [v for v in vals if 1.8 <= v <= 2.6]
    print("== 训练集：人工球台框 宽/高（逐视频中位）==")
    print("  视频 %d 条；中位 %.2f，p25 %.2f，p75 %.2f；落在 [1.8,2.6] 的 %d 条"
          % (len(vals), statistics.median(vals), vals[len(vals) // 4],
             vals[3 * len(vals) // 4], len(band)))
    print("  （口径提示：公开集用 YOLO 框、训练集用人工框，两者不可直接相减比较）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    a = ap.parse_args()
    public_ratios()
    train_ratios(Path(a.ann))
    return 0


if __name__ == "__main__":
    sys.exit(main())
