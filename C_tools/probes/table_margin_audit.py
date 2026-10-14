# -*- coding: utf-8 -*-
"""球台框"容差策略"与"框抖动"的两项本地审计（对应队里第 2 项待办的一半）。

A. 非对称容差在训练集上的影响
   现行策略：上 50px / 左 50px / **下 0 / 右 0**（旧策略是四周都 50）。
   拿 A 的 825 个预测 × 154 条**人工球台框**，比较两种策略各保留多少；
   被非对称策略拒掉的点，再用人工球轨迹判断"那里有没有球、有没有反折"。

   实测（2026-10-14）：四周 50 保留 791，非对称保留 791 ⇒ **被拒 0 个**。
   ⇒ 在人工框口径下，非对称策略没有伤到 A 的任何一个预测。
   ⚠ 局限：算法实际用的是 **YOLO 框**，与人工框的尺度不同（y 方向人工框通常更大），
   所以这条只能说明"人工框口径下没问题"，不能替代用真实落点 GT 的检验（属 D 的待办）。

B. 公开集上 YOLO 框的**逐帧抖动** vs 真点到框边的余量
   现行代码用的是**事件那一帧**检出的框。若框逐帧抖得厉害，"下/右不留余量"就成了看运气。

   实测：抖动最大的是 v000038（x1 标准差 103px）；**v000019 的某个真点只离下边 0.6px**，
   而该视频的框抖动（x2 标准差 18px / y2 7px）远大于这条余量 ⇒
   这条真点被不被接受，取决于用到哪一帧的框。**这是"下/右不留余量"最脆的一处。**

Run:
    D:\\python\\python.exe C_tools\\probes\\table_margin_audit.py ^
        --ann D:\\code\\_c_run\\train_ann\\pingpang\\train_data\\annotations ^
        --pred D:\\code\\_c_run\\A_train_pred.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # C_tools/probes
for _p in (_HERE, _HERE.parent, _HERE.parent.parent / "pingpang" / "participant"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REPO = _HERE.parent.parent
BOXES = _HERE / "table_boxes.json"
GT = REPO / "pingpang/public_data/gt_public.jsonl"

M_TOP = M_LEFT = M_ALL = 50.0      # 上/左/旧策略的余量（像素）
M_BOTTOM = M_RIGHT = 0.0           # 现行：下/右不留余量


def load_ann(root: Path, video_id: str):
    short = video_id.replace("train_", "")
    d, f = short.split("_")
    p = root / d / (f + ".json")
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    balls, tables = {}, {}
    for fr in doc["frames"]:
        fid = fr["frame_id"]
        for a in fr.get("annotations", []):
            bb = a.get("bbox_xyxy")
            if not bb:
                continue
            box = bb[0] if isinstance(bb[0], (list, tuple)) else bb
            if a.get("label") == "ball":
                x1, y1, x2, y2 = box
                balls[fid] = ((x1 + x2) / 2, (y1 + y2) / 2)
            elif a.get("label") == "table" and fid not in tables:
                tables[fid] = tuple(box)
    return balls, tables


def part_a(ann_root: Path, pred_path: Path):
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["video_id"]].append(r)
    keep_sym = keep_asym = 0
    rejected = []
    for vid, rs in sorted(by.items()):
        ann = load_ann(ann_root, vid)
        if ann is None:
            continue
        balls, tables = ann
        for r in rs:
            f = int(r["frame_id"])
            box = tables.get(f) or tables.get(f - 1) or tables.get(f + 1)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            e = {"left": r["x"] - x1, "right": x2 - r["x"],
                 "top": r["y"] - y1, "bottom": y2 - r["y"]}
            sym = all(e[k] >= -M_ALL for k in e)
            asym = (e["left"] >= -M_LEFT and e["right"] >= -M_RIGHT
                    and e["top"] >= -M_TOP and e["bottom"] >= -M_BOTTOM)
            keep_sym += sym
            keep_asym += asym
            if sym and not asym:
                near = min((math.hypot(balls[g][0] - r["x"], balls[g][1] - r["y"])
                            for g in (f - 1, f, f + 1) if g in balls), default=None)
                ext = None
                if all(g in balls for g in (f - 1, f, f + 1)):
                    ext = balls[f][1] >= balls[f - 1][1] and balls[f][1] >= balls[f + 1][1]
                rejected.append((vid, f, min(e["right"], e["bottom"]), near, ext))
    print("== A. 训练集 825 个预测 × 人工球台框 ==")
    print("  四周 50px（旧）保留 %d ；非对称（现行）保留 %d ⇒ 被拒 %d"
          % (keep_sym, keep_asym, keep_sym - keep_asym))
    if rejected:
        print("  被拒点越界/球距:")
        for vid, f, m, near, ext in rejected[:10]:
            print("    %s f=%d 越界%.1fpx 球距%s 反折%s"
                  % (vid, f, -m, "%.1f" % near if near is not None else "n/a", ext))
    print()


def part_b():
    boxes = json.loads(BOXES.read_text(encoding="utf-8"))
    gt = collections.defaultdict(list)
    for line in GT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("valid"):
                gt[e["video_id"]].append(e)
    print("== B. 公开集 YOLO 框逐帧抖动 vs 真点到框边的余量 ==")
    print("%-9s %-26s %-22s %s" % ("video", "各边抖动(标准差 px)", "真点最小余量(下/右)", "风险"))
    rows = []
    for vid, d in sorted(boxes.items()):
        bs = [b for b in d["boxes"] if b]
        if len(bs) < 5:
            continue
        sd = [statistics.pstdev(a) for a in zip(*[(b[0], b[1], b[2], b[3]) for b in bs])]
        g = gt.get(vid, [])
        mb = mr = None
        resid = []
        for e in g:
            f = min(max(e["frame_id"], 0), len(d["boxes"]) - 1)
            b = d["boxes"][f]
            if b:
                resid.append((b[3] - e["y"], b[2] - e["x"]))
        if resid:
            mb, mr = min(r[0] for r in resid), min(r[1] for r in resid)
            rows.append((min(mb, mr), max(sd), vid, mb, mr))
        flag = ""
        if mb is not None and max(sd) > min(mb, mr):
            flag = "⚠ 抖动 > 真点余量"
        print("%-9s %-26s %-22s %s"
              % (vid, "x1 %.1f y1 %.1f x2 %.1f y2 %.1f" % tuple(sd),
                 "%.1f / %.1f" % (mb, mr) if mb is not None else "无 GT", flag))
    if rows:
        rows.sort()
        print()
        print("  余量最小的一条: %s 真点离框边仅 %.1f px，而该视频框抖动最大 %.1f px"
              % (rows[0][2], rows[0][0], rows[0][1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    part_a(Path(a.ann), Path(a.pred))
    part_b()
    return 0


if __name__ == "__main__":
    sys.exit(main())
