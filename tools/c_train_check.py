"""用训练集「人工标注的球轨迹」独立复核 C 的 kink 判据（不需要视频、不需要 GPU）。

为什么需要这一步
----------------
K=16 是在 **15 条公开验证集**上标定的，存在过拟合风险。训练集有 154 段视频的
**逐帧人工标注**（球 bbox + 球台 bbox），与验证集完全独立，可以拿来当"没见过的数据"。
训练集**没有触台事件标签**，所以这里不算 F1，只回答三个稳健性问题：

  Q1 密度：kink 规则的报点数（每 100 帧）是否落在合理区间？
     （公开验证集 GT 的真实密度是 0°/45°/90° = 3.41 / 4.20 / 5.59 个/100 帧）
  Q2 几何：报出来的点有多少落在**球台区域内**？真触台必然在台上。
  Q3 尺度：训练集是 720p、评测是 1080p。阈值是按"像素/帧²"定的，
     所以必须按分辨率归一化，否则换分辨率就失效。

用法：
    python tools/c_train_check.py --ann D:\\code\\_c_scratch\\pingpang\\train_data\\annotations
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from bounce_detector import is_kink_candidate, kink_value   # noqa: E402

MIN_GAP = 10
FALL_AMP, RISE_AMP = 2.0, 1.0


# ── 读标注 ──────────────────────────────────────────────────────────────────

def load_video(path: Path) -> dict:
    """返回 {"w","h","frames":[(frame_id,x,y,conf)],"table":(x1,y1,x2,y2)|None}。"""
    doc = json.loads(path.read_text(encoding="utf-8"))
    traj, table = [], None
    for fr in doc["frames"]:
        fid = int(fr["frame_id"])
        for ann in fr.get("annotations", []):
            label, boxes = ann.get("label"), ann.get("bbox_xyxy") or []
            if label == "ball" and boxes:
                x1, y1, x2, y2 = boxes[0][:4]
                traj.append((fid, (x1 + x2) / 2.0, (y1 + y2) / 2.0, 1.0))
            elif label == "table" and boxes and table is None:
                table = tuple(float(v) for v in boxes[0][:4])
    traj.sort(key=lambda t: t[0])
    return {"w": int(doc["frame_width"]), "h": int(doc["frame_height"]),
            "frames": traj, "table": table, "num_frames": int(doc["num_frames"])}


# ── 两种判据（用同一套发射时序，保证可比） ──────────────────────────────────

def emit_batch(traj: list, is_cand) -> list[dict]:
    """批量等价于官方 _emit：按帧号升序扫，命中就消费最小间隔。"""
    out, last = [], -10_000
    for j in range(1, len(traj) - 1):
        fid = traj[j][0]
        if fid - last < MIN_GAP:
            continue
        if is_cand(traj, j):
            last = fid
            out.append({"frame_id": fid, "x": traj[j][1], "y": traj[j][2]})
    return out


def official_cand(traj, j) -> bool:
    y, py, ny = traj[j][2], traj[j - 1][2], traj[j + 1][2]
    return (y > py and y >= ny and (y - py) >= FALL_AMP and (y - ny) >= RISE_AMP)


def make_kink(k: float):
    return lambda traj, j: is_kink_candidate(traj, j, k)


def in_table(ev: dict, table, margin: float) -> bool:
    if table is None:
        return False
    x1, y1, x2, y2 = table
    return (x1 - margin <= ev["x"] <= x2 + margin
            and y1 - margin <= ev["y"] <= y2 + margin)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="train_data/annotations 目录")
    ap.add_argument("--margin", type=float, default=30.0, help="球台框外扩像素")
    args = ap.parse_args()

    files = sorted(Path(args.ann).rglob("*.json"))
    print(f"标注文件：{len(files)} 段")
    if not files:
        print("没找到标注，检查 --ann 路径")
        return 1

    # 判据：官方 / kink(绝对 16px) / kink(按分辨率归一化到 1080p)
    rules = {
        "官方(y局部极大)": official_cand,
        "kink K=16(不归一化)": make_kink(16.0),
        "kink K=16(按高度归一化)": None,     # 每段视频单独算，见下
    }
    agg = {name: {"reports": 0, "frames": 0, "in_table": 0, "per_video": []} for name in rules}
    n_with_table = 0
    heights = []

    for fp in files:
        v = load_video(fp)
        traj = v["frames"]
        if len(traj) < 5:
            continue
        heights.append(v["h"])
        if v["table"] is not None:
            n_with_table += 1
        k_norm = 16.0 * v["h"] / 1080.0          # 按分辨率缩放（720p -> 10.67）
        dets = {
            "官方(y局部极大)": emit_batch(traj, rules["官方(y局部极大)"]),
            "kink K=16(不归一化)": emit_batch(traj, make_kink(16.0)),
            "kink K=16(按高度归一化)": emit_batch(traj, make_kink(k_norm)),
        }
        span = traj[-1][0] - traj[0][0] + 1
        for name, evs in dets.items():
            agg[name]["reports"] += len(evs)
            agg[name]["frames"] += span
            agg[name]["in_table"] += sum(1 for e in evs if in_table(e, v["table"], args.margin))
            if span > 0:
                agg[name]["per_video"].append(100.0 * len(evs) / span)

    print(f"其中 {n_with_table} 段有球台标注；分辨率：{sorted(set(heights))}")
    print(f"\n{'判据':<24}{'报点/100帧':>12}{'中位':>8}{'p90':>8}{'落在球台内':>12}")
    for name, a in agg.items():
        dens = 100.0 * a["reports"] / max(1, a["frames"])
        med = st.median(a["per_video"]) if a["per_video"] else 0.0
        p90 = sorted(a["per_video"])[int(0.9 * (len(a["per_video"]) - 1))] if a["per_video"] else 0.0
        frac = a["in_table"] / max(1, a["reports"])
        print(f"{name:<24}{dens:>12.2f}{med:>8.2f}{p90:>8.2f}{frac:>11.1%}")

    print("\n参照：公开验证集 GT 的真实落点密度 = 3.41 / 4.20 / 5.59 个/100 帧（0°/45°/90°）")
    print("说明：训练集用的是**人工标注轨迹**（比模型检测干净、无漏检），")
    print("      所以密度天然会偏高一些；这里看的是**量级**与**球台命中率**。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
