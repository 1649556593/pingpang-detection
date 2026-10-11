"""C 层的**唯一现行流水线**：给定缓存 + 官方基线预测，产出最终落点。

顺序（任何一步换序都会改变结果，别乱动）：
  1. 官方规则原样跑（基线预测）
  2. kink 增量补丁：分视角阈值 K，先到先得、最小间隔 10、偏移 -1
  3. 补丁新增点按 conf >= 0.86 过滤（后置，不参与去重/间隔）
  4. 0° 视角专用过滤（x 离中位太远 / 贴局部下包络 ⇒ 剔除）

返回 {video_id: [ {frame_id,x,y,conf,src}, ... ]}（按 frame_id 升序）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from c_replay import load_baseline_pred, load_cache    # noqa: E402
from bounce_detector import BounceDetector             # noqa: E402

MANIFEST = REPO / "pingpang" / "public_data" / "manifest.json"


def angle_map() -> dict[str, str]:
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {v["video_id"]: v["angle"] for v in doc["videos"]}


def final_predictions(cache=None, base=None, det=None, angles=None):
    cache = cache if cache is not None else load_cache()
    base = base if base is not None else load_baseline_pred()
    det = det or BounceDetector()
    angles = angles or angle_map()
    out = {}
    for vid in sorted(cache):
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        extra = det.extra_events(traj, base.get(vid, []),
                                 angle=angles[vid], image_height=1080)
        merged = sorted(list(base.get(vid, [])) + list(extra),
                        key=lambda e: e["frame_id"])
        out[vid] = det.filter_events(merged, traj, angle=angles[vid], image_width=1920)
    return out


def dump_jsonl(preds: dict, path: str | Path) -> int:
    n = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for vid in sorted(preds):
            for e in preds[vid]:
                f.write(json.dumps({"video_id": vid, "frame_id": int(e["frame_id"]),
                                    "x": round(float(e["x"]), 3),
                                    "y": round(float(e["y"]), 3)}) + "\n")
                n += 1
    return n


if __name__ == "__main__":
    n = dump_jsonl(final_predictions(), REPO / "out" / "c_final" / "predictions.jsonl")
    print(f"已写出 {n} 条到 out/c_final/predictions.jsonl")
