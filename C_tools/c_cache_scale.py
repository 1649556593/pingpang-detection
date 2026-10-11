"""重跑公开验证集的检测，额外记录**球的成像尺寸**（缓存里原来没有的信息）。

目的：试一个此前用不到的信息通道 —— 球的表观大小 ∝ 1/距离。
     用于检验"某些误报其实是球不在台面高度"这个假设。

口径必须与 A 的 cache_detections.py 完全一致（否则一切对比失效）：
  解码    av (PyAV) rgb24
  预处理  cv2.resize 到 512x288 -> /255 -> ImageNet mean/std -> CHW
  推理    3 帧滑窗拼 (1,9,288,512)，取输出 ch1
  解码    heat > 0.7 的 mask，按热值加权质心；坐标按 W/512、H/288 回原图
额外记录：blob 面积、blob 外接框、按热值加权的等效半径

用法：python tools/c_cache_scale.py --set val
输出：A_tools/cache/pingpang_val_scale/<video_id>.jsonl（HEAD + 逐帧）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

IN_H, IN_W = 288, 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCORE_TH, OUT_CHANNEL = 0.7, 1

ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"
MANIFEST = REPO / "pingpang" / "public_data" / "manifest.json"
OUT_DIR = REPO / "A_tools" / "cache" / "pingpang_val_scale"


def normalize(frame_rgb: np.ndarray) -> np.ndarray:
    x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    x = x.astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    blank = normalize(np.zeros((IN_H, IN_W, 3), np.uint8))

    videos = json.loads(MANIFEST.read_text(encoding="utf-8"))["videos"]
    if args.limit:
        videos = videos[:args.limit]
    root = MANIFEST.parent

    for v in videos:
        vid, path = v["video_id"], root / v["path"]
        out_path = OUT_DIR / f"{vid}.jsonl"
        if out_path.exists():
            print(f"跳过（已存在） {vid}")
            continue
        buf = [blank, blank]
        recs = []
        with av.open(str(path)) as container:
            for fid, frame in enumerate(container.decode(video=0)):
                rgb = frame.to_ndarray(format="rgb24")
                buf.append(normalize(rgb))
                buf = buf[-3:]
                inp = np.concatenate(buf, axis=0)[None].astype(np.float32)
                heat = sess.run(None, {in_name: inp})[0][0, OUT_CHANNEL]
                mask = heat > SCORE_TH
                if not mask.any():
                    recs.append({"fid": fid, "none": 1})
                    continue
                ys, xs = np.nonzero(mask)
                w = heat[ys, xs].astype(np.float64)
                total = w.sum()
                cx = float((xs * w).sum() / total)
                cy = float((ys * w).sum() / total)
                # 额外：blob 尺寸信息
                area = int(mask.sum())
                r_heat = float(np.sqrt(area / np.pi))                  # 等效半径(热图px)
                # 按热值加权的 RMS 半径（比面积更抗单像素噪声）
                r_rms = float(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2) * w).sum() / total)
                recs.append({
                    "fid": fid,
                    "x": cx * v["width"] / IN_W, "y": cy * v["height"] / IN_H,
                    "conf": float(heat[mask].max()),
                    "hmax": float(heat.max()), "hmean": float(heat.mean()),
                    "area": area, "r_heat": r_heat, "r_rms": r_rms,
                    "r_orig": r_heat * v["width"] / IN_W,
                })
        head = {"cache_version": 1, "set": args.set, "video_id": vid,
                "angle": v["angle"], "n_frames": v["n_frames"],
                "w": v["width"], "h": v["height"], "score_th": SCORE_TH,
                "extra": "blob area / r_heat / r_rms / r_orig（球的成像尺寸）"}
        with out_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(head, ensure_ascii=False) + "\n")
            for r in recs:
                f.write(json.dumps(r) + "\n")
        n_det = sum(1 for r in recs if not r.get("none"))
        print(f"{vid} 帧 {len(recs)}，有检测 {n_det}")
    print(f"\n输出目录：{OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
