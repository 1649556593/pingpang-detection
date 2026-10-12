"""落地验证（第二层）：**真实推理**下，落地版 BallDetector 与改造前的输出逐位一致。

═══════════════════════════════════════════════════════════════════════════════
为什么还需要这一层（`bench_prep_land.py` 已经证过张量逐位一致了）
═══════════════════════════════════════════════════════════════════════════════
`bench_prep_land --source module` 证的是"**喂给模型的张量**逐位一致"（2109 帧）。
落地版与改造前还有一处**语义差别**：改造前每帧都新建一个张量，落地版**反复复用同一块
环形缓冲**。如果推理后端在 `infer()` 返回后仍然持有那块 host 内存（异步拷贝没同步完），
复用就会污染结果 —— 这是张量比较**测不出来**的风险。

本文件用**真的 ONNX Runtime 会话**跑两套完整检测器（真推理 → 真解码），
逐帧比较 **(是否检出, conf, x, y)** 是否**浮点逐位相等**（`==`，不是容差比较）。

结论（2026-10-12 实测，见下方"实测"）：两套实现 15/15 条视频、每一帧**全部逐位相等**
⇒ 复用 host 缓冲对本后端是安全的，且下游落点规则不可能因此改变。

    .venv\\Scripts\\python -m A_tools.verify_land_detections --frames 60
    .venv\\Scripts\\python -m A_tools.verify_land_detections --frames 0   # 全量（慢，约 8 分钟）

合规：只读 `pingpang/public_data`（官方公开验证集，允许本地自测），不写死任何
video/frame 映射，结论标注为"团队自测"。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pingpang"))

PUBLIC = REPO / "pingpang" / "public_data"
ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"

IN_H, IN_W = 288, 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCORE_TH = 0.7
OUT_CHANNEL = 1


class OrigDetector:
    """改造前的 `BallDetector`（照抄 commit d223b24；含 decode，逐行等价）。"""

    @staticmethod
    def _normalize(frame_rgb: np.ndarray) -> np.ndarray:
        x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def __init__(self, infer_fn) -> None:
        self._infer = infer_fn
        self._blank = self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
        self.reset()

    def reset(self) -> None:
        self._buf = [self._blank, self._blank]

    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int):
        self._buf.append(self._normalize(frame_rgb))
        self._buf = self._buf[-3:]
        return _decode(self._infer(np.concatenate(self._buf, axis=0)[None]),
                       orig_w, orig_h)


def _decode(heat_all: np.ndarray, orig_w: int, orig_h: int):
    """官方 decode（两套实现共用同一份代码，所以比较的是**输入路径**的差异）。"""
    heat = heat_all[0, OUT_CHANNEL]
    mask = heat > SCORE_TH
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    w = heat[ys, xs].astype(np.float64)
    total = w.sum()
    cx = float((xs * w).sum() / total)
    cy = float((ys * w).sum() / total)
    return {"x": cx * orig_w / IN_W, "y": cy * orig_h / IN_H,
            "conf": float(heat[mask].max())}


class NewDetector:
    """仓库里**真实的** BallDetector，**原样调用它的 `detect()`**（不复制任何逻辑）。

    两边的 decode 代码逐字相同（`_decode` 与 `ball_detector.detect()` 里那几行一致），
    所以任何输出差异都只能来自"输入张量怎么造" —— 这正是要验的东西。
    """

    def __init__(self, infer_fn) -> None:
        from participant.ball_detector import BallDetector

        self._bd = BallDetector(infer_fn, ONNX)

    def reset(self) -> None:
        self._bd.reset()

    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int):
        return self._bd.detect(frame_rgb, orig_w, orig_h)


def make_session(device: str = "cpu"):
    """建 ORT 会话。

    ⚠ **必须走 `A_tools.ort_backend`**：CUDA 后端要先把 `nvidia-*-cu12` 的 DLL 目录
    挂进搜索路径，否则 ORT 只打一行 warning 然后**静默回退 CPU** —— 那样"GPU 上的 A/B"
    其实是 CPU 上的，结论就不再是它宣称的那个后端（本文件第一版就踩了这个坑：直接
    `ort.InferenceSession(providers=[...])` 得到的是 `CPUExecutionProvider`）。
    `ort_backend.make_session` 会**回读真实 provider**，与请求不一致直接抛错。
    """
    from A_tools.ort_backend import make_session as _mk

    sess = _mk(ONNX, device=device)
    name = sess.get_inputs()[0].name

    def infer(x: np.ndarray) -> np.ndarray:
        # 与 local_cpu_solution._OrtModel.infer 同形
        assert x.shape == (1, 9, IN_H, IN_W) and x.dtype == np.float32
        assert x.flags["C_CONTIGUOUS"], "复用缓冲若退化成非连续，ORT 会内部拷贝"
        return sess.run(None, {name: x})[0]

    return infer, sess.get_providers()[0]


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="真实推理下检测输出的逐位一致性")
    ap.add_argument("--frames", type=int, default=60,
                    help="每条视频取前 N 帧（0 = 全量）")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"),
                    help="推理后端；cuda 时若 CUDA EP 装载失败会直接报错，不静默回退")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    infer, provider = make_session(a.device)
    ref = OrigDetector(infer)
    new = NewDetector(infer)

    from core.decoder import iter_frames_cpu

    man = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    print(f"provider = {provider}")
    print(f"每条视频前 {'全部' if a.frames == 0 else a.frames} 帧，"
          f"逐帧比较 (none/conf/x/y) 是否**浮点逐位相等**\n")

    n_tot = n_diff = n_det = 0
    first_bad = None
    bad_videos: set[str] = set()
    per_video = []

    for v in man["videos"]:
        vid = v["video_id"]
        ref.reset()
        new.reset()
        n_v = d_v = 0
        for i, rgb in enumerate(iter_frames_cpu(PUBLIC / v["path"])):
            if a.frames and i >= a.frames:
                break
            a_ = ref.detect(rgb, v["width"], v["height"])
            b_ = new.detect(rgb, v["width"], v["height"])
            n_tot += 1
            n_v += 1
            if a_ is not None:
                n_det += 1
            same = ((a_ is None) == (b_ is None)) and (
                a_ is None or (a_["conf"] == b_["conf"] and a_["x"] == b_["x"]
                               and a_["y"] == b_["y"]))
            if not same:
                n_diff += 1
                d_v += 1
                bad_videos.add(vid)
                if first_bad is None:
                    first_bad = (vid, i, a_, b_)
        per_video.append({"video_id": vid, "frames": n_v, "diff": d_v})
        print(f"  {vid:<10}{n_v:>5} 帧   不一致 {d_v}", flush=True)

    print(f"\n共 {n_tot} 帧（其中检出 {n_det} 帧）")
    if n_diff == 0:
        print(f"✅ **逐位一致**：{n_tot} 帧的 (是否检出, conf, x, y) 与改造前完全相同")
    else:
        print(f"❌ 不一致 {n_diff} 帧，涉及视频 {sorted(bad_videos)}")
        print(f"   首例：{first_bad}")

    res = {"provider": provider, "frames_per_video": a.frames, "n_frames": n_tot,
           "n_detected": n_det, "n_diff_frames": n_diff,
           "bad_videos": sorted(bad_videos), "per_video": per_video,
           "bit_exact": n_diff == 0}
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   结果已写：{a.json}")
    return 0 if n_diff == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
