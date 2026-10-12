"""预处理微基准：`_normalize`（cv2.resize + 归一化 + CHW 转置）到底占多少、能省多少。

背景（2026-10-11 实测）：换到 5060 之后，缓存生成的分项耗时从
`decode 2% / prep 4% / infer 91%` 变成 `decode 6% / prep 18% / infer 61%`
—— **推理不再是最大头，预处理成了 CPU 侧的第二大开销**，而且它跟显卡无关。

本工具比较三种实现的**逐元素一致性 + 吞吐**：

  A. 现状（`cache_detections._normalize`）：cv2.resize → /255 → (x-mean)/std → transpose → ascontiguous
  B. 原地版：cv2.resize 到复用缓冲 → 在 (3,H,W) 视图上原地减均值除方差（省掉整块 transpose 分配）
  C. 内存序版：cv2.resize → cv2 直接按 (H,W,3)→(3,H,W) 的 split 写入复用缓冲

判据：A 与 B/C 的 `max|Δ|` 必须为 0（逐位一致），否则不用 —— 因为缓存要跟历史结果可比。

    .venv\\Scripts\\python -m A_tools.bench_prep --frames 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from A_tools.cache_detections import IN_H, IN_W, PUBLIC, _MEAN, _STD, _normalize

REPO = Path(__file__).resolve().parent.parent
_MEAN3 = _MEAN.reshape(3, 1, 1).astype(np.float32)
_STD3 = _STD.reshape(3, 1, 1).astype(np.float32)


def make_variants():
    """返回 {名字: (函数, 说明)}；每个函数签名统一为 f(frame_rgb) -> np.ndarray (3,H,W)。"""
    import cv2

    class Buf:
        """复用缓冲。放类属性里是为了避开 Python 闭包的一个坑：
        内层函数写 `base /= 255.0` 会被当成"内层局部变量"从而 UnboundLocalError。"""

        def __init__(self):
            self.u8 = np.empty((IN_H, IN_W, 3), np.uint8)
            self.f32 = np.empty((3, IN_H, IN_W), np.float32)

    buf = Buf()

    def cur(frame_rgb):
        return _normalize(frame_rgb)

    def inplace_chw(frame_rgb):
        """B：resize 到 u8 缓冲 → 直接写进 float 缓冲（省掉 transpose 的大分配）→ 原地归一化。"""
        cv2.resize(frame_rgb, (IN_W, IN_H), dst=buf.u8, interpolation=cv2.INTER_LINEAR)
        ch = buf.u8.transpose(2, 0, 1)       # (3,H,W) u8 视图，只读
        for c in range(3):
            buf.f32[c] = ch[c]
        buf.f32 /= 255.0
        buf.f32 -= _MEAN3
        buf.f32 /= _STD3
        return buf.f32

    def split_fusion(frame_rgb):
        """C：同样的落法，但把 /255、-mean、/std 三步合成一次 scale+shift。

        fused = x * (1/(255*std)) - mean/std —— 数学上等价，但少两次全缓冲遍历。
        """
        cv2.resize(frame_rgb, (IN_W, IN_H), dst=buf.u8, interpolation=cv2.INTER_LINEAR)
        ch = buf.u8.transpose(2, 0, 1)
        for c in range(3):
            buf.f32[c] = ch[c]
        scale = (1.0 / (255.0 * _STD)).reshape(3, 1, 1).astype(np.float32)
        shift = (_MEAN / _STD).reshape(3, 1, 1).astype(np.float32)
        np.multiply(buf.f32, scale, out=buf.f32)
        buf.f32 -= shift
        return buf.f32

    return {
        "A_当前实现": cur,
        "B_复用缓冲+原地": inplace_chw,
        "C_融合scale_shift": split_fusion,
    }


def load_frames(n: int) -> list[np.ndarray]:
    import av
    import json

    man = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    path = PUBLIC / man["videos"][0]["path"]
    container = av.open(str(path))
    stream = container.streams.video[0]
    frames = []
    for f in container.decode(stream):
        frames.append(f.to_ndarray(format="rgb24"))
        if len(frames) >= n:
            break
    container.close()
    return frames


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="预处理微基准（一致性 + 吞吐）")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    frames = load_frames(a.frames)
    print(f"样本 {len(frames)} 帧 1080p（真实视频前 {a.frames} 帧）\n")

    variants = make_variants()
    ref = variants["A_当前实现"]
    out: dict = {}

    # ① 一致性：逐位比较
    print("① 一致性（与 A 逐元素比较，max|Δ| 必须为 0）")
    ref_out = [ref(f).copy() for f in frames[:10]]
    for name, fn in variants.items():
        worst = 0.0
        for f, r in zip(frames[:10], ref_out):
            worst = max(worst, float(np.abs(fn(f) - r).max()))
        print(f"   {name:20s} max|Δ| = {worst:.3e}   {'OK' if worst == 0 else '不一致'}")
        out[name] = {"max_abs_diff": worst}

    # ② 吞吐：同一批帧跑 reps 轮
    print("\n② 吞吐（每轮 {} 帧 × {} 轮）".format(len(frames), a.reps))
    for name, fn in variants.items():
        best = None
        for _ in range(a.reps):
            t = time.perf_counter()
            for f in frames:
                fn(f)
            dt = time.perf_counter() - t
            best = dt if best is None else min(best, dt)
        per = 1000 * best / len(frames)
        print(f"   {name:20s} {per:7.2f} ms/帧  ({len(frames)/best:6.1f} fps)")
        out[name]["ms_per_frame"] = per

    base = out["A_当前实现"]["ms_per_frame"]
    print("\n③ 结论")
    for name in variants:
        gain = base / out[name]["ms_per_frame"]
        same = out[name]["max_abs_diff"] == 0
        print(f"   {name:20s} 相对现状 {gain:5.2f}×  逐位一致={same}"
              f"{'  ← 可安全落地' if same and gain > 1.05 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
