"""预处理落地验证：`_normalize` + 3 帧栈的「逐位一致 + 提速」双重证明。

═══════════════════════════════════════════════════════════════════════════════
为什么要有这个文件（它和 `A_tools/bench_prep.py` 的分工）
═══════════════════════════════════════════════════════════════════════════════
`bench_prep.py`（2026-10-11）量的是**孤立的一步 `_normalize`**：4.83 ms/帧，
"复用缓冲 + 原地归一化" 0.83 ms/帧（5.80×）且 `max|Δ| = 0`。

但 `BallDetector.detect()` 每一帧真正交给模型的是
`np.concatenate(self._buf, axis=0)[None]` —— 一个 **(1,9,288,512)** 的 9 通道栈，
它还有一次 **5.3 MB 的分配 + 拷贝**，`bench_prep.py` 没有覆盖这一步。

于是本文件量的是**整条预处理链路**（预处理 → 3 帧栈 → 模型输入张量），
并用**逐位比较**（不是"误差很小"）证明落地版与改造前完全等价。

═══════════════════════════════════════════════════════════════════════════════
两种模式
═══════════════════════════════════════════════════════════════════════════════
    # ① 落地前选型：改造前的实现 vs 两个候选实现（都在本文件内定义）
    .venv\\Scripts\\python -m A_tools.bench_prep_land --source local

    # ② 落地后验收：改造前的实现 vs **仓库里真实的** BallDetector（import 它）
    .venv\\Scripts\\python -m A_tools.bench_prep_land --source module

判据（两条都必须过，缺一不落地）：
    · 逐位一致：每一帧的 (1,9,288,512) 张量与改造前 **np.array_equal == True**；
    · 有提速：整条链路 ms/帧显著低于改造前。
数据是**全部 15 条公开验证视频的每一帧**（2109 帧真实 1080p），不是合成帧。

合规：只读 `pingpang/public_data`（官方公开验证集，允许本地自测），
不写死任何 video/frame 映射，不参与提交。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pingpang"))

PUBLIC = REPO / "pingpang" / "public_data"
IN_H, IN_W = 288, 512

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MEAN_CHW = _MEAN.reshape(3, 1, 1)
_STD_CHW = _STD.reshape(3, 1, 1)
_STACK = 3


# ── 基线：改造前的实现（照抄 commit d223b24 的 ball_detector.py）──────────────
class OrigStack:
    """改造前：每帧新分配 + transpose/ascontiguous + concatenate。"""

    @staticmethod
    def _normalize(frame_rgb: np.ndarray) -> np.ndarray:
        x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def __init__(self) -> None:
        self._blank = self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
        self.reset()

    def reset(self) -> None:
        self._buf = [self._blank, self._blank]

    def push(self, frame_rgb: np.ndarray) -> np.ndarray:
        self._buf.append(self._normalize(frame_rgb))
        self._buf = self._buf[-_STACK:]
        return np.concatenate(self._buf, axis=0)[None]


# ── 候选 B：预分配的 3 个槽位 + 仍然 concatenate ─────────────────────────────
class Slots3Concat:
    """只把 `_normalize` 改成原地，栈还靠 `np.concatenate`（保留 5.3 MB 拷贝）。"""

    def __init__(self) -> None:
        self._u8 = np.empty((IN_H, IN_W, 3), np.uint8)
        self._slots = [np.empty((3, IN_H, IN_W), np.float32) for _ in range(_STACK)]
        self._blank = np.empty((3, IN_H, IN_W), np.float32)
        self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8), self._blank)
        self.reset()

    def _normalize(self, frame_rgb: np.ndarray, dst: np.ndarray) -> None:
        cv2.resize(frame_rgb, (IN_W, IN_H), dst=self._u8, interpolation=cv2.INTER_LINEAR)
        chw = self._u8.transpose(2, 0, 1)
        for c in range(3):
            dst[c] = chw[c]
        dst /= 255.0
        dst -= _MEAN_CHW
        dst /= _STD_CHW

    def reset(self) -> None:
        self._slots = [self._blank.copy(), self._blank.copy(), self._blank.copy()]

    def push(self, frame_rgb: np.ndarray) -> np.ndarray:
        # 覆盖"最老"的那一格，再轮转，省掉一次整块分配
        self._slots.append(self._slots.pop(0))
        self._normalize(frame_rgb, self._slots[-1])
        return np.concatenate(self._slots, axis=0)[None]


# ── 候选 C：12 槽环形缓冲，栈直接取连续视图（零拷贝）────────────────────────
class Ring12:
    """预处理写进环上被顶掉的那一格；3 帧栈 = 环上连续 9 通道视图，不拷贝。

    环尾回绕时（每 12 帧中 2 帧）退化成一次 5.3 MB 拷贝，摊薄后约为 0。
    """

    _SLOTS = 12
    _CH = _SLOTS * 3

    def __init__(self) -> None:
        self._u8 = np.empty((IN_H, IN_W, 3), np.uint8)
        self._ring = np.empty((1, self._CH, IN_H, IN_W), np.float32)
        self._wrap = np.empty((1, _STACK * 3, IN_H, IN_W), np.float32)
        self._blank = np.empty((3, IN_H, IN_W), np.float32)
        self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8), self._blank)
        self.reset()

    def _normalize(self, frame_rgb: np.ndarray, dst: np.ndarray) -> None:
        cv2.resize(frame_rgb, (IN_W, IN_H), dst=self._u8, interpolation=cv2.INTER_LINEAR)
        chw = self._u8.transpose(2, 0, 1)
        for c in range(3):
            dst[c] = chw[c]
        dst /= 255.0
        dst -= _MEAN_CHW
        dst /= _STD_CHW

    def reset(self) -> None:
        # 帧 -2 / -1 是 blank（与改造前 prefill 2 帧一致），落在环尾两格
        self._ring[0, (self._SLOTS - 2) * 3:self._SLOTS * 3] = np.concatenate(
            [self._blank, self._blank], axis=0)
        self._n = 0

    def push(self, frame_rgb: np.ndarray) -> np.ndarray:
        slot = self._n % self._SLOTS
        self._normalize(frame_rgb, self._ring[0, slot * 3: slot * 3 + 3])
        self._n += 1
        start = ((self._n - _STACK) % self._SLOTS) * 3
        end = start + _STACK * 3
        if end <= self._CH:
            return self._ring[:, start:end]
        head = self._CH - start
        self._wrap[:, :head] = self._ring[:, start:]
        self._wrap[:, head:] = self._ring[:, :end - self._CH]
        return self._wrap


# ── 真实数据 ────────────────────────────────────────────────────────────────
def iter_val_frames():
    """按官方 cpu 解码路径逐视频、逐帧产出真实 1080p RGB 帧（流式，不占内存）。"""
    from core.decoder import iter_frames_cpu

    man = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    for v in man["videos"]:
        path = PUBLIC / v["path"]
        for rgb in iter_frames_cpu(path):
            yield v["video_id"], rgb


def module_stack():
    """把仓库里真实的 BallDetector 包成 push() 接口（--source module 用）。

    用"吞掉推理"的 infer_fn 截获张量：`detect()` 里张量的构造方式与提交时
    **完全同一条代码路径**，只是不真的跑模型。
    """
    from participant.ball_detector import BallDetector

    captured: list[np.ndarray] = []
    det = BallDetector(lambda x: (captured.append(x),
                                  np.zeros((1, 3, IN_H, IN_W), np.float32))[1],
                       PUBLIC.parent / "participant" / "weights" / "ball.onnx")

    class _Mod:
        def reset(self) -> None:
            det.reset()

        def push(self, frame_rgb: np.ndarray) -> np.ndarray:
            captured.clear()
            det.detect(frame_rgb, 1920, 1080)
            return captured[-1]

    return _Mod()


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="预处理落地验证（整条链路逐位一致 + 提速）")
    ap.add_argument("--source", choices=("local", "module"), default="local",
                    help="local=本文件内的候选实现；module=仓库里真实的 BallDetector")
    ap.add_argument("--json", type=Path, default=None, help="把结果写到 JSON")
    a = ap.parse_args()

    ref = OrigStack()
    if a.source == "local":
        cands = {"B_预分配槽位+concat": Slots3Concat(), "C_12槽环形零拷贝": Ring12()}
    else:
        cands = {"落地版 BallDetector": module_stack()}

    t_ref = 0.0
    t_cand = {k: 0.0 for k in cands}
    n_frames = 0
    n_diff = {k: 0 for k in cands}
    worst = {k: 0.0 for k in cands}
    first_bad: dict[str, str] = {}
    per_video: dict[str, int] = {}

    print(f"数据源：{PUBLIC}（全部公开验证视频的**每一帧**，真实 1080p）")
    print(f"{'视频':<10}{'帧数':>6}   （逐帧逐位比较中…）")

    last_vid = None
    for vid, rgb in iter_val_frames():
        if vid != last_vid:
            if last_vid is not None:
                print(f"  {last_vid:<10}{per_video[last_vid]:>6}", flush=True)
            ref.reset()
            for c in cands.values():
                c.reset()
            last_vid = vid
        n_frames += 1
        per_video[vid] = per_video.get(vid, 0) + 1

        t0 = time.perf_counter()
        r = ref.push(rgb)
        t_ref += time.perf_counter() - t0

        for k, c in cands.items():
            t0 = time.perf_counter()
            y = c.push(rgb)
            t_cand[k] += time.perf_counter() - t0
            if not np.array_equal(r, y):
                n_diff[k] += 1
                worst[k] = max(worst[k], float(np.abs(r - y).max()))
                first_bad.setdefault(k, f"{vid} frame#{per_video[vid] - 1}")
            elif r.shape != y.shape:
                n_diff[k] += 1
                first_bad.setdefault(k, f"{vid} frame#{per_video[vid] - 1} shape")

    print(f"\n共 {n_frames} 帧 / {len(per_video)} 条视频\n")
    print(f"  {last_vid:<10}{per_video[last_vid]:>6}", flush=True)

    print("① 逐位一致（与改造前 np.array_equal，必须每一帧都为真）")
    ok_all = True
    for k in cands:
        ok = n_diff[k] == 0
        ok_all &= ok
        print(f"   {k:<22} 不一致帧 {n_diff[k]:>5}/{n_frames}   "
              f"max|Δ| = {worst[k]:.3e}   {'✅ 逐位一致' if ok else '❌ 有差异 @ ' + first_bad.get(k, '?')}")

    print(f"\n② 整条链路吞吐（预处理 + 3 帧栈 → (1,9,288,512)）")
    base = 1000 * t_ref / n_frames
    print(f"   {'改造前（OrigStack）':<22} {base:7.2f} ms/帧   1.00×")
    res = {"n_frames": n_frames, "n_videos": len(per_video), "source": a.source,
           "orig_ms_per_frame": base,
           "orig_fps": n_frames / t_ref}
    for k in cands:
        per = 1000 * t_cand[k] / n_frames
        gain = base / per
        same = n_diff[k] == 0
        print(f"   {k:<22} {per:7.2f} ms/帧   {gain:5.2f}×   "
              f"逐位一致={'✅' if same else '❌'}")
        res[k] = {"ms_per_frame": per, "gain": gain,
                  "bit_exact": bool(same), "n_diff_frames": n_diff[k],
                  "max_abs_diff": worst[k]}

    print("\n③ 结论")
    if ok_all:
        print(f"   全部候选与改造前**逐位一致**（{n_frames} 帧无一例外）"
              f"；最快的落地候选为 "
              f"{max(cands, key=lambda k: base / (1000 * t_cand[k] / n_frames))}"
              f"（{max(base / (1000 * t_cand[k] / n_frames) for k in cands):.2f}×）。")
    else:
        print("   ⚠ 存在不一致的候选，**不得落地**（逐位一致是硬判据）。")

    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n   结果已写：{a.json}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
