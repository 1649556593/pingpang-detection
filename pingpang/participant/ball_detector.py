"""球检测模型最小实现（官方示例，教学基线，不追精度）。

参赛者仿写本文件即可完成完整接入（含 TensorRT）：
  1. 权重只带 ONNX（weights/ball.onnx，跨机器可移植的唯一交付格式）
  2. 模型加载 / TRT 转换由参赛者在 Solution.prepare 里自己写——见 solution.py
  3. 本文件只管预处理 + 推理 + 解码

预处理在 CPU（cv2+numpy）做：resize 到 288x512 -> /255 -> ImageNet mean/std
-> 3 帧滑动栈拼 (1,9,288,512)；解码取 ch1 热图 >0.7 的 blob 加权质心，
坐标按 sx=W/512, sy=H/288 回原分辨率

已知简化（与更复杂实现的差异，README 有声明）：
  - cv2.resize 与 F.interpolate 有微小数值差异，不保证逐字节一致
  - 不做多窗口投票，固定解码输出通道 ch1（中间帧，固有 1 帧滞后）

── 预处理性能（2026-10-11 落地，A）──────────────────────────────────────────
改造前每帧要新建并拷贝约 14 MB：`astype(float32)` + `transpose/ascontiguous` 各一次，
再由 `np.concatenate` 分配 5.3 MB 的 9 通道栈。换到 GPU 推理后 `prep` 占比升到
18~22%（decode 6% / prep 20% / infer 60%），是本地唯一还没被动过的 CPU 侧开销。

现在改成**预分配环形缓冲**：`_normalize` 原地写进环上被顶掉的那一格，3 帧栈直接取
环上连续 9 通道的**视图**（不拷贝）。整条链路（预处理 + 拼栈 → (1,9,288,512)）
在**全部 15 条公开验证视频的 2109 帧真实 1080p** 上实测：

    改造前 5.18 ms/帧  →  现在 1.05 ms/帧（4.95×），且输出张量 **逐位一致
    （np.array_equal 每一帧都为真，max|Δ| = 0）**

复核命令（可复现，判据是"逐位一致"而非"误差很小"）：
    .venv\\Scripts\\python -m A_tools.bench_prep_land --source module
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .blurball_decode import decode_heatmap

IN_H, IN_W = 288, 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# (3,1,1) 视图：与 (3,H,W) 缓冲原地广播，省掉 (H,W,3) 上的 mean/std 副本
_MEAN_CHW = _MEAN.reshape(3, 1, 1)
_STD_CHW = _STD.reshape(3, 1, 1)
SCORE_TH = 0.7
OUT_CHANNEL = 1  # 3 通道热图对应 buffer 的 [旧, 中, 新] 三帧，取中间帧

_STACK = 3    # 模型输入的帧数（9 通道 = 3 帧 × 3 通道）
_SLOTS = 12   # 帧环的槽位数；每个槽占 3 个连续通道（= 1 帧）


class BallDetector:
    """球检测器：依赖一个外部传入的推理函数 _infer（输入 (1,9,H,W)，输出热图）。"""

    def __init__(self, infer_fn, onnx_path: str | Path):
        self._infer = infer_fn
        self.onnx_path = Path(onnx_path)

        # ── 预分配缓冲：构造时一次性分配，之后每帧复用，不再产生新数组 ────────
        self._u8 = np.empty((IN_H, IN_W, 3), np.uint8)                  # cv2.resize 目标
        self._ring = np.empty((1, _SLOTS * 3, IN_H, IN_W), np.float32)  # 帧环（12 帧 / 36 通道）
        self._wrap = np.empty((1, _STACK * 3, IN_H, IN_W), np.float32)  # 环尾回绕时的落点
        self._blank = np.empty((3, IN_H, IN_W), np.float32)             # 预热空帧

        self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8), self._blank)
        self.reset()

    # ── 预处理 ──────────────────────────────────────────────────────────────
    def _normalize(self, frame_rgb: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """(H,W,3) uint8 → (3,288,512) float32，**原地**写进 dst 并返回 dst。

        数学上与改造前的
            `cv2.resize → astype(float32)/255 → (x-mean)/std → transpose → ascontiguous`
        **逐位相同**：同样的 resize 参数，同样的 `(v/255 - mean) / std` 运算顺序与精度
        （全程 float32，不引入 float64）。差别只在**内存路径**：先按通道写进 (3,H,W)，
        省掉一次整块 `astype` 与一次 `transpose/ascontiguous` 的分配拷贝。
        """
        cv2.resize(frame_rgb, (IN_W, IN_H), dst=self._u8,
                   interpolation=cv2.INTER_LINEAR)
        chw = self._u8.transpose(2, 0, 1)     # (3,H,W) uint8 只读视图，零拷贝
        for c in range(3):
            dst[c] = chw[c]                   # uint8 → float32 逐通道写
        dst /= 255.0
        dst -= _MEAN_CHW
        dst /= _STD_CHW
        return dst

    def reset(self) -> None:
        """每个视频开始时调用：环上"最近 2 格"填 blank。

        等价于改造前的 `self._buf = [self._blank, self._blank]`：
        视频前两帧的 9 通道输入同样是"blank + blank + 当前帧"。
        """
        slot0 = (_SLOTS - _STACK + 1) * 3     # 倒数第 2 帧占用的首个通道
        self._ring[0, slot0:_SLOTS * 3] = np.concatenate(
            [self._blank, self._blank], axis=0)
        self._n = 0                            # 已写入环的帧数；槽位 = _n % _SLOTS

    # ── 推理 + 解码 ─────────────────────────────────────────────────────────
    def _stack(self) -> np.ndarray:
        """返回 (1,9,288,512) 的 3 帧栈，顺序 [旧, 中, 新]。

        环上连续时**直接给视图**（12 帧里有 10 帧走这条，零拷贝）；跨过环尾时
        拷进 `_wrap`（每 12 帧 2 次，摊薄后约 0.04 ms/帧）。
        """
        start = ((self._n - _STACK) % _SLOTS) * 3   # 最旧一帧所在的首通道
        end = start + _STACK * 3
        if end <= _SLOTS * 3:
            return self._ring[:, start:end]
        head = _SLOTS * 3 - start                   # 环尾还剩几个通道
        self._wrap[:, :head] = self._ring[:, start:]
        self._wrap[:, head:] = self._ring[:, :end - _SLOTS * 3]
        return self._wrap

    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        """返回球心 + 模糊属性（原分辨率像素）或 None。当前帧结果对应 ch1（滞后 1 帧）。

        2026-10-18 A 改造（论文 arXiv:2509.18387）：
          · **轨迹点 x/y/conf 保持官方口径**（全 mask 加权质心 + max），
            这样 C 的事件检测与改造前逐条一致，A 的改动不会引入新的 FP/FN；
          · 另用“包含峰值的连通域 + PCA + 高斯拟合”给出 x_fine/y_fine 与
            blur_l/blur_theta（论文 §3.3），只用于最终事件**坐标精修**；
          · conf_mean 为论文推荐的均值置信度，保留给后续分析。
        """
        slot = self._n % _SLOTS               # 本帧写进"最老"的那一格（它正好要被顶掉）
        self._normalize(frame_rgb, self._ring[0, slot * 3: slot * 3 + 3])
        self._n += 1
        heat = self._infer(self._stack())[0, OUT_CHANNEL]   # (288,512) sigmoid 已含

        # ① 官方轨迹点：全图 mask 加权质心。这里保留旧实现的逐行写法，
        #    不引入任何额外几何计算，确保事件集合与改造前逐位一致。
        mask = heat > SCORE_TH
        if not mask.any():
            return None
        ys, xs = np.nonzero(mask)
        w = heat[ys, xs].astype(np.float64)
        total = float(w.sum())
        if total <= 0:
            return None
        cx = float((xs * w).sum() / total)
        cy = float((ys * w).sum() / total)
        conf = float(heat[mask].max())

        # ② 论文式属性：主连通域 + PCA + 高斯中心。只进 x_fine / blur_*。
        fine = decode_heatmap(heat, SCORE_TH, component=True, gauss=True)
        sx, sy = orig_w / IN_W, orig_h / IN_H
        if fine is None:
            fine = {"x_fine": cx, "y_fine": cy, "conf_mean": conf,
                    "l": 0.0, "theta": 0.0, "area": int(mask.sum())}
        return {
            "x": cx * sx,
            "y": cy * sy,
            "conf": conf,
            "x_fine": fine["x_fine"] * sx,
            "y_fine": fine["y_fine"] * sy,
            "conf_mean": fine["conf_mean"],
            "blur_l": fine["l"] * sx,          # 半长（原图像素）
            "blur_theta": fine["theta"],       # 弧度
            "area": fine["area"],
        }
