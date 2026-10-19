"""BlurBall 解码器：把 (288,512) 概率热图解码成「球心 + 运动模糊」属性。

对应论文 2509.18387 的两处做法：
  1. §3.3 Estimating motion blur：阈值 δ 提取 blob → PCA 主轴 → 角度 θ、
     半长 l；球心取 blob 的**热图加权质心**（blur 中心，而不是拖影前缘）。
  2. §3.2：置信度用 blob 的**均值**更稳（长拖影不会因为像素多而虚高）；
     为兼容现有 C 层，本模块同时返回 max（沿用官方 conf 口径）和 mean。

本文件只做“单张热图”的纯几何解码，不依赖 torch / scipy，运行时只用 numpy + cv2。
它是 A 层新增的**可解释位置判断**：官方实现只取全图质心 + 最大值，
本模块额外给出主连通域、PCA 方向/长度、高斯亚像素中心与均值置信度。
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _peak(heat: np.ndarray) -> tuple[int, int]:
    i = int(np.argmax(heat))
    h, w = heat.shape
    return i // w, i % w


def _component_mask(heat: np.ndarray, thresh: float) -> tuple[np.ndarray, int]:
    """阈值化后取**包含全局峰值**的 8 连通域；没有峰值时退化为最大连通域。

    这一步是相对官方实现的第一个改动：官方把全图所有 >δ 的像素一起做加权质心，
    画面里只要还有一个背景高响应，质心就会被两团像素“平均”到中间。
    """
    mask = heat > thresh
    if not mask.any():
        return mask, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask, 0
    py, px = _peak(heat)
    lid = int(labels[py, px])
    if lid == 0:
        lid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == lid, int(stats[lid, cv2.CC_STAT_AREA])


def _pca(mask: np.ndarray, weights: np.ndarray) -> tuple[float, float, float, float]:
    """加权 PCA：返回 (cx, cy, 半长 l, 角度 theta[rad])。"""
    ys, xs = np.nonzero(mask)
    w = weights[ys, xs].astype(np.float64)
    s = float(w.sum())
    if s <= 0 or xs.size < 4:
        return 0.0, 0.0, 0.0, 0.0
    cx = float((xs * w).sum() / s)
    cy = float((ys * w).sum() / s)
    dx = xs - cx
    dy = ys - cy
    cxx = float((w * dx * dx).sum() / s)
    cyy = float((w * dy * dy).sum() / s)
    cxy = float((w * dx * dy).sum() / s)
    # 2x2 对称矩阵的解析特征向量（避免额外依赖）
    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = max(0.0, tr * tr / 4.0 - det)
    lam = tr / 2.0 + math.sqrt(disc)
    if abs(cxy) > 1e-12:
        vx, vy = lam - cyy, cxy
    else:
        vx, vy = (1.0, 0.0) if cxx >= cyy else (0.0, 1.0)
    norm = math.hypot(vx, vy) or 1.0
    vx, vy = vx / norm, vy / norm
    proj = dx * vx + dy * vy
    l = float(proj.max() - proj.min()) / 2.0
    theta = math.atan2(vy, vx)
    return cx, cy, l, theta


def _gauss_center(heat: np.ndarray, r: int = 6) -> tuple[float, float, float] | None:
    """峰值邻域的对数抛物线拟合：log h ≈ a·y² + b·x² + c·y + d·x + e。

    球的热图响应近似二维高斯 ⇒ log 后是抛物面，顶点即亚像素中心。
    只用于**事件坐标精修**，不改变轨迹/事件检测，因此风险很低。
    """
    py, px = _peak(heat)
    y0, y1 = max(0, py - r), min(heat.shape[0], py + r + 1)
    x0, x1 = max(0, px - r), min(heat.shape[1], px + r + 1)
    patch = heat[y0:y1, x0:x1].astype(np.float64)
    if patch.size < 25:
        return None
    lg = np.log(np.clip(patch, 1e-9, None))
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dy = (ys - py).ravel().astype(np.float64)
    dx = (xs - px).ravel().astype(np.float64)
    A = np.stack([dy * dy, dx * dx, dy, dx, np.ones_like(dy)], axis=1)
    try:
        coef, *_ = np.linalg.lstsq(A, lg.ravel(), rcond=None)
    except np.linalg.LinAlgError:
        return None
    ay, ax, by, bx, _ = coef
    if ay >= -1e-12 or ax >= -1e-12:
        return None
    cy = py - by / (2.0 * ay)
    cx = px - bx / (2.0 * ax)
    var = float(-1.0 / (2.0 * (ay + ax) / 2.0))
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return None
    return float(cx), float(cy), var


def decode_heatmap(heat: np.ndarray, thresh: float = 0.7,
                   component: bool = True, gauss: bool = True) -> dict | None:
    """解码一张 (H,W) 热图。返回热图坐标系下的字段，None 表示无球。

    返回：
        x, y         加权质心（与官方 decode 同口径；模糊拖影下即拖影中心）
        x_fine, y_fine 高斯亚像素中心（事件坐标精修用；失败时等于 x,y）
        conf         blob 内热图最大值（沿用官方 conf 口径）
        conf_mean    blob 内热图均值（论文 §3.3 推荐的置信度）
        l, theta     PCA 半长（像素）与角度（弧度）
        area, var    主连通域像素数 / 高斯拟合方差
    """
    if component:
        mask, area = _component_mask(heat, thresh)
    else:
        mask = heat > thresh
        area = int(mask.sum())
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    w = heat[ys, xs].astype(np.float64)
    total = float(w.sum())
    if total <= 0:
        return None
    cx = float((xs * w).sum() / total)
    cy = float((ys * w).sum() / total)
    l, theta = 0.0, 0.0
    if xs.size >= 4:
        _cx, _cy, l, theta = _pca(mask, heat)
    gx, gy, var = cx, cy, 0.0
    if gauss:
        g = _gauss_center(heat)
        if g is not None:
            gx, gy, var = g
    return {
        "x": cx, "y": cy,
        "x_fine": gx, "y_fine": gy,
        "conf": float(heat[mask].max()),
        "conf_mean": float(w.mean()),
        "l": float(l), "theta": float(theta),
        "area": int(area), "var": float(var),
    }


__all__ = ["decode_heatmap"]
