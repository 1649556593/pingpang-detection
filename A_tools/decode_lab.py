"""热图解码实验台：在**同一张热图**上对照多种解码器，量化"解码是否比官方更准"。

═══════════════════════════════════════════════════════════════════════════════
为什么必须在这一层做实验（而不是继续调事件规则）
═══════════════════════════════════════════════════════════════════════════════
事件层实验（`A_tools/event_lab.py`）已经查到一个硬边界：
    · 把 `CONF_TH` 从 0.75 降到 0.5，结果**一个数字都不变**。
    · 原因：缓存里的 `conf` **就是** `SCORE_TH=0.7` 过滤后的热图峰值
      （1690 个检测里只有 34 个落在 0.70~0.75）。
    ⇒ 也就是说，"触台后 1~2 帧的弱证据"在**解码阶段就已经被判成没有球了**，
      事件层再怎么调都拿不回来。要拿回它，只能回到热图。

官方解码（`ball_detector.py`）的做法是：
    1. `mask = heat > 0.7`
    2. 取 **所有** 超过阈值的像素做加权质心
    3. `conf = heat[mask].max()`

它的三个已知弱点（本文件逐一对照）：
    (a) **硬阈值**：峰值 0.699 的弱球直接判成"无球"，而那常出现在高速运动模糊帧
        ——恰好是判触台要用的证据；
    (b) **全图质心**：背景干扰点只要也超过 0.7，就会被一起加权进质心，把坐标拽偏；
        未做任何"连通域/取主峰"处理；
    (c) **硬取 ch1**：模型输出 3 个通道（3 帧栈的 [旧,中,新]），只用中间那个 ⇒
        固有 1 帧滞后，另两个通道的信息被丢掉了。

═══════════════════════════════════════════════════════════════════════════════
对照的解码器（都吃同一张 (3,288,512) 热图）
═══════════════════════════════════════════════════════════════════════════════
    official          : 官方复刻（阈值 0.7 + 全图加权质心 + ch1）
    softmax_full      : 全图 soft-argmax，温度 T（概率归一化后取期望）
    softmax_win       : 在峰值附近 (2r+1)² 窗口内做 soft-argmax
    gauss_fit         : 峰值附近窗口内的**对数抛物线**拟合（亚像素中心 + 方差）
    thresh_centroid   : 指定阈值下的全图加权质心（扫描阈值本身的影响）
    maxpeak            : 直接取单像素 argmax（最稳但量化到 3.75 原图像素）
    topk_nearest      : 取 Top-K 峰，再选离"上一帧位置"最近的那个（抗背景干扰）

用法（仓库根目录；热图缓存由 cache_heatmaps.py 生成）：
    .venv\\Scripts\\python -m A_tools.decode_lab --localize        # 只在 GT 触台帧上比定位/召回
    .venv\\Scripts\\python -m A_tools.decode_lab --e2e             # 端到端 F1 对照（走事件层）
    .venv\\Scripts\\python -m A_tools.decode_lab --e2e --decoders official,softmax_win,maxpeak
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
IN_H, IN_W = 288, 512
CH = 1                    # 官方固定取中间通道（对应真实帧 fid-1）


# ── 读取 ────────────────────────────────────────────────────────────────────
def load_heat(video_id: str, set_name: str = "val") -> tuple[dict, np.ndarray]:
    """读热图缓存。统一走 `cache_heatmaps.load_heat`，避免两份实现漂移。

    2026-10-11：`pingpang_heat` 改成按集合分子目录（val 平铺、train 按 group），
    并且训练集热图也已生成 ⇒ 这里不再自己拼路径。
    """
    from A_tools.cache_heatmaps import load_heat as _load

    return _load(video_id, set_name)


def available_videos() -> list[str]:
    from A_tools.cache_heatmaps import CACHE_ROOT

    base = CACHE_ROOT / "pingpang_heat" / "val"
    return sorted(p.stem for p in list(base.glob("*.jsonl")) + list(base.glob("*/*.jsonl")))


# ── 解码器 ──────────────────────────────────────────────────────────────────
def _peak(heat: np.ndarray) -> tuple[int, int]:
    i = int(np.argmax(heat))
    return divmod(i, heat.shape[1])


def dec_official(heat: np.ndarray, th: float = 0.7) -> dict | None:
    """官方复刻：阈值 + **全图**加权质心。"""
    mask = heat > th
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    w = heat[ys, xs].astype(np.float64)
    tot = w.sum()
    return {"cx": float((xs * w).sum() / tot), "cy": float((ys * w).sum() / tot),
            "conf": float(heat[mask].max()), "n_px": int(mask.sum())}


def dec_thresh_centroid(heat: np.ndarray, th: float) -> dict | None:
    """指定阈值的全图加权质心（用于扫描阈值本身）。"""
    return dec_official(heat, th)


def dec_maxpeak(heat: np.ndarray) -> dict | None:
    py, px = _peak(heat)
    return {"cx": float(px), "cy": float(py), "conf": float(heat[py, px]), "n_px": 1}


def dec_softmax_full(heat: np.ndarray, T: float = 0.02) -> dict | None:
    """全图 soft-argmax：p = softmax(heat/T)，坐标 = argmax 的期望（亚像素、可微、无硬阈值）。"""
    z = heat / max(T, 1e-6)
    z -= z.max()
    p = np.exp(z.astype(np.float64))
    s = p.sum()
    if s <= 0 or not np.isfinite(s):
        return None
    ys, xs = np.mgrid[0:heat.shape[0], 0:heat.shape[1]]
    return {"cx": float((xs * p).sum() / s), "cy": float((ys * p).sum() / s),
            "conf": float(heat.max()), "n_px": int((heat > heat.max() * 0.5).sum())}


def dec_softmax_win(heat: np.ndarray, r: int = 6, T: float = 0.02) -> dict | None:
    """峰值附近 (2r+1)² 窗口内的 soft-argmax。

    与全图版的区别：把 softmax 的归一化范围限制在峰值邻域 ⇒ 背景干扰点
    （通常离球很远）**拿不到权重**，因此不会被"全图质心"平均进来。
    """
    py, px = _peak(heat)
    y0, y1 = max(0, py - r), min(heat.shape[0], py + r + 1)
    x0, x1 = max(0, px - r), min(heat.shape[1], px + r + 1)
    patch = heat[y0:y1, x0:x1].astype(np.float64)
    z = patch / max(T, 1e-6)
    z -= z.max()
    p = np.exp(z)
    s = p.sum()
    if s <= 0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return {"cx": float((xs * p).sum() / s), "cy": float((ys * p).sum() / s),
            "conf": float(patch.max()), "n_px": int(patch.size)}


def dec_gauss_fit(heat: np.ndarray, r: int = 6) -> dict | None:
    """峰值附近窗口内的**对数抛物线**拟合：log h ≈ a(x²+y²) + bx + cy + d。

    球的热图响应近似二维高斯 ⇒ 取对数后是抛物面 ⇒ 抛物面顶点就是亚像素球心，
    且 `-1/(2a)` 直接给出**方差**（可作为该检测的不确定度，喂给轨迹关联当权重）。
    好处：只用到峰值邻域内的形状，对远处的背景响应不敏感。
    """
    py, px = _peak(heat)
    y0, y1 = max(0, py - r), min(heat.shape[0], py + r + 1)
    x0, x1 = max(0, px - r), min(heat.shape[1], px + r + 1)
    patch = heat[y0:y1, x0:x1].astype(np.float64)
    eps = 1e-9
    lg = np.log(np.clip(patch, eps, None))
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dy = (ys - py).ravel().astype(np.float64)
    dx = (xs - px).ravel().astype(np.float64)
    A = np.stack([dy * dy, dx * dx, dy, dx, np.ones_like(dy)], axis=1)
    try:
        coef, *_ = np.linalg.lstsq(A, lg.ravel(), rcond=None)
    except np.linalg.LinAlgError:
        return None
    ay, ax, by, bx, _ = coef
    if ay >= -1e-12 or ax >= -1e-12:          # 不是开口向下的抛物面 ⇒ 拟合失败
        return dec_maxpeak(heat)
    cy = py - by / (2 * ay)
    cx = px - bx / (2 * ax)
    var = float(-1.0 / (2.0 * (ay + ax) / 2.0))
    return {"cx": float(cx), "cy": float(cy), "conf": float(patch.max()),
            "n_px": int(patch.size), "var": var}


def dec_topk_nearest(heat: np.ndarray, k: int = 5, th: float = 0.25,
                     prev: tuple[float, float] | None = None) -> dict | None:
    """取 Top-K 局部峰，再选**离上一帧位置最近**的峰（抗背景干扰）。

    为什么需要它：官方取全图质心，一旦画面里另有一处背景响应 >0.7，
    质心会被"平均"到两者之间 —— 这是 47 个 FP 里"背景跳点"类的主要成因。
    选峰而不是平均，从根上避免"两点之间"这种物理上不存在的位置。
    """
    h, w = heat.shape
    # 简易 3x3 非极大抑制找候选峰
    cand: list[tuple[float, int, int]] = []
    thr = max(th, heat.max() * 0.5)
    ys, xs = np.nonzero(heat > thr)
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1 = max(0, y - 1), min(h, y + 2)
        x0, x1 = max(0, x - 1), min(w, x + 2)
        if heat[y, x] < heat[y0:y1, x0:x1].max():
            continue
        cand.append((float(heat[y, x]), y, x))
    if not cand:
        return None
    cand.sort(reverse=True)
    cand = cand[:k]
    if prev is None or len(cand) == 1:
        v, y, x = cand[0]
        return {"cx": float(x), "cy": float(y), "conf": v, "n_px": len(cand)}
    px, py = prev
    v, y, x = min(cand, key=lambda c: (c[2] - px) ** 2 + (c[1] - py) ** 2)
    return {"cx": float(x), "cy": float(y), "conf": v, "n_px": len(cand)}


DECODERS = {
    "official": dec_official,
    "maxpeak": dec_maxpeak,
    "softmax_full": dec_softmax_full,
    "softmax_win": dec_softmax_win,
    "gauss_fit": dec_gauss_fit,
    "topk_nearest": dec_topk_nearest,
}


# ── 实验 1：GT 触台帧上的定位精度与检出率 ────────────────────────────────────
def localize(decoders: list[str], ths: list[float], scale_w: int = 1920,
             scale_h: int = 1080, radius: int = 1) -> None:
    """在 GT 触台帧上量：(a) 有没有球 (b) 坐标误差 (c) 多大范围外的检出会被算进来。

    允许 ±radius 帧（与评测的 ±1 帧一致）：取该窗口内离 GT 最近的检测作为该点的观测。
    """
    gt = [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = [g for g in gt if g.get("valid", True)]
    vids = [v for v in available_videos() if any(g["video_id"] == v for g in gt)]
    sx, sy = scale_w / IN_W, scale_h / IN_H

    cache = {v: load_heat(v) for v in vids}
    print(f"热图缓存可用 {len(vids)}/{len({g['video_id'] for g in gt})} 条视频；"
          f"GT 触台 {sum(1 for g in gt if g['video_id'] in cache)} 个\n")

    # 官方解码作为基线（含 SCORE_TH 行为）
    rows = []
    for name in decoders:
        for th in (ths if name in ("official", "thresh_centroid") else [None]):
            tag = name if th is None else f"{name}@{th}"
            n_det = n_ok = 0
            dists, confs_at_weak = [], []
            for g in gt:
                if g["video_id"] not in cache:
                    continue
                head, heat = cache[g["video_id"]]
                best = None
                for df in range(-radius, radius + 1):
                    idx = g["frame_id"] + 1 + df          # 缓存行 = 真实帧 + 1
                    if not (0 <= idx < heat.shape[0]):
                        continue
                    hm = heat[idx, CH]
                    d = (dec_thresh_centroid(hm, th) if th is not None
                         else DECODERS[name](hm))
                    if d is None:
                        continue
                    x = d["cx"] * sx
                    y = d["cy"] * sy
                    dd = float(np.hypot(x - g["x"], y - g["y"]))
                    if best is None or dd < best[0]:
                        best = (dd, d["conf"], abs(df))
                if best is not None:
                    n_det += 1
                    dists.append(best[0])
                    if best[0] <= 50.0:
                        n_ok += 1
                # 该 GT 帧主解码（无 ± 容差）是否检出
            d = np.array(dists) if dists else np.array([np.nan])
            rows.append((tag, n_det, n_ok, float(np.median(d)), float(np.percentile(d, 90))))

    n_gt = sum(1 for g in gt if g["video_id"] in cache)
    print(f"{'解码器':>22s}{'有检出':>8s}{'<=50px':>8s}{'坐标中位':>10s}{'p90':>9s}"
          f"{'检出率':>8s}{'可用率':>8s}")
    for tag, n_det, n_ok, med, p90 in rows:
        print(f"{tag:>22s}{n_det:>8d}{n_ok:>8d}{med:>10.2f}{p90:>9.2f}"
              f"{100*n_det/n_gt:>7.1f}%{100*n_ok/n_gt:>7.1f}%")
    print(f"\n（GT 触台 {n_gt} 个；『有检出』= ±{radius} 帧窗口内该解码器给出球；"
          f"『可用率』= 坐标误差 ≤50px）")


# ── 实验 2：端到端（走事件层，与官方 F1 同口径）──────────────────────────────
def _rule_kwargs(rule: str, trim: int, half: int) -> dict:
    """把 `--rule` 翻成 `event_lab.run_pipeline` 的关键字参数。

    ⚠ 为什么必须显式给这个开关（犯过一次的错，记下来）：
        本函数的默认曾是 `kink=True`，于是"比解码器"时**顺带**用了折角判据 ——
        而折角判据已被 `--cv` 护栏否掉（7 胜 6 负）。那样的对照测的是
        "解码器 × 已被否掉的判据"的组合，**不能用来决定换不换解码器**。
        对照必须一次只动一个因素：解码器变、判据固定为**已通过护栏的那一套**。
    """
    kw: dict = {"trim": trim}
    if rule == "official":
        kw["kink"] = True; kw["half"] = half      # 历史对照：折角判据
    elif rule == "discrete":
        pass                                      # 官方离散判据
    elif rule == "gap":
        kw["sup"] = 2; kw["sup_side"] = "right"   # 当前候选：缺口门
    else:
        raise ValueError(f"unknown rule: {rule!r}")
    return kw


def e2e(decoders: list[str], kink: bool, half: int, trim: int, rule: str = "gap",
        subset: bool = True) -> None:
    """把每个解码器的输出喂给**同一套事件规则**，比端到端 F1（口径与 event_lab 一致）。

    ⚠ **公平性要求**：热图缓存可能只跑了一部分视频（生成中）。此时**必须**把基线也
      限制在同一子集上重算，否则"候选用 10 条、基线用 15 条"比出来的是假的。
      `subset=True` 就做这件事（默认开），并显式打印基线数字供对照。
    """
    from A_tools import event_lab as EL

    gt = EL.load_gt()
    angles = EL.load_angles()
    vids = {g["video_id"] for g in gt}
    cache_v = [v for v in available_videos() if v in vids]
    rkw = _rule_kwargs(rule, trim, half)
    print(f"热图缓存可用 {len(cache_v)}/{len(vids)} 条视频"
          + ("（**已自动限制到同子集**）" if subset else "（⚠ 未限制，与全量基线不可比）"))
    print(f"事件判据固定为 rule={rule}（{rkw}）—— 对照只动解码器这一个因素\n")

    heats = {v: load_heat(v) for v in cache_v}
    base_cache = {v: EL.load_cache(EL.CACHE_VAL)[v] for v in cache_v}
    gt_sub = [g for g in gt if g["video_id"] in heats]
    print(EL._fmt("[基线] 官方解码 + 官方判据", EL.evaluate(
        EL.run_pipeline(base_cache, vids), gt_sub, angles)))
    print(EL._fmt(f"[基线] 官方解码 + rule={rule}", EL.evaluate(
        EL.run_pipeline(base_cache, vids, **rkw), gt_sub, angles)))
    print()

    for name in decoders:
        fake_cache: dict[str, list[dict]] = {}
        for v in cache_v:
            head, heat = heats[v]
            n, _, hh, ww = heat.shape
            sx, sy = head["w"] / ww, head["h"] / hh
            rows = []
            prev = None
            for fid in range(n):
                hm = heat[fid, CH]
                d = (DECODERS[name](hm, prev=prev) if name == "topk_nearest"
                     else DECODERS[name](hm))
                if d is None:
                    rows.append({"fid": fid, "none": 1})
                    continue
                rows.append({"fid": fid, "x": d["cx"] * sx, "y": d["cy"] * sy,
                             "conf": d["conf"]})
                prev = (d["cx"], d["cy"])
            fake_cache[v] = rows
        preds = EL.run_pipeline(fake_cache, vids, **rkw)
        print(EL._fmt(f"{name} + rule={rule}", EL.evaluate(preds, gt_sub, angles)))


def recovery(ths: list[float]) -> None:
    """量化"降 SCORE_TH 能恢复多少在 GT 触台附近丢掉的检测"——这是热图层唯一的真机会。

    背景（已实测）：事件层把 CONF_TH 从 0.75 降到 0.5 **一个数字都不变**，因为缓存里的
    `conf` 是 SCORE_TH=0.7 过滤后的峰值（1690 个检测只有 34 个落在 0.70~0.75）
    ⇒ 弱证据在**解码阶段**就已经被判成"没有球"。本函数直接量这块损失有多大：
        · 每个阈值下"有检测的帧数"涨多少（= 恢复的证据量）
        · 每个阈值下"GT 触台 ±1 帧内有检测"的比例涨多少（= 与得分的直接关联）
        · 降阈值新增的检测里，有多少落在**离任何 GT 触台都很远**的位置（= 纯噪声风险）
    只有"离 GT 近的恢复量明显大于远处噪声增量"时，降阈值才值得。
    """
    gt = [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt = [g for g in gt if g.get("valid", True)]
    vids = [v for v in available_videos() if any(g["video_id"] == v for g in gt)]
    heats = {v: load_heat(v) for v in vids}
    sx, sy = 1920 / IN_W, 1080 / IN_H
    n_gt = sum(1 for g in gt if g["video_id"] in heats)
    n_frames = sum(h.shape[0] for _, h in heats.values())

    print(f"热图缓存可用 {len(vids)} 条 / GT 触台 {n_gt} 个 / 总帧 {n_frames}\n")
    print(f"{'SCORE_TH':>9s}{'有检测帧':>10s}{'帧占比':>9s}"
          f"{'GT±1帧内有检测':>15s}{'GT三点覆盖率':>13s}{'远离GT的检测':>13s}")
    gt_by_v: dict[str, list[dict]] = defaultdict(list)
    for g in gt:
        gt_by_v[g["video_id"]].append(g)

    for th in ths:
        ndet = ngt_tol = nfar = 0
        n_gt_slots = 0
        for v, (head, heat) in heats.items():
            near = np.zeros(heat.shape[0], dtype=bool)
            for g in gt_by_v[v]:
                idx = g["frame_id"] + 1
                for df in (-1, 0, 1):
                    j = idx + df
                    if 0 <= j < heat.shape[0]:
                        near[j] = True
                        n_gt_slots += 1
            for fid in range(heat.shape[0]):
                hm = heat[fid, CH]
                if not (hm > th).any():
                    continue
                ndet += 1
                if near[fid]:
                    ngt_tol += 1
                else:
                    nfar += 1
        print(f"{th:>9.2f}{ndet:>10d}{100*ndet/n_frames:>8.1f}%"
              f"{ngt_tol:>15d}{100*ngt_tol/max(n_gt_slots,1):>12.1f}%{nfar:>13d}")
    print(f"\n『GT±1帧内有检测』的满额 = {n_gt_slots}（= GT 触台数 × 最多 3 帧）；"
          f"该比例的提升是**收益上限**，")
    print("『远离GT的检测』的增量是**噪声代价**。若后者增速远快于前者，"
          "降 SCORE_TH 就是错的（会把背景响应当球）。")


def main() -> int:
    ap = argparse.ArgumentParser(description="热图解码实验台（吃热图缓存，零推理）")
    ap.add_argument("--localize", action="store_true")
    ap.add_argument("--recover", action="store_true", help="降 SCORE_TH 的收益/代价量化")
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--decoders", default="official,maxpeak,softmax_full,softmax_win,gauss_fit,topk_nearest")
    ap.add_argument("--ths", default="0.5,0.6,0.7")
    ap.add_argument("--kink", action="store_true", default=True)
    ap.add_argument("--rule", default="gap", choices=["gap", "discrete", "official"],
                    help="对照时固定使用的事件判据：gap=缺口门（当前候选，默认）、"
                         "discrete=官方离散、official=折角（仅历史对照，已被护栏否掉）")
    ap.add_argument("--half", type=int, default=2)
    ap.add_argument("--trim", type=int, default=1)
    a = ap.parse_args()

    names = [s.strip() for s in a.decoders.split(",") if s.strip()]
    bad = [n for n in names if n not in DECODERS]
    if bad:
        print(f"未知解码器 {bad}；可选 {sorted(DECODERS)}")
        return 2
    ths = [float(s) for s in a.ths.split(",") if s.strip()]

    if a.localize:
        localize(names, ths)
    if a.recover:
        recovery([0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    if a.e2e:
        import traceback as _tb
        try:
            e2e(names, a.kink, a.half, a.trim, rule=a.rule)
        except Exception:            # noqa: BLE001
            # 实验台吞异常会让"没输出"看起来像"没差异"，必须显式暴露
            print("!! e2e 失败：")
            _tb.print_exc()
            return 3
    if not (a.localize or a.e2e or a.recover):
        print("至少给一个 --localize / --recover / --e2e")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
