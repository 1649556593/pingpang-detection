"""落点事件判定实验台：在**已有检测缓存**上对照不同策略，零推理、秒级迭代。

═══════════════════════════════════════════════════════════════════════════════
它回答的问题（按重要性排序）
═══════════════════════════════════════════════════════════════════════════════
基线（官方参考实现）：**F1 = 0.6100**（TP61/FP47/FN31），精度分 44.05/75。
47 个 FP 的归因已经查清（本文件用 `--attrib` 复现）：

    · 20 个：**最后一次有效落点之后的"尾巴"** —— 回合已结束，规则还在报
    · 22 个：回合内、但轨迹上出现了一个**假的 y 局部极大**
    ·  5 个：落在 GT 标为 `valid=false` 的二次落点上

31 个 FN 的归因（`A_tools/diag_fn.py` 已给出）：NO_DETECT 5 / NO_LOCAL_MAX 22 /
被 MIN_GAP 压制 4 ⇒ **26/31 是"检测看见了球，但规则没判出触台"**。

⇒ 因此本实验台只动**C 层（事件判定）**，一个像素都不碰模型，也就顺带回答了
   "在已有热图（以及它的解码结果）之下还能不能更准"。

═══════════════════════════════════════════════════════════════════════════════
每个开关对应一个**可独立验收**的假设
═══════════════════════════════════════════════════════════════════════════════
    --gate-vel PX   速度门控：新检测若偏离"由前两点线性外推的预测位置"超过 PX 像素，
                    视为跳点，**不进轨迹**。针对：背景误检把轨迹拽出假拐点。
    --vertex       顶点判定：用窗口内二次拟合的**顶点**取代"离散局部极大 + 幅度门控"。
                    针对：25fps 下触台拐点被摊平到 1~3 帧、或拐点落在两点之间。
    --trim-tail N  尾部裁剪：最后一次"有前文支撑"的落点之后，再报 N 个为止。
                    针对：20 个尾巴 FP。
    --conf-th X     轨迹点置信门槛（官方 0.75）
    --min-gap N     两次落点最小帧间隔（官方 10）

⚠ 口径声明：全部为**团队自测口径**（±1 帧 / 50px / Hungarian 一对一），
  GT 只取 `valid==true`。不是官方分数。任何结论都必须与同配置基线同批评比。

用法（仓库根目录）：
    .venv\\Scripts\\python -m A_tools.event_lab --attrib
    .venv\\Scripts\\python -m A_tools.event_lab --compare
    .venv\\Scripts\\python -m A_tools.event_lab --sweep-gate
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
MANIFEST = REPO / "pingpang" / "public_data" / "manifest.json"
CACHE_VAL = REPO / "A_tools" / "cache" / "pingpang_val"

# 官方评测口径（团队文档 §1.2）
FRAME_TOL = 1
DIST_TOL = 50.0

# 官方参考实现常量（逐行照抄 pingpang/participant/solution.py）
CONF_TH = 0.75
FALL_AMP = 2.0
RISE_AMP = 1.0
MIN_GAP = 10


# ── 数据 ────────────────────────────────────────────────────────────────────
def load_gt() -> list[dict]:
    return [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_angles() -> dict[str, str]:
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {v["video_id"]: v["angle"] for v in doc["videos"]}


def load_cache(cache_dir: Path) -> dict[str, list[dict]]:
    """返回 {video_id: [ {fid, x, y, conf, ...} 或 {'fid','none'} ]}，保持帧序。

    ⚠ 帧号语义：缓存第 `fid` 条 = 处理第 fid 帧时的模型输出，坐标属于**真实第 fid-1 帧**。
      因此本文件内部统一用 `real = fid - 1` 作为轨迹点的时间戳，与 solution.py 的
      `Landing(frame_id=fid - 1, ...)` 完全一致（已用 A/B 实测确认这个偏移是对的：
      改成 fid 会让 F1 从 0.6100 掉到 0.5500）。
    """
    out: dict[str, list[dict]] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            out[head["video_id"]] = [json.loads(l) for l in f if l.strip()]
    return out


# ── 轨迹构建（可插速度门控）────────────────────────────────────────────────
def build_traj(rows: list[dict], conf_th: float, gate_vel: float | None) -> list[tuple[int, float, float, float]]:
    """把逐帧检测串成轨迹（可选：先剔掉**离群检测**）。

    ⚠ 记录两次失败的写法（都实测过，别重犯）：

    1) **逐点硬门控**：边串边拒 —— 混进一个背景误检后，下一帧的真球被判成"偏离预测"
       而丢弃，轨迹当场断掉且**永远不恢复**。实测 25px 门控让 TP 从 61 崩到 1。
    2) **固定像素阈值的邻域线性外推**：在触台拐点处 x(t) 的斜率会真实跳变，线性外推
       的残差本来就大 ⇒ 固定阈值必然误杀**拐点附近的真检测**，而拐点恰恰是我们要的点。
       实测 25px 时 TP 61→42、FN 31→50 —— 越"清理"越差。

    ⇒ 因此本函数用的是**尺度自适应**判据（不设绝对像素阈值）：
        · 先算全视频每个点的"邻域线性外推残差" r_i（含拐点，所以 r 的分布本身混合了
          "正常飞行"与"真实拐点"两种成因）；
        · 取 r 的**中位数** m 作为"这个视频、这个视角、这个球速下的正常残差尺度"；
        · 只有 r_i > **k×m** 的点才删（默认 k=8）。
       这样拐点带来的大残差是**普遍现象**（抬高 m），而背景误检是**孤立尖峰**（远超 m），
       两者被自动分开，不需要我们手工猜一个像素数。
       `gate_vel` 在这里的语义就是 k（倍数），None 表示不清理。
    """
    traj: list[tuple[int, float, float, float]] = []
    for r in rows:
        if r.get("none") or r["conf"] < conf_th:
            continue
        traj.append((r["fid"] - 1, r["x"], r["y"], r["conf"]))
    if gate_vel is None or len(traj) < 8:
        return traj

    k_win = 3
    n = len(traj)
    res = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - k_win), min(n - 1, i + k_win)
        nb = [j for j in range(lo, hi + 1) if j != i]
        ts = np.array([traj[j][0] for j in nb], dtype=np.float64) - traj[i][0]
        if np.ptp(ts) < 2:
            res[i] = np.nan
            continue
        ex = np.polyval(np.polyfit(ts, [traj[j][1] for j in nb], 1), 0.0)
        ey = np.polyval(np.polyfit(ts, [traj[j][2] for j in nb], 1), 0.0)
        res[i] = np.hypot(traj[i][1] - ex, traj[i][2] - ey)
    med = float(np.nanmedian(res))
    if not np.isfinite(med) or med <= 0:
        return traj
    thr = gate_vel * med
    return [t for i, t in enumerate(traj) if not (np.isfinite(res[i]) and res[i] > thr)]


# ── 事件判定 ────────────────────────────────────────────────────────────────
def emit_discrete(traj, min_gap=MIN_GAP, fall=FALL_AMP, rise=RISE_AMP,
                  need_future=2, last_emit=-10_000) -> list[dict]:
    """官方 `_emit`：离散局部极大 + 下落/反弹幅度门控。逐行照抄。"""
    out = []
    n = len(traj)
    for j in range(1, n - need_future):
        fid, x, y, conf = traj[j]
        if fid - last_emit < min_gap:
            continue
        if (y > traj[j - 1][2] and y >= traj[j + 1][2]
                and (y - traj[j - 1][2]) >= fall
                and (y - traj[j + 1][2]) >= rise):
            out.append({"frame_id": fid, "x": x, "y": y})
            last_emit = fid
    return out


def emit_kink(traj, half: int = 3, min_gap: int = MIN_GAP, min_kink: float = 0.0,
              max_dt: float = 1.5, need_dt: bool = True) -> list[dict]:
    """折角判定：**两侧斜率符号翻转 + 交点亚帧定位**。这是本实验台的主推判据。

    ═══ 为什么它是对的（全部为实测，不是推理）═══
    在验证集 92 个真实触台上量各信号的判别力（`A_tools/bounce_discrim.py`）：

        信号            AUC     真触台中位   非触台中位
        sl_l(左斜率)    0.276     +10.59       -0.45     ← 越小越像（应为正）
        sl_r(右斜率)    0.264     -10.23       +1.02     ← 越大越像（应为负）
        flip(翻转)      0.806      1.00         0.00
        kink(折角)      0.772     21.22        10.50
        spd_ratio       0.602      0.80         0.94
        xspd_jump       0.583      6.77         3.78

    即：**真触台处 y 的斜率确实由正翻负**（图像 y 向下：下落 dy>0 → 上升 dy<0），
    而"合速度下降"「x 速度跳变」这些看似物理的信号**几乎不可用**（AUC 0.58~0.60）。
    ⇒ 唯一正确的物理模型是 **速度折角**，而不是"y 的抛物线顶点"。

    ═══ 为什么官方"离散局部极大"会丢 1~2 帧 ═══
    训练集（无事件标注，只看形状）实测：候选点的 dy 中位 **+0.20** —— 也就是说
    "y[j] > y[j-1] 且 y[j] >= y[j+1]" 挑出来的点，**并不落在真正的转折处**，
    而是偏在平台区的一侧（整数比较在平台区没有唯一解）。
    而本判据的折角交点 dt 在真触台上**中位 −0.05 帧、仅 1% 超过 ±1.5 帧**
    ⇒ 亚帧定位是准的，量化到整数帧后帧号误差显著小于离散比较。

    ═══ 参数 ═══
        half    : 两侧各取 half+1 个点做直线拟合（3 → 每侧 4 点）
        min_kink: 折角幅度门控 |sl_r - sl_l| 的下限（px/帧）
        max_dt  : 交点离当前点的最大允许偏移；`need_dt=True` 时超限即弃
    ⚠ 已知召回上限：真触台中只有 **70.8%** 出现斜率翻转 ⇒ 剩下 29% 靠斜率类判据
      永远判不出，必须靠别的信号（见 README 的后续方向），不要试图调阈值去够它们。
    """
    out: list[dict] = []
    n = len(traj)
    last_emit = -10_000
    for i in range(half, n - half):
        fid, x0, y0, _ = traj[i]
        if fid - last_emit < min_gap:
            continue
        seg = traj[i - half:i + half + 1]
        f = np.array([s[0] for s in seg], dtype=np.float64)
        if np.ptp(np.diff(f)) > 1:          # 有缺口 ⇒ 拟合不可信
            continue
        x = np.array([s[1] for s in seg], dtype=np.float64)
        y = np.array([s[2] for s in seg], dtype=np.float64)
        t = f - f[half]
        L, R = slice(0, half + 1), slice(half, half * 2 + 1)
        sl_l, il = np.polyfit(t[L], y[L], 1)
        sl_r, ir = np.polyfit(t[R], y[R], 1)
        if not (sl_l > 0 > sl_r):           # 必须是"下落转上升"
            continue
        # ⚠ 必须取绝对值：翻转时 sl_l>0>sl_r ⇒ `sl_r - sl_l` 是负的，
        #    直接当幅度用会被 `kink < min_kink` 全部挡掉（第一版就是这么写出 0 事件的）。
        kink = abs(float(sl_r - sl_l))
        if kink < min_kink:
            continue
        dt = float((il - ir) / (sl_r - sl_l)) if abs(sl_r - sl_l) > 1e-9 else 0.0
        if need_dt and abs(dt) > max_dt:
            continue
        # 亚帧定位：折角时刻 = fid + dt，四舍五入到整数帧（评测只认整数帧）
        f_event = int(round(fid + dt))
        # 位置：在折角时刻取两侧直线拟合的交点（比直接取 traj[i] 更准）
        y_event = float(sl_l * dt + il)
        vx_l = np.polyfit(t[L], x[L], 1)[0]
        vx_r = np.polyfit(t[R], x[R], 1)[0]
        bx_l = np.polyval(np.polyfit(t[L], x[L], 1), 0.0)
        bx_r = np.polyval(np.polyfit(t[R], x[R], 1), 0.0)
        # x 在折角处一般不连续跳变（水平速度连续），取两段的加权平均
        x_event = float(0.5 * (bx_l + bx_r) + 0.5 * (vx_l + vx_r) * dt)
        out.append({"frame_id": max(0, f_event), "x": x_event, "y": y_event,
                    "_kink": kink, "_dt": dt})
        last_emit = fid
    return out


def emit_vertex(traj, win: int = 7, min_gap: int = MIN_GAP, need_future: int = 2,
                resid_px: float | None = None) -> list[dict]:
    """顶点判定：窗口内二次拟合 y = a t² + b t + c，取顶点 t* = -b/(2a) 作为触台时刻。

    为什么比"离散局部极大"强（这是本实验台最核心的假设）：
        · 25fps 下触台拐点常被摊平到 1~3 帧（球在最高点附近竖直速度本来就小），
          "y[j] > y[j-1] 且 y[j] >= y[j+1]" 这种**整数比较**在平台区会随机取到平台
          边缘，帧号误差 1~2 帧 ⇒ 正好吃掉 ±1 帧的容差；
        · 二次顶点把拐点定位到**亚帧**，再四舍五入，等价于对 1~2 帧的量化误差做平均；
        · 同时 a < 0（开口向下）是"局部极大"的连续判据，比两次整数比较稳健。

    `resid_px` 非空时启用**残差门控**：若窗口内二次拟合的 RMS 残差超过 resid_px，
    说明这一段不是"抛物线形状的自由飞行"，判为噪声/跳点，不报事件。
    """
    out = []
    n = len(traj)
    half = win // 2
    last_emit = -10_000
    for j in range(half, n - max(half, need_future)):
        fid = traj[j][0]
        if fid - last_emit < min_gap:
            continue
        seg = traj[j - half: j + half + 1]
        ts = np.array([s[0] for s in seg], dtype=np.float64)
        ys = np.array([s[2] for s in seg], dtype=np.float64)
        if ts[-1] - ts[0] < 4:          # 窗口被缺口打散 ⇒ 不评
            continue
        ts = ts - ts.mean()
        try:
            a, b, c = np.polyfit(ts, ys, 2)
        except Exception:               # noqa: BLE001
            continue
        if a >= 0:                      # 开口向上 ⇒ 不是极大
            continue
        if resid_px is not None:
            rms = float(np.sqrt(np.mean((np.polyval((a, b, c), ts) - ys) ** 2)))
            if rms > resid_px:
                continue
        t_star = -b / (2 * a)           # 顶点相对窗口中心的偏移
        f_star = fid + t_star
        if abs(t_star) > 1.5:           # 顶点跑出窗口中心附近 ⇒ 不是本点附近的拐点
            continue
        # 顶点时刻必须落在当前点附近的那一帧上（避免同一次触台被相邻点重复报出）
        f_round = int(round(f_star))
        if abs(f_round - fid) > 1:
            continue
        y_star = float(np.polyval((a, b, c), t_star))
        # 顶点位置的 x：用同窗口线性拟合取该时刻的 x（球在 x 上近似匀速）
        xs = np.array([s[1] for s in seg], dtype=np.float64)
        ax, bx = np.polyfit(ts, xs, 1)
        x_star = float(ax * t_star + bx)
        out.append({"frame_id": max(0, f_round), "x": x_star, "y": y_star})
        last_emit = fid
    return out


def trim_tail(preds: list[dict], traj: list[tuple], n_keep: int) -> list[dict]:
    """尾部裁剪：丢掉"后面已经没有轨迹支撑"的落点。

    事实依据（本文件 `--attrib` 实测）：47 个 FP 里有 **23 个出现在最后一次有效落点之后**，
    而那段区间**置信度依然是 0.9+** ⇒ 靠 conf 门控救不了，必须靠"回合是否还在进行"。

    判据（`n_keep=0`）：只保留严格早于**最后一个轨迹点**的落点。
        物理含义：真正得分的落点之后，球会被接回来、继续产生检测；
        而"最后一个落点贴着轨迹尾部"意味着这一击之后球没有被接回（出界/得分结束），
        它的落点**不在标注里**。
    `n_keep=k`：放宽为允许最后 k 个落点处于轨迹尾部（保守档，用于对照）。
    """
    if not preds:
        return preds
    if not traj:
        return []
    last_t = traj[-1][0]
    if n_keep <= 0:
        return [p for p in preds[:-1] if p["frame_id"] < last_t]
    return preds[:max(0, len(preds) - n_keep)]


# ── 评测（官方口径：±1 帧 / 50px / Hungarian 一对一）────────────────────────
def evaluate(preds: dict[str, list[dict]], gt: list[dict], angles: dict[str, str]) -> dict:
    from scipy.optimize import linear_sum_assignment

    by_v: dict[str, list[dict]] = defaultdict(list)
    for g in gt:
        if g.get("valid", True):
            by_v[g["video_id"]].append(g)
    for v in by_v.values():
        v.sort(key=lambda r: r["frame_id"])

    tot = {"tp": 0, "fp": 0, "fn": 0}
    per_ang: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    detail = []
    for v, gs in by_v.items():
        ps = sorted(preds.get(v, []), key=lambda r: r["frame_id"])
        pairs = []
        for gi, g in enumerate(gs):
            for pi, p in enumerate(ps):
                df = abs(p["frame_id"] - g["frame_id"])
                if df > FRAME_TOL:
                    continue
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d > DIST_TOL:
                    continue
                pairs.append((gi, pi, df, d))
        m: list[tuple[int, int]] = []
        if pairs and gs and ps:
            inf = 2.0 * len(pairs) + 1.0
            cost = np.full((len(gs), len(ps)), inf)
            for gi, pi, df, d in pairs:
                cost[gi, pi] = 1.0 + df / (FRAME_TOL + 1) + 0.5 * d / DIST_TOL
            rr, cc = linear_sum_assignment(cost)
            m = [(int(a), int(b)) for a, b in zip(rr, cc) if cost[a, b] < inf]
        tp = len(m)
        fp, fn = len(ps) - tp, len(gs) - tp
        tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn
        a = angles.get(v, "?")
        per_ang[a]["tp"] += tp; per_ang[a]["fp"] += fp; per_ang[a]["fn"] += fn
        detail.append({"video_id": v, "n_gt": len(gs), "n_pred": len(ps), "tp": tp, "fp": fp, "fn": fn})

    def prf(t, f, n):
        p = t / (t + f) if t + f else 0.0
        r = t / (t + n) if t + n else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    P, R, F = prf(tot["tp"], tot["fp"], tot["fn"])
    res = {"tp": tot["tp"], "fp": tot["fp"], "fn": tot["fn"],
           "precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4),
           "per_angle": {}, "detail": detail}
    for a, c in sorted(per_ang.items()):
        _, _, f1 = prf(c["tp"], c["fp"], c["fn"])
        res["per_angle"][a] = {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"], "f1": round(f1, 4)}
    res["precision_score_75"] = round(sum(25 * res["per_angle"][a]["f1"] for a in res["per_angle"]), 2)
    return res


# ── 管线 ────────────────────────────────────────────────────────────────────
def merge_preds(a: list[dict], b: list[dict], dist: float = 40.0, dframe: int = 1) -> list[dict]:
    """合并两套判据的输出并去重：同视频、|Δ帧|≤dframe 且距离≤dist 视为同一事件。

    为什么需要合并：两套判据的**漏检是互补的**——
        · 折角判据要求"斜率符号翻转"，实测只有 70.8% 的真触台满足 ⇒ 系统性漏 29%；
        · 官方离散局部极大不要求翻转，能覆盖其中一部分，但 FP 高（47 个）。
    合并后按"折角优先"保留（折角的帧号/坐标精度更高，见 bounce_discrim 的 dt 中位 -0.05 帧）。
    去重阈值取 dist=40px / dframe=1：与评测口径同量级，避免把两个真落点并成一个
    （GT 里最小的连续落点间隔是 8 帧，远大于 dframe=1）。
    """
    out = list(a)
    for p in b:
        if any(abs(p["frame_id"] - q["frame_id"]) <= dframe
               and float(np.hypot(p["x"] - q["x"], p["y"] - q["y"])) <= dist for q in out):
            continue
        out.append(p)
    return sorted(out, key=lambda r: r["frame_id"])


def run_pipeline(cache, gt_videos, *, conf_th=CONF_TH, min_gap=MIN_GAP,
                 gate_vel=None, vertex=False, kink=False, half=3, min_kink=0.0,
                 win=7, resid_px=None, trim=0, fall=FALL_AMP, rise=RISE_AMP,
                 merge=False, gated=False, nms=False, nms_win: int = 7,
                 pick: str = "kink", sup: int = -1, sup_side: str = "both",
                 fill: int = -1, fill_mode: str = "linear"
                 ) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for v, rows in cache.items():
        if v not in gt_videos:
            continue
        traj = build_traj(rows, conf_th, gate_vel)
        if fill >= 0 and sup >= 0:
            # 补缺口后再加缺口门：补过之后"缺口"只可能是长缺口，门的语义变成
            # "拐点两侧必须是短缺口"，与"任一侧相邻帧必须有检测"不同，需单独验证。
            ev = emit_supported_t(traj, min_gap=min_gap, fall=fall, rise=rise,
                                  max_gap=sup, side=sup_side, fill=fill,
                                  fill_mode=fill_mode)
        elif fill >= 0:
            ev = emit_discrete_filled(
                fill_gaps(traj, max_fill=fill, mode=fill_mode),
                min_gap=min_gap, fall=fall, rise=rise)
        elif sup >= 0:
            ev = emit_supported(traj, min_gap=min_gap, fall=fall, rise=rise,
                                max_gap=sup, side=sup_side)
        elif nms:
            ev = emit_nms_kink(traj, min_gap=min_gap, fall=fall, rise=rise,
                               half=half, nms_win=nms_win, pick=pick)
        elif kink:
            ev = emit_kink(traj, half=half, min_gap=min_gap, min_kink=min_kink)
            if merge:
                dis = emit_discrete(traj, min_gap=min_gap, fall=fall, rise=rise)
                ev = merge_preds(ev, dis)
        elif gated:
            ev = emit_discrete_gated(traj, min_gap=min_gap, fall=fall, rise=rise,
                                     half=half, min_kink=min_kink)
        elif vertex:
            ev = emit_vertex(traj, win=win, min_gap=min_gap, resid_px=resid_px)
        else:
            ev = emit_discrete(traj, min_gap=min_gap, fall=fall, rise=rise)
        if trim:
            ev = trim_tail(ev, traj, trim)
        out[v] = ev
    return out


def _fmt(tag: str, r: dict) -> str:
    pa = "  ".join(f"{a}:{r['per_angle'][a]['f1']:.4f}" for a in sorted(r["per_angle"]))
    return (f"{tag:34s} TP{r['tp']:>3d} FP{r['fp']:>3d} FN{r['fn']:>3d}  "
            f"P{r['precision']:.4f} R{r['recall']:.4f} F1={r['f1']:.4f}  "
            f"分{r['precision_score_75']:>5.2f}/75 | {pa}")


def attrib(cache, gt, angles) -> None:
    """把 FP / FN 按成因归类（这是本文件存在的理由，别删）。"""
    preds = run_pipeline(cache, {g["video_id"] for g in gt})
    by_v = defaultdict(list)
    for g in gt:
        by_v[g["video_id"]].append(g)
    from scipy.optimize import linear_sum_assignment
    fp_cat = defaultdict(int)
    fn_cat = defaultdict(int)
    for v, ps in preds.items():
        allg = sorted(by_v[v], key=lambda r: r["frame_id"])
        gs = [g for g in allg if g.get("valid", True)]
        inv = [g for g in allg if not g.get("valid", True)]
        last_valid = max([g["frame_id"] for g in gs], default=-1)
        pairs = []
        for gi, g in enumerate(gs):
            for pi, p in enumerate(ps):
                if abs(p["frame_id"] - g["frame_id"]) <= FRAME_TOL and \
                        np.hypot(p["x"] - g["x"], p["y"] - g["y"]) <= DIST_TOL:
                    pairs.append((gi, pi))
        matched_p, matched_g = set(), set()
        if pairs:
            inf = 2.0 * len(pairs) + 1.0
            cost = np.full((len(gs), len(ps)), inf)
            for gi, pi in pairs:
                cost[gi, pi] = 1.0
            rr, cc = linear_sum_assignment(cost)
            for a, b in zip(rr, cc):
                if cost[a, b] < inf:
                    matched_g.add(int(a)); matched_p.add(int(b))
        for pi, p in enumerate(ps):
            if pi in matched_p:
                continue
            if p["frame_id"] > last_valid + 1:
                fp_cat["尾巴：最后一次有效落点之后"] += 1
            elif any(abs(g["frame_id"] - p["frame_id"]) <= 1 and
                     np.hypot(g["x"] - p["x"], g["y"] - p["y"]) <= DIST_TOL for g in inv):
                fp_cat["命中 GT 标为 valid=false 的落点"] += 1
            else:
                fp_cat["回合内假拐点（含背景跳点）"] += 1
        for gi, g in enumerate(gs):
            if gi not in matched_g:
                fn_cat["未被报出"] += 1
    print("── FP 归因（共 %d）──" % sum(fp_cat.values()))
    for k, n in sorted(fp_cat.items(), key=lambda kv: -kv[1]):
        print(f"   {n:>3d}  {k}")
    print("── FN 归因（共 %d）──" % sum(fn_cat.values()))
    for k, n in sorted(fn_cat.items(), key=lambda kv: -kv[1]):
        print(f"   {n:>3d}  {k}")


def kink_amp(traj, i: int, half: int = 2) -> float | None:
    """在轨迹点 i 处估计折角幅度，**允许窗口被缺口截断**（这是与 emit_kink 的关键区别）。

    `emit_kink` 要求 ±half 帧**连续**（`np.ptp(np.diff(f)) <= 1`）才给判定 —— 这既是它
    精度高的原因，也是它在 45° 上丢 8 个点的原因：触台后 1~2 帧常常无检测（运动模糊），
    窗口一断它就直接放弃。而官方离散判据只比较相邻两点，不怕缺口。

    本函数取两者的长处：**仍然用"两侧直线拟合的斜率差"当质量分**，但两侧各自
    **只要求时间单调、不要求连续**（在 ±half 帧的帧号范围内尽量取到点，取到几个算几个，
    至少各 2 个）。于是官方判据先负责"不漏"（不怕缺口），本函数再负责"不误"
    （拐点必须是真折角而不是检测抖动）。
    """
    n = len(traj)
    f_i = traj[i][0]
    L = [j for j in range(max(0, i - half), i) if f_i - traj[j][0] <= half]
    R = [j for j in range(i + 1, min(n, i + half + 1)) if traj[j][0] - f_i <= half]
    if len(L) < 2 or len(R) < 2:
        return None
    tl = np.array([traj[j][0] for j in L] + [f_i], dtype=np.float64) - f_i
    yl = np.array([traj[j][2] for j in L] + [traj[i][2]], dtype=np.float64)
    tr = np.array([f_i] + [traj[j][0] for j in R], dtype=np.float64) - f_i
    yr = np.array([traj[i][2]] + [traj[j][2] for j in R], dtype=np.float64)
    if np.ptp(tl) < 1 or np.ptp(tr) < 1:
        return None
    sl_l = float(np.polyfit(tl, yl, 1)[0])
    sl_r = float(np.polyfit(tr, yr, 1)[0])
    return abs(sl_r - sl_l)


def emit_discrete_gated(traj, min_gap=MIN_GAP, fall=FALL_AMP, rise=RISE_AMP,
                        half: int = 2, min_kink: float = 10.0) -> list[dict]:
    """官方离散判据 + **折角质量门**。

    为什么是"加法"而不是"替换"（由实测决定，不是偏好）：
        · 逐视频留一对照（`event_lab --cv`）显示：直接把判据换成折角，虽然总体 F1
          0.6100→0.6587，但胜负是 **7 胜 6 负**，增益高度集中在 v000117(+0.36)，
          而 v000047 单独 −0.42 ⇒ 不可轻信（15 条视频/92 个目标的噪声量级就在 ±2 TP）。
        · 折角的优势（精度）和劣势（怕缺口）是同一个原因：它要求 ±half 帧连续窗口。
          45° 视角下触台后 1~2 帧常无检测（运动模糊）⇒ 窗口断裂 ⇒ 白丢 8 个真落点。
    因此本判据保留官方"相邻两点比较"的不怕缺口特性，只在报出前**追加一次质量检查**：
    用允许缺口的两侧拟合（`kink_amp`）算折角幅度，低于 `min_kink` 就丢弃。
    这样召回仍由官方判据决定（不会因窗口断裂而掉），精确率由折角门提升。
    """
    out: list[dict] = []
    n = len(traj)
    for j in range(1, n - 2):
        fid, x, y, conf = traj[j]
        if fid - (out[-1]["frame_id"] if out else -10_000) < min_gap:
            continue
        if (y > traj[j - 1][2] and y >= traj[j + 1][2]
                and (y - traj[j - 1][2]) >= fall
                and (y - traj[j + 1][2]) >= rise):
            ka = kink_amp(traj, j, half=half)
            if ka is None or ka < min_kink:
                continue
            out.append({"frame_id": fid, "x": x, "y": y})
    return out


def emit_nms_kink(traj, min_gap: int = MIN_GAP, fall: float = FALL_AMP,
                  rise: float = RISE_AMP, half: int = 2,
                  nms_win: int = 7, pick: str = "kink") -> list[dict]:
    """在官方候选（y 局部极大）中，于每个拐点邻域内**只保留折角最强的一个**。

    与 `emit_discrete_gated` 的区别（后者实测无效，原因值得记下来）：
        门控版是"逐个候选测试 kink ≥ 阈值" —— 一个拐点区里若有 3 个候选，
        弱的被丢、强的留下，但**剩下的那个未必是真正的顶点**；
        更糟的是它把"区域内所有候选都没过阈值"的情况变成零输出（丢真落点）。
    本函数改成**区域内 NMS（非极大抑制）**：
        1. 先把官方所有候选（y 局部极大 + 幅度门控）全收下来，并算各自的折角强度；
        2. 在 ±nms_win 帧的邻域内，只保留 `pick` 指标最强的那一个；
        3. 再按 min_gap 去重。
    这样"一个拐点只报一次"由**区域内择优**保证，而不是由"先到先得 + 固定帧间隔"保证
    —— 官方 `MIN_GAP=10` 的"先到先得"正是把落点报偏的机制之一（先出现的弱候选占了名额）。

    `pick="kink"` 时按折角强度择优；`pick="fall"` 时按下落幅度（退化为官方偏好）。
    """
    n = len(traj)
    cands: list[dict] = []
    for j in range(1, n - 1):
        fid, x, y, conf = traj[j]
        if (y > traj[j - 1][2] and y >= traj[j + 1][2]
                and (y - traj[j - 1][2]) >= fall
                and (y - traj[j + 1][2]) >= rise):
            ka = kink_amp(traj, j, half=half)
            cands.append({"frame_id": fid, "x": x, "y": y, "i": j,
                          "kink": ka if ka is not None else -1.0,
                          "fall": float(y - traj[j - 1][2])})
    if not cands:
        return []
    key = (lambda c: c["kink"]) if pick == "kink" else (lambda c: c["fall"])

    # 区域 NMS：按 |Δ帧| ≤ nms_win 聚成一簇，只留簇内最优
    cands.sort(key=lambda c: c["frame_id"])
    kept: list[dict] = []
    cluster: list[dict] = []
    for c in cands:
        if cluster and c["frame_id"] - cluster[-1]["frame_id"] > nms_win:
            kept.append(max(cluster, key=key))
            cluster = []
        cluster.append(c)
    if cluster:
        kept.append(max(cluster, key=key))

    kept.sort(key=lambda c: c["frame_id"])
    out: list[dict] = []
    last = -10_000
    for c in kept:
        if c["frame_id"] - last < min_gap:
            continue
        out.append({"frame_id": c["frame_id"], "x": c["x"], "y": c["y"]})
        last = c["frame_id"]
    return out


def emit_supported(traj, min_gap: int = MIN_GAP, fall: float = FALL_AMP,
                   rise: float = RISE_AMP, max_gap: int = 0,
                   side: str = "both") -> list[dict]:
    """官方离散判据 + **缺口门**：候选点左右必须被"连续的检测"支撑。

    ═══ 为什么是这个门（数据说话，不是直觉）═══
    把基线的 108 个候选拆成 TP 61 / 回合内 FP 24 / 尾巴 FP 23，逐个量化"候选点紧邻
    检测缺口"的比例（`event_lab` 内部实测）：

        特征                  TP      回合内FP    尾巴FP
        右侧缺口 ≥1 帧        8.2%     62.5%      17.4%
        任一侧缺口 ≥1 帧      9.8%     70.8%      26.1%

    ⇒ 回合内的假拐点有 **7~8 倍富集**在检测缺口旁边。物理解释：真触台是**看得见**的
      连续轨迹上的拐点；而"某一帧没检出 → 下一帧在别处重新检出"会让 y(t) 出现一个
      纯粹的**跳变尖峰**，它满足"y 比左右都大"却完全不是触台。
      （前一轮试过的 kink 门/NMS/顶点法都失败，正是因为这个失效模式的主角是**缺口**，
      而 kink 恰恰依赖 ±half 帧连续窗口 ⇒ 缺口处它直接弃权，等于放行。）

    参数：
        max_gap: 允许的缺口帧数。0 = 相邻帧必须都有检测（最严）；1 = 允许隔 1 帧。
        side   : "both" 两侧都查；"right" 只查右侧（右侧富集最强且最便宜）。
    ⚠ 代价已知：TP 里也有 9.8% 紧邻缺口（真实触台恰逢弱检出），会被误杀。因此
      必须与 `trim` 一起评估总体 F1，并过 `--cv` 逐视频护栏。
    """
    n = len(traj)
    frames = [t[0] for t in traj]
    out: list[dict] = []
    last_emit = -10_000
    for j in range(1, n - 1):
        fid, x, y, conf = traj[j]
        if fid - last_emit < min_gap:
            continue
        if not (y > traj[j - 1][2] and y >= traj[j + 1][2]
                and (y - traj[j - 1][2]) >= fall
                and (y - traj[j + 1][2]) >= rise):
            continue
        # 缺口检查：j+1 必须是 fid+1（右侧），且（可选）j-1 必须是 fid-1
        gr = (traj[j + 1][0] - fid) - 1          # 右侧缺了几帧
        gl = (fid - traj[j - 1][0]) - 1          # 左侧缺了几帧
        if side == "right":
            ok = gr <= max_gap
        else:
            ok = (gr <= max_gap and gl <= max_gap)
        if not ok:
            continue
        out.append({"frame_id": fid, "x": x, "y": y})
        last_emit = fid
    return out


def fill_gaps(traj: list[tuple[int, float, float, float]], max_fill: int = 3,
              mode: str = "linear") -> list[tuple[int, float, float, float, bool]]:
    """补上短缺口，消除"跳变尖峰"这一假拐点的主要来源。

    ═══ 为什么是"补缺口"而不是"绕开缺口" ═══
    实测（把基线 108 个候选拆成 TP 61 / 回合内 FP 24 / 尾巴 FP 23）：

        候选点紧邻检测缺口的比例       TP      回合内FP
        右侧缺口 ≥1 帧                8.2%     62.5%
        任一侧缺口 ≥1 帧              9.8%     70.8%

    回合内假拐点有 7~8 倍富集在缺口旁边。缺口为什么造假的极值？因为某一帧漏检后，
    下一帧的检出位置相对上一帧是**一个大跳变**，y 的差分序列被这一跳污染，
    "y 比左右都大"这个条件被纯粹的运动学假象满足。
    ⇒ 与其给候选加门（会连带杀掉真触台，实测 `both,0` 只有 8 胜 7 负），
      不如**把缺口填平**：缺口没了，跳变没了，假极值自然消失，而真触台的拐点还在。

    实现（刻意保守，避免"补出"不存在的拐点）：
        · 只在缺口 ≤ `max_fill` 帧时补（缺口太长时插值不可信，宁可不补）；
        · 每个插入点的 y 由**两侧端点的线性插值**给出（`mode="linear"`），
          或由两侧各 3 点拟合的二次曲线外推取平均（`mode="quad"`）；
        · 插入点标记 `real=False` —— 它**不参与**"是否报出"的判定，但**参与**邻域比较
          （即它能让两侧的真实候选拿到连续的支撑，这正是目的）。
        · ⚠ 不补序列两端的缺口（没有两侧信息），保持官方"尾部降级"的行为。

    返回 [(frame, x, y, conf, is_real), ...]；`conf` 对插入点取两侧较小值 × 0.5，
    以便下游若要用 conf 加权时不会把插值点当成强观测。
    """
    if len(traj) < 2:
        return [(t[0], t[1], t[2], t[3], True) for t in traj]
    out: list[tuple[int, float, float, float, bool]] = []
    for a, b in zip(traj, traj[1:]):
        out.append((a[0], a[1], a[2], a[3], True))
        gap = int(b[0] - a[0]) - 1
        if gap <= 0:
            continue
        if gap > max_fill:
            continue
        for k in range(1, gap + 1):
            f = a[0] + k
            w = k / (gap + 1)
            if mode == "linear":
                x = a[1] + (b[1] - a[1]) * w
                y = a[2] + (b[2] - a[2]) * w
            else:                      # quad：两侧局部二次外推再平均
                ys = _side_extrap(traj, a, b, k, gap)
                x = a[1] + (b[1] - a[1]) * w
                y = ys
            out.append((f, float(x), float(y), min(a[3], b[3]) * 0.5, False))
    out.append((traj[-1][0], traj[-1][1], traj[-1][2], traj[-1][3], True))
    return out


def _side_extrap(traj, a, b, k: int, gap: int) -> float:
    """用缺口左侧 3 点与右侧 3 点各拟合一条二次曲线，在目标帧取平均。"""
    ia = traj.index(a)
    ib = traj.index(b)
    yv = []
    for idx, target in ((ia, a[0] + k), (ib, b[0] - (gap + 1 - k))):
        lo, hi = max(0, idx - 2), min(len(traj), idx + 4)
        seg = traj[lo:hi]
        if len(seg) < 3:
            yv.append(a[2] + (b[2] - a[2]) * (k / (gap + 1)))
            continue
        ts = np.array([s[0] for s in seg], dtype=np.float64)
        ys = np.array([s[2] for s in seg], dtype=np.float64)
        try:
            c = np.polyfit(ts - target, ys, min(2, len(seg) - 1))
            yv.append(float(np.polyval(c, 0.0)))
        except Exception:  # noqa: BLE001
            yv.append(a[2] + (b[2] - a[2]) * (k / (gap + 1)))
    return float(np.mean(yv))


def emit_discrete_filled(traj_f, min_gap: int = MIN_GAP, fall: float = FALL_AMP,
                         rise: float = RISE_AMP) -> list[dict]:
    """补缺口后跑官方离散判据。**只有真实检测点可以成为落点**（插值点只做支撑）。"""
    n = len(traj_f)
    out: list[dict] = []
    last_emit = -10_000
    for j in range(1, n - 1):
        f, x, y, conf, real = traj_f[j]
        if not real:
            continue
        if f - last_emit < min_gap:
            continue
        if (y > traj_f[j - 1][2] and y >= traj_f[j + 1][2]
                and (y - traj_f[j - 1][2]) >= fall
                and (y - traj_f[j + 1][2]) >= rise):
            out.append({"frame_id": f, "x": x, "y": y})
            last_emit = f
    return out


def emit_supported_t(traj, min_gap: int = MIN_GAP, fall: float = FALL_AMP,
                     rise: float = RISE_AMP, max_gap: int = 0,
                     side: str = "both", fill: int = 0,
                     fill_mode: str = "linear") -> list[dict]:
    """**先补短缺口、再要求拐点两侧无长缺口**的组合判据。

    为什么要分开写而不是复用 `emit_supported`：补过缺口之后轨迹里已经没有短缺口了，
    "缺口"只剩长缺口（> fill 帧）。此时 `max_gap=0` 的语义变成
    "拐点两侧必须是**连续的真实检测**"，是一个**更严**的判据，与直接在原始轨迹上
    查缺口不是同一件事 —— 两者必须分别验证，不能假定等价。
    """
    tf = fill_gaps(traj, max_fill=fill, mode=fill_mode)
    n = len(tf)
    out: list[dict] = []
    last_emit = -10_000
    for j in range(1, n - 1):
        f, x, y, conf, real = tf[j]
        if not real or f - last_emit < min_gap:
            continue
        if not (y > tf[j - 1][2] and y >= tf[j + 1][2]
                and (y - tf[j - 1][2]) >= fall
                and (y - tf[j + 1][2]) >= rise):
            continue
        # 相邻支撑点是否"真实"（插值点或真实点都算支撑，但要求相邻帧存在）
        gr = (tf[j + 1][0] - f) - 1
        gl = (f - tf[j - 1][0]) - 1
        ok = gr <= max_gap if side == "right" else (gr <= max_gap and gl <= max_gap)
        if not ok:
            continue
        out.append({"frame_id": f, "x": x, "y": y})
        last_emit = f
    return out


def run_streaming(cache, gt_videos, *, conf_th=CONF_TH, min_gap=MIN_GAP,
                  fall=FALL_AMP, rise=RISE_AMP, sup: int = -1,
                  sup_side: str = "both", trim: int = 0) -> dict[str, list[dict]]:
    """**忠实的流式重放**：逐帧调 `_emit(need_future=2)`，最后再调一次 `_emit(need_future=1)`。

    ═══ 为什么必须单独有它（这是本轮抓到的一个真 bug，别删）═══
    原先所有带门的配置都用 `run_pipeline`（一次性在完整轨迹上过滤候选）。
    结果它与**真实端到端产物**对不上：同一份 `trim_solution` 真实跑出 **91** 条落点，
    而一次性重放只有 **81** 条 —— 每条视频差 1 个、且差在末尾。

    根因是 `last_emit` 的语义：
        · 官方是**每帧重扫**，`last_emit` 只在"报出落点时"前进；
        · 因此被门**丢掉**的候选**不会**推进 `last_emit`：
          下一次 `_emit` 会用**更靠后**的候选去比 `fid - last_emit < MIN_GAP`
          ⇒ "谁占了 MIN_GAP 名额"与一次性过滤完全不同；
        · 而且丢掉一个候选后，同一帧的下一次重扫仍会从更早的索引开始，
          于是**真实实现报出的落点可以比一次性重放更多**。

    ⚠ 影响面：**只有"带门/带筛选"的配置会失真**（无门时两者逐条一致，
      这也是为什么历史基线数字一直是对的）。凡是给出带门配置的 F1，
      都必须用本函数，或者直接用真实端到端产物核对。
    """
    out: dict[str, list[dict]] = {}
    for v, rows in cache.items():
        if v not in gt_videos:
            continue
        traj = build_traj(rows, conf_th, None)
        last = -10_000

        def one(need_future: int) -> list[dict]:
            nonlocal last
            ev: list[dict] = []
            n = len(traj)
            for j in range(1, n - need_future):
                fid, x, y, conf = traj[j]
                if fid - last < min_gap:
                    continue
                py, ny = traj[j - 1][2], traj[j + 1][2]
                if not (y > py and y >= ny and (y - py) >= fall and (y - ny) >= rise):
                    continue
                if sup >= 0:
                    gr = (traj[j + 1][0] - fid) - 1
                    gl = (fid - traj[j - 1][0]) - 1
                    ok = gr <= sup if sup_side == "right" else (gr <= sup and gl <= sup)
                    if not ok:
                        continue
                ev.append({"frame_id": fid, "x": x, "y": y})
                last = fid
            return ev

        allout: list[dict] = []
        for _ in range(2, len(traj)):        # 模拟逐帧推进（每帧一次 need_future=2）
            allout += one(2)
        tail = one(1)                        # finish_video 的降级扫描
        if trim and not tail and allout:
            allout = allout[:-1]             # 规则 1：丢掉视频最后一个落点
        out[v] = allout
    return out


def replay_solution(cache, gt_videos, *, conf_th=CONF_TH, min_gap=MIN_GAP,
                    fall=FALL_AMP, rise=RISE_AMP, allow_gap: int = 2,
                    trim_last: bool = True) -> dict[str, list[dict]]:
    """**逐行等价于 `pingpang/participant/trim_solution.py`** 的重放器（探针版）。

    存在的唯一理由：`event_lab` 里其它重放函数都在"完整轨迹上一次过滤候选"，
    而真实实现是**每帧重扫**，`last_emit` 只在真正报出落点时前进
    ⇒ 被门丢掉的候选**不会**推进 `last_emit`，后续候选的 `MIN_GAP` 比较对象就不同。
    实测：同一份候选，一次性重放给 81 条，真实产物是 **91** 条 —— 差 10 条，
    够了。凡是要给"带门的配置"报 F1，**必须用本函数**。

    已验证的锚点（必须保持成立，改动后要重跑核对）：
        官方基线            → 108 条 / F1 0.6100 / 精度分 44.05
        allow_gap=2+trim    → **91 条 / F1 0.6339 / 精度分 45.59**（与真实 `out/cand_A` 逐条一致）
    """
    out: dict[str, list[dict]] = {}
    for v, rows in cache.items():
        if v not in gt_videos:
            continue
        traj = build_traj(rows, conf_th, None)
        last = -10_000
        acc: list[dict] = []

        def scan(upto: int, need_future: int) -> list[dict]:
            """`trim_solution._emit_filtered` 的逐行复刻（含 `fid-1` 滞后补偿）。"""
            nonlocal last
            ev: list[dict] = []
            for j in range(1, upto - need_future):
                fid, x, y, _ = traj[j]
                if fid - last < min_gap:
                    continue
                py, ny = traj[j - 1][2], traj[j + 1][2]
                if not (y > py and y >= ny and (y - py) >= fall and (y - ny) >= rise):
                    continue
                gap_r = (traj[j + 1][0] - fid) - 1
                gap_l = (fid - traj[j - 1][0]) - 1
                if allow_gap >= 0 and (gap_r > allow_gap or gap_l > allow_gap):
                    continue
                ev.append({"frame_id": max(0, fid - 1), "x": x, "y": y})
                last = fid
            return ev

        for k in range(2, len(traj) + 1):      # 逐帧推进：每帧一次 need_future=2
            acc += scan(k, 2)
        tail = scan(len(traj), 1)              # finish_video 的尾帧降级
        if trim_last and not tail and acc:
            acc = acc[:-1]
        out[v] = acc
    return out


def crossval(cache, gt, angles, cand_kw: dict, tag: str) -> None:
    """按视频留一：候选配置 vs 官方基线，在**每一条视频上**比 F1。

    为什么必须做（而不是只看总体 F1）：验证集只有 15 条视频、92 个目标，总体 F1 上
    ±2 个 TP 的差别就在噪声量级。如果某个改动只在 1~2 条视频上大涨、其余全跌，
    那它是**过拟合这条公开验证集**，不该进提交物。这里给出逐视频胜负表作为护栏。
    """
    vids = sorted({g["video_id"] for g in gt})
    print(f"\n{'视频':10s}{'视角':>6s}{'nGT':>5s}{'基线F1':>9s}{'候选F1':>9s}{'Δ':>8s}")
    wins = losses = ties = 0
    dsum = 0.0
    for v in vids:
        sub = {v: cache[v]} if v in cache else {}
        if not sub:
            continue
        gv = [g for g in gt if g["video_id"] == v]
        rb = evaluate(run_pipeline(sub, {v}), gv, angles)
        rc = evaluate(run_pipeline(sub, {v}, **cand_kw), gv, angles)
        d = rc["f1"] - rb["f1"]
        dsum += d
        if d > 1e-9:
            wins += 1
        elif d < -1e-9:
            losses += 1
        else:
            ties += 1
        print(f"{v:10s}{angles.get(v,'?'):>6s}{len([g for g in gv if g.get('valid',True)]):>5d}"
              f"{rb['f1']:>9.3f}{rc['f1']:>9.3f}{d:>+8.3f}")
    print(f"\n{tag}: 胜 {wins} / 负 {losses} / 平 {ties}；平均 ΔF1 = {dsum/len(vids):+.4f}")
    print("判读：胜负大致均衡且平均为正 ⇒ 是真实改善；若少数视频扛起全部增益 ⇒ 可疑，需换数据复核。")


def main() -> int:
    ap = argparse.ArgumentParser(description="落点事件判定实验台（吃检测缓存，零推理）")
    ap.add_argument("--cache", default=str(CACHE_VAL))
    ap.add_argument("--attrib", action="store_true", help="FP/FN 归因")
    ap.add_argument("--compare", action="store_true", help="对照若干候选策略")
    ap.add_argument("--sweep-gate", action="store_true", help="尺度自适应去离群点扫描")
    ap.add_argument("--sweep-conf", action="store_true",
                    help="置信度门槛扫描（0.75 是否在杀触台证据 —— 主推实验）")
    ap.add_argument("--sweep-kink", action="store_true", help="折角判据扫描（主推）")
    ap.add_argument("--sweep-vertex", action="store_true", help="顶点窗口/残差门控扫描")
    ap.add_argument("--sweep-fill", action="store_true",
                    help="缺口填补扫描（把造成假拐点的跳变直接消掉）")
    ap.add_argument("--sweep-sup", action="store_true",
                    help="缺口门扫描（候选点必须被连续检测支撑）—— 主推")
    ap.add_argument("--sweep-nms", action="store_true",
                    help="区域内择优（NMS）扫描：同一拐点区只报折角最强的候选")
    ap.add_argument("--sweep-gated", action="store_true",
                    help="官方判据 + 折角质量门扫描（推荐落地路径）")
    ap.add_argument("--cv", action="store_true",
                    help="逐视频留一对照（防过拟合护栏：看胜/负是否均衡）")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    cache = load_cache(Path(a.cache))
    gt = load_gt()
    angles = load_angles()
    vids = {g["video_id"] for g in gt}
    print(f"缓存视频 {len(cache)} 条 / GT 有效落点 {sum(1 for g in gt if g.get('valid', True))} 个")
    print(f"口径：±{FRAME_TOL} 帧 / {DIST_TOL:.0f}px / Hungarian 一对一 / GT 只取 valid=true\n")

    if a.attrib:
        attrib(cache, gt, angles)
        print()
        return 0

    results: dict[str, dict] = {}

    def rec(tag, **kw):
        r = evaluate(run_pipeline(cache, vids, **kw), gt, angles)
        results[tag] = r
        print(_fmt(tag, r), flush=True)
        return r

    def dump() -> int:
        """把本轮 results 落盘，并返回 0（供各分支直接 `return dump()`）。

        ⚠ 为什么要有这个函数（2026-10-11 发现并修）：
           原先 `--json` 只在 main **末尾**写，而 `--sweep-fill / -sup / -nms / -gated`
           四个分支在到达末尾之前就 `return 0` 了 ⇒ **这四个 sweep 的 JSON 从未落盘**。
            后果很实际：台账 §3/§4 把"缺口填补 / 缺口门 / NMS / 折角质量门"列为**已封死方向**，
            却只有 conf/kink 两轮有可复算产物，另外四个长期**拿不出证据**。
            这里统一收口：凡是收集了 results 的分支，离开前都必须经过它。
        """
        if a.json:
            p = Path(a.json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                         encoding="utf-8")
            print(f"\n已写入 {p}")
        return 0

    if a.sweep_fill:
        rec("官方基线（离散局部极大）")
        rec("官方判据 + trim", trim=1)
        for fm in ("linear", "quad"):
            for nf in (1, 2, 3, 4, 6):
                rec(f"缺口填补 mode={fm} max={nf}", fill=nf, fill_mode=fm)
                rec(f"缺口填补 mode={fm} max={nf} + trim", fill=nf, fill_mode=fm, trim=1)
        print()
        for nf in (2, 3, 4):
            rec(f"缺口填补 linear max={nf} + 缺口门both0 + trim",
                fill=nf, fill_mode="linear", sup=0, sup_side="both", trim=1)
        return dump()

    if a.sweep_sup:
        rec("官方基线（离散局部极大）")
        rec("官方判据 + trim", trim=1)
        for side in ("both", "right"):
            for g in (0, 1, 2):
                rec(f"缺口门 side={side} maxGap={g}", sup=g, sup_side=side)
                rec(f"缺口门 side={side} maxGap={g} + trim", sup=g, sup_side=side, trim=1)
        return dump()

    if a.sweep_nms:
        rec("官方基线（离散局部极大，先到先得 + MIN_GAP=10）")
        rec("官方判据 + trim", trim=1)
        for half_ in (2, 3):
            for win_ in (5, 7, 10, 14):
                for pk in ("kink", "fall"):
                    rec(f"NMS half={half_} win={win_} pick={pk} trim",
                        nms=True, half=half_, nms_win=win_, pick=pk, trim=1)
        return dump()

    if a.sweep_gated:
        rec("官方基线（离散局部极大）")
        rec("官方判据 + trim", trim=1)
        for half_ in (1, 2, 3):
            for mk in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
                rec(f"折角门 half={half_} minKink={mk:g} + trim",
                    gated=True, half=half_, min_kink=mk, trim=1)
        return dump()

    if a.cv:
        rec("官方基线（离散局部极大）")
        rec("候选：折角 half=2 trim", kink=True, half=2, min_kink=0.0, trim=1)
        rec("候选：官方判据 + trim", trim=1)
        print()
        crossval(cache, gt, angles, {"kink": True, "half": 2, "min_kink": 0.0, "trim": 1},
                 "折角 half=2 trim")
        print()
        crossval(cache, gt, angles, {"trim": 1}, "官方判据 + trim")
        print()
        crossval(cache, gt, angles, {"sup": 0, "sup_side": "both", "trim": 1},
                 "缺口门(both,0) + trim")
        print()
        crossval(cache, gt, angles, {"sup": 2, "sup_side": "right", "trim": 1},
                 "缺口门(right,2) + trim")
        return dump()

    if a.sweep_gate:
        rec("官方基线（无门控）")
        for g in (3, 4, 5, 6, 8, 10, 14, 20, 30):
            rec(f"去离群点 k={g}x中位", gate_vel=g)
            rec(f"去离群点 k={g} + trim", gate_vel=g, trim=1)
    elif a.sweep_conf:
        rec("官方基线（conf_th=0.75 离散）")
        # 官方判据：只降 conf 门槛
        for c in (0.72, 0.70, 0.65, 0.60, 0.55, 0.50):
            rec(f"官方判据 conf_th={c}", conf_th=c)
            rec(f"官方判据 conf_th={c} + trim", conf_th=c, trim=1)
        print()
        # 折角判据：只降 conf 门槛（折角需要连续窗口，弱检测正是它缺的证据）
        for c in (0.75, 0.70, 0.65, 0.60, 0.55, 0.50):
            rec(f"折角 half=2 conf_th={c} + trim",
                kink=True, half=2, conf_th=c, trim=1)
        print()
        # 双向对照：低 conf + 无 trim（看 FP 是否被 trim 吸收）
        for c in (0.65, 0.60, 0.55):
            rec(f"折角 half=2 conf_th={c} 无trim", kink=True, half=2, conf_th=c)
    elif a.sweep_kink:
        rec("官方基线（离散局部极大）")
        rec("官方判据 + trim", trim=1)
        # 主推档：折角，撒开参数
        for h in (1, 2, 3):
            for mk in (0.0, 6.0, 10.0, 14.0):
                for trim_ in (0, 1):
                    rec(f"折角 half={h} minKink={mk:g} trim={trim_}",
                        kink=True, half=h, min_kink=mk, trim=trim_)
        # 合并档（折角 + 官方离散，去重）
        for h in (1, 2, 3):
            rec(f"合并 折角half={h} + 官方 trim", kink=True, half=h, merge=True, trim=1)
            rec(f"合并 折角half={h} + 官方 无trim", kink=True, half=h, merge=True)
    elif a.sweep_vertex:
        rec("官方基线（离散局部极大）")
        for w in (5, 7, 9, 11):
            rec(f"顶点 win={w}", vertex=True, win=w)
            for rp in (3.0, 6.0, 10.0):
                rec(f"顶点 win={w} 残差<={rp}px", vertex=True, win=w, resid_px=rp)
    else:
        rec("官方基线（离散局部极大）")
        rec("min_gap=8", min_gap=8)
        rec("尾部裁剪", trim=1)
        rec("尾部裁剪+min_gap=8", trim=1, min_gap=8)
        rec("去离群点 25px", gate_vel=25)
        rec("去离群点 25px + min_gap=8", gate_vel=25, min_gap=8)
        rec("顶点 win=7", vertex=True, win=7)
        rec("顶点 win=7 + min_gap=8", vertex=True, win=7, min_gap=8)
        rec("顶点 win=7 + 去离群点25", vertex=True, win=7, gate_vel=25)
        rec("顶点 win=7 + 去离群点25 + min_gap=8", vertex=True, win=7, gate_vel=25, min_gap=8)
        rec("全开：顶点+去离群点25+trim+gap8",
            vertex=True, win=7, gate_vel=25, min_gap=8, trim=1)

    return dump()


if __name__ == "__main__":
    raise SystemExit(main())
