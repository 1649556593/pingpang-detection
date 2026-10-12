"""inject_detections.py —— 在检测流缓存上做「受控性状注入」（A7 因果实验）

═══════════════════════════════════════════════════════════════════════════════
它回答什么问题
═══════════════════════════════════════════════════════════════════════════════
现有证据只是**相关**：假落点紧邻"检测跳变/缺口"的比例是真落点的 2.8~3.9 倍
（docs/A/HISTORY_A.md §2.100 A6）。相关无法排除另一种解释——"球真的那样动，检测没错"。
唯一能把两者分开的办法：**人工把轨迹修干净，看假落点是否消失**。

本脚本把"修干净"做成可复现的**缓存注入**：只改 `A_tools/cache/pingpang_val/public/*.jsonl`
里的行，然后照样跑官方 `Solution`（经 `participant.cache_solution` 读缓存）。
⇒ 规则一行不改、评测口径不变，变的只有"检测流长什么样"。

═══════════════════════════════════════════════════════════════════════════════
⚠ 与旧实验（`event_lab --sweep-fill`，已记为"无效"）的四处差异
═══════════════════════════════════════════════════════════════════════════════
旧实现的插值点被标 `real=False`，**不参与「是否报出」的判定** ⇒ 它结构上不可能把
"漏掉的极值"变成"报出的落点"，只能给邻点当支撑。所以那句"结果不变"只证明了
**"补支撑压不掉假拐点"**，从未测试"补出落点那一帧能不能救 FN"。本脚本：
  ① 插值点**允许当候选**（conf ≥ CONF_TH，默认 0.80）；
  ② 走**真实端到端**（缓存 → `cache_solution` → `run.py`），不是 replay；
  ③ 支持**折角（两条直线）交点**填充，不是线性/二次
     （依据：`bounce_discrim.py` 实测触台是速度折角、`flip` AUC 0.806、
       折角交点定位误差中位 −0.05 帧；且**线性中点数学上不可能成为极值**）；
  ④ 注入在**检测流本身**。

═══════════════════════════════════════════════════════════════════════════════
⚠ 两个必须守住的约定（写错整轮作废）
═══════════════════════════════════════════════════════════════════════════════
1. **行数必须与原来完全一致**：`_CacheModel.next_detection()` 每帧吐一行，少一行就抛错。
   ⇒ 三种注入都是**逐行替换**（补缺口 = 把 `{"fid":N,"none":1}` 换成一条检测行）。
2. **HEAD 行原样保留**：里面有 `onnx_key` 与 `score_th`，改了会被判"缓存已失效"。
3. 帧偏移：缓存第 `fid` 行是**处理序号**，其检测属于**真实第 fid−1 帧**。
   本脚本按**行号**注入，不自己换算真实帧；输出里两边都打印，便于人工核对。

用法：
    .venv\\Scripts\\python -m A_tools.inject_detections --case b2_kink
    .venv\\Scripts\\python -m A_tools.inject_detections --case anchor      # 自证锚点（原样拷贝）
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "A_tools" / "cache" / "pingpang_val" / "public"
OUT_ROOT = REPO / "A_audit" / "out" / "inject"
CONF_TH_OFFICIAL = 0.75

CASES = {
    "anchor": "原样拷贝（自证锚点：必须复现 108 条 / TP61 FP47 FN31 / F1 0.6100）",
    "b1_linear": "B1 单帧缺口 → 线性中点填充，conf 允许当候选",
    "b2_kink": "B2 单帧缺口 → 折角（两侧各 3 点两直线）交点填充，退化时回退线性",
    "b3_flip": "B3 只填「空洞两侧斜率反号」者（疑似极值处），仍用折角交点",
    "a1_swap_lin": "A1 孤立跳变 → 线性中点**替换**（conf 保持原值）",
    "a2_swap_kink": "A2 孤立跳变 → 折角交点**替换**",
    "a3_drop": "A3 孤立跳变 → **直接删除**（该行变 none，行数不变）",
    "c1_drop_hmean": "C1 把 hmean > 该视频 p95 的检出删掉（背景污染代理；**预判无变化**）",
}


def load(path: Path) -> tuple[str, list[dict]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[0], [json.loads(l) for l in lines[1:] if l.strip()]


def is_det(r: dict) -> bool:
    return not r.get("none")


def fit_line(pts: list[tuple[float, float]]) -> tuple[float, float] | None:
    """最小二乘拟合 y = a*x + b；x 全同或点数 <2 时返回 None。"""
    if len(pts) < 2:
        return None
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    if xs.ptp() < 1e-6:
        return None
    a, b = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def kink_fill(left_pts: list[tuple[float, float]], right_pts: list[tuple[float, float]],
              fallback_px: float = 80.0) -> tuple[float, float, str]:
    """在两侧邻点之间补一个点：**折角交点**（退化时回退线性中点）。

    ⚠ 邻点必须由调用方给出**最近的若干个真实检测点**（跳过空洞），
      不能用"连续行号"——`v000106` 的 row 159/161 是两个相邻空洞，
      用连续行号取右邻点会拿到 `none` 行（2026-10-11 踩过，KeyError）。

    折角模型：触台是**速度折角**，所以两侧各拟合一条直线、取交点，
    交点可以落在两邻点的连线之外（V 形顶点）——这正是"线性中点数学上
    不可能成为极值"的破法。
    """
    xa, ya = left_pts[-1]
    xb, yb = right_pts[0]
    xl = xa + (xb - xa) * 0.5                     # 线性中点（回退基准）
    yl = ya + (yb - ya) * 0.5
    L, R = fit_line(left_pts), fit_line(right_pts)
    if L is None or R is None:
        return xl, yl, "linear(点数不足)"
    a1, b1 = L
    a2, b2 = R
    if abs(a1 - a2) < 1e-9:
        return xl, yl, "linear(两线平行)"
    xi = (b2 - b1) / (a1 - a2)
    yi = a1 * xi + b1
    if not np.isfinite(xi) or not np.isfinite(yi):
        return xl, yl, "linear(交点非有限)"
    if ((xi - xl) ** 2 + (yi - yl) ** 2) ** 0.5 > fallback_px:
        return xl, yl, "linear(交点离中点>%.0fpx)" % fallback_px
    return float(xi), float(yi), "kink"


def inject(rows: list[dict], case: str, max_gap: int, conf: float,
           fallback_px: float, side: int = 3) -> tuple[list[dict], list[dict]]:
    """按行号识别空洞并**逐行替换**；返回 (新 rows, 注入清单)。"""
    out = [dict(r) for r in rows]
    log: list[dict] = []
    n = len(out)
    i = 0
    while i < n:
        if is_det(out[i]):
            i += 1
            continue
        j = i                                   # 空洞 = [i, j)
        while j < n and not is_det(out[j]):
            j += 1
        L = j - i
        # 只处理"两侧都有检测点"的空洞；序列两端不补（没有两侧信息）
        if i > 0 and j < n and L <= max_gap:
            det_idx = [k for k in range(n) if is_det(out[k])]     # 每次重算（out 会被改）
            left_idx = [k for k in det_idx if k < i][-side:]
            right_idx = [k for k in det_idx if k >= j][:side]
            left_pts = [(out[k]["x"], out[k]["y"]) for k in left_idx]
            right_pts = [(out[k]["x"], out[k]["y"]) for k in right_idx]
            ia, ib = left_idx[-1], right_idx[0]
            # B3：只有"空洞两侧斜率反号"才填（疑似极值处）
            do_it, why = True, ""
            if case == "b3_flip":
                if len(left_pts) < 2 or len(right_pts) < 2:
                    do_it, why = False, "flip(缺更外层邻点)"
                else:
                    dyl = left_pts[-1][1] - left_pts[-2][1]
                    dyr = right_pts[1][1] - right_pts[0][1]
                    if dyl == 0 or dyr == 0 or (dyl > 0) == (dyr > 0):
                        do_it, why = False, "flip(同号)"
            if do_it:
                # 折角交点只对**单帧**空洞有意义（多点时逐点线性）
                kink_xy = (kink_fill(left_pts, right_pts, fallback_px)
                           if (L == 1 and case in ("b2_kink", "b3_flip")) else None)
                for k in range(i, j):
                    w = (k - ia) / (ib - ia)
                    xl = out[ia]["x"] + (out[ib]["x"] - out[ia]["x"]) * w
                    yl = out[ia]["y"] + (out[ib]["y"] - out[ia]["y"]) * w
                    if kink_xy is not None:
                        x, y, how = kink_xy
                    else:
                        x, y, how = xl, yl, "linear"
                    hm = 0.5 * (out[ia].get("hmean", 0.0) + out[ib].get("hmean", 0.0))
                    out[k] = {"fid": out[k]["fid"], "x": float(x), "y": float(y),
                              "conf": float(conf), "hmax": float(conf),
                              "hmean": float(hm), "injected": True, "how": how}
                    log.append({"kind": "fill",
                                "video_row": out[k]["fid"], "real_frame": out[k]["fid"] - 1,
                                "x": round(float(x), 2), "y": round(float(y), 2),
                                "conf": conf, "how": how,
                                "d_prev": round(float(np.hypot(x - out[ia]["x"],
                                                               y - out[ia]["y"])), 1),
                                "d_next": round(float(np.hypot(x - out[ib]["x"],
                                                               y - out[ib]["y"])), 1),
                                "x_lin": round(xl, 2), "y_lin": round(yl, 2)})
            else:
                log.append({"video_row": out[i]["fid"], "skipped": why})
        i = j
    return out, log


def inject_jumps(rows: list[dict], case: str, jump_px: float, mode: str,
                 fallback_px: float, side: int = 3,
                 jump_ratio: float = 2.0) -> tuple[list[dict], list[dict]]:
    """臂 A：把**孤立跳变点**替换（或删除）。

    动机（`A_audit` A6 的最强相关）：假落点紧邻"检测跳变/缺口"的比例是真落点的
    **2.8~3.9 倍**。机制假设：某帧检到别的东西（背景/人/球拍）→ 与前后邻点形成大跳变
    → y 的差分被污染 → 规则凭空判出一个局部极大 ⇒ 假落点。
    本臂直接把那个跳变点**改掉**，看假落点是否消失。

    判定（**用原始行**判定，避免级联修改互相影响）：
        · 取该点的**最近真实检测邻点**（跳过空洞）；
        · `both`（默认，保守）：与前后邻点距离**都** > jump_px ⇒ 视为孤立尖峰（离群点）；
        · `any`：只要一侧 > jump_px 就改（更激进，会把"漏检后第一个正确点"也牵连进来）。
    处理：
        · `a1_swap_lin`  → 用两邻点线性中点替换（conf 保持原值）；
        · `a2_swap_kink` → 用折角交点替换（退化时回退线性）；
        · `a3_drop`      → 该行改成 `none`（行数不变）。
    """
    out = [dict(r) for r in rows]
    log: list[dict] = []
    n = len(out)
    det_idx = [k for k in range(n) if is_det(rows[k])]      # ⚠ 用 rows（原始）判定
    pos = {k: (rows[k]["x"], rows[k]["y"]) for k in det_idx}
    for i, k in enumerate(det_idx):
        if i == 0 or i == len(det_idx) - 1:                 # 两端没有两侧信息
            continue
        ka, kb = det_idx[i - 1], det_idx[i + 1]
        xa, ya = pos[ka]
        xb, yb = pos[kb]
        xk, yk = pos[k]
        d_prev = ((xk - xa) ** 2 + (yk - ya) ** 2) ** 0.5
        d_next = ((xk - xb) ** 2 + (yk - yb) ** 2) ** 0.5
        d_pn = max(((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5, 1e-6)
        ratio = (d_prev + d_next) / d_pn          # 共线≈1；离群点 >>1（尺度无关）
        if mode == "both":
            hit = d_prev > jump_px and d_next > jump_px
        elif mode == "any":
            hit = d_prev > jump_px or d_next > jump_px
        else:                                      # robust：量级 + 形状（三角形检验）
            hit = (d_prev > jump_px and d_next > jump_px and ratio > jump_ratio)
        if not hit:
            continue
        xl, yl = (xa + xb) * 0.5, (ya + yb) * 0.5
        if case == "a3_drop":
            out[k] = {"fid": out[k]["fid"], "none": 1, "dropped": True}
            how, x, y = "drop", None, None
        else:
            if case == "a2_swap_kink":
                left_pts = [(rows[j]["x"], rows[j]["y"]) for j in det_idx[max(0, i - side):i]]
                right_pts = [(rows[j]["x"], rows[j]["y"]) for j in det_idx[i + 1:i + 1 + side]]
                x, y, how = kink_fill(left_pts, right_pts, fallback_px)
            else:
                x, y, how = xl, yl, "linear"
            out[k] = {**out[k], "x": float(x), "y": float(y),
                      "replaced": True, "how": how}
        log.append({"kind": "replace" if case != "a3_drop" else "drop",
                    "video_row": out[k]["fid"], "real_frame": out[k]["fid"] - 1,
                    "d_prev": round(d_prev, 1), "d_next": round(d_next, 1),
                    "x": None if x is None else round(float(x), 2),
                    "y": None if y is None else round(float(y), 2),
                    "x_lin": round(xl, 2), "y_lin": round(yl, 2), "how": how})
    return out, log


def inject_hmean(rows: list[dict], pct: float) -> tuple[list[dict], list[dict]]:
    """臂 C：把 `hmean` 偏高（背景响应脏）的检出**删掉**（该行变 `none`，行数不变）。

    动机：`hmean` = 热图**整帧均值**，是最直觉的"背景污染"代理。
    ⚠ 但 A4/A5 已用数据证伪过它（误检落在台面内的比例 **低于**命中基线、
      误检帧与命中帧的 `hmean` 几乎相同）⇒ 本臂**预判为无变化**，
      做它是为了在**因果**层面正式关闭这条线，而不是期待收益。
    阈值：该视频**检出帧** `hmean` 的 `pct` 分位（默认 95），逐视频自适应。
    """
    out = [dict(r) for r in rows]
    det = [r for r in rows if is_det(r)]
    log: list[dict] = []
    if not det:
        return out, log
    vals = np.array([float(r.get("hmean", 0.0)) for r in det], dtype=float)
    thr = float(np.percentile(vals, pct))
    for i, r in enumerate(rows):
        if not is_det(r):
            continue
        if float(r.get("hmean", 0.0)) > thr:
            out[i] = {"fid": r["fid"], "none": 1, "dropped_hmean": True}
            log.append({"kind": "drop", "video_row": r["fid"], "real_frame": r["fid"] - 1,
                        "hmean": round(float(r.get("hmean", 0.0)), 6),
                        "thr": round(thr, 6), "d_prev": 0.0, "d_next": 0.0,
                        "x": None, "y": None, "x_lin": 0.0, "y_lin": 0.0, "how": "drop_hmean"})
    return out, log


def main() -> int:
    ap = argparse.ArgumentParser(description="检测流缓存注入（A7 因果实验）")
    ap.add_argument("--case", default="b2_kink", choices=sorted(CASES))
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=None, help="默认 A_audit/out/inject/<case>/public")
    ap.add_argument("--max-gap", type=int, default=1, help="只填长度 ≤ 该值的空洞")
    ap.add_argument("--conf", type=float, default=0.80,
                    help="注入点的 conf（必须 ≥ 官方 CONF_TH=0.75 才会进轨迹）")
    ap.add_argument("--fallback-px", type=float, default=80.0,
                    help="折角交点离线性中点超过此距离则回退线性")
    ap.add_argument("--jump-px", type=float, default=100.0,
                    help="臂 A：单帧跳变阈值（与前后邻点的距离都/任一超过它即视为跳变）")
    ap.add_argument("--jump-mode", default="both", choices=("both", "any", "robust"),
                    help="臂 A：both=两侧都超阈值（保守）；any=任一侧；"
                         "robust=两侧都超阈值**且**三角形检验通过（尺度无关，能区分快速运动与离群点）")
    ap.add_argument("--jump-ratio", type=float, default=2.0,
                    help="robust 模式的形状阈值：(d_prev+d_next)/d(prev,next) 超过它才算离群")
    ap.add_argument("--hmean-pct", type=float, default=95.0,
                    help="臂 C：删除 hmean 超过该视频检出帧 hmean 的此分位的行")
    a = ap.parse_args()

    src = Path(a.src)
    out_dir = Path(a.out) if a.out else (OUT_ROOT / a.case / "public")
    out_dir.mkdir(parents=True, exist_ok=True)
    assert a.conf >= CONF_TH_OFFICIAL, "注入点 conf 必须 ≥ 0.75，否则进不了轨迹"

    files = sorted(src.glob("*.jsonl"))
    print("case      : %s   (%s)" % (a.case, CASES[a.case]))
    print("src       : %s  (%d videos)" % (src, len(files)))
    print("out       : %s" % out_dir)
    print("params    : max_gap=%d conf=%.2f fallback_px=%.0f jump_px=%.0f jump_mode=%s"
          % (a.max_gap, a.conf, a.fallback_px, a.jump_px, a.jump_mode))
    print("-" * 100)
    tot_inj = tot_skip = 0
    for f in files:
        head, rows = load(f)
        if a.case == "anchor":
            new, log = [dict(r) for r in rows], []
        elif a.case.startswith("a"):
            new, log = inject_jumps(rows, a.case, a.jump_px, a.jump_mode, a.fallback_px,
                                    jump_ratio=a.jump_ratio)
        elif a.case.startswith("c"):
            new, log = inject_hmean(rows, a.hmean_pct)
        else:
            new, log = inject(rows, a.case, a.max_gap, a.conf, a.fallback_px)
        assert len(new) == len(rows), "row count changed! %s" % f.name
        # 逐行校验：fid 必须一一对应（只允许改内容，不允许增删行）
        for r0, r1 in zip(rows, new):
            assert r0["fid"] == r1["fid"]
        dst = out_dir / f.name
        with dst.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(head + "\n")
            for r in new:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        inj = [x for x in log if "kind" in x]
        skp = [x for x in log if "skipped" in x]
        tot_inj += len(inj)
        tot_skip += len(skp)
        if inj or skp:
            print("%-12s n_frames=%4d  changed=%d skipped=%d" %
                  (f.stem, len(rows), len(inj), len(skp)))
            for x in inj:
                if x["kind"] == "drop":
                    print("    row=%-4d real_frame=%-4d  DROP   (d_prev=%.1f d_next=%.1f)"
                          % (x["video_row"], x["real_frame"], x["d_prev"], x["d_next"]))
                else:
                    print("    row=%-4d real_frame=%-4d (%7.2f,%7.2f)  %-24s "
                          "d_prev=%-7.1f d_next=%-7.1f [linear (%7.2f,%7.2f)]"
                          % (x["video_row"], x["real_frame"], x["x"], x["y"],
                             x["how"], x["d_prev"], x["d_next"], x["x_lin"], x["y_lin"]))
            for x in skp:
                print("    row=%-4d SKIPPED %s" % (x["video_row"], x["skipped"]))
    print("-" * 100)
    print("TOTAL changed=%d skipped=%d  -> %s" % (tot_inj, tot_skip, out_dir))
    print("next: set PP_CACHE_DIR=%s" % out_dir.parent)
    print("      (⚠ 必须给**上一级**：cache_solution 会再 glob 一层 `*/<vid>.jsonl`，")
    print("       即它要的是 'set' 目录，不是放 jsonl 的那层。传错会报「缓存未命中」，")
    print("       而文件其实就在下一层 —— 2026-10-11 已踩过一次。)")
    return 0


if __name__ == "__main__":
    for _s in ("stdout", "stderr"):
        try:
            getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    raise SystemExit(main())
