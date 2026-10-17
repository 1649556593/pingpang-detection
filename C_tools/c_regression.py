"""C 层一键回归：跑完所有检查并断言关键数字（改代码后先跑这个）。

用法：
    python tools/c_regression.py
退出码 0 = 全部通过；非 0 = 有检查失败。

覆盖四道关：
  1. 复现器自证      —— 离线复现必须与官方端到端产物 15/15 逐条一致
  2. 模块 vs 实验脚本 —— 新增事件必须逐条一致（防止"改了模块忘了改实验"）
  3. 指标            —— 用官方 GT 复算，必须复原到 TP/FP/FN = 83/13/9、F1 0.8830、67.25 分
  4. 后置过滤        —— 模块的 rev/dx/env 规则必须与独立实现逐条一致
  5. 0° 放松峰 A/B    —— 关掉回到 81/13/11、打开到 83/13/9
  6. 第二道补充 pass  —— 关掉回到 79/13/13、打开到 83/13/9
  7. 相邻落点去重 A/B —— 关掉回到 83/15/9、打开到 83/13/9
  8. 折点取样间隔 A/B —— 关掉回到 83/16/9、打开到 83/13/9
  9. 数据可信度 A/B   —— 全局折变下限 / 0°折变下限 / env 门槛 / 0°右侧间隔 / 第二道连续性
 10. 模块自测        —— bounce_detector.py 内置 7 个场景

注意：以上都是 **C 模块的离线口径**（吃 `A_tools/cache/` + `out/local_cpu/` 基线），
**不含** `solution.py` 里新增的"球台框过滤 / 缺帧速度跳变"两道收尾筛；
真实端到端数字（含台面过滤）见 `docs/C_report_2026-10-11.md`。
（训练集独立复核 `c_train_check.py` 需要标注目录，未纳入自动断言，见文档。）
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

# 定稿的分视角拐折阈值（与 bounce_detector.DEFAULT_CFG 一致：0°=5.0）
PER_ANGLE_K = {"0": 5.0, "45": 18.0, "90": 16.0}
# 2026-10-13 加"弹道一致性"：FP 13 -> 12；2026-10-14 按 A 的消融做两处**验证集零代价**改动：
#   dx_max 关闭（它删的 3 个误报在补丁层显形：12 -> 15）、0° 折变下限 7.5 -> 7.0（本层无影响）。
# ⚠ 这一项量的是**补丁层**（台面核验之前）的链，端到端仍是 83/2/9 = 70.513。
EXPECT = {"tp": 83, "fp": 15, "fn": 9, "f1": 0.873684, "score": 65.852}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


def run_verify() -> bool:
    # 注意：工具在 2026-10-13 从 tools/ 挪到了 C_tools/，这里必须跟着改
    out = subprocess.run([PY, str(Path(__file__).resolve().parent / "c_replay.py"), "verify"],
                         capture_output=True, text=True, encoding="utf-8",
                         cwd=str(REPO), env={**__import__("os").environ,
                                             "PYTHONIOENCODING": "utf-8"})
    txt = (out.stdout or "") + (out.stderr or "")
    m = re.search(r"逐条完全一致\s+(\d+)/(\d+)", txt)
    ok = bool(m) and m.group(1) == m.group(2)
    return check("复现器与官方产物逐条一致", ok, (m.group(0) if m else txt.strip()[-120:]))


def run_selftest() -> bool:
    out = subprocess.run([PY, str(REPO / "pingpang" / "participant" / "bounce_detector.py")],
                         capture_output=True, text=True, encoding="utf-8",
                         env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    txt = (out.stdout or "") + (out.stderr or "")
    return check("bounce_detector 自测", "自测通过：7/7" in txt, txt.strip()[-80:])


def run_metrics() -> bool:
    """用**官方 GT**复算指标（不再依赖"超集 + 已知 FN"的推算）。"""
    from c_conf_filter import build, match_count, prf
    data, gt, angle_of = build()
    _ = data      # build() 只是为了拿到 gt / angle_of，实际预测走 c_pipeline
    from c_pipeline import final_predictions
    preds_all = final_predictions()
    tp = fp = fn = 0
    per: dict[str, dict] = {}
    for vid, preds in preds_all.items():
        t = match_count(preds, gt.get(vid, []))
        a = angle_of[vid]
        d = per.setdefault(a, {"tp": 0, "fp": 0, "fn": 0})
        d["tp"] += t; d["fp"] += len(preds) - t; d["fn"] += len(gt.get(vid, [])) - t
        tp += t; fp += len(preds) - t; fn += len(gt.get(vid, [])) - t
    p, r, f1 = prf(tp, fp, fn)
    score = 25.0 * sum(prf(d["tp"], d["fp"], d["fn"])[2] for d in per.values())
    ok = ((tp, fp, fn) == (EXPECT["tp"], EXPECT["fp"], EXPECT["fn"])
          and abs(f1 - EXPECT["f1"]) < 5e-4 and abs(score - EXPECT["score"]) < 0.05)
    return check("官方 GT 实测指标", ok,
                 f"TP {tp} FP {fp} FN {fn} P{p:.4f} R{r:.4f} F1 {f1:.4f} "
                 f"精度分 {score:.2f}/75（期望 {EXPECT['tp']}/{EXPECT['fp']}/{EXPECT['fn']}, "
                 f"F1 {EXPECT['f1']}, {EXPECT['score']}）")


def run_relaxed_peak_ab() -> bool:
    """A/B 校验"0° 放松峰"这一路：关掉它必须回到 76/21/16，打开必须到 78/21/14。

    这里**关掉第二道补充 pass**，让这条断言只反映"放松峰"这一路的影响。
    """
    from c_conf_filter import build, match_count, prf
    from c_pipeline import angle_map
    from c_replay import load_baseline_pred, load_cache
    from bounce_detector import BounceDetector

    _d, gt, _a = build()
    cache, base, am = load_cache(), load_baseline_pred(), angle_map()

    def metric(views):
        det = BounceDetector({"relaxed_peak_views": views})
        tp = fn = n = 0
        for vid in sorted(cache):
            traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                    if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
            ex = det.extra_events(traj, base.get(vid, []), angle=am[vid], image_height=1080)
            final = det.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                             key=lambda e: e["frame_id"]),
                                      traj, angle=am[vid], image_width=1920)
            t = match_count(final, gt.get(vid, []))
            n += len(final); tp += t; fn += len(gt.get(vid, [])) - t
        return tp, n - tp, fn

    off = metric([])
    on = metric(["0"])
    ok = off == (81, 15, 11) and on == (83, 15, 9)
    return check("0° 放松峰 A/B", ok,
                 f"关闭 {off} → 打开 {on}（期望 关闭(81,15,11) 打开(83,15,9)）")


def run_second_pass_ab() -> bool:
    """A/B 校验"第二道补充 pass"：关掉回到 78/21/14，打开到 82/23/10（都是离线口径）。"""
    from c_conf_filter import build, match_count
    from c_pipeline import angle_map
    from c_replay import load_baseline_pred, load_cache
    from bounce_detector import BounceDetector

    _d, gt, _a = build()
    cache, base, am = load_cache(), load_baseline_pred(), angle_map()

    def metric(frac):
        det = BounceDetector({"second_pass_frac": frac})
        tp = fn = n = 0
        for vid in sorted(cache):
            traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                    if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
            ex = det.extra_events(traj, base.get(vid, []), angle=am[vid], image_height=1080)
            final = det.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                             key=lambda e: e["frame_id"]),
                                      traj, angle=am[vid], image_width=1920)
            t = match_count(final, gt.get(vid, []))
            n += len(final); tp += t; fn += len(gt.get(vid, [])) - t
        return tp, n - tp, fn

    off = metric(0.0)
    on = metric(0.6)
    ok = off == (79, 15, 13) and on == (83, 15, 9)
    return check("第二道补充 pass A/B", ok,
                 f"关闭 {off} → 打开 {on}（期望 关闭(79,15,13) 打开(83,15,9)）")


def run_dedup_ab() -> bool:
    """A/B 校验"相邻落点去重"：关掉 83/23/9，打开 83/21/9（TP 一个不丢，FP 少 2 个）。"""
    from c_conf_filter import build, match_count
    from c_pipeline import angle_map
    from c_replay import load_baseline_pred, load_cache
    from bounce_detector import BounceDetector

    _d, gt, _a = build()
    cache, base, am = load_cache(), load_baseline_pred(), angle_map()

    def metric(enabled):
        det = BounceDetector({"dedup_keep_late": {"enabled": enabled}})
        tp = fn = n = 0
        for vid in sorted(cache):
            traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                    if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
            ex = det.extra_events(traj, base.get(vid, []), angle=am[vid], image_height=1080)
            final = det.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                             key=lambda e: e["frame_id"]),
                                      traj, angle=am[vid], image_width=1920)
            t = match_count(final, gt.get(vid, []))
            n += len(final); tp += t; fn += len(gt.get(vid, [])) - t
        return tp, n - tp, fn

    off = metric(False)
    on = metric(True)
    ok = off == (83, 17, 9) and on == (83, 15, 9)
    return check("相邻落点去重 A/B", ok,
                 f"关闭 {off} → 打开 {on}（期望 关闭(83,17,9) 打开(83,15,9)）")


def run_fold_gap_ab() -> bool:
    """A/B 校验"折点取样间隔上限"：关掉 83/21/9，打开 83/18/9（TP 不丢，FP 少 3 个）。"""
    from c_conf_filter import build, match_count
    from c_pipeline import angle_map
    from c_replay import load_baseline_pred, load_cache
    from bounce_detector import BounceDetector

    _d, gt, _a = build()
    cache, base, am = load_cache(), load_baseline_pred(), angle_map()

    def metric(gap):
        det = BounceDetector({"max_fold_gap": gap})
        tp = fn = n = 0
        for vid in sorted(cache):
            traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                    if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
            ex = det.extra_events(traj, base.get(vid, []), angle=am[vid], image_height=1080)
            final = det.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                             key=lambda e: e["frame_id"]),
                                      traj, angle=am[vid], image_width=1920)
            t = match_count(final, gt.get(vid, []))
            n += len(final); tp += t; fn += len(gt.get(vid, [])) - t
        return tp, n - tp, fn

    off = metric(0)
    on = metric(8)
    ok = off == (83, 18, 9) and on == (83, 15, 9)
    return check("折点取样间隔 A/B", ok,
                 f"关闭 {off} → 打开 {on}（期望 关闭(83,18,9) 打开(83,15,9)）")


def run_resolution_scaling() -> bool:
    """**全部像素量纲阈值**必须随分辨率缩放（2026-10-14 修 + 二修）。

    第一修只覆盖 0° 专属的 `kink_min`（A 的 train_01_002 给的证据）。
    分辨率压力测试（`C_tools/probes/res_stress.py`）随后证明同一个量纲错误还在
    全局兜底 `kink_min`(5.0)、`merge_dist`(60)、`outlier_max_resid`(200)、
    `dedup_keep_late.dist`(100)、`zigzag.min_step`(40) 和 solution.py 的 50px 台面余量里
    —— 把公开集仿真缩到 720p，不修要掉 **1.95 分**。
    **1080p 上系数恒为 1.0 ⇒ 公开集（1920×1080）结果逐字节不变。**
    """
    from bounce_detector import BounceDetector
    d = BounceDetector()
    a1080, a720 = d.kink_min_for("0度", 1080), d.kink_min_for("0度", 720)
    g1080, g720 = d.kink_min_for(None, 1080), d.kink_min_for(None, 720)
    p1080, p720 = d.px_scale(1080), d.px_scale(720)
    ok = (abs(a1080 - 7.0) < 1e-9 and abs(a720 - 7.0 * 720 / 1080) < 1e-6
          and abs(g1080 - 5.0) < 1e-9 and abs(g720 - 5.0 * 720 / 1080) < 1e-6
          and abs(p1080 - 1.0) < 1e-12 and abs(p720 - 720.0 / 1080.0) < 1e-12)
    return check("分辨率缩放（全部像素量纲阈值）", ok,
                 f"0° kink_min 1080p {a1080:.3f} → 720p {a720:.3f}；"
                 f"全局兜底 {g1080:.3f} → {g720:.3f}；"
                 f"px_scale 1080p {p1080:.3f} → 720p {p720:.4f}")


def run_zigzag_ab() -> bool:
    """A/B 校验"弹道一致性"（球不会在十几帧里来回折返多次）：关掉 83/13/9，打开 83/12/9。

    依据：86 个最终落点里 83 个**真点**的"大折返"次数最大是 2，
    唯一达到 4 次的是 v000085 帧 154 那个误报（检测点在一簇位置之间来回跳）。
    安全条件"真点 < 4 次"在 5 组 × 2 半集上全部成立（余量 2）。
    """
    from c_conf_filter import build, match_count
    from c_pipeline import angle_map
    from c_replay import load_baseline_pred, load_cache
    from bounce_detector import BounceDetector

    _d, gt, _a = build()
    cache, base, am = load_cache(), load_baseline_pred(), angle_map()

    def filters(enabled):
        return {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                "zigzag": {"enabled": enabled},
                "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0, "env_span": 8,
                                   "env_kink_mult": 3.0, "fold_gap_after": 3},
                             "45": {}, "90": {}}}

    def metric(enabled):
        det = BounceDetector({"filters": filters(enabled)})
        tp = fn = n = 0
        for vid in sorted(cache):
            traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                    if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
            ex = det.extra_events(traj, base.get(vid, []), angle=am[vid], image_height=1080)
            final = det.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                             key=lambda e: e["frame_id"]),
                                      traj, angle=am[vid], image_width=1920)
            t = match_count(final, gt.get(vid, []))
            n += len(final); tp += t; fn += len(gt.get(vid, [])) - t
        return tp, n - tp, fn

    off = metric(False)
    on = metric(True)
    ok = off == (83, 13, 9) and on == (83, 12, 9)
    return check("弹道一致性 A/B", ok,
                 f"关闭 {off} → 打开 {on}（期望 关闭(83,13,9) 打开(83,12,9)）")


def run_credibility_ab() -> bool:
    """A/B 校验 2026-10-13 第四轮的 4 条"数据可信度"规则（每条都只掉误报、不掉真点）。"""
    from c_conf_filter import build, match_count
    from c_pipeline import angle_map
    from c_replay import load_baseline_pred, load_cache
    from bounce_detector import BounceDetector

    _d, gt, _a = build()
    cache, base, am = load_cache(), load_baseline_pred(), angle_map()

    def metric(cfg):
        det = BounceDetector(cfg)
        tp = fn = n = 0
        for vid in sorted(cache):
            traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                    if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
            ex = det.extra_events(traj, base.get(vid, []), angle=am[vid], image_height=1080)
            final = det.filter_events(sorted(list(base.get(vid, [])) + list(ex),
                                             key=lambda e: e["frame_id"]),
                                      traj, angle=am[vid], image_width=1920)
            t = match_count(final, gt.get(vid, []))
            n += len(final); tp += t; fn += len(gt.get(vid, [])) - t
        return tp, n - tp, fn

    no_fold_after = {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                                 "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0,
                                                    "env_span": 8, "env_kink_mult": 3.0,
                                                    "fold_gap_after": 0},
                                              "45": {}, "90": {}}}}
    off_env = {"filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                           "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0,
                                              "env_span": 8, "env_kink_mult": 0.0,
                                              "fold_gap_after": 3},
                                        "45": {}, "90": {}}}}
    cases = [
        # 注意：下面几条的配置没有显式给 by_angle，所以它们走的是**新默认**（dx_max=0）；
        # 期望值已按"dx_max 关闭后"更新（补丁层口径，端到端不变）。
        ("全局折变下限（关掉）", {"kink_min": 0.0, "kink_min_by_angle": {}}, (83, 18, 9)),
        ("0° 折变下限（关掉）", {"kink_min_by_angle": {}}, (83, 16, 9)),
        ("env 强拐折门槛（关掉）", off_env, (82, 12, 10)),
        ("0° 右侧间隔（关掉）", no_fold_after, (83, 13, 9)),
        ("第二道折点连续性（关掉）", {"second_pass_contiguous": False}, (83, 16, 9)),
        # ⚠ 下面这条**已由训练集证否**（真球位移可达 0.151×W > 0.13），默认关闭；
        #   这里只断言"打开它在本机上的效果"，防止有人误开。
        ("单帧位移上限 0.13（已证否，打开）", {"speed_cap_frac": 0.13}, (83, 14, 9)),
    ]
    detail, ok = [], True
    for name, off_cfg, want_off in cases:
        off = metric(off_cfg)
        if off != want_off:
            ok = False
        detail.append(f"{name} 关闭{off}/期望{want_off}")
    on = metric(None)
    if on != (83, 15, 9):
        ok = False
    return check("数据可信度 A/B", ok,
                 "；".join(detail) + f"；全部按默认 {on}（期望 (83,15,9)）")


def run_module_vs_experiment() -> bool:
    """两级一致性检查：① 发射/去重/间隔逻辑（关掉 conf 过滤）② 0° 后置过滤。"""
    from c_replay import load_baseline_pred, load_cache, load_known_gt
    from c_candidates import run_merge, run_rule, make_official_rule
    from bounce_detector import BounceDetector
    from c_angle0_filter import apply_filter, build as build_a0
    from c_conf_filter import build as build_generic

    A0 = "\u0030\u5ea6"
    _data, _gt, angle_of = build_generic()

    cache, base, known = load_cache(), load_baseline_pred(), load_known_gt()
    # 这里关掉两个**后置筛**（置信度、速度连续性），单独验证"发射/去重/间隔"逻辑
    # 与实验脚本逐条一致；这两个筛都只是最后一步后置处理，见 module 里的注释。
    det = BounceDetector({"conf_min": 0.0, "conf_min_by_angle": {},
                          "max_speed_ratio": 0.0, "relaxed_peak_views": [],
                          "outlier_max_resid": 0.0, "second_pass_frac": 0.0})
    bad, tot = 0, 0
    for vid in sorted(cache):
        a = known[vid]["angle"]
        key = re.findall(r"\d+", str(a))[0]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        mod = det.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        merged = run_merge(cache[vid]["recs"], PER_ANGLE_K[key],
                           merge_dt=1, merge_dist=60.0)
        off = {(e["frame_id"], round(e["x"], 6), round(e["y"], 6))
               for e in run_rule(cache[vid]["recs"], make_official_rule())}
        exp = [e for e in merged if (e["frame_id"], round(e["x"], 6), round(e["y"], 6)) not in off]
        mk = sorted((e["frame_id"], round(e["x"], 6), round(e["y"], 6)) for e in mod)
        ek = sorted((e["frame_id"], round(e["x"], 6), round(e["y"], 6)) for e in exp)
        tot += len(mk)
        if mk != ek:
            bad += 1
    ok1 = check("发射逻辑 vs 实验脚本", bad == 0, f"新增 {tot} 个，不一致 {bad}/15 个视频")

    # ② 后置过滤与独立实现一致（全局 rev 规则 + 0° 专用 dx/env 规则）
    from c_angle_opt import extract
    rows_by_angle = {a: extract(a) for a in ("\u0030\u5ea6", "45\u5ea6", "90\u5ea6")}
    # 这一项只验证 rev / dx / env 三道核心过滤（含 env 的"只对强拐折生效"门槛）；
    # "台面离群剔除""相邻落点去重""折点取样间隔""数据可信度三条"各自由指标项 /
    # 专门的 A/B 项覆盖，这里都关掉，只留 rev / dx / env 三道。
    det2 = BounceDetector({"outlier_max_resid": 0.0,
                           "dedup_keep_late": {"enabled": False},
                           "max_fold_gap": 0,
                           "kink_min": 0.0,
                           "kink_min_by_angle": {},
                           "speed_cap_frac": 0.0,
                           "filters": {"reject_vx_reversal": True, "vx_reversal_min": 2.0,
                                       "zigzag": {"enabled": False},
                                       "by_angle": {"0": {"dx_max": 200.0, "env_max": 5.0,
                                                          "env_span": 8, "env_kink_mult": 3.0},
                                                    "45": {}, "90": {}}}})
    bad2 = 0
    for vid in sorted(cache):
        a = angle_of[vid]
        rows = rows_by_angle.get(a, {}).get(vid, [])
        exp = []
        for r in rows:
            # 全局规则：反号且两侧水平速度都够大 ⇒ 球拍击球
            if (r["rev"] > 0 and not np.isnan(r["vxb"])
                    and min(abs(r["vxb"]), abs(r["vxa"])) >= 2.0):
                continue
            if a == A0:                                       # 0° 专用
                if r["dx"] > 200.0:
                    continue
                # env 只对强拐折生效：|kink| >= 3.0 × 主阈值(5.0) 才吃这条规则
                strong = (not np.isnan(r["akink"])) and r["akink"] >= 3.0 * 5.0
                if strong and not np.isnan(r["env"]) and r["env"] <= 5.0:
                    continue
            exp.append(r)
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in cache[vid]["recs"]
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        ex = det2.extra_events(traj, base.get(vid, []), angle=a, image_height=1080)
        merged = sorted(base.get(vid, []) + ex, key=lambda e: e["frame_id"])
        mod = det2.filter_events(merged, traj, angle=a, image_width=1920)
        k1 = sorted((e["frame_id"], round(e["x"], 6), round(e["y"], 6)) for e in mod)
        k2 = sorted((r["frame_id"], round(r["x"], 6), round(r["y"], 6)) for r in exp)
        if k1 != k2:
            bad2 += 1
    ok2 = check("后置过滤 vs 独立实现", bad2 == 0, f"不一致 {bad2}/15 个视频")
    return ok1 and ok2


def run_config_policy() -> bool:
    """锁定"靠 154 条训练集证据定稿的默认值"——公开集上它们与旧值**逐字节相同**，
    所以任何 A/B 回归都分辨不出来，只能直接断言配置值本身。

    2026-10-17：0° `fold_gap_after` 3 → 2。依据（成员 A，154 条完整视频复跑）：
      ① 训练集 0° FP 80 → 76，TP/FN 不变（0° 分 +0.119）；
      ② 公开集 15 条完整视频预测与 3 时 **SHA256 相同**；
      ③ 按视频组 5 折留出：五折都选中 2，留出收益 4 折为正 / 1 折持平。
    ⇒ 这是继"关 0° `dx_max`"之后**第二条两边都不亏**的改动。

    ⚠ 这条断言存在的意义：**别因为"公开集看不出区别"就把它改回 3**。
    """
    from bounce_detector import DEFAULT_CFG

    z = ((DEFAULT_CFG.get("filters") or {}).get("by_angle") or {}).get("0") or {}
    ok = float(z.get("fold_gap_after", -1)) == 2.0 and float(z.get("dx_max", -1)) == 0.0
    return check("配置政策（训练集证据定稿的默认值）", ok,
                 f"0° fold_gap_after={z.get('fold_gap_after')}（应 2）/ "
                 f"dx_max={z.get('dx_max')}（应 0）")


def main() -> int:
    print("═══ C 层回归 ═══")
    results = [run_verify(), run_module_vs_experiment(), run_relaxed_peak_ab(),
               run_second_pass_ab(), run_dedup_ab(), run_fold_gap_ab(),
               run_zigzag_ab(), run_resolution_scaling(), run_config_policy(),
               run_credibility_ab(),
               run_metrics(), run_selftest()]
    print("═══ " + ("全部通过" if all(results) else "有失败项，先修再继续") + " ═══")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
