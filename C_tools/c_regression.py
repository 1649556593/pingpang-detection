"""C 层一键回归：跑完所有检查并断言关键数字（改代码后先跑这个）。

用法：
    python tools/c_regression.py
退出码 0 = 全部通过；非 0 = 有检查失败。

覆盖四道关：
  1. 复现器自证      —— 离线复现必须与官方端到端产物 15/15 逐条一致
  2. 模块 vs 实验脚本 —— 新增事件必须逐条一致（防止"改了模块忘了改实验"）
  3. 指标            —— 用官方 GT 复算，必须复原到 TP/FP/FN = 78/21/14、F1 0.8168、62.21 分
  4. 后置过滤        —— 模块的 rev/dx/env 规则必须与独立实现逐条一致
  5. 0° 放松峰 A/B    —— 关掉回到 76/21/16、打开到 78/21/14
  6. 模块自测        —— bounce_detector.py 内置 6 个场景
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
EXPECT = {"tp": 78, "fp": 21, "fn": 14, "f1": 0.816754, "score": 62.211}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


def run_verify() -> bool:
    out = subprocess.run([PY, str(REPO / "tools" / "c_replay.py"), "verify"],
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
    return check("bounce_detector 自测", "自测通过：6/6" in txt, txt.strip()[-80:])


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
    """A/B 校验"0° 放松峰"这一路：关掉它必须回到 76/21/16，打开必须到 78/21/14。"""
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
    ok = off == (76, 21, 16) and on == (78, 21, 14)
    return check("0° 放松峰 A/B", ok,
                 f"关闭 {off} → 打开 {on}（期望 关闭(76,21,16) 打开(78,21,14)）")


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
                          "outlier_max_resid": 0.0})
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
    # 这一项只验证 rev / dx / env 三道核心过滤；最后那道"台面离群剔除"单独由指标项覆盖
    det2 = BounceDetector({"outlier_max_resid": 0.0})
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
                if not np.isnan(r["env"]) and r["env"] <= 5.0:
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


def main() -> int:
    print("═══ C 层回归 ═══")
    results = [run_verify(), run_module_vs_experiment(), run_relaxed_peak_ab(),
               run_metrics(), run_selftest()]
    print("═══ " + ("全部通过" if all(results) else "有失败项，先修再继续") + " ═══")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
