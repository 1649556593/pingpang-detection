"""精确评估「增量补丁」规则的 F1（不需要完整 GT）。

原理（这是本脚本存在的理由，别删）
----------------------------------
已知：验证集 GT 共 92 个落点；基线（官方规则）TP=61、FP=47、FN=31；F1=0.6100。
若候选规则是**基线的超集**（官方预测一条不改，只**新增**）：
  - 一对一匹配是最大基数匹配，加预测**不可能减少 TP**；
  - GT 里尚未被匹配的只剩那 31 个 FN；
  ⇒ TP = 61 + (新增里命中的 FN 数)，FN = 31 - 命中数，FP = 预测总数 - TP。
于是 **F1 可以精确算出来**，不需要 gt_public.jsonl。

（31 个 FN 的坐标来自 A 的 A_tools/out/fn_diag.json；分视角基线来自
 A_tools/out/eval_baseline.json。两者都是团队已复现的产物。）

用法：
    python tools/c_eval_patch.py                # 扫 K，打印总表 + 分视角
    python tools/c_eval_patch.py --ks 16 --json A_tools/out/c_best.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from c_replay import (load_baseline_pred, load_cache, load_known_gt,  # noqa: F401
                      match_counts)
from c_candidates import run_merge

REPO = Path(__file__).resolve().parent.parent
EVAL_BASELINE = REPO / "A_tools" / "out" / "eval_baseline.json"
BASE_OVERALL = {"tp": 61, "fp": 47, "fn": 31}

# 分视角阈值（本仓库实测定稿，见 docs/C_findings_2026-10-11.md §5）
PER_ANGLE_K = {"0": 6.0, "45": 18.0, "90": 16.0}


def angle_key(angle) -> str:
    """从 manifest 的 angle 字符串里取数字：'0度' -> '0'。"""
    digits = re.findall(r"\d+", str(angle))
    return digits[0] if digits else ""


def baseline_per_angle() -> dict[str, dict]:
    doc = json.loads(EVAL_BASELINE.read_text(encoding="utf-8-sig"))
    return {a: {"tp": v["tp"], "fp": v["fp"], "fn": v["fn"]}
            for a, v in doc["per_angle"].items()}


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return p, r, (2 * p * r / (p + r) if (p + r) else 0.0)


def evaluate(k: float, cache, known, base_by_angle, per_angle: bool = False) -> dict:
    per = {a: {"pred": 0, "tp": v["tp"], "fn": v["fn"]} for a, v in base_by_angle.items()}
    recovered = 0
    for vid in sorted(cache):
        kk = PER_ANGLE_K.get(angle_key(known[vid]["angle"]), k) if per_angle else k
        # 去重口径与 pingpang/validate.py 完全对齐（Δt<=1 且 <=50px），
        # 这样既不会产生"近邻重复"警告，也是模块的默认参数。
        preds = run_merge(cache[vid]["recs"], kk, merge_dt=1, merge_dist=50.0)
        angle = known[vid]["angle"]
        per[angle]["pred"] += len(preds)
        h, _ = match_counts(preds, known[vid]["fn_events"])
        per[angle]["tp"] += h
        per[angle]["fn"] -= h
        recovered += h

    out_per = {}
    for a, v in per.items():
        fp = v["pred"] - v["tp"]
        p, r, f1 = prf(v["tp"], fp, v["fn"])
        out_per[a] = {"tp": v["tp"], "fp": fp, "fn": v["fn"],
                      "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    tp = BASE_OVERALL["tp"] + recovered
    fn = BASE_OVERALL["fn"] - recovered
    fp = sum(v["pred"] for v in per.values()) - tp
    p, r, f1 = prf(tp, fp, fn)
    score = 25.0 * sum(out_per[a]["f1"] for a in out_per)
    return {"k": k, "recovered_fn": recovered,
            "overall": {"tp": tp, "fp": fp, "fn": fn,
                        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)},
            "per_angle": out_per, "score_out_of_75": round(score, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="4,6,8,10,12,14,15,16,17,18,19,20,24")
    ap.add_argument("--per-angle", action="store_true",
                    help="用分视角阈值表（0°/45°/90° = 6/18/16）而不是单一 K")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cache = load_cache()
    known = load_known_gt()
    base_by_angle = baseline_per_angle()

    print("基线（官方规则）: TP 61  FP 47  FN 31  P 0.565 R 0.663 F1 0.6100  精度分 44.05/75")
    print("分视角基线: " + "  ".join(f"{a} {v['f1'] if 'f1' in v else ''}" for a, v in
                                     json.loads(EVAL_BASELINE.read_text(encoding='utf-8-sig'))["per_angle"].items()))
    print()
    print(f"{'K':>4}{'找回FN':>8}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>8}{'R':>8}{'F1':>8}"
          f"{'精度分':>9}   分视角F1")
    results = []
    best = None
    for k in [float(x) for x in args.ks.split(",")]:
        r = evaluate(k, cache, known, base_by_angle, per_angle=args.per_angle)
        results.append(r)
        o = r["overall"]
        f1s = " ".join(f"{a[:4]} {v['f1']:.4f}" for a, v in r["per_angle"].items())
        print(f"{k:>4.0f}{r['recovered_fn']:>8}{o['tp']:>5}{o['fp']:>5}{o['fn']:>5}"
              f"{o['precision']:>8.3f}{o['recall']:>8.3f}{o['f1']:>8.4f}"
              f"{r['score_out_of_75']:>9.2f}   {f1s}")
        if best is None or o["f1"] > best["overall"]["f1"]:
            best = r

    print(f"\n最佳 K={best['k']:.0f}: F1 {best['overall']['f1']:.4f} "
          f"(基线 0.6100, 提升 {best['overall']['f1'] - 0.61:+.4f}), "
          f"精度分 {best['score_out_of_75']}/75")
    if args.json:
        Path(args.json).write_text(json.dumps({"sweep": results, "best": best},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
