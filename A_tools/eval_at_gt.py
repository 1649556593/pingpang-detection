"""落点帧处的检测可用性分析：回答"A 是不是漏检的元凶"（只吃缓存，零推理）。

═══════════════════════════════════════════════════════════════════════════════
为什么需要单独一个脚本（而不是塞进 eval_detection.py）
═══════════════════════════════════════════════════════════════════════════════
1. `A_tools/eval_detection.py` 已在被其他成员（在做 Hungarian 匹配改造）修改，
   为避免互相覆盖，本分析独立成文件；
2. 它问的是一个**与端到端 F1 完全不同的问题**，混在一起会让两边都难读。

═══════════════════════════════════════════════════════════════════════════════
它问什么、为什么这个问法才是 A 该问的
═══════════════════════════════════════════════════════════════════════════════
端到端 F1 把两件事混在一起：
    A（检测层）：这一帧球在哪、有多确定？
    C（触台判定）：轨迹的局部极大 + 幅度门控 + MIN_GAP 能不能把这个落点报出来？
于是"F1 低"既可能是 A 看不见球，也可能是 C 判不出来 —— 分不清就会乱改。

本脚本只看 A：**在每一个 GT 落点帧上，检测器到底给出球了吗？给得准吗？**
  · 若「有检测 + conf ≥ 0.75 + 坐标误差远小于 50px」的比例接近 1
        ⇒ **A 没失职，落点报不出来的责任在 C 的规则**，A 不该去乱改模型；
  · 若大量「无检测」或「conf < 0.75」
        ⇒ 这才是 A 的问题（漏检/弱检出），改 SCORE_TH 或重训才有意义。

⚠ **1 帧滞后（最易错的一点）**：缓存第 `fid` 条记录对应真实第 `fid-1` 帧
  （解码取 ch1 = 3 帧栈的中间帧）。所以"GT 第 f 帧"要取缓存的第 **f+1** 条。
  搞错这一点会凭空造出 1 帧系统误差，结论全废。

═══════════════════════════════════════════════════════════════════════════════
用法
═══════════════════════════════════════════════════════════════════════════════
    .venv\\Scripts\\python -m A_tools.eval_at_gt --cache A_tools/cache/pingpang_val
    .venv\\Scripts\\python -m A_tools.eval_at_gt --cache A_tools/cache/pingpang_train ^
        --conf-th 0.75 --json A_tools/out/at_gt_train.json

    # 只看"报不出来的那 7 个（MIN_GAP 压制）"是否真的无检测
    .venv\\Scripts\\python -m A_tools.eval_at_gt --cache A_tools/cache/pingpang_val --only-missing
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GT = REPO / "pingpang" / "public_data" / "gt_public.jsonl"
CACHE_VAL = REPO / "A_tools" / "cache" / "pingpang_val"


def load_cache(cache_dir: Path) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            out[head["video_id"]] = {
                r["fid"]: r for r in (json.loads(l) for l in f if l.strip())}
    return out


def analyse(cache_dir: Path, conf_th: float) -> dict:
    gt = [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    cache = load_cache(cache_dir)

    per_v = defaultdict(lambda: {"n_valid": 0, "no_detect": 0, "low_conf": 0,
                                 "dists": [], "n_invalid": 0, "invalid_miss": 0})
    valid_total = miss = low = 0
    dists_all: list[float] = []
    miss_list: list[dict] = []

    for r in sorted(gt, key=lambda x: (x["video_id"], x["frame_id"])):
        v = r["video_id"]
        if v not in cache:
            continue
        d = per_v[v]
        is_valid = r.get("valid", True)
        # ⚠ 滞后补偿：GT 第 f 帧 ↔ 缓存第 f+1 条
        rec = cache[v].get(r["frame_id"] + 1)
        if not is_valid:
            d["n_invalid"] += 1
            if rec is None or rec.get("none"):
                d["invalid_miss"] += 1
            continue
        valid_total += 1
        d["n_valid"] += 1
        if rec is None or rec.get("none"):
            miss += 1
            d["no_detect"] += 1
            miss_list.append({"video_id": v, "frame_id": r["frame_id"],
                              "gt_x": r["x"], "gt_y": r["y"]})
            continue
        dist = float(np.hypot(rec["x"] - r["x"], rec["y"] - r["y"]))
        d["dists"].append(dist)
        dists_all.append(dist)
        if rec["conf"] < conf_th:
            low += 1
            d["low_conf"] += 1

    rows = []
    for v, d in sorted(per_v.items()):
        rows.append({
            "video_id": v, "n_gt_valid": d["n_valid"], "n_gt_invalid": d["n_invalid"],
            "no_detect": d["no_detect"], "low_conf": d["low_conf"],
            "dist_median": round(float(np.median(d["dists"])), 2) if d["dists"] else None,
            "dist_max": round(max(d["dists"]), 2) if d["dists"] else None,
            "invalid_also_missed": d["invalid_miss"],
        })

    # ⚠ 样本太小时不要给"结论"：0°/45°/90° 三视角各只有几十个目标，
    # 单条视频就能让比例跳 ±5%。少于 20 个 GT 时只报数、不下判断。
    enough = valid_total >= 20
    ok = valid_total - miss - low
    usable = ok / valid_total if valid_total else 0.0
    med = float(np.median(dists_all)) if dists_all else None
    if not enough:
        verdict = (f"样本不足（valid GT {valid_total} < 20）⇒ 只报数不下结论。"
                   f"等缓存跑完（92 个）再看。")
    elif usable >= 0.9 and med is not None and med < 20:
        verdict = ("检测层在落点处**没有失职**（可用率≥90%、误差中位远小于 50px）"
                   "⇒ 落点报不出来的责任在触台规则（C），不要靠改检测模型去救")
    else:
        verdict = "检测层在落点处存在明显缺口 ⇒ 值得查 SCORE_TH / 弱检出成因"

    return {
        "cache_dir": str(cache_dir), "conf_th": conf_th,
        "videos_with_cache": len(per_v), "n_gt_valid": valid_total,
        "with_detect": valid_total - miss, "no_detect": miss, "low_conf": low,
        "detect_rate_at_gt": round((valid_total - miss) / valid_total, 4) if valid_total else None,
        "usable_rate_at_gt": round(usable, 4) if valid_total else None,
        "dist_px": {
            "median": round(med, 2) if med is not None else None,
            "p90": round(float(np.percentile(dists_all, 90)), 2) if dists_all else None,
            "max": round(max(dists_all), 2) if dists_all else None,
        },
        "missing_at": miss_list,
        "per_video": rows,
        "sample_sufficient": enough,
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="落点帧处检测可用性（吃缓存，零推理）")
    ap.add_argument("--cache", default=str(CACHE_VAL))
    ap.add_argument("--conf-th", type=float, default=0.75)
    ap.add_argument("--only-missing", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    doc = analyse(Path(a.cache), a.conf_th)
    if doc["n_gt_valid"] == 0:
        print(f"缓存里没有可分析的 GT（{doc['videos_with_cache']} 条视频）——先跑 cache_detections")
        return 2

    print("══ GT 落点帧处的检测可用性（A 层，与 C 的规则解耦）══════════════")
    print(f"缓存视频 {doc['videos_with_cache']} 条 / GT valid 落点 {doc['n_gt_valid']} 个")
    print(f"\n有检测          : {doc['with_detect']}  ({doc['detect_rate_at_gt']:.1%})")
    print(f"完全无检测      : {doc['no_detect']}")
    print(f"conf < {a.conf_th}      : {doc['low_conf']}   ← 等于没有（进不了轨迹）")
    print(f"⇒ 可用率        : {doc['usable_rate_at_gt']:.1%}")
    print(f"\n落点帧处坐标误差: 中位 {doc['dist_px']['median']} px  "
          f"p90 {doc['dist_px']['p90']} px  最大 {doc['dist_px']['max']} px（容差 50 px）")
    print(f"\n【判断】{doc['verdict']}")

    if a.only_missing:
        print(f"\n无检测的落点帧（{len(doc['missing_at'])} 个）：")
        for m in doc["missing_at"]:
            print(f"  {m['video_id']}  帧 {m['frame_id']}  GT=({m['gt_x']}, {m['gt_y']})")

    print(f"\n{'video':10s}{'GT可得分':>9s}{'无检测':>8s}{'低conf':>8s}"
          f"{'距离中位':>10s}{'最大':>8s}{'干扰点也未检出':>14s}")
    for r in doc["per_video"]:
        print(f"{r['video_id']:10s}{r['n_gt_valid']:>9d}{r['no_detect']:>8d}"
              f"{r['low_conf']:>8d}{str(r['dist_median']):>10s}{str(r['dist_max']):>8s}"
              f"{r['invalid_also_missed']:>14d}")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
