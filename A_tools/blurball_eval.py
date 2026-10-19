"""BlurBall A/B 离线评测台（吃热图缓存，零推理）。

三个子命令：
    python -m A_tools.blurball_eval --mode a --limit 40   # A：定位误差 / 检出率 / 模糊属性
    python -m A_tools.blurball_eval --mode b --limit 25   # B：论文式轨迹预测 MAE
    python -m A_tools.blurball_eval --mode c              # C：公开集落点 F1/精度分

mode c 的口径与 C_tools/c_pipeline.py 一致（官方规则 + C 补丁/过滤），
只是把最终落点坐标换成 A 的高斯亚像素中心 / B 的二次拟合兜底。

注意：这是**离线缓存口径**，不含 solution.py 的球台框过滤；端到端数字以
out/blurball_val/run_status.json + 官方 GT 为准。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "C_tools"))
sys.path.insert(0, str(REPO / "pingpang" / "participant"))

from C_tools.c_replay import official_rule, load_cache, match_counts  # noqa: E402
from C_tools.c_conf_filter import load_gt, match_count, prf       # noqa: E402
from C_tools.c_pipeline import angle_map                          # noqa: E402
from bounce_detector import BounceDetector                        # noqa: E402
from blurball_decode import decode_heatmap                        # noqa: E402
from trajectory import fit_quadratic_blur, refine_event           # noqa: E402

IN_H, IN_W = 288, 512
QUANT = 20000.0
VAL_HEAT = REPO / "A_tools" / "cache" / "pingpang_heat" / "val"
TRAIN_HEAT = REPO / "A_tools" / "cache" / "pingpang_heat" / "train"
ANN = REPO / "pingpang" / "train_data" / "annotations"
OUT = REPO / "A_tools" / "out"


def _heat(path: Path):
    return np.memmap(path, dtype=np.int16, mode="r")


def _hm(arr, row: int, ch: int = 1):
    b = (row * 3 + ch) * IN_H * IN_W
    return np.asarray(arr[b:b + IN_H * IN_W]).reshape(IN_H, IN_W).astype(np.float32) / QUANT


def _ann(vid: str):
    p = vid.split("_")
    d = json.loads((ANN / p[1] / (p[2] + ".json")).read_text(encoding="utf-8"))
    out = {}
    for fr in d["frames"]:
        for a in fr["annotations"]:
            if a["label"] == "ball":
                b = a["bbox_xyxy"][0]
                out[int(fr["frame_id"])] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
    return out, float(d["frame_width"]), float(d["frame_height"])


def _train_videos(limit: int | None):
    vids = sorted(Path(p).stem for p in glob.glob(str(TRAIN_HEAT / "*" / "*.bin")))
    if limit:
        random.Random(0).shuffle(vids)
        vids = sorted(vids[:limit])
    return vids


def _train_heat(vid: str):
    p = vid.split("_")
    return TRAIN_HEAT / p[1] / (vid + ".bin")


# ── A：定位与模糊属性 ─────────────────────────────────────────────────────
def mode_a(limit: int | None = None) -> dict:
    rows = {"official": [], "blurball": [], "blur_l": [], "n_gt": 0, "n_det": 0}
    for vid in _train_videos(limit):
        ann, w, h = _ann(vid)
        arr = _heat(_train_heat(vid))
        nf = len(arr) // (3 * IN_H * IN_W)
        sx, sy = w / IN_W, h / IN_H
        for t, (gx, gy) in ann.items():
            row = t + 1
            if not (0 <= row < nf):
                continue
            rows["n_gt"] += 1
            hm = _hm(arr, row)
            d0 = decode_heatmap(hm, 0.7, component=False, gauss=False)
            d1 = decode_heatmap(hm, 0.7, component=True, gauss=False)
            if d0 is not None:
                rows["official"].append(math.hypot(d0["x"] * sx - gx, d0["y"] * sy - gy))
            if d1 is not None:
                rows["blurball"].append(math.hypot(d1["x"] * sx - gx, d1["y"] * sy - gy))
                rows["blur_l"].append(d1["l"] * sx)
                rows["n_det"] += 1

    def stat(v):
        v = sorted(v)
        if not v:
            return {}
        return {"n": len(v), "median": round(statistics.median(v), 3),
                "p90": round(v[int(0.9 * len(v))], 3),
                "mean": round(statistics.mean(v), 3)}

    res = {"n_gt": rows["n_gt"], "n_det": rows["n_det"],
           "detect_rate": round(rows["n_det"] / max(rows["n_gt"], 1), 4),
           "official": stat(rows["official"]), "blurball": stat(rows["blurball"]),
           "blur_l": stat(rows["blur_l"])}
    print("A 定位（训练集逐帧球心）")
    print(f"  GT {res['n_gt']} / 检出 {res['n_det']} ({100*res['detect_rate']:.1f}%)")
    print(f"  官方全图质心 : med {res['official']['median']}px  p90 {res['official']['p90']}px")
    print(f"  BlurBall 主连通域: med {res['blurball']['median']}px  p90 {res['blurball']['p90']}px")
    print(f"  PCA 半长 l   : med {res['blur_l']['median']}px  p90 {res['blur_l']['p90']}px")
    return res


# ── B：论文式轨迹预测 ─────────────────────────────────────────────────────
def mode_b(limit: int | None = None) -> dict:
    errs_p, errs_b = [], []
    n_seg = 0
    for vid in _train_videos(limit):
        ann, w, h = _ann(vid)
        arr = _heat(_train_heat(vid))
        nf = len(arr) // (3 * IN_H * IN_W)
        sx = w / IN_W
        fs = sorted(ann)
        i = 0
        while i + 13 <= len(fs):
            win = fs[i:i + 13]
            if win[-1] - win[0] != 12:
                i += 1
                continue
            ys = [ann[f][1] for f in win]
            vs = [ys[k + 1] - ys[k] for k in range(12)]
            sp = statistics.mean(
                math.hypot(ann[win[k + 1]][0] - ann[win[k]][0],
                           ann[win[k + 1]][1] - ann[win[k]][1]) for k in range(12))
            if sp < 3 or not (min(vs) > 0 or max(vs) < 0):
                i += 1
                continue
            ts, xs, yss, blurs = [], [], [], []
            ok = True
            for k in range(3):
                t = win[k]
                row = t + 1
                if not (0 <= row < nf):
                    ok = False
                    break
                d = decode_heatmap(_hm(arr, row), 0.7, True, True)
                if d is None:
                    ok = False
                    break
                ts.append(k)
                xs.append(ann[t][0])
                yss.append(ann[t][1])
                blurs.append((d["l"] * sx, d["theta"]))
            if not ok:
                i += 1
                continue
            fp = fit_quadratic_blur(ts, xs, yss, None, fps=25.0)
            fb = fit_quadratic_blur(ts, xs, yss, blurs, fps=25.0, weight=0.2)
            for k in range(3, 13):
                gx, gy = ann[win[k]]
                px, py = fp.predict(k)
                bx, by = fb.predict(k)
                errs_p.append(math.hypot(px - gx, py - gy))
                errs_b.append(math.hypot(bx - gx, by - gy))
            n_seg += 1
            i += 1

    def stat(v):
        v = sorted(v)
        return {"n": len(v), "mean": round(statistics.mean(v), 2),
                "median": round(statistics.median(v), 2),
                "p90": round(v[int(0.9 * len(v))], 2)}

    res = {"segments": n_seg, "position_only": stat(errs_p), "position_blur": stat(errs_b),
           "improved_points": sum(1 for a, b in zip(errs_p, errs_b) if b < a)}
    print("B 论文式轨迹预测（前 3 帧拟合，预测后 10 帧）")
    print(f"  {n_seg} 段 / {len(errs_p)} 个预测点")
    print(f"  position-only : mean {res['position_only']['mean']}px  med {res['position_only']['median']}px  p90 {res['position_only']['p90']}px")
    print(f"  position+blur : mean {res['position_blur']['mean']}px  med {res['position_blur']['median']}px  p90 {res['position_blur']['p90']}px")
    print(f"  逐点改善 {res['improved_points']}/{len(errs_p)}")
    return res


# ── C：公开集落点指标 ─────────────────────────────────────────────────────
def mode_c() -> dict:
    cache = load_cache()
    gt = load_gt()
    am = angle_map()
    det = BounceDetector()

    def score(events_by_vid, angles):
        per = {}
        tp = fp = fn = 0
        dists = []
        for vid, ev in events_by_vid.items():
            t, pairs = match_counts(ev, gt.get(vid, []))
            for i, j in pairs:
                dists.append(math.hypot(ev[i]["x"] - gt[vid][j]["x"],
                                        ev[i]["y"] - gt[vid][j]["y"]))
            d = per.setdefault(angles[vid], [0, 0, 0])
            d[0] += t
            d[1] += len(ev) - t
            d[2] += len(gt.get(vid, [])) - t
            tp += t
            fp += len(ev) - t
            fn += len(gt.get(vid, [])) - t
        p, r, f1 = prf(tp, fp, fn)
        out_per = {}
        for a, v in per.items():
            pp, rr, ff = prf(*v)
            out_per[a] = {"tp": v[0], "fp": v[1], "fn": v[2], "precision": round(pp, 4),
                          "recall": round(rr, 4), "f1": round(ff, 4)}
        ds = sorted(dists)
        coord = ({"median": round(statistics.median(ds), 2),
                  "p90": round(ds[int(0.9 * len(ds))], 2),
                  "max": round(max(ds), 2)} if ds else {})
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
                "f1": round(f1, 4), "score_out_of_75": round(25.0 * sum(v["f1"] for v in out_per.values()), 3),
                "coord": coord, "per_angle": out_per}

    base, refined = {}, {}
    for vid in sorted(cache):
        recs = cache[vid]["recs"]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= 0.75]
        base_ev = official_rule(recs)
        extra = det.extra_events(traj, base_ev, angle=am[vid], image_height=1080)
        final = det.filter_events(sorted(list(base_ev) + list(extra), key=lambda e: e["frame_id"]),
                                  traj, angle=am[vid], image_width=1920, image_height=1080)
        base[vid] = final
        arr = _heat(VAL_HEAT / (vid + ".bin"))
        nf = len(arr) // (3 * IN_H * IN_W)
        out = []
        for e in final:
            t = int(e["frame_id"])
            row = t + 1
            x, y = float(e["x"]), float(e["y"])
            used_a = False
            if 0 <= row < nf:
                d = decode_heatmap(_hm(arr, row), 0.7, True, True)
                if d is not None:
                    gx, gy = d["x_fine"] * 1920 / IN_W, d["y_fine"] * 1080 / IN_H
                    if math.hypot(gx - x, gy - y) <= 20.0:
                        x, y, used_a = gx, gy, True
            if not used_a:
                b = refine_event(traj, row, 6, 60.0)
                if b is not None:
                    x, y = b["x"], b["y"]
            out.append({"frame_id": t, "x": x, "y": y})
        refined[vid] = out

    res = {"baseline": score(base, am), "refined": score(refined, am)}
    print("C 公开集（离线缓存口径，官方规则 + C 补丁/过滤）")
    for name in ("baseline", "refined"):
        r = res[name]
        print(f"  {name:8s} TP{r['tp']:3d} FP{r['fp']:3d} FN{r['fn']:2d} "
              f"F1 {r['f1']:.4f} 精度分 {r['score_out_of_75']:.2f}  "
              + " ".join(f"{a} {v['f1']:.4f}" for a, v in sorted(r["per_angle"].items()))
              + f"  坐标 med {r['coord'].get('median')} / p90 {r['coord'].get('p90')} / max {r['coord'].get('max')}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["a", "b", "c"], required=True)
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = {"a": mode_a, "b": mode_b, "c": lambda _: mode_c()}[a.mode](a.limit)
    path = Path(a.json) if a.json else OUT / f"blurball_{a.mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
