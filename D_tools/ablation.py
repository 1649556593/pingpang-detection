"""消融实验工具：回答"每个过滤器/规则各自贡献多少分"。

两个子命令，对应 2026-10-13 验证报告的两张表：

  ① filters —— 把正式方案的两个过滤器（球台框 / 连续性）拆开做 4 组合消融
     需要先用 `D_tools/instr_solution.py` 跑一遍带埋点的端到端，产出 abl_log.jsonl。
     一次运行即可推出全部 4 档，不必为每档各跑一遍（每档约 4 分钟）。

         python -m D_tools.ablation filters --log work/abl_log.jsonl

  ② arules —— 把 A 的规则候选（trim_solution 的两条规则）叠加到给定预测上
     纯离线：读 predictions.jsonl + 官方检测缓存，不需要重跑模型。

         python -m D_tools.ablation arules --pred out/mine/main_official/predictions.jsonl

两者都只读数据、不改算法；评测口径与 `A_tools/eval_detection.py` 完全一致
（±1 帧 / 50px / valid==True / 一对一 Hungarian）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_CACHE = REPO / "A_tools" / "cache" / "pingpang_val"
ALLOW_GAP = 2.0     # A 的规则 2：候选点两侧允许空掉的最大帧数
MATCH_TOL = 0.5     # 离线匹配缓存轨迹点时的坐标容差（缓存坐标保留 3 位小数）


# ── 评测 ────────────────────────────────────────────────────────────────────
def _score(pred_map: dict, tag: str, verbose: bool = True) -> dict:
    from A_tools.eval_detection import load_gt, load_manifest, match_events

    angle_of = {m["video_id"]: m["angle"] for m in load_manifest()}
    gt_by_v: dict[str, list] = defaultdict(list)
    for r in load_gt():
        gt_by_v[r["video_id"]].append(r)

    agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for vid in angle_of:
        gts = [g for g in gt_by_v.get(vid, []) if g.get("valid", True)]
        m = match_events(pred_map.get(vid, []), gts, "hungarian")
        a = agg[angle_of[vid]]
        a["tp"] += m["tp"]; a["fp"] += m["fp"]; a["fn"] += m["fn"]

    tot = {k: sum(a[k] for a in agg.values()) for k in ("tp", "fp", "fn")}

    def f1(d):
        p = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 0.0
        r = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0

    f0, f45, f90 = f1(agg["0度"]), f1(agg["45度"]), f1(agg["90度"])
    n = sum(len(v) for v in pred_map.values())
    row = {"tag": tag, "n": n, **tot, "f1": round(f1(tot), 4),
           "score": round(25 * (f0 + f45 + f90), 3),
           "f1_0": round(f0, 4), "f1_45": round(f45, 4), "f1_90": round(f90, 4)}
    if verbose:
        print(f"{tag:<34} n={n:>3}  TP/FP/FN={tot['tp']:>3}/{tot['fp']:>3}/{tot['fn']:>3}  "
              f"F1={row['f1']:.4f}  精度分={row['score']:.3f}  | "
              f"0:{f0:.4f} 45:{f45:.4f} 90:{f90:.4f}")
    return row


# ── ① 过滤器消融（读埋点日志）──────────────────────────────────────────────
def cmd_filters(args) -> int:
    recs, checks = [], []
    for line in Path(args.log).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        (checks if d.get("_check") else recs).append(d)

    bad = [c for c in checks if not c.get("replica_matches_official")]
    print(f"埋点日志：候选事件 {len(recs)} 条，自检 {len(checks)} 条，"
          f"复刻与官方不一致 {len(bad)} 条（应为 0）")
    print()

    # 球台判定：优先用独立重算的结果（埋点里连续性没过的事件不会算球台，
    # 会导致"只加球台过滤"这一档偏乐观；独立重算对所有事件都给判定）
    use_indep = all("indep_pass_table" in r for r in recs)
    print(f"球台判定来源：{'独立重算（对全部事件）' if use_indep else '埋点（连续性通过者）'}")
    print()

    def pass_t(r):
        return bool(r["indep_pass_table"]) if use_indep else bool(r["pass_table"])

    rows = [
        _score(_to_map(recs), "1 原C（都不过滤）"),
        _score(_to_map([r for r in recs if pass_t(r)]), "2 只加球台过滤"),
        _score(_to_map([r for r in recs if r["pass_continuity"]]), "3 只加连续性过滤"),
        _score(_to_map([r for r in recs if r["pass_continuity"] and pass_t(r)]),
               "4 正式版（两者都加）"),
    ]
    out = {"log": str(args.log), "n_candidates": len(recs), "rows": rows}
    _save(out, args.out)
    return 0


def _to_map(rows):
    m = defaultdict(list)
    for r in rows:
        m[r["video_id"]].append(
            {"frame_id": int(r["frame_id"]), "x": float(r["x"]), "y": float(r["y"])})
    for v in m.values():
        v.sort(key=lambda r: r["frame_id"])
    return m


# ── ② A 的规则候选叠加 ─────────────────────────────────────────────────────
def _load_traj(cache_root: Path, vid: str, conf_th: float = 0.75):
    hits = sorted(Path(cache_root).glob(f"*/{vid}.jsonl"))
    if not hits:
        return []
    out = []
    with open(hits[0], encoding="utf-8") as f:
        f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("none"):
                continue
            if float(r.get("conf", 0)) >= conf_th:
                out.append((int(r["fid"]), float(r["x"]), float(r["y"])))
    return out


def _gap_of(traj, fid: int, x: float, y: float):
    """与 A 的 trim_filter_solution._gap_of 同义，但用容差匹配（缓存坐标是 3 位小数）。

    实测规律：事件 frame_id + 1 == 缓存行号。
    """
    for j, t in enumerate(traj):
        if t[0] == fid + 1 and abs(t[1] - x) <= MATCH_TOL and abs(t[2] - y) <= MATCH_TOL:
            gl = (t[0] - traj[j - 1][0]) - 1 if j > 0 else None
            gr = (traj[j + 1][0] - t[0]) - 1 if j + 1 < len(traj) else None
            return gl, gr
    return None


def cmd_arules(args) -> int:
    preds = defaultdict(list)
    for line in Path(args.pred).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            preds[d["video_id"]].append(
                {"frame_id": int(d["frame_id"]), "x": float(d["x"]), "y": float(d["y"])})
    for v in preds.values():
        v.sort(key=lambda r: r["frame_id"])

    cache = Path(args.cache)
    rows = [_score(preds, "正式版（现状）")]
    print()
    for tag, r2, r1 in (("+ 规则2（两侧检测支撑）", True, False),
                        ("+ 规则1（丢最后一个）", False, True),
                        ("+ 规则1+规则2（trim_solution）", True, True)):
        pm = {}
        for vid, ps in preds.items():
            tr = _load_traj(cache, vid) if r2 else []
            kept = []
            for ld in ps:
                if r2:
                    g = _gap_of(tr, ld["frame_id"], ld["x"], ld["y"])
                    if g is not None:
                        gl, gr = g
                        if ((gl is not None and gl > ALLOW_GAP)
                                or (gr is not None and gr > ALLOW_GAP)):
                            continue
                kept.append(ld)
            if r1 and kept:
                kept = kept[:-1]
            pm[vid] = kept
        rows.append(_score(pm, tag))
    out = {"pred": str(args.pred), "cache": str(cache), "rows": rows}
    _save(out, args.out)
    return 0


def _save(doc: dict, out: str | None):
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="消融实验")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("filters", help="过滤器 4 组合消融（需埋点日志）")
    f.add_argument("--log", required=True, help="abl_log.jsonl 路径")
    f.add_argument("--out", default=None)

    a = sub.add_parser("arules", help="把 A 的规则候选叠加到预测上")
    a.add_argument("--pred", required=True, help="predictions.jsonl")
    a.add_argument("--cache", default=str(DEFAULT_CACHE))
    a.add_argument("--out", default=None)

    args = ap.parse_args()
    return cmd_filters(args) if args.cmd == "filters" else cmd_arules(args)


if __name__ == "__main__":
    raise SystemExit(main())
