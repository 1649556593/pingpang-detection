#!/usr/bin/env python3
"""漏检成因分类器（B 工具）：把"没报出来的 GT 落点"归到明确类别，给 C 排障用。

背景
----
成员 B 在 2026-10-12 做"方向二"时，把 C 定稿规则下剩的 10 个 LOST_GAP 逐帧拆完，
发现它们**不是轨迹洞**，而是 C 的门控 / 视频开头无检测 / 拐折偏弱。本工具把这段
分析固化成一条命令：给定 A 的检测缓存 + GT + 一份预测文件，自动列出"没报出来的
落点"各卡在哪一类。

纯标准库，零依赖。只读数据，不改任何算法文件。

用法（在仓库根目录，用 python 3.10+）
-----------------------------------
    python B_tools/analyze_bounce_miss.py \
        --cache A_tools/cache/pingpang_val/public \
        --manifest pingpang/public_data/manifest.json \
        --gt       pingpang/public_data/gt_public.jsonl \
        --pred     out/c_final/predictions.jsonl

输出：按 cause 分组的计数表 + 每个漏检点的一句话说明。

cause 取值：
    HOLE_AT_BOUNCE   触台帧无检测（含视频开头无锚点）
    WEAK_KINK        拐折存在但低于该视角阈值
    WRONG_SIGN_KINK  拐折为正（0° 球朝镜头飞）
    GATED_MIN_GAP    拐折够强但被更早的强拐折吃掉最小间隔
    GATED_SPEED      拐折够强但前后速度比过大
    GATED_CONF       拐折够强但 conf 低于该视角门槛
    GATED_DEDUP      与已报落点过近被去重
    KINK_OK_UNEXPLAINED  拐折够强且未命中已知门控（需再查）

⚠ 口径边界：本工具只覆盖"kink 补丁生成之前"的门控（洞 / 拐折强弱与符号 /
最小间隔 / 速度比 / conf / 去重）。C 的 `filter_events` 后置规则（vx 反号、
0° dx/env 包络、台面离群）不在本工具建模范围内，那类漏检会落进
GATED_MIN_GAP / KINK_OK_UNEXPLAINED 等近似类别；精确归因请用 C 自己的
`tools/c_fn_breakdown.py`。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PART = REPO / "pingpang" / "participant"
if str(PART) not in sys.path:
    sys.path.insert(0, str(PART))

from tracking import classify_bounce_miss  # noqa: E402

TOL_FRAME = 1
TOL_DIST = 50.0
CONF_TH = 0.75


def read_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def load_cache(cache_dir: Path) -> dict[str, list[dict]]:
    """读 A 的检测缓存目录：{video_id: [rec, ...]}，rec 含 fid/x/y/conf/none。"""
    out: dict[str, list[dict]] = {}
    for p in sorted(cache_dir.rglob("*.jsonl")):
        lines = [s for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not lines:
            continue
        head = json.loads(lines[0])
        if not isinstance(head, dict) or "video_id" not in head:
            continue
        vid = head["video_id"]
        recs = [json.loads(s) for s in lines[1:]]
        out[vid] = recs
    return out


def load_gt(gt_path: Path) -> tuple[list[dict], list[dict]]:
    """GT 拆成 valid（可得分）与 invalid（干扰点）。"""
    valid, invalid = [], []
    for r in read_jsonl(gt_path):
        (valid if r.get("valid", True) else invalid).append(r)
    return valid, invalid


def load_manifest(manifest_path: Path) -> dict[str, str]:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {v["video_id"]: v["angle"] for v in doc["videos"]}


def match_missed(preds: dict[str, list[tuple[int, float, float]]],
                 gt_valid: list[dict]) -> list[dict]:
    """返回没有被预测命中的 valid GT（帧±1、50px、贪心一对一）。"""
    by_v: dict[str, list[dict]] = defaultdict(list)
    for g in gt_valid:
        by_v[g["video_id"]].append(g)
    missed: list[dict] = []
    for vid, gs in by_v.items():
        ps = preds.get(vid, [])
        pairs = []
        for i, g in enumerate(gs):
            for j, p in enumerate(ps):
                if abs(p[0] - g["frame_id"]) <= TOL_FRAME and \
                        math.hypot(p[1] - g["x"], p[2] - g["y"]) <= TOL_DIST:
                    pairs.append((math.hypot(p[1] - g["x"], p[2] - g["y"]), i, j))
        pairs.sort()
        used_g, used_p = set(), set()
        for _d, i, j in pairs:
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
        for i, g in enumerate(gs):
            if i not in used_g:
                missed.append(g)
    return missed


def main() -> int:
    ap = argparse.ArgumentParser(description="漏检成因分类（B 工具）")
    ap.add_argument("--cache", required=True, help="A 的检测缓存目录")
    ap.add_argument("--manifest", required=True, help="manifest.json")
    ap.add_argument("--gt", required=True, help="gt_public.jsonl")
    ap.add_argument("--pred", required=True, help="要对照的 predictions.jsonl")
    ap.add_argument("--conf-th", type=float, default=CONF_TH,
                    help="进轨迹的检测置信门槛（默认 0.75，与 C 一致）")
    ap.add_argument("--json", default=None, help="可选：结果落盘路径")
    a = ap.parse_args()

    cache = load_cache(Path(a.cache))
    angle_of = load_manifest(Path(a.manifest))
    gt_valid, _ = load_gt(Path(a.gt))

    preds: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for r in read_jsonl(Path(a.pred)):
        preds[r["video_id"]].append(
            (int(r["frame_id"]), float(r["x"]), float(r["y"])))

    missed = match_missed(preds, gt_valid)
    if not missed:
        print("没有未命中的 GT（这份预测全部命中）。")
        return 0

    tally: dict[str, int] = defaultdict(int)
    rows = []
    for g in missed:
        vid = g["video_id"]
        if vid not in cache:
            continue
        recs = cache[vid]
        traj = [(r["fid"], r["x"], r["y"], r["conf"]) for r in recs
                if not r.get("none") and float(r.get("conf", 0)) >= a.conf_th]
        d = classify_bounce_miss(traj, int(g["frame_id"]),
                                 angle=angle_of.get(vid, "45度"))
        tally[d["cause"]] += 1
        rows.append((vid, g["frame_id"], angle_of.get(vid, "?"),
                     d["cause"], d["detail"]))

    print("漏检成因分布（共 %d 个）：" % len(rows))
    for k in sorted(tally):
        print("  %-22s %d" % (k, tally[k]))
    print("\n明细：")
    for vid, f, ang, cause, detail in sorted(rows):
        print("  %-9s %-5s 帧%-4d %-20s %s" % (vid, ang, f, cause, detail))

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(
            [{"video_id": r[0], "frame_id": r[1], "angle": r[2],
              "cause": r[3], "detail": r[4]} for r in rows],
            ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n已写入 %s" % a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
