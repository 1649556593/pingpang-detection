"""GT 落点帧的"贴边"统计：有多少真落点落在视频**开头 10 帧 / 结尾 10 帧**里。

为什么要看这个（背景）：
    检测器对视频**首尾**是结构性弱的 ——
      · `BallDetector.reset()` 只预热 **2 帧 blank** ⇒ 前两帧的 9 通道输入是 blank+blank+当前帧；
      · 解码固定取 ch1（3 帧栈的中间帧）⇒ **固有 1 帧滞后**，`solution.py` 用 `frame_id-1` 补偿；
      · 尾帧只能靠 `finish_video(need_future=1)` 降级判定（正常是 `need_future=2`）。
    所以"贴边落点"天然是**低召回区**，它有多少，直接决定"边缘 FN 是不是主要矛盾"。

输出：总表（全部 GT / valid=true 两套口径）+ 逐视频表 + 离边距离分布。
     也可 `--json` 落盘，供其他脚本复用。

    .venv\\Scripts\\python -m A_tools.gt_edge_stats
    .venv\\Scripts\\python -m A_tools.gt_edge_stats --edge 10 --json A_tools\\out\\gt_edge_stats.json
    # 顺带核对这些贴边落点在某个预测文件里是 TP 还是 FN（注解口径，非官方一对一）
    .venv\\Scripts\\python -m A_tools.gt_edge_stats --pred out\\local_cpu_land\\predictions.jsonl

合规：只读 `pingpang/public_data`（官方公开验证集），不写死任何映射，不参与提交。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PUBLIC = REPO / "pingpang" / "public_data"
MANIFEST = PUBLIC / "manifest.json"
GT = PUBLIC / "gt_public.jsonl"


def load() -> tuple[list[dict], dict[str, dict]]:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    vids = {v["video_id"]: v for v in man["videos"]}
    rows = [json.loads(l) for l in GT.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows, vids


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="GT 落点帧的贴边占比统计")
    ap.add_argument("--edge", type=int, default=10, help="贴边窗口宽度（帧），默认 10")
    ap.add_argument("--pred", type=Path, default=None,
                    help="预测文件（predictions.jsonl）；给了就顺带标注贴边样本是 TP 还是 FN")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    E = a.edge

    rows, vids = load()

    # ── 可选：读预测，给贴边样本做命中标注 ────────────────────────────────
    preds: dict[str, list[dict]] = {}
    if a.pred:
        for l in Path(a.pred).read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                preds.setdefault(d["video_id"], []).append(d)

    def hit(r: dict) -> tuple[int, int, float] | None:
        """注解口径（**非官方一对一**）：同视频、|Δ帧| ≤ 1、距离 ≤ 50px 里最近的那个。"""
        best = None
        for p in preds.get(r["video_id"], []):
            df = abs(p["frame_id"] - r["frame_id"])
            if df > 1:
                continue
            d = ((p["x"] - r["x"]) ** 2 + (p["y"] - r["y"]) ** 2) ** 0.5
            if d <= 50.0 and (best is None or d < best[2]):
                best = (p["frame_id"], df, d)
        return best

    # ── 标注每条 GT ────────────────────────────────────────────────────────
    for r in rows:
        v = vids[r["video_id"]]
        n = v["n_frames"]
        r["_n"] = n
        r["_angle"] = v["angle"]
        r["_from_start"] = r["frame_id"]            # 距开头：帧号本身（0 基）
        r["_to_end"] = (n - 1) - r["frame_id"]      # 距结尾：最后一帧为 0
        r["_head"] = r["_from_start"] < E
        r["_tail"] = r["_to_end"] < E
        r["_edge"] = r["_head"] or r["_tail"]

    allrows = rows
    valrows = [r for r in rows if r.get("valid") is True]

    def block(rs: list[dict]) -> dict:
        head = sum(1 for r in rs if r["_head"])
        tail = sum(1 for r in rs if r["_tail"])
        both = sum(1 for r in rs if r["_head"] and r["_tail"])   # 极短视频可能同时算两头
        edge = sum(1 for r in rs if r["_edge"])
        return {"n": len(rs), "head": head, "tail": tail,
                "both": both, "edge": edge,
                "head_pct": 100.0 * head / len(rs) if rs else 0.0,
                "tail_pct": 100.0 * tail / len(rs) if rs else 0.0,
                "edge_pct": 100.0 * edge / len(rs) if rs else 0.0}

    A, V = block(allrows), block(valrows)

    print(f"数据：{PUBLIC}")
    print(f"视频 {len(vids)} 条｜GT {len(allrows)} 条（其中 valid=true {len(valrows)} 条）")
    print(f"判据：开头 = frame_id ≤ {E - 1}；结尾 = frame_id ≥ n_frames-{E}；窗口宽 {E} 帧\n")

    # ── 一致性自检：manifest 声明的 n_valid_landings 是否与 GT 对得上 ────────
    bad = [(vid, v["n_valid_landings"],
            sum(1 for r in valrows if r["video_id"] == vid))
           for vid, v in vids.items()
           if v.get("n_valid_landings") is not None
           and v["n_valid_landings"] != sum(1 for r in valrows if r["video_id"] == vid)]
    print(f"自检：manifest 的 n_valid_landings 与 GT valid=true 计数 "
          f"{'✅ 逐条一致' if not bad else '❌ 不一致 ' + str(bad)}\n")

    # ── 总表 ───────────────────────────────────────────────────────────────
    print(f"{'=' * 66}\n总表\n{'=' * 66}")
    hdr = f"{'项':<22}{'全部 GT':>12}{'valid=true':>14}"
    print(hdr)
    print("-" * len(hdr))
    print(f"{'GT 总数':<22}{A['n']:>12}{V['n']:>14}")
    print(f"{'开头 %d 帧' % E:<22}{A['head']:>12}{V['head']:>14}")
    print(f"{'结尾 %d 帧' % E:<22}{A['tail']:>12}{V['tail']:>14}")
    print(f"{'头尾合计（去重）':<20}{A['edge']:>12}{V['edge']:>14}")
    print("-" * len(hdr))
    print(f"{'开头占比':<22}{A['head_pct']:>11.2f}%{V['head_pct']:>13.2f}%")
    print(f"{'结尾占比':<22}{A['tail_pct']:>11.2f}%{V['tail_pct']:>13.2f}%")
    print(f"{'头尾合计占比':<20}{A['edge_pct']:>11.2f}%{V['edge_pct']:>13.2f}%")

    # ── 逐视频表 ───────────────────────────────────────────────────────────
    print(f"\n{'=' * 66}\n逐视频\n{'=' * 66}")
    hdr2 = (f"{'video':<9}{'视角':<7}{'帧数':>5}{'GT':>4}{'val':>4}"
            f"{'头':>4}{'尾':>4}{'头尾':>5}{'占比':>8}")
    print(hdr2)
    print("-" * len(hdr2))
    per_video = []
    n_edge_v = 0
    v_sorted = sorted(vids.values(), key=lambda v: (v["angle"], v["video_id"]))
    for v in v_sorted:
        vid = v["video_id"]
        rs = [r for r in valrows if r["video_id"] == vid]
        n_v = v["n_frames"]
        head = sum(1 for r in rs if r["_head"])
        tail = sum(1 for r in rs if r["_tail"])
        edge = sum(1 for r in rs if r["_edge"])
        n_edge_v += edge
        pct = 100.0 * edge / len(rs) if rs else 0.0
        print(f"{vid:<9}{v['angle']:<7}{n_v:>5}{len(rs):>4}{len(rs):>4}"
              f"{head:>4}{tail:>4}{edge:>5}{pct:>7.1f}%")
        per_video.append({"video_id": vid, "angle": v["angle"], "n_frames": n_v,
                          "n_valid": len(rs), "head": head, "tail": tail,
                          "edge": edge, "edge_pct": pct})
    print("-" * len(hdr2))
    print(f"{'合计':<9}{'':<7}{'':>5}{'':>4}{len(valrows):>4}"
          f"{V['head']:>4}{V['tail']:>4}{n_edge_v:>5}{V['edge_pct']:>7.1f}%")

    # ── 离边距离分布（valid=true）：更细地看"贴到什么程度" ────────────────
    print(f"\n{'=' * 66}\n离边距离分布（valid=true，取到两端更近的一侧）\n{'=' * 66}")
    buckets = [(0, 0, "紧贴首/末帧"), (1, 2, "1~2 帧"), (3, 4, "3~4 帧"),
               (5, 9, "5~9 帧"), (10, 19, "10~19 帧"), (20, 10 ** 9, "≥20 帧")]
    print(f"{'离边距离':<16}{'条数':>6}{'占 valid':>10}")
    print("-" * 34)
    dist_hist = []
    for lo, hi, label in buckets:
        c = sum(1 for r in valrows if lo <= min(r["_from_start"], r["_to_end"]) <= hi)
        pct = 100.0 * c / len(valrows) if valrows else 0.0
        dist_hist.append({"bucket": label, "lo": lo, "hi": hi, "count": c, "pct": pct})
        print(f"{label:<16}{c:>6}{pct:>9.2f}%")

    # ── 列出所有贴边样本，便于人工核对 ────────────────────────────────────
    print(f"\n{'=' * 66}\n贴边样本清单（valid=true，开头或结尾 {E} 帧内）\n{'=' * 66}")
    cols = f"{'video':<9}{'frame':>6}{'n_frames':>9}{'距头':>5}{'距尾':>5}{'侧':>6}"
    if a.pred:
        cols += f"{'判定':>6}{'命中帧':>7}{'距离px':>8}"
    print(cols)
    print("-" * len(cols))
    edge_samples = []
    for r in sorted([r for r in valrows if r["_edge"]],
                    key=lambda r: (r["video_id"], r["frame_id"])):
        side = "头" if r["_head"] and not r["_tail"] else ("尾" if r["_tail"] and not r["_head"] else "头+尾")
        line = (f"{r['video_id']:<9}{r['frame_id']:>6}{r['_n']:>9}"
                f"{r['_from_start']:>5}{r['_to_end']:>5}{side:>6}")
        rec = {"video_id": r["video_id"], "frame_id": r["frame_id"],
               "n_frames": r["_n"], "angle": r["_angle"],
               "from_start": r["_from_start"], "to_end": r["_to_end"],
               "side": side}
        if a.pred:
            h = hit(r)
            if h:
                line += f"{'TP':>6}{h[0]:>7}{h[2]:>8.1f}"
                rec.update({"verdict": "TP", "pred_frame_id": h[0], "dist_px": round(h[2], 2)})
            else:
                line += f"{'FN':>6}{'-':>7}{'-':>8}"
                rec.update({"verdict": "FN"})
        print(line)
        edge_samples.append(rec)

    n_edge_fn = sum(1 for s in edge_samples if s.get("verdict") == "FN")
    if a.pred:
        print("-" * len(cols))
        print(f"贴边样本 {len(edge_samples)} 条：TP {len(edge_samples) - n_edge_fn} / "
              f"**FN {n_edge_fn}**（注解口径，非官方一对一匹配）")

    res = {"edge_window": E, "n_videos": len(vids),
           "all": A, "valid": V, "per_video": per_video,
           "dist_hist": dist_hist,
           "pred": str(a.pred) if a.pred else None,
           "edge_fn": n_edge_fn if a.pred else None,
           "edge_samples": edge_samples}
    if a.json:
        try:
            a.json.parent.mkdir(parents=True, exist_ok=True)
            a.json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n结果已写：{a.json}")
        except PermissionError as e:
            # 本机沙箱有时不允许子进程写工作区子目录（harness 自带的写文件工具不受限）
            print(f"\n⚠ 写不进去：{a.json}（{e}）\n"
                  f"  脚本本身已跑完、上面的表就是全部结果；"
                  f"要落盘可改写到工作区根目录，或用编辑器把本段输出存成文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
