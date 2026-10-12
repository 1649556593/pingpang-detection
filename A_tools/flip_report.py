"""找出两份缓存里"有点/没点"翻转的帧，并检查它们是不是卡在 SCORE_TH 边界上。

背景：GPU 与 CPU 的热图有 ~1e-3 的浮点重排。绝大多数帧无影响，但**恰好在阈值附近**
的帧可能从"有检测"翻成"无检测"。本工具把这些帧连同两侧的 `hmax` 一起列出来，
让你判断它是不是边界效应（hmax≈SCORE_TH），而不是模型行为变了。

    .venv\\Scripts\\python -m A_tools.flip_report A_tools\\cache\\pingpang_train_cpu A_tools\\cache\\pingpang_train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(root: Path) -> dict[str, tuple[dict, list[dict]]]:
    out = {}
    for jl in sorted(root.glob("*/*.jsonl")):
        with jl.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            rows = [json.loads(l) for l in f if l.strip()]
        out[head["video_id"]] = (head, rows)
    return out


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="列出有/无检测翻转的帧及其 hmax")
    ap.add_argument("a")
    ap.add_argument("b")
    a = ap.parse_args()

    A, B = load(Path(a.a)), load(Path(a.b))
    flips = []
    for vid in sorted(set(A) & set(B)):
        ha, ra = A[vid]
        hb, rb = B[vid]
        th = float(ha.get("score_th", 0.7))
        for i in range(min(len(ra), len(rb))):
            x, y = ra[i], rb[i]
            nx, ny = bool(x.get("none")), bool(y.get("none"))
            if nx != ny:
                flips.append({
                    "video": vid, "fid": x["fid"], "score_th": th,
                    "cpu": "none" if nx else "det",
                    "gpu": "none" if ny else "det",
                    "cpu_hmax": x.get("hmax"), "gpu_hmax": y.get("hmax"),
                    "cpu_conf": x.get("conf"), "gpu_conf": y.get("conf"),
                })

    print(f"翻转帧数: {len(flips)}")
    if flips:
        print(f"{'video':18s}{'fid':>6s}{'cpu':>6s}{'gpu':>6s}"
              f"{'cpu_hmax':>11s}{'gpu_hmax':>11s}{'|Δhmax|':>10s}{'距阈值':>10s}")
        for f in flips:
            hs = [h for h in (f["cpu_hmax"], f["gpu_hmax"]) if h is not None]
            near = min(abs(h - f["score_th"]) for h in hs) if hs else float("nan")
            d = (abs(f["cpu_hmax"] - f["gpu_hmax"])
                 if f["cpu_hmax"] is not None and f["gpu_hmax"] is not None else float("nan"))
            print(f"{f['video']:18s}{f['fid']:>6d}{f['cpu']:>6s}{f['gpu']:>6s}"
                  f"{(f['cpu_hmax'] or float('nan')):>11.5f}"
                  f"{(f['gpu_hmax'] or float('nan')):>11.5f}{d:>10.2e}{near:>10.2e}")

        worst = max(min(abs(h - f["score_th"]) for h in (f["cpu_hmax"], f["gpu_hmax"])
                        if h is not None) for f in flips)
        print(f"\n⇒ 翻转帧的 hmax 距阈值最近距离: {worst:.2e}"
              f"  （阈值 {flips[0]['score_th']}）")
        if worst < 5e-3:
            print("   判定：**边界效应** —— 翻转发生在阈值 ±5e-3 之内，"
                  "属于 GPU/CPU 浮点重排的必然结果，不是模型行为变化。")
        else:
            print("   判定：⚠ 距离阈值较远，需要人工查明原因，不要直接接受。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
