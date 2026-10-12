"""热图原图缓存完整性核查：**逐条视频**确认 .bin 与 .jsonl 齐全、帧数自洽、可读出球峰。

为什么要单独一个（`cache_heatmaps --verify` 已查长度，但不查这些）：
  · 素材/GUI 里"有时有热图、有时没有"的第一嫌疑人就是"这条视频/这一帧根本不在缓存里"；
  · 只知道"文件在"不够：还要知道**每一帧都能读出 ch1**，以及**热图里到底有没有一个像样的峰**
    （hmax 太小 ⇒ 画出来必然一片黑）。

    .venv\\Scripts\\python -m A_tools.check_heat_cache                # val（15 条）
    .venv\\Scripts\\python -m A_tools.check_heat_cache --set train    # train（154 条）
    .venv\\Scripts\\python -m A_tools.check_heat_cache --deep         # 逐帧真读 ch1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from A_tools.cache_detections import PUBLIC, TRAIN, enum_train, enum_val

REPO = Path(__file__).resolve().parent.parent
HEAT = REPO / "A_tools" / "cache" / "pingpang_heat"
SHAPE = (3, 288, 512)
FB = int(np.prod(SHAPE)) * 2
Q = 20000.0


def _items(set_name: str) -> list[dict]:
    return enum_val(None) if set_name == "val" else enum_train(None, None)


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="热图缓存完整性核查")
    ap.add_argument("--set", choices=["train", "val"], default="val")
    ap.add_argument("--deep", action="store_true", help="逐帧读 ch1 统计（慢一点，但能证明可读）")
    ap.add_argument("--limit", type=int, default=None, help="只看前 N 条")
    a = ap.parse_args()

    items = _items(a.set)
    if a.limit:
        items = items[:a.limit]
    print(f"set={a.set}  队列 {len(items)} 条   热图缓存目录: {HEAT / a.set}")
    print(f"{'video':22s}{'bin':>4s}{'jsonl':>6s}{'frames':>8s}{'bin_ok':>7s}"
          f"{'MB':>7s}{'hmax_med':>10s}")

    miss_bin, miss_jl, bad_len = [], [], []
    tot_frames = 0
    tot_mb = 0.0
    for v in items:
        vid = v["video_id"]
        group = v.get("group")
        d = HEAT / a.set / (group if (a.set == "train" and group) else "")
        bp, jp = d / f"{vid}.bin", d / f"{vid}.jsonl"
        okb, okj = bp.exists(), jp.exists()
        if not okb:
            miss_bin.append(vid)
        if not okj:
            miss_jl.append(vid)
        n = head_n = 0
        hmax_med = float("nan")
        if okj:
            lines = [json.loads(l) for l in jp.open(encoding="utf-8") if l.strip()]
            head, rows = lines[0], lines[1:]
            head_n = head.get("n_frames", 0)
            n = len(rows)
            hmax_med = float(np.median([r["hmax"] for r in rows])) if rows else float("nan")
            if [r["fid"] for r in rows] != list(range(n)):
                bad_len.append(f"{vid}(fid 不连续)")
        bin_ok = okb and n and bp.stat().st_size == n * FB
        if okb and n and not bin_ok:
            bad_len.append(f"{vid}(bin={bp.stat().st_size} != {n}x{FB})")
        if head_n and n and head_n != n:
            bad_len.append(f"{vid}(HEAD={head_n} 实际={n})")
        tot_frames += n
        mb = bp.stat().st_size / 1e6 if okb else 0.0
        tot_mb += mb
        if not okb or not okj:
            print(f"{vid:22s}{('Y' if okb else 'N'):>4s}{('Y' if okj else 'N'):>6s}"
                  f"{n:>8d}{'--':>7s}{mb:>7.1f}{hmax_med:>10.4f}")
        else:
            print(f"{vid:22s}{'Y':>4s}{'Y':>6s}{n:>8d}"
                  f"{('OK' if bin_ok else 'BAD'):>7s}{mb:>7.1f}{hmax_med:>10.4f}")

    print(f"\n视频数 {len(items)} / 总帧数 {tot_frames} / 合计 {tot_mb/1000:.2f} GB")
    print(f"缺 .bin : {miss_bin[:5] or '无'}{' ...' if len(miss_bin) > 5 else ''}"
          f"（{len(miss_bin)} 条）")
    print(f"缺 .jsonl: {miss_jl[:5] or '无'}{' ...' if len(miss_jl) > 5 else ''}"
          f"（{len(miss_jl)} 条）")
    print(f"长度/帧号异常: {bad_len[:5] or '无'}{' ...' if len(bad_len) > 5 else ''}"
          f"（{len(bad_len)} 条）")

    if a.deep:
        print("\n--deep：逐帧读 ch1（验证真的可读 + 峰的形状）")
        worst = []
        for v in items:
            vid = v["video_id"]
            group = v.get("group")
            d = HEAT / a.set / (group if (a.set == "train" and group) else "")
            jp, bp = d / f"{vid}.jsonl", d / f"{vid}.bin"
            if not (jp.exists() and bp.exists()):
                continue
            rows = [json.loads(l) for l in jp.open(encoding="utf-8") if l.strip()][1:]
            raw = np.fromfile(bp, dtype=np.int16)
            if raw.size != len(rows) * int(np.prod(SHAPE)):
                print(f"  {vid:22s} ⚠ bin 长度不自洽，跳过")
                continue
            vol = raw.reshape(len(rows), *SHAPE)
            h = vol[:, 1, :, :].astype(np.float32) / Q
            mx = h.max(axis=(1, 2))
            npx = (h > 0.7).sum(axis=(1, 2))
            empty = int((npx == 0).sum())
            worst.append((float(mx.min()), vid, empty, int(npx.max()), len(rows)))
            print(f"  {vid:22s} ch1 hmax: min {mx.min():.4f} med {np.median(mx):.4f} "
                  f"max {mx.max():.4f} | >0.7 像素 med {int(np.median(npx))} "
                  f"max {npx.max()} | 无峰帧 {empty}/{len(rows)}")
        if worst:
            print("\n  hmax 最低的 3 条（画出来最容易'一片黑'）:")
            for m, vid, empty, mx_n, n in sorted(worst)[:3]:
                print(f"    {vid}: 最小 hmax={m:.4f}  无峰帧={empty}/{n}  峰像素最多={mx_n}")
    return 1 if (miss_bin or miss_jl or bad_len) else 0


if __name__ == "__main__":
    raise SystemExit(main())



if __name__ == "__main__":
    raise SystemExit(main())
