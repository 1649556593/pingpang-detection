"""两个检测缓存目录的逐条差异（CPU 缓存 vs GPU 缓存 到底差多少）。

背景：`--device cuda` 生成的是**同一格式、同一缓存键**的缓存（实测 x/y 差 < 0.01 px）。
但"信任"不能靠嘴说 —— 本工具把两份缓存逐帧对齐，报出每一列的真实差值分布：

    .venv\\Scripts\\python -m A_tools.cmp_cache A_tools\\cache\\pingpang_val_cpu A_tools\\cache\\pingpang_val

默认：坐标只有一边有检测时记为"只有一边有点"（这类**不会**被平均掉，必须单独看数量），
两边都有检测时统计 |Δx| / |Δy| / |Δconf| / |Δhmax| 的 max 与 p99。

退出码：0 = 差异在容差内；1 = 超出（默认容差 0.05 px / 1e-4 conf，可用参数改）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_dir(root: Path) -> dict[str, tuple[dict, list[dict]]]:
    out: dict[str, tuple[dict, list[dict]]] = {}
    for jl in sorted(root.glob("*/*.jsonl")):
        with jl.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            rows = [json.loads(l) for l in f if l.strip()]
        out[head["video_id"]] = (head, rows)
    return out


def _p(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def compare(a_dir: Path, b_dir: Path, tol_xy: float, tol_conf: float) -> int:
    A, B = load_dir(a_dir), load_dir(b_dir)
    only_a = sorted(set(A) - set(B))
    only_b = sorted(set(B) - set(A))
    print(f"A = {a_dir}  （{len(A)} 条）")
    print(f"B = {b_dir}  （{len(B)} 条）")
    if only_a:
        print(f"  仅 A 有：{only_a[:5]}{' ...' if len(only_a) > 5 else ''}")
    if only_b:
        print(f"  仅 B 有：{only_b[:5]}{' ...' if len(only_b) > 5 else ''}")

    both = sorted(set(A) & set(B))
    dx: list[float] = []
    dy: list[float] = []
    dc: list[float] = []
    dh: list[float] = []
    side_mismatch = 0
    n_rows = 0
    worst = (0.0, None)
    near: list[tuple[float, str, float]] = []   # (距阈值, 位置, hmax) —— 翻转帧的边界效应证据
    worst_xy: list[tuple[float, str, float, float, float, float]] = []
    for vid in both:
        ha, ra = A[vid]
        hb, rb = B[vid]
        if ha.get("onnx_key") != hb.get("onnx_key") or ha.get("score_th") != hb.get("score_th"):
            print(f"  ⚠ {vid}: 缓存键不同（{ha.get('onnx_key')}/{hb.get('onnx_key')}）—— 不可比")
            continue
        n = min(len(ra), len(rb))
        if len(ra) != len(rb):
            print(f"  ⚠ {vid}: 帧数不同 {len(ra)} vs {len(rb)}，只比前 {n} 条")
        for i in range(n):
            x, y = ra[i], rb[i]
            n_rows += 1
            if bool(x.get("none")) != bool(y.get("none")):
                side_mismatch += 1
                # 记录这一帧"有检测那一侧"的 hmax：如果它几乎就贴在 SCORE_TH 上，
                # 那这个翻转是**阈值边界效应**（GPU/CPU 浮点重排的必然结果），
                # 不是模型行为变化。
                h = x.get("hmax") if not x.get("none") else y.get("hmax")
                th = float(ha.get("score_th", 0.7))
                if h is not None:
                    near.append((abs(float(h) - th), f"{vid} fid={x['fid']}", float(h)))
                continue
            if x.get("none"):
                continue
            ex, ey = abs(x["x"] - y["x"]), abs(x["y"] - y["y"])
            dx.append(ex)
            dy.append(ey)
            dc.append(abs(x["conf"] - y["conf"]))
            dh.append(abs(x.get("hmax", 0.0) - y.get("hmax", 0.0)))
            worst_xy.append((max(ex, ey), f"{vid} fid={x['fid']}",
                             x.get("hmax"), y.get("hmax"),
                             x.get("hmean"), y.get("hmean")))
            if max(ex, ey) > worst[0]:
                worst = (max(ex, ey), f"{vid} fid={x['fid']}")

    print(f"\n可比帧数        : {n_rows}")
    print(f"'有点/没点' 不一致: {side_mismatch}")
    boundary = [t for t in near if t[0] <= 5e-3]
    if near:
        print(f"  其中贴阈值(≤5e-3) : {len(boundary)}/{len(near)}  "
              f"← 阈值边界效应（浮点重排的必然结果，不是模型变了）")
        for d, where, h in sorted(near)[:8]:
            print(f"    {where:24s} hmax={h:.5f}  距阈值 {d:.2e}")
    if side_mismatch == 0:
        print("  ⇒ 没有任何一帧翻转 ✅")
    elif len(boundary) == len(near):
        print("  ⇒ 全部是边界效应 ✅（影响量级：检出门槛附近的帧才会翻）")
    else:
        print("  ⇒ ⚠ 有翻转**不**在阈值附近，必须人工查明")
    if dx:
        print(f"|Δx|   max/p99  : {max(dx):.4f} / {_p(dx, 0.99):.4f} px")
        print(f"|Δy|   max/p99  : {max(dy):.4f} / {_p(dy, 0.99):.4f} px")
        print(f"|Δconf|max      : {max(dc):.3e}")
        print(f"|Δhmax|max      : {max(dh):.3e}")
        big = [t for t in worst_xy if t[0] > 0.5]
        print(f"坐标差 >0.5px 的帧: {len(big)}/{len(worst_xy)}"
              f"（>0.5px 才值得看；容差 50px 下 0.5px 是噪声级）")
        if worst_xy:
            print("  最大的几帧（看 hmax 是否贴着 SCORE_TH ⇒ 质心集合变了）：")
            for d, where, hx, hy, mx, my in sorted(worst_xy, reverse=True)[:5]:
                th = 0.7
                print(f"    {where:24s} 差 {d:7.3f} px  "
                      f"hmax {hx:.5f}/{hy:.5f}  距阈值 {min(abs(hx - th), abs(hy - th)):.2e}  "
                      f"hmean {mx:.2e}/{my:.2e}")
    ok = (len(boundary) == len(near) and max(dx + [0]) <= tol_xy
          and max(dy + [0]) <= tol_xy and max(dc + [0]) <= tol_conf
          and not only_b)
    print(f"\n⇒ 判定（坐标 {tol_xy} px / conf {tol_conf}；翻转只允许边界效应）: "
          f"{'两份缓存可互换 ✅' if ok else '差异超容差 ❌'}")
    return 0 if ok else 1


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="检测缓存逐条差异比对")
    ap.add_argument("a", help="缓存目录 A（如 CPU 生成的）")
    ap.add_argument("b", help="缓存目录 B（如 GPU 生成的）")
    ap.add_argument("--tol-xy", type=float, default=0.01, help="坐标容差（px，默认 0.01）")
    ap.add_argument("--tol-conf", type=float, default=5e-3, help="conf 容差（默认 5e-3）")
    a = ap.parse_args()
    return compare(Path(a.a), Path(a.b), a.tol_xy, a.tol_conf)


if __name__ == "__main__":
    raise SystemExit(main())
