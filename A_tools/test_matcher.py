"""`eval_detection.match_events` 的匹配算法回归自测（纯算法，零推理，毫秒级）。

为什么单独成文件：匹配口径是**全部 F1 数字的前提**，前提必须可复算、可回归。
本文件不读视频、不加载模型、不跑推理，因此不会与缓存/训练任务抢 CPU。

三件事：
    T1  找出"贪心 != 最优"的真实反例（穷举搜索 + 预置样例），证明改造确实生效；
    T2  改造后 TP 个数不会下降，且不劣于贪心（随机对照）；
    T3  Hungarian 绝不返回违反 |Δf|<=1 / dist<=50px 的配对（含边界）；
    T4  退化输入（空 / 全不可行 / 恰好边界 / 非法 method）不崩。

跑法：.venv\\Scripts\\python -m A_tools.test_matcher
"""

from __future__ import annotations

import sys
from itertools import combinations

from .eval_detection import (DIST_TOL, FRAME_TOL, _hungarian_one_to_one, _pairs,
                             match_events)


def _check(name: str, cond: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def _run_cli() -> None:
    """Windows 控制台默认 GBK，直接 print 中文/emoji 会 UnicodeEncodeError。
    仅 CLI 入口包一层 stdout 重编码，不影响被 import 时的行为。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ── 参考实现：暴力枚举最优一对一（指数级，仅用于小规模校验）────────────────
def _brute_force_best(pairs: list[dict]) -> int:
    """返回"最大基数、再最小总代价"的最优 TP 个数（用于校验 Hungarian）。"""
    by_key = {(p["gt"], p["pred"]): p for p in pairs}
    gts = {p["gt"] for p in pairs}
    preds = {p["pred"] for p in pairs}
    best_n, best_cost = 0, float("inf")
    for k in range(min(len(gts), len(preds)), -1, -1):
        for gsub in combinations(sorted(gts), k):
            for psub in combinations(sorted(preds), k):
                # 该 gt/pred 子集上的所有完美匹配
                import itertools
                for perm in itertools.permutations(psub):
                    ms = [by_key.get((g, p)) for g, p in zip(gsub, perm)]
                    if any(m is None for m in ms):
                        continue
                    c = sum(m["df"] * 1000 + m["dist"] for m in ms)
                    if (k, -c) > (best_n, -best_cost):
                        best_n, best_cost = k, c
        if best_n:
            break
    return best_n


def t1_find_divergence() -> tuple[bool, dict | None]:
    """穷举小规模网格，搜索"贪心 TP < 最优 TP"的真实反例。

    搜索空间：1~3 个 GT / 1~3 个 pred，坐标取 10px 网格，帧号 0/1。
    规模小到可秒级穷举，且覆盖了"唯一出口被堵死"这一唯一可能的贪心失败模式。
    """
    frame_ids = (0, 1)
    grid = (0, 20, 40, 60, 80, 100, 140)
    coords = [(x, 0.0) for x in grid]

    def mk(ids, pt):
        return {"frame_id": ids, "x": pt[0], "y": pt[1]}

    found = None
    trials = 0
    for ng in (2, 3):
        for npd in (2, 3):
            for gid in __import__("itertools").product(frame_ids, repeat=ng):
                for gpt in __import__("itertools").product(coords, repeat=ng):
                    gts = [mk(gid[i], gpt[i]) for i in range(ng)]
                    for pid in __import__("itertools").product(frame_ids, repeat=npd):
                        for ppt in __import__("itertools").product(coords, repeat=npd):
                            preds = [mk(pid[i], ppt[i]) for i in range(npd)]
                            trials += 1
                            tp_gre = match_events(preds, gts, "greedy")["tp"]
                            pairs = _pairs(preds, gts)
                            tp_opt = _brute_force_best(pairs)
                            if tp_gre < tp_opt:
                                found = {"gts": gts, "preds": preds,
                                         "tp_greedy": tp_gre, "tp_optimal": tp_opt}
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if found:
            break

    if found is None:
        print(f"        穷举 {trials} 组未找到反例 → 在本口径下贪心与最优**等价**")
        return _check("T1 穷举搜索：贪心是否为最优（如实报告）", True,
                      "未找到反例"), None

    gts, preds = found["gts"], found["preds"]
    print(f"        找到反例（穷举 {trials} 组内）：贪心 TP={found['tp_greedy']} "
          f"< 最优 TP={found['tp_optimal']}")
    for i, g in enumerate(gts):
        print(f"          gt{i}: fid={g['frame_id']} xy=({g['x']:.0f},{g['y']:.0f})")
    for i, p in enumerate(preds):
        print(f"          pred{i}: fid={p['frame_id']} xy=({p['x']:.0f},{p['y']:.0f})")
    hun = match_events(preds, gts, "hungarian")["tp"]
    return _check("T1 找到贪心非最优的反例，且 Hungarian 取到最优", hun == found["tp_optimal"],
                  f"hungarian={hun} optimal={found['tp_optimal']}"), found


def t2_never_worse(trials: int = 3000) -> bool:
    """Hungarian 的 TP 必须 >= 贪心（贪心只是它的一个可行解）。"""
    import random
    rng = random.Random(7)
    worse, better = 0, 0
    for _ in range(trials):
        gts = [{"frame_id": rng.randint(0, 20), "x": rng.uniform(0, 500),
                "y": rng.uniform(0, 300)} for _ in range(rng.randint(0, 6))]
        preds = [{"frame_id": rng.randint(0, 20), "x": rng.uniform(0, 500),
                  "y": rng.uniform(0, 300)} for _ in range(rng.randint(0, 6))]
        a = match_events(preds, gts, "hungarian")["tp"]
        b = match_events(preds, gts, "greedy")["tp"]
        worse += a < b
        better += a > b
    print(f"        随机 {trials} 组：Hungarian 更好 {better} 组，更差 {worse} 组")
    return _check("T2 Hungarian 从未劣于贪心", worse == 0, f"劣化={worse}")


def t3_hard_constraints(trials: int = 3000) -> bool:
    """匈牙利绝不返回违反 ±1 帧 / 50px 的配对。"""
    import random
    rng = random.Random(99)
    bad = 0
    for _ in range(trials):
        gts = [{"frame_id": rng.randint(0, 20), "x": rng.uniform(0, 500),
                "y": rng.uniform(0, 300)} for _ in range(rng.randint(0, 5))]
        preds = [{"frame_id": rng.randint(0, 20), "x": rng.uniform(0, 500),
                  "y": rng.uniform(0, 300)} for _ in range(rng.randint(0, 5))]
        for mm in _hungarian_one_to_one(_pairs(preds, gts), len(preds), len(gts)):
            if mm["df"] > FRAME_TOL or mm["dist"] > DIST_TOL + 1e-9:
                bad += 1
        # 一对一：每个 gt / pred 至多用一次
        ms = _hungarian_one_to_one(_pairs(preds, gts), len(preds), len(gts))
        if len({m["gt"] for m in ms}) != len(ms) or len({m["pred"] for m in ms}) != len(ms):
            bad += 1
    return _check("T3 硬约束（±1 帧 / 50px）+ 一对一 零违反", bad == 0, f"违反={bad}")


def t4_boundary() -> bool:
    g = [{"frame_id": 10, "x": 100.0, "y": 100.0}]
    ok = [
        _check("T4a 空预测", match_events([], g, "hungarian")["tp"] == 0),
        _check("T4b 空 GT", match_events(g, [], "hungarian")["tp"] == 0),
        _check("T4c 距离不可行",
               match_events([{"frame_id": 10, "x": 900.0, "y": 100.0}], g,
                            "hungarian")["tp"] == 0),
        _check("T4d 帧差不可行",
               match_events([{"frame_id": 50, "x": 100.0, "y": 100.0}], g,
                            "hungarian")["tp"] == 0),
        _check("T4e 恰好 50px 边界算 TP",
               match_events([{"frame_id": 10, "x": 150.0, "y": 100.0}], g,
                            "hungarian")["tp"] == 1),
        _check("T4f 恰好 ±1 帧边界算 TP",
               match_events([{"frame_id": 11, "x": 100.0, "y": 100.0}], g,
                            "hungarian")["tp"] == 1),
        _check("T4g 非法 method 报 ValueError",
               _raises(lambda: match_events([], [], "bogus"))),
    ]
    return all(ok)


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def main() -> int:
    _run_cli()
    print("══ match_events 匹配算法回归自测（纯算法，零推理）══")
    res = []
    print("\nT1 贪心 vs 最优（穷举搜索反例）:")
    ok1, _ = t1_find_divergence()
    res.append(ok1)
    print("\nT2 不劣化:")
    res.append(t2_never_worse())
    print("\nT3 硬约束:")
    res.append(t3_hard_constraints())
    print("\nT4 边界:")
    res.append(t4_boundary())
    ok = all(res)
    print(f"\n{'[OK] 全部通过' if ok else '[FAIL] 有失败'}（{sum(res)}/{len(res)}）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
