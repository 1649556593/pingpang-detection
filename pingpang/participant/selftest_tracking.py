"""离线自测：用合成弹道喂 tracking.py，检查它是否避开了该避开的坑。

不需要 GPU / 模型 / 网络，纯标准库。
用法：python selftest_tracking.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 与 tracking.py 同目录即可导入；不依赖任何绝对路径（clone 后随处能跑）
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tracking import (TrajectoryBuilder, classify_bounce_miss,  # noqa: E402
                      filter_candidates, kink_value, x_residual)

CONTACTS = [20, 60, 100]
SEGS = [(-20, 20), (20, 60), (60, 100), (100, 140)]
N = 140
Y_TOP, DEPTH = 500.0, 200.0


def ball_y(t: int) -> float:
    for s, e in SEGS:
        if s <= t <= e:
            mid, half = (s + e) / 2.0, (e - s) / 2.0
            return Y_TOP - DEPTH * (1.0 - ((t - mid) / half) ** 2)
    return Y_TOP


def ball_x(t: int) -> float:
    return 300.0 + 6.0 * t


def build(drop=(), spike_frames=(), spike_dx=300.0, cfg=None):
    tb = TrajectoryBuilder(video_id="synthetic", n_frames=N, cfg=cfg)
    for t in range(N):
        if t in drop:
            tb.add(t, None, None, 0.0)
            continue
        x = ball_x(t)
        if t in spike_frames:
            x += spike_dx
        tb.add(t, x, ball_y(t), 0.95)
    return tb.finalize()


RESULTS = []


def check(name, cond, detail):
    RESULTS.append(bool(cond))
    print(("[OK ] " if cond else "[BAD] ") + name + "  ->  " + detail)


def main() -> int:
    print("=" * 74)
    print("轨迹模块自测（B 模块）   合成弹道：触台帧 " + str(CONTACTS))
    print("=" * 74)

    r = build()
    s = r.summary()
    check("1 干净输入不产生缺口/跳点",
          s["observed"] == N and s["gaps"] == 0 and s["rejected_spikes"] == 0
          and s["segments"] == 1,
          "observed=%d gaps=%d rejected=%d segments=%d"
          % (s["observed"], s["gaps"], s["rejected_spikes"], s["segments"]))

    r = build(drop=(30, 31, 32))
    s = r.summary()
    g = r.gaps[0] if r.gaps else None
    check("2 普通缺口被线性插值补上",
          s["interp"] == 3 and s["segments"] == 1 and g is not None
          and g.filled and not g.possible_bounce,
          "interp=%d segments=%d 缺口%d->%d 已补=%s 可能触台=%s"
          % (s["interp"], s["segments"], g.prev_frame, g.next_frame,
             g.filled, g.possible_bounce))

    r = build(drop=(58, 59, 60, 61))
    s = r.summary()
    g = r.gaps[0] if r.gaps else None
    check("3 跨触台的缺口不插值（保住拐点）",
          g is not None and g.possible_bounce and not g.filled
          and s["interp"] == 0 and s["segments"] == 2,
          "已补=%s 可能触台=%s interp=%d segments=%d"
          % (g.filled, g.possible_bounce, s["interp"], s["segments"]))

    r = build(spike_frames=(45,), cfg={"spike_tol": 10.0})
    s = r.summary()
    hit = [x for x in r.rejected if x["frame_id"] == 45]
    check("4 横向跳点被剔除",
          len(hit) == 1 and s["observed"] == N - 1,
          "rejected=%d (frame=%s) observed=%d"
          % (s["rejected_spikes"], hit[0]["frame_id"] if hit else "-",
             s["observed"]))

    r = build(cfg={"spike_tol": 10.0})
    s = r.summary()
    check("5 真触台峰不被误杀（最关键）",
          s["rejected_spikes"] == 0 and s["observed"] == N,
          "rejected=%d observed=%d" % (s["rejected_spikes"], s["observed"]))

    # 6) 候选点体检：x 跳变造成的假峰要被剔除。
    #    注意：这里直接构造"原始检测点"（假峰还在）——因为真实管线里
    #    filter_candidates 面对的正是原始点集，而不是轨迹处理后的点集。
    pts = {t: (ball_x(t) + (300.0 if t == 40 else 0.0), ball_y(t), 0.95)
           for t in range(N)}
    r40 = x_residual(pts, 40)
    r60 = x_residual(pts, 60)
    kept = filter_candidates([(40, 1.0), (60, 1.0)], pts)
    check("6 x 跳变的假峰被过滤剔除",
          r40 is not None and r40 > 90 and kept == [(60, 1.0)],
          "x偏离@40=%.1f  x偏离@60=%.1f  保留=%s"
          % (r40 if r40 is not None else -1, r60 if r60 is not None else -1, kept))

    # 7) 候选点体检：真触台的候选不能被误杀
    tb = TrajectoryBuilder(video_id="synthetic", n_frames=N)
    for t in range(N):
        tb.add(t, ball_x(t), ball_y(t), 0.95)
    pts = {p.frame: (p.x, p.y, p.conf) for p in tb.finalize().points}
    kept = [c for c in [(20, 1.0), (60, 1.0), (100, 1.0)]
            if filter_candidates([c], pts) == [c]]
    check("7 真触台候选不被误杀",
          kept == [(20, 1.0), (60, 1.0), (100, 1.0)],
          "全部保留=%s" % (kept,))

    # 8) 镜头切换保护：持续平移要切断分段，不能把切换前后当成同一条轨迹
    tb = TrajectoryBuilder(video_id="synthetic", n_frames=N)
    for t in range(N):
        x = ball_x(t)
        if t >= 70:
            x += 400.0 + (t - 70) * 120.0        # 位置持续平移（不是跳一下又回来）
        tb.add(t, x, ball_y(t), 0.95)
    res = tb.finalize()
    segs = len(res.segments())
    cuts = [g for g in res.gaps if "镜头切换" in g.reason]
    check("8 疑似镜头切换被切断分段",
          segs >= 2 and len(cuts) >= 1,
          "段数=%d  切换处=%d  (%s)"
          % (segs, len(cuts), cuts[0].reason if cuts else "-"))

    # 9) 触台拐折量：触台（图像 y 先增后减）⇒ 强负拐折；飞行最高点 ⇒ 正拐折
    traj_bounce = [(t, 0.0,
                    300.0 + 8.0 * t if t <= 5 else 340.0 - 8.0 * (t - 5), 0.9)
                   for t in range(10)]
    traj_apex = [(t, 0.0, 400.0 + 0.5 * (t - 5) ** 2, 0.9) for t in range(10)]
    k_b = kink_value(traj_bounce, 5)
    k_a = kink_value(traj_apex, 5)
    check("9 拐折量符号正确（触台=负 / 最高点=正）",
          k_b is not None and k_b < -12 and k_a is not None and k_a > 0,
          "触台拐折=%.1f  最高点拐折=%.1f" % (k_b, k_a))

    # 10) 漏检成因分类：触台帧有洞 → HOLE_AT_BOUNCE；飞行最高点 → WRONG_SIGN_KINK
    c_hole = classify_bounce_miss(traj_bounce, 99, "45度")      # 没有 fid=100 的点
    c_apex = classify_bounce_miss(traj_apex, 5, "45度")         # 拐折为正
    check("10 漏检成因分类器可用",
          c_hole["cause"] == "HOLE_AT_BOUNCE"
          and c_apex["cause"] == "WRONG_SIGN_KINK",
          "洞=%s  拐折=%s" % (c_hole["cause"], c_apex["cause"]))

    print("=" * 74)
    ok = all(RESULTS)
    print("RESULT: " + ("PASS  全部通过" if ok else "FAIL  有未通过项"))
    print("=" * 74)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
