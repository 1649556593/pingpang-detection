"""C 层候选规则集合（供 c_replay.py sweep 调用）。

设计依据（实测，见 A_tools/out/c_probe.json 与 fn_diag.json）
------------------------------------------------------------
官方规则用「y 的局部极大 + 下落≥2px + 上升≥1px」判定触台，但在 31 个漏检点上：
  y 的局部极大落在 GT 帧上的只有 19.4%（6/31）
  —— 因为 0°/90° 视角下球朝镜头飞，"撞台"在图像 y 上**不一定反转**。

真正在 GT 帧上稳定出现的信号是 **y 速度的突然拐折**：
    撞台前球在图像里近乎"停住"（|dy|≈0），撞台后 dy 突然变大。
记 kink[j] = v_after - v_before（单位 px/帧/帧），则触台处 **kink 明显为负**。
而球的飞行最高点（y 的极小）处 kink 为正 ⇒ 天然被排除。

所以候选规则统一写成：**kink <= -K**，再用同一套官方时序（每帧重扫 + MIN_GAP）发射。
这样对比才公平：只换了"判据"，没换"发射时序"。
"""

from __future__ import annotations

CONF_TH = 0.75
MIN_GAP = 10


def run_rule(recs: list[dict], is_candidate, lookahead: int = 2,
             min_gap: int = MIN_GAP, conf_th: float = CONF_TH,
             frame_offset: int = -1) -> list[dict]:
    """通用发射引擎：复刻 solution.py 的 process_frame/finish_video 时序。

    is_candidate(traj, j) -> bool 决定 traj[j] 是否是触台候选；
    发射、MIN_GAP、last_emit、frame_id 偏移全部与官方一致。
    """
    traj: list[tuple[int, float, float, float]] = []
    out: list[dict] = []
    shift = frame_offset          # 官方是 -1（补偿 ch1 中间帧带来的 1 帧滞后）
    last_emit = -10_000

    def emit(need_future: int) -> None:
        nonlocal last_emit
        for j in range(1, len(traj) - need_future):
            fid, x, y, _c = traj[j]
            if fid - last_emit < min_gap:
                continue
            if is_candidate(traj, j):
                out.append({"frame_id": max(0, fid + shift), "x": x, "y": y, "fid": fid})
                last_emit = fid

    for r in recs:
        if not r.get("none") and float(r.get("conf", 0.0)) >= conf_th:
            traj.append((int(r["fid"]), float(r["x"]), float(r["y"]), float(r["conf"])))
        emit(lookahead)
    emit(max(1, lookahead - 1))
    return out


# ── 判据工具 ────────────────────────────────────────────────────────────────

def _v(traj, j, k) -> float:
    """从 traj[j] 指向 traj[k] 的平均速度（px/帧）。"""
    t0, t1 = traj[j][0], traj[k][0]
    dy = traj[k][2] - traj[j][2]
    return dy / (t1 - t0) if t1 != t0 else 0.0


def kink(traj, j) -> float:
    """y 速度的拐折量 v_after - v_before（负 = 由"缓慢/静止"突然变快）。"""
    return _v(traj, j, j + 1) - _v(traj, j - 1, j)


def _slope(traj, idx: list[int]):
    """对给定索引上的 (fid, y) 做最小二乘拟合，返回斜率 px/帧。"""
    if len(idx) < 2:
        return None
    ts = [traj[k][0] for k in idx]
    ys = [traj[k][2] for k in idx]
    n = len(ts)
    mt = sum(ts) / n
    my = sum(ys) / n
    den = sum((t - mt) ** 2 for t in ts)
    if den == 0:
        return None
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / den


def kink_fit(traj, j, span: int = 2) -> float:
    """对检测缺口更稳健的拐折量：用前/后各 span 个点的**拟合斜率**作差。

    动机（实测）：缓存里约 20~30% 的帧没有检测点，相邻轨迹点可能隔 5~7 帧。
    单点差分 v=(y[k]-y[k-1])/(t[k]-t[k-1]) 在这种情况下会把 7 帧的平均速度
    当成"瞬时速度"，把真实拐点稀释掉（例如 v000028 帧 35 就是这样漏掉的）。
    改用最小二乘斜率可显著降低这种稀释。
    """
    lo = list(range(max(0, j - span), j))
    hi = list(range(j + 1, min(len(traj), j + 1 + span)))
    sb, sa = _slope(traj, lo), _slope(traj, hi)
    if sb is None or sa is None:                 # 点太少就退回单点差分
        return kink(traj, j)
    return sa - sb


def make_kink_fit_rule(k: float, span: int = 2):
    return lambda traj, j: (j >= 1 and j + 1 < len(traj)
                            and kink_fit(traj, j, span) <= -k)


def make_kink_rule(k: float, require_rise: float = 0.0):
    """候选 = 拐折幅度 kink <= -k（可选再加"后面确实上升或加速"约束）。"""
    def is_cand(traj, j) -> bool:
        if kink(traj, j) > -k:
            return False
        if require_rise > 0.0:
            # 撞台后 y 相对撞台点至少变化 require_rise（向下继续或向上反转都算）
            if abs(traj[j + 1][2] - traj[j][2]) < require_rise:
                return False
        return True
    return is_cand


def make_peak_plus_kink_rule(k: float, rise: float = 1.0):
    """混合：y 的局部极大（放宽 fall 门限）+ 拐折判据，二选一。"""
    def is_cand(traj, j) -> bool:
        y, prev_y, next_y = traj[j][2], traj[j - 1][2], traj[j + 1][2]
        peak_ok = (y >= prev_y and y >= next_y and (y - next_y) >= rise)
        return peak_ok or (kink(traj, j) <= -k)
    return is_cand


def make_official_rule(fall: float = 2.0, rise: float = 1.0):
    """官方判据（照抄），用于在同一个引擎里做对照。"""
    def is_cand(traj, j) -> bool:
        y, prev_y, next_y = traj[j][2], traj[j - 1][2], traj[j + 1][2]
        return (y > prev_y and y >= next_y
                and (y - prev_y) >= fall and (y - next_y) >= rise)
    return is_cand


def make_union_rule(k: float, fall: float = 2.0, rise: float = 1.0):
    """并集：官方峰值判据 **或** kink 判据。

    为什么必须用并集而不是替换（实测）：kink 单独替换官方规则时，
    基线 108 条预测里有 27 条不再出现，其中 21 条落在该校视频 GT 取值范围附近
    ⇒ 大概率是丢掉了真实命中（Recall 会掉）。并集保住官方已拿到的点，
    只用 kink 去补它漏掉的点。
    """
    off = make_official_rule(fall, rise)
    kin = make_kink_rule(k)
    def is_cand(traj, j) -> bool:
        return off(traj, j) or kin(traj, j)
    return is_cand


def run_merge(recs: list[dict], k: float, merge_dt: int = 2, merge_dist: float = 40.0,
              base_rule=None, gap_to_base: int = 0, extra_offset: int = -1,
              kink_rule=None) -> list[dict]:
    """两遍合并：**官方规则原样输出**，再把 kink 判据新发现的点补进去。

    为什么这么做（两个硬理由）：
      1) 若让两个判据在同一次扫描里互相抢 last_emit，官方原有的点会被挤掉
         （实测丢 17~26 条，其中 21 条落在 GT 范围内 ⇒ 会掉 Recall）；
      2) 官方预测集合是新预测集合的**子集**时，一对一匹配的 TP 数**不可能减少**
         （匹配是最大基数匹配，超集的最优解不会更差）⇒ 只会增加 TP 或 FP，绝不掉分。
    所以"只做增量补充"在数学上是安全的选择。
    """
    base = base_rule or make_official_rule()
    kept = run_rule(recs, base)                       # 官方：frame_offset 固定 -1
    # 补出来的点单独用 extra_offset：kink 是"中心对称"判据，
    # 最优帧号未必与官方（局部极大）相同，需要单独标定。
    extra = run_rule(recs, kink_rule or make_kink_rule(k), frame_offset=extra_offset)
    out = list(kept)
    for e in extra:
        # 与已有事件太近（同一次触台）就不补
        dup = any(abs(e["frame_id"] - o["frame_id"]) <= merge_dt
                  and ((e["x"] - o["x"]) ** 2 + (e["y"] - o["y"]) ** 2) ** 0.5 <= merge_dist
                  for o in out)
        # 可选：与官方已报的落点强制拉开最小帧间隔（防止"同一次触台报两条"）
        if not dup and gap_to_base > 0:
            dup = any(abs(e["frame_id"] - o["frame_id"]) < gap_to_base for o in kept)
        if not dup:
            out.append(e)
    out.sort(key=lambda e: e["frame_id"])
    return out


def run_merge_v2(recs: list[dict], k: float, merge_dt: int = 1, merge_dist: float = 50.0,
                 extra_min_gap: int = 10, pick: str = "first",
                 extra_offset: int = -1, theta: float = 3.0) -> list[dict]:
    """v2：把"先到先得"改成"候选成簇后再挑"。

    动机（实测，见 docs §11）：剩余漏检里有 4 个是**同一物理事件产生两个相邻的
    kink 候选**，先到的那个被发射、后到的被 `extra_min_gap` 挤掉；而先到的那个
    位置误差往往更大（球速快时 x 每帧能走 100+ px）。

    pick="first"      : 与 v1 相同（按帧序先到先得）
    pick="strongest"  : 先把帧距 <= theta 的候选聚成一簇，簇内取 |kink| 最大者
    """
    base = make_official_rule()
    kept = run_rule(recs, base)
    # 收集所有 kink 候选（不做 min_gap 过滤）
    cands = []
    traj: list[tuple[int, float, float, float]] = []
    for r in recs:
        if not r.get("none") and float(r.get("conf", 0.0)) >= CONF_TH:
            traj.append((int(r["fid"]), float(r["x"]), float(r["y"]), float(r["conf"])))
    for j in range(1, len(traj) - 1):
        kv = kink(traj, j)
        if kv <= -k:
            cands.append({"fid": traj[j][0], "x": traj[j][1], "y": traj[j][2], "kink": kv})

    if pick == "strongest":
        # 按帧聚簇：帧距 <= theta 视作同一个物理事件
        cands.sort(key=lambda c: c["fid"])
        clusters: list[list[dict]] = []
        for c in cands:
            if clusters and c["fid"] - clusters[-1][-1]["fid"] <= theta:
                clusters[-1].append(c)
            else:
                clusters.append([c])
        # 簇内取 |kink| 最大；平手取帧号靠后的（更靠近球落到台面的那一下）
        picked = [max(cl, key=lambda c: (abs(c["kink"]), c["fid"])) for cl in clusters]
    else:
        picked = cands

    out = list(kept)
    taken = [(float(_g(e, "frame_id")), float(_g(e, "x")), float(_g(e, "y"))) for e in out]
    last_hit = -10_000
    for c in picked:
        fid = c["fid"]
        if fid - last_hit < extra_min_gap:
            continue
        last_hit = fid
        out_fid = max(0, fid + extra_offset)
        if any(abs(out_fid - f) <= merge_dt
               and ((c["x"] - px) ** 2 + (c["y"] - py) ** 2) ** 0.5 <= merge_dist
               for f, px, py in taken):
            continue
        ev = {"frame_id": out_fid, "x": c["x"], "y": c["y"], "fid": fid}
        out.append(ev)
        taken.append((float(out_fid), float(c["x"]), float(c["y"])))
    out.sort(key=lambda e: e["frame_id"])
    return out


def _g(obj, key):
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


# ── 参与 sweep 的规则表 ─────────────────────────────────────────────────────

RULES = {
    "official(基线)": lambda recs, head: run_rule(recs, make_official_rule()),
    "补丁 K=4": lambda recs, head: run_merge(recs, 4.0),
    "补丁 K=6": lambda recs, head: run_merge(recs, 6.0),
    "补丁 K=8": lambda recs, head: run_merge(recs, 8.0),
    "补丁 K=10": lambda recs, head: run_merge(recs, 10.0),
    "补丁 K=12": lambda recs, head: run_merge(recs, 12.0),
    "补丁 K=16": lambda recs, head: run_merge(recs, 16.0),
    "补丁 K=20": lambda recs, head: run_merge(recs, 20.0),
    "补丁 K=24": lambda recs, head: run_merge(recs, 24.0),
    "补丁 K=28": lambda recs, head: run_merge(recs, 28.0),
    "补丁 K=32": lambda recs, head: run_merge(recs, 32.0),
    "补丁 K=40": lambda recs, head: run_merge(recs, 40.0),
}
