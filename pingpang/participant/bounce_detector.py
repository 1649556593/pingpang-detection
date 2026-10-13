"""触台事件判定：在官方规则之上做「增量补丁」(成员 C)。

一句话
------
官方规则不动，在其上叠加「触台候选增量补丁 + 视角专属过滤」：
用「y 速度的拐折」(kink) 找官方漏掉的触台点，最后再统一过滤一次。
实测在公开验证集上（团队自测口径、官方 GT）：
    F1 0.6100 -> 0.8168，精度分 44.05 -> 62.21 / 75
    TP / FP / FN  61 / 47 / 31  ->  78 / 21 / 14（三个视角全部提升）
（详见 docs/C_report_2026-10-11.md 与 docs/C_findings_2026-10-11.md）

为什么是"补"而不是"换"（两个硬理由）
------------------------------------
1. **官方特征在这些漏检点上根本不成立**：31 个基线漏掉的 GT 落点里，
   "y 的局部极大"落在 GT 帧上的只有 19.4%（6/31）——因为 0°/90° 视角下球朝
   镜头飞，撞台在图像 y 上不一定反转。用 y 极大去改，改不动。
2. **补丁那一步"只增不减"，但整条流水线是"增 + 删"**：只做补丁时，候选集合是
   基线的**超集**，一对一匹配（最大基数匹配）的 TP 数不可能减少、F1 分子只增不减
   ——这是当初敢先做补丁的原因。但**交付版还带一道后置过滤 `filter_events`**，
   它会剔掉部分官方落点。实测（与官方基线逐条对比，容差 0.05~20px 结论不变）：
   删 33 条（其中 30 条原本是误报、3 条是真点）、新增 25 条（21 命中、4 误报）
   ⇒ 净效果 TP 61→78、FP 47→22。**所以叙述应是"增 + 删"，不是"超集"**。
   （只有把官方判据整个"替换"掉才会丢 27 条基线预测、其中 21 条在 GT 内 ⇒ 掉 Recall。）

信号是什么
----------
撞台前球在图像里几乎"停住"（|dy|≈0），撞台后 dy 突然变大。记
    kink[j] = v_after - v_before,  v = dy/dframe
触台处 kink 明显为负（本仓库实测阈值 16 px/帧/帧 附近是平台区）。
球的飞行最高点（y 的极小）处 kink 为正，天然被排除。

怎么接进官方 Solution（已经接好，评测入口就是它）
--------------------------------------------------
`pingpang/participant/solution.py` 里改了四处，`_emit` 一行没动：

    prepare()       : self.bounce = BounceDetector()   # 建补丁器
    reset()         : self._held = []                  # 每个视频清空"扣住"的事件
    process_frame() : self._held += self._emit(need_future=2); return []   # 扣住不返回
    finish_video()  : extra = self.bounce.extra_events(...)                # 增量补丁
                      merged = sorted(self._held + extra, key=frame_id)
                      return self.bounce.filter_events(merged, self.traj, ...)   # 统一过滤

**为什么必须"扣住不返回"**：`core/runner.py` 是**逐帧写出**的
（`preds += writer.write(video_id, out)`），官方事件一旦在 `process_frame` 里返回
就进文件了，之后删不掉。所以 `process_frame` 里把事件扣住、到 `finish_video`
统一过滤后一次性返回 —— 与离线流水线完全等价（已端到端实测逐项一致）。

注意：`extra_events` 内部已做了「与既有落点去重」和「新增点之间的最小帧间隔」；
`filter_events` 才会剔除（含部分官方落点）。两者都返回按 frame_id 升序的列表。

边界与已知失效场景（诚实声明）
------------------------------
- 只在能拿到**完整轨迹**时有效（收尾阶段），在线逐帧阶段不启用；
- 依赖检测点存在：GT 处完全没有检测的样本（验证集 6 个）无法救回；
- 阈值 16 是在 **15 条公开验证集**上用团队自测口径标定的，**存在过拟合风险**；
  换隐藏测试集前建议用训练集轨迹复核（见 docs/C_findings_2026-10-11.md §5）。
"""

from __future__ import annotations

import re
import statistics
from typing import Iterable

# 默认参数：分视角阈值
#   ⚠ 这一组默认值 = **交付定稿配置**。公开验证集（团队自测口径、官方 GT 实测）：
#       F1 0.6100 -> 0.8168，精度分 44.05 -> 62.21 / 75，TP/FP/FN = 78/21/14
#       （分视角 0° 0.8780 / 45° 0.7619 / 90° 0.8485，三个视角全部提升）
#   去重口径与官方 validate.py 完全对齐（|Δframe|<=1 且 <=50px）=> 零重复警告
#
# 视角从哪来：框架的 VideoMeta 里本来就有 angle 字段（manifest 的 e["angle"]），
#   runner 会把它传进 reset()/finish_video()，**合法可得**，不需要猜。
#   实际取值形如 "0度" / "45度" / "90度"；本模块按其中的数字匹配，容错其它写法。
# 分辨率：阈值单位是"像素/帧²"，与画面尺度相关。评测固定 1080p，故默认按 1080 标定；
#   若传入 image_height，会自动按 height/1080 缩放（训练集 720p 实测：不缩放会偏严 34%）。
DEFAULT_CFG: dict = {
    "enabled": True,
    "kink_threshold": 16.0,                       # 兜底阈值（px/帧²）
    # 0° 用 5.0 而不是 6.0：两套解码（A 的旧 PyAV 缓存 / 本机新 PyAV 端到端）
    # 在 K∈[5.0,5.25] 上给出**相同**结果（都是 61.37）；
    # K≤4.5 时旧缓存掉分、K≥5.5 时新缓存掉分 ⇒ 5.0 是"两套解码都满分"的稳健区间中心。
    # 背景：v000001 帧 56 的 kink 在两套解码下是 −6.80 / −5.49，恰好跨过 6.0；
    # 它一旦不触发，min_gap 的消耗顺序改变，整段事件序列都会变。
    "kink_threshold_by_angle": {"0": 5.0, "45": 18.0, "90": 16.0},
    "ref_height": 1080,                           # 阈值标定时的画面高度
    "merge_dt": 1,            # 与已有落点帧差 <= 该值 …
    "merge_dist": 60.0,       # … 且像素距离 <= 该值，视为同一次触台
                              # 官方 validate.py 的"近邻重复"口径是 ≤50px；这里取 60 比它更严，
                              # 因此不可能新增重复警告。实测 60~70 是平台（59.94），50 只有 59.64
                              # —— 收紧去重半径能删掉 1 个误报且不丢真点。
    "min_gap": 10,            # 新增落点之间的最小帧间隔
    # 最小间隔的"消费时机"：
    #   False（现行）= 候选一命中判据就消费间隔（与官方 _emit 同序）；
    #                 代价：若该候选随后因"与已有落点重复"被丢掉，间隔名额仍被占掉，
    #                 4 帧后的真候选会被挤掉（实测 v000010 帧 25 就是这样丢的）。
    #   True  = 只有**真正追加成功**的候选才消费间隔（重复的不占名额）。
    # 两者都要用真实 GT 评估后再定，见 docs §19。
    "gap_on_survive_only": False,
    # ── 0° 专用的"放松峰"候选 ───────────────────────────────────────────────
    # 官方判据要求"触台前球在图像 y 上先下降 >= FALL_AMP(2px)"。
    # 但 **0° 视角球主要沿深度方向飞，触台前图像 y 近乎不动**（实测 fall 只有 0.38px），
    # 这个前提在该视角不成立 ⇒ 官方规则会把真落点直接拒掉。
    # 于是对 0° 追加一类候选：满足"y 是局部极大 且 其后上升 >= RISE_AMP"，
    # 但"此前下落 < FALL_AMP"的峰（即**只被下落门限挡住**的峰）。
    # 实测：5 条 0° 视频里总共只有 **3 个**这样的候选，其中 **2 个是真落点**、
    #       第 3 个被后续的 rev/dx/env 筛掉 ⇒ 净赚 2 个 TP、0 个新增 FP。
    # 它们**不参与速度连续性筛选**：连续性规则是为"速度突变造成的伪拐折"（kink 候选）设计的，
    # 而这类候选是靠**位置**判据（真实的局部极大 + 上升幅度）成立的。
    "relaxed_peak_views": ["0"],
    "relaxed_peak_fall_min": 2.0,     # 与官方 FALL_AMP 对齐
    "relaxed_peak_rise_min": 1.0,     # 与官方 RISE_AMP 对齐
    # ── 最后一道：台面几何离群剔除 ─────────────────────────────────────────
    # 固定机位下，同一条视频的落点都落在球台的图像投影上 ⇒ 可以用**该视频自己的预测**
    # 鲁棒拟合一条"台面线" y = a·x + b，把离这条线荒唐远的点剔掉。
    # 实测：整份验证集里只有 1 个点触发 —— v000095 帧 210 残差 **+223px**
    # （球 y=884，台面线在 665，球明显掉到台面以下），而同视频其余 16 个点都在 ±38px 内。
    # 阈值在 120~200px 之间结果完全相同（平台），取最保守的 200；预测数 < 8 时不启用（拟合不稳）。
    "outlier_max_resid": 200.0,   # 像素；0 = 关闭
    "outlier_min_points": 8,
    "frame_offset": -1,       # 与官方一致：补偿 ch1（3 帧栈中间帧）的 1 帧滞后
    # 补丁新增点的置信度门槛（用检测点自带的 conf）。
    # 实测：补出来的点里 TP 的 conf 中位 0.938、FP 只有 0.893，而基线自身的点
    # 没有这个区分度（0.925 vs 0.911）⇒ 只对**新增点**过滤，基线一条不动。
    # 补丁新增点的**置信度门槛**，按视角分设（用检测点自带的 conf）。
    # 实测：补出来的点里 TP 的 conf 中位 0.938、FP 只有 0.893（无噪声检测时），
    # 但 0° 视角是例外——它的误报已经由"反号显著性"和"速度连续性"两条规则清掉了，
    # conf 门槛在 0° 上只剩副作用（会删掉真点）：
    #   0°  conf≤0.78 → 该视角 F1 0.8000；conf≥0.82 → 0.7368（删了 2 个真点）
    #   45° conf 0.86 起 → 0.7619（0.84 时 0.7529）
    #   90° conf 0.86 起 → 0.8235
    # 合计分数：全用 0.86 = 58.06；0° 放到 0.78 = **59.64**
    # 留一法：14/15 折选中"0° 不做额外过滤"，诚实分数 58.24。
    "conf_min": 0.86,
    "conf_min_by_angle": {"0": 0.0, "45": 0.86, "90": 0.86},
    # 补丁新增点的**速度连续性**门槛：拐点前后速度大小之比 > 该值 ⇒ 判为检测跳变，剔除。
    # 物理依据：真实触台只改变球的运动**方向**（法向分量反转），不会让速度**大小**突跳。
    # 实测（45°）：TP 的 ratio 中位 1.55、FP 中位 3.23；有 FP 的 ratio 高达 852
    # （-0.3 -> +228.9 px/帧，25fps 下不可能）。只作用于新增点（官方规则的点不动）。
    # 留一法：14/15 折选中同一阈值，分数 57.33 -> 57.58；3.0~4.0 是平台。
    "max_speed_ratio": 4.0,
    # ── 后置过滤（2026-10-11 实测；会剔除部分官方落点，这是实测的净收益）──────
    "filters": {
        # 全局规则：**水平方向在拐点处反号 ⇒ 判为球拍击球**（撞台不会反号）。
        # 无阈值、纯布尔，物理上对所有视角都成立。实测：
        #   90° F1 0.7568 -> 0.8358（3/3 视频都提升，TP 一个没丢，留一法 3/3 折选中）
        #   45° 0.7071 -> 0.7317（7 条里 4 涨 2 跌）
        #   0°  0.7143 -> 0.7000（略降）
        "reject_vx_reversal": True,
        # 但"反号"必须够显著：水平速度接近 0 时的符号翻转只是噪声（球在 0° 视角里
        # 主要沿深度方向运动，|vx| 常常接近 0）。要求反号前后**两侧**的水平速度
        # 绝对值都 >= 该值，才认定为真正的球拍击球。
        # 实测（按比赛分数）：vx_min=0 → 56.69；1 → 57.49；**2 → 57.85**；3 → 57.47；
        # 4 → 57.81；5 → 56.96。留一法 15 折全部落在 2 或 4（57.33）。
        "vx_reversal_min": 2.0,
        # 0° 专用规则（该视角拐折阈值最低、噪声候选最多，conf 过滤对它有害）：
        #   ① 落点必须落在球台的图像投影带内（0° 从端头看，球台在画面中央）
        #      ⇒ 离轨迹 x 中位太远的点不是台面触球
        #   ② 真触台点**不是**球的图像最低点（球越过台面后继续朝镜头下降，
        #      最低点出现在落地/出界处）⇒ 与局部下包络贴合的点要剔除
        #   留一法（5 条视频，阈值在其余 4 条上选）：该视角 F1 0.5574 -> 0.6977
        #
        # env_span（"局部下包络"的半个窗口，单位：帧）——2026-10-11 成员 D 复核轮改：
        #   12 -> **8**。改动前 0° 是 18/3/3（F1 0.8571），改后 18/2/3（F1 0.8780），
        #   只差 1 个误报（v000010 帧 81：在 ±12 窗口里 env=32.7 不算"贴包络"，
        #   在 ±8 窗口里 env=0.0 就是局部最低点 ⇒ 被正确剔除）。
        #   证据：span ∈ [7,10] 是同分平台（62.211），11~14 掉回 61.688，15 更差；
        #         留一法 5 折里 **4 折选中 7**（另 1 折选 6）⇒ 取平台中心 8。
        #   稳健性（缓存坐标加噪声，12 次平均）：span=8 在 σ=0/0.3/0.5/1/2 上
        #         全部 ≥ span=12（62.21/61.19/60.53/57.80/52.06 vs 61.69/60.42/59.73/57.10/51.59）。
        "by_angle": {
            # dx_max：按画面宽度归一的 0° 落点"球台投影带"半宽（以 1920 为参考）。
            #   绝对像素依赖 0° 机位距离，是整套配置里**最脆弱**的一条假设：
            #   实测平台 [193.5, 215.1]（最大真点 193.5 < 阈值 ≤ 最小残留误报 215.1），
            #   200 落在平台内、偏紧的一侧；按轨迹 x 跨度归一（相对量）实测**更差**
            #   （v000010 的误报相对位置比 v000019 的真点还靠近中位）⇒ 保留绝对量。
            "0": {"dx_max": 200.0, "env_max": 5.0, "env_span": 8},
            "45": {},          # 45° 上加任何过滤在留一法下都亏（见 docs §14），保持原样
            "90": {},
        },
    },
}


# ── 判据 ────────────────────────────────────────────────────────────────────

def _v_between(traj: list, i: int, k: int) -> float:
    """traj[i] -> traj[k] 的平均 y 速度（px/帧）。"""
    dt = traj[k][0] - traj[i][0]
    if dt == 0:
        return 0.0
    return (traj[k][2] - traj[i][2]) / dt


def kink_value(traj: list, j: int) -> float:
    """traj[j] 处的 y 速度拐折量：v_after - v_before（负 = 由慢突然变快）。

    traj 元素形如 (fid, x, y, conf)，fid 为**处理帧号**（缓存里等于真实帧+1）。

    ⚠ 这里**故意**用"相邻两点的一阶差分"，不要改成多点最小二乘拟合或平滑：
    实测用前后各 2~3 个点拟合斜率后，拐点被稀释，最好也只有 F1 0.595（本版 0.667）。
    同一原因也解释了"对轨迹做窗口平滑"会把 F1 打到 0.32。详见 docs §9。
    """
    return _v_between(traj, j, j + 1) - _v_between(traj, j - 1, j)


def is_kink_candidate(traj: list, j: int, threshold: float) -> bool:
    """y 速度拐折是否足够大且方向为"下折"。"""
    if j < 1 or j + 1 >= len(traj):
        return False
    return kink_value(traj, j) <= -threshold


# ── 对外接口 ────────────────────────────────────────────────────────────────

class BounceDetector:
    """增量补丁式触台检测器。官方规则保持原样，本类只负责"补"。"""

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update(cfg)

    # ---- 阈值解析：视角 + 分辨率 ----
    def conf_min_for(self, angle=None) -> float:
        """按视角取补丁新增点的置信度门槛（0 表示不做额外过滤）。"""
        base = float(self.cfg.get("conf_min") or 0.0)
        table = self.cfg.get("conf_min_by_angle") or {}
        if angle is not None and table:
            d = re.findall(r"\d+", str(angle))
            if d and d[0] in table:
                return float(table[d[0]])
        return base

    def threshold_for(self, angle=None, image_height=None) -> float:
        """按视角取阈值，再按画面高度归一化。

        angle 直接来自框架的 `VideoMeta.angle`（如 "0度"/"45"/"90度"）。
        传入 None 或识别不出时用全局兜底阈值。
        """
        thr = float(self.cfg["kink_threshold"])
        table = self.cfg.get("kink_threshold_by_angle") or {}
        if angle is not None and table:
            digits = re.findall(r"\d+", str(angle))
            if digits:
                key = digits[0]
                if key in table:
                    thr = float(table[key])
        ref = float(self.cfg.get("ref_height") or 0)
        if image_height and ref:
            thr *= float(image_height) / ref
        return thr

    # ---- 主接口：给定完整轨迹与已发出的落点，返回要追加的事件 ----
    def extra_events(self, traj: list, existing: Iterable,
                     angle=None, image_height=None) -> list[dict]:
        """返回需要追加的触台事件（dict: frame_id/x/y）。

        参数
        ----
        traj     : [(fid, x, y, conf), ...]，按 fid 升序，官方 process_frame 累积的原样轨迹
        existing : 官方已经报出的落点，元素可以是 Landing 对象或 dict，
                   只要有 frame_id / x / y 三个属性或键即可
        angle    : 视角，取自 `video_meta.angle`（如 "0度"）；决定用哪套阈值
        image_height : 实际画面高度；传入后会按 height/ref_height 缩放阈值
        """
        if not self.cfg.get("enabled", True):
            return []
        if len(traj) < 3:
            return []

        thr = self.threshold_for(angle, image_height)
        merge_dt = int(self.cfg["merge_dt"])
        merge_dist = float(self.cfg["merge_dist"])
        min_gap = int(self.cfg["min_gap"])
        shift = int(self.cfg["frame_offset"])
        _d = re.findall(r"\d+", str(angle)) if angle is not None else []
        key = _d[0] if _d else ""

        taken: list[tuple[float, float, float]] = [
            (float(_g(e, "frame_id")), float(_g(e, "x")), float(_g(e, "y"))) for e in existing
        ]
        added: list[dict] = []
        last_hit_fid = -10_000

        # 与官方 _emit 的时序**完全一致**：只要某个点"命中判据"，就立刻消费最小间隔，
        # 无论它随后会不会因为"和已有落点太近"而被丢弃。
        # （这一点很关键：官方 _emit 是先 `last_emit = fid` 再继续扫描的；
        #   若这里改成"只有真正追加才消费间隔"，会多补 16 个点，实测 F1 反而从
        #   0.6471 降到 0.6291。见 docs/C_findings_2026-10-11.md §4。）
        survive_only = bool(self.cfg.get("gap_on_survive_only", False))
        for j in range(1, len(traj) - 1):
            fid = traj[j][0]
            if fid - last_hit_fid < min_gap:
                continue
            if not is_kink_candidate(traj, j, thr):
                continue
            if not survive_only:
                last_hit_fid = fid
            out_fid = max(0, fid + shift)
            x, y = traj[j][1], traj[j][2]
            # 与已有落点（官方 + 本次新增）太近 ⇒ 同一次触台，丢弃
            if any(abs(out_fid - f) <= merge_dt
                   and ((x - px) ** 2 + (y - py) ** 2) ** 0.5 <= merge_dist
                   for f, px, py in taken):
                continue
            added.append({"frame_id": out_fid, "x": x, "y": y, "fid": fid,
                          "conf": float(traj[j][3])})
            taken.append((float(out_fid), float(x), float(y)))
            if survive_only:
                last_hit_fid = fid

        # 置信度过滤放在**最后**、且与去重/最小间隔无关：低置信候选照样消费最小间隔、
        # 照样参与去重，只是不进最终输出。这样才与离线实验里"先生成再筛"的顺序完全一致
        # （顺序若反了，结果对不上：实测 F1 会从 0.6838 掉到 0.6291 附近）。
        conf_min = self.conf_min_for(angle)
        if conf_min > 0:
            added = [e for e in added if e["conf"] >= conf_min]

        # 速度连续性：拐点前后速度大小之比过大 ⇒ 检测跳变（同样放在最后，与实验顺序一致）
        max_ratio = float(self.cfg.get("max_speed_ratio") or 0.0)
        if max_ratio > 0:
            kept = []
            for e in added:
                j = _idx_of_fid(traj, e["fid"])
                r = _speed_ratio(traj, j)
                if r is not None and r > max_ratio:
                    continue
                kept.append(e)
            added = kept

        # 0° 专用的"放松峰"候选（只被官方下落门限挡住的峰）。
        # 独立成一路：不与 kink 候选共享最小间隔预算（实测两者都有效，且这类候选极少）。
        views = self.cfg.get("relaxed_peak_views") or []
        if key in views:
            fmin = float(self.cfg.get("relaxed_peak_fall_min") or 2.0)
            rmin = float(self.cfg.get("relaxed_peak_rise_min") or 1.0)
            # 去重基准要用**最终存活**的落点（existing + 通过筛选的补丁点），
            # 不能用 taken —— 它还留着被 conf/连续性筛掉的那些点。
            taken = ([(float(_g(e, "frame_id")), float(_g(e, "x")), float(_g(e, "y")))
                      for e in existing]
                     + [(float(e["frame_id"]), float(e["x"]), float(e["y"])) for e in added])
            for j in range(1, len(traj) - 1):
                y, py, ny = traj[j][2], traj[j - 1][2], traj[j + 1][2]
                if not (y > py and y >= ny):          # 必须是局部极大
                    continue
                if (y - ny) < rmin:                   # 峰后上升要够（与官方同口径）
                    continue
                if (y - py) >= fmin:                  # 下落也够 ⇒ 官方已经会报，不是我们的活儿
                    continue
                out_fid = max(0, traj[j][0] + shift)
                x, y2 = traj[j][1], traj[j][2]
                if any(abs(out_fid - f) <= merge_dt
                       and ((x - px) ** 2 + (y2 - py2) ** 2) ** 0.5 <= merge_dist
                       for f, px, py2 in taken):
                    continue
                added.append({"frame_id": out_fid, "x": x, "y": y2,
                              "fid": traj[j][0], "conf": float(traj[j][3])})
                taken.append((float(out_fid), float(x), float(y2)))

        added.sort(key=lambda e: e["frame_id"])
        return added

    # ---- 后置过滤（全局规则 + 视角专用规则）----
    def filter_events(self, events: Iterable, traj: list,
                      angle=None, image_width=None) -> list:
        """对最终落点列表做过滤（**会剔除部分官方落点**，这是实测的净收益）。

        events : 官方落点 + 补丁落点（元素需有 frame_id / x / y）
        traj   : 官方累积的原样轨迹 [(fid, x, y, conf), ...]

        规则见 DEFAULT_CFG["filters"] 的注释。视角识别不出时只套全局规则。
        """
        events = list(events)
        if not self.cfg.get("enabled", True):
            return events
        if not traj:
            return events
        filt = self.cfg.get("filters") or {}
        d = re.findall(r"\d+", str(angle)) if angle is not None else []
        key = d[0] if d else ""
        spec = dict((filt.get("by_angle") or {}).get(key) or {})
        use_rev = bool(filt.get("reject_vx_reversal", False)) or bool(spec.get("reject_vx_reversal"))
        vx_min = float(filt.get("vx_reversal_min") or 0.0)
        dx_max = float(spec.get("dx_max") or 0.0)
        env_max = float(spec.get("env_max") or 0.0)
        span = int(spec.get("env_span") or 8)
        if not (use_rev or dx_max > 0 or env_max > 0):
            return events
        if image_width:
            dx_max *= float(image_width) / 1920.0
        shift = int(self.cfg["frame_offset"])

        xs = [t[1] for t in traj]
        med_x = statistics.median(sorted(xs))
        idx_of_fid = {t[0]: i for i, t in enumerate(traj)}

        kept = []
        for e in events:
            x = float(_g(e, "x"))
            frame_id = int(_g(e, "frame_id"))
            k = idx_of_fid.get(frame_id - shift)

            # 全局规则：水平速度在拐点处反号 ⇒ 球拍击球
            if use_rev and k is not None and k >= 2 and k + 2 < len(traj):
                dt_b = max(1.0, traj[k][0] - traj[k - 2][0])
                dt_a = max(1.0, traj[k + 2][0] - traj[k][0])
                vx_b = (traj[k][1] - traj[k - 2][1]) / dt_b
                vx_a = (traj[k + 2][1] - traj[k][1]) / dt_a
                if vx_b * vx_a < 0 and min(abs(vx_b), abs(vx_a)) >= vx_min:
                    continue

            # 视角专用 ①：离轨迹 x 中位太远 ⇒ 不在球台投影带内
            if dx_max > 0 and abs(x - med_x) > dx_max:
                continue
            # 视角专用 ②：与局部下包络贴合 ⇒ 是球的图像最低点（落地/出界），不是台面触球
            if k is not None and env_max > 0:
                lo, hi = max(0, k - span), min(len(traj), k + span + 1)
                if hi > lo:
                    local_low = max(t[2] for t in traj[lo:hi])
                    if local_low - float(_g(e, "y")) <= env_max:
                        continue
            kept.append(e)

        # 最后一道：台面几何离群剔除（用**该视频自己的预测**鲁棒拟合台面线）
        max_resid = float(self.cfg.get("outlier_max_resid") or 0.0)
        min_n = int(self.cfg.get("outlier_min_points") or 0)
        if max_resid > 0 and len(kept) >= max(min_n, 3):
            kept = _drop_table_outliers(kept, max_resid)
        return kept


def _drop_table_outliers(events: list, max_resid: float) -> list:
    """鲁棒拟合 y = a·x + b（迭代剔除），丢掉残差超过 max_resid 的点。"""
    xs = [float(_g(e, "x")) for e in events]
    ys = [float(_g(e, "y")) for e in events]
    idx = list(range(len(xs)))
    for _ in range(6):
        if len(idx) < 3:
            return events                     # 拟合不稳，原样返回
        a, b = _fit_line([xs[i] for i in idx], [ys[i] for i in idx])
        r = [ys[i] - (a * xs[i] + b) for i in range(len(xs))]
        med = statistics.median([r[i] for i in idx])
        mad = statistics.median([abs(r[i] - med) for i in idx]) * 1.4826 + 1e-6
        idx = [i for i in idx if abs(r[i] - med) <= 2.5 * mad]
    a, b = _fit_line([xs[i] for i in idx], [ys[i] for i in idx])
    return [e for i, e in enumerate(events) if abs(ys[i] - (a * xs[i] + b)) <= max_resid]


def _fit_line(xs: list, ys: list) -> tuple[float, float]:
    """最小二乘拟合 y = a·x + b（纯标准库）。"""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return a, my - a * mx


def _g(obj, key):
    """同时支持 dict 与对象（Landing）。"""
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


def _idx_of_fid(traj: list, fid: int):
    for i, t in enumerate(traj):
        if t[0] == fid:
            return i
    return None


def _speed_ratio(traj: list, j):
    """拐点前后 2D 速度大小之比（越小越连续）。两侧任一速度接近 0 时返回 None。"""
    if j is None or j < 2 or j + 2 >= len(traj):
        return None
    dt_b = max(1.0, traj[j][0] - traj[j - 2][0])
    dt_a = max(1.0, traj[j + 2][0] - traj[j][0])
    vb = ((traj[j][1] - traj[j - 2][1]) ** 2 + (traj[j][2] - traj[j - 2][2]) ** 2) ** 0.5 / dt_b
    va = ((traj[j + 2][1] - traj[j][1]) ** 2 + (traj[j + 2][2] - traj[j][2]) ** 2) ** 0.5 / dt_a
    if min(vb, va) <= 0.5:            # 一方近乎静止 ⇒ 比值无物理意义，放行
        return None
    return max(vb, va) / min(vb, va)


# ── 自测：不依赖任何数据，直接 python bounce_detector.py ────────────────────

def _self_test() -> None:
    det = BounceDetector()

    # 场景 1：**真实触台**（图像 y 由降转升，速度大小连续）——补丁应找到它
    # 前 30 帧 x+10/帧、y+10/帧（下降）；后 30 帧 x+10、y-10（上升）
    traj1 = []
    y = 300.0
    for t in range(60):
        y += 10.0 if t < 30 else -10.0
        traj1.append((t, 800.0 + 10 * t, y, 0.95))
    e1 = det.extra_events(traj1, existing=[])
    assert len(e1) == 1, f"场景1 应恰好 1 个事件，实际 {len(e1)}: {e1}"
    assert abs(e1[0]["frame_id"] - 29) <= 2, f"场景1 帧号应约 29，实际 {e1[0]}"

    # 场景 2：纯抛物线顶点（球的飞行最高点）——kink 为正，不应被补
    traj2 = [(t, 1000.0, 500.0 - 0.5 * (t - 30) ** 2, 0.9) for t in range(60)]
    assert det.extra_events(traj2, existing=[]) == [], "飞行顶点不应被当成触台"

    # 场景 3：与已有落点重合 ⇒ 去重后不重复报
    traj3 = []
    y = 300.0
    for t in range(60):
        y += 10.0 if t < 30 else -10.0
        traj3.append((t, 900.0, y, 0.95))
    guess = det.extra_events(traj3, existing=[])
    assert guess, "场景3 该轨迹应当有候选"
    assert det.extra_events(traj3, existing=guess) == [], "已有落点附近不应重复补"

    # 场景 4：阈值按视角分流 + 分辨率归一化
    assert det.threshold_for("0度") == 5.0
    assert det.threshold_for("45度") == 18.0
    assert det.threshold_for("90") == 16.0
    assert det.threshold_for("未知视角") == 16.0          # 识别不出 → 兜底
    assert abs(det.threshold_for(None, 720) - 16.0 * 720 / 1080) < 1e-6

    # 场景 5：**检测跳变** —— 形态与真实数据一致：球先"几乎不动"，然后突然高速移动
    # （如 v000085 帧 103：前后速度 0.3 -> 228.9 px/帧）。速度连续性规则应拦掉；
    # 把门槛关掉时它会被当成候选（证明这条规则确实在起作用）。
    traj5 = []
    for t in range(60):
        y = 300.0 + 0.5 * t if t < 33 else 300.0 + 0.5 * 33 - 60.0 * (t - 33)
        traj5.append((t, 800.0 + 10 * t, y, 0.95))
    assert BounceDetector().extra_events(traj5, existing=[]) == [], \
        "检测跳变应被速度连续性规则剔除"
    assert BounceDetector({"max_speed_ratio": 0.0}).extra_events(traj5, existing=[]), \
        "关掉连续性门槛后，该跳变应能被检出（说明规则确实在起作用）"

    # 场景 6：开关关闭时什么都不做
    assert BounceDetector({"enabled": False}).extra_events(traj1, existing=[]) == [], \
        "enabled=False 必须原样返回"

    print("bounce_detector 自测通过：6/6")


if __name__ == "__main__":
    _self_test()
