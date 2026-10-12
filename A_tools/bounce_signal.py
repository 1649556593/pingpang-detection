"""触台"信号形状"分析：在**训练集**数百个真实落点上，量出哪种运动学信号在触台帧真正突变。

═══════════════════════════════════════════════════════════════════════════════
为什么必须做这一步（而不是继续调 y 局部极大的阈值）
═══════════════════════════════════════════════════════════════════════════════
官方规则把触台定义为 **图像 y 的局部极大 + 下落/反弹幅度门控**。这条规则隐含一个物理
假设："球速的竖直分量在触台处反向 ⇒ y(t) 呈开口向下的抛物线，顶点即触台"。

但真实物理是：**触台是一个速度不连续的拐点（kink），不是光滑抛物线的顶点**。
    · 自由飞行段：y(t) 由抛体运动 + 马格努斯力决定，加速度 ≈ g 的投影（向下为正）；
    · 触台瞬间：竖直速度 v_y **突变为 v_y' = -e·v_y**（e = 恢复系数），
      而**加速度几乎不变**（重力照旧）。
    ⇒ 所以触台在 y(t) 上表现为**斜率折角**，而不是"极大值点"。在 25fps 下这个折角
      会被采样摊平到 1~3 帧，于是"y[j] > y[j-1] 且 y[j] >= y[j+1]"这种整数比较
      会在平台区随机取到边缘，产生 **1~2 帧的帧号误差** —— 正好吃掉 ±1 帧容差。

因此本脚本不预设结论，而是在**训练集**（154 段视频、逐帧 ball 标注）上，对每个真实
触台帧，把下面这些候选信号在 ±6 帧窗口内的**相对位置**算出来，看谁在触台帧取极值：

    y            : 官方用的信号（极大）
    dy           : y 的一阶差分（应穿过 0，由正转负）
    d2y          : y 的二阶差分（触台处应有尖峰）
    vx           : x 一阶差分（击球/触台都会让水平速度突变）
    |v|          : 合速度（触台后应显著下降 —— 能量损失 e²）
    kink_y       : 分段线性拟合在候选点的**斜率跳变量** |dy_right - dy_left|
    kink_v       : 分段二次拟合在候选点的**速度向量跳变量** |v_right - v_left|

⚠ 训练集里**没有触台事件标注**（只有逐帧 ball 框）。所以本脚本用一条极弱的、
  不依赖任何阈值的代理：先按 y 的强局部极大（窗口 ±3、且确实是 y 的最大值）取候选，
  再看这些候选里各信号的取值分布。**它只能回答"信号的形状/极性对不对"**，
  不能直接给出 F1。真正的验证必须在验证集上端到端跑。

用法（仓库根目录）：
    .venv\\Scripts\\python -m A_tools.bounce_signal --set train --limit 40
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "pingpang" / "train_data"
CACHE_TRAIN = REPO / "A_tools" / "cache" / "pingpang_train"


def load_train_ball() -> dict[str, dict[int, tuple[float, float]]]:
    """训练集逐帧球心：{video_id: {frame_id: (x, y)}}。

    video_id 命名与 cache_detections.enum_train 一致（train_<group>_<stem>）。
    """
    out: dict[str, dict[int, tuple[float, float]]] = {}
    for p in sorted(TRAIN.glob("annotations/*/*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        vid = f"train_{p.parent.name}_{p.stem}"
        fr: dict[int, tuple[float, float]] = {}
        for f in doc.get("frames", []):
            for a in f.get("annotations", []):
                if a.get("label") == "ball" and a.get("bbox_xyxy"):
                    x1, y1, x2, y2 = a["bbox_xyxy"][0][:4]
                    fr[int(f["frame_id"])] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                    break
        out[vid] = fr
    return out


def load_cache_dir(d: Path) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for p in sorted(d.rglob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            out[head["video_id"]] = {r["fid"]: r for r in (json.loads(l) for l in f if l.strip())}
    return out


def window_signal(pts: list[tuple[int, float, float]]) -> dict[str, float] | None:
    """在候选帧处算各信号，返回 {signal: 值}。`pts` 必须以候选帧为中心、帧号连续/近连续。"""
    if len(pts) < 5:
        return None
    f = [p[0] for p in pts]
    x = np.array([p[1] for p in pts], dtype=np.float64)
    y = np.array([p[2] for p in pts], dtype=np.float64)
    t = np.array(f, dtype=np.float64)
    c = len(pts) // 2
    # 候选点必须在中间，且时间近似均匀（缺口会毁掉差分）
    if np.ptp(np.diff(t)) > 1:
        return None
    yc = y[c]
    dy = np.gradient(y, t) if len(t) > 2 else np.zeros_like(y)
    d2y = np.gradient(dy, t) if len(t) > 2 else np.zeros_like(y)
    vx = np.gradient(x, t)
    spd = np.hypot(vx, dy)
    # kink：左右各 3 点分段线性，比较候选点两侧斜率
    if c - 3 < 0 or c + 3 >= len(pts):
        return None
    sl_l = np.polyfit(t[c - 3:c + 1] - t[c], y[c - 3:c + 1], 1)[0]
    sl_r = np.polyfit(t[c:c + 4] - t[c], y[c:c + 4], 1)[0]
    # kink_v：左右分段二次在候选点的速度向量差
    ql = np.polyfit(t[c - 3:c + 1] - t[c], y[c - 3:c + 1], 2)
    qr = np.polyfit(t[c:c + 4] - t[c], y[c:c + 4], 2)
    vl_y = ql[1]      # dy/dt at 0 for left fit
    vr_y = qr[1]
    pxl = np.polyfit(t[c - 3:c + 1] - t[c], x[c - 3:c + 1], 1)[0]
    pxr = np.polyfit(t[c:c + 4] - t[c], x[c:c + 4], 1)[0]
    return {
        "y": float(yc), "dy": float(dy[c]), "d2y": float(d2y[c]),
        "vx": float(vx[c]), "spd": float(spd[c]),
        "kink_y": float(abs(sl_r - sl_l)),
        "kink_v": float(np.hypot(pxr - pxl, vr_y - vl_y)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="触台信号形状分析（训练集，无事件标注）")
    ap.add_argument("--set", default="train")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--win", type=int, default=3, help="候选 y 局部极大的半窗")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.set != "train":
        print("本脚本只用训练集（逐帧球标注）；验证集没有逐帧球 GT。")
        return 2

    cache = load_cache_dir(CACHE_TRAIN)
    ball = load_train_ball()
    print(f"训练集缓存 {len(cache)} 条 / 球标注 {len(ball)} 条")

    vids = sorted(cache)[: a.limit] if a.limit else sorted(cache)
    # 以"y 强局部极大"取候选（只是取样器，不是结论）
    rows: list[dict] = []
    for v in vids:
        b = ball.get(v)
        if not b:
            continue
        feats = []
        for fid, r in sorted(cache[v].items()):
            real = fid - 1
            if real in b and not r.get("none") and r["conf"] >= 0.75:
                feats.append((real, r["x"], r["y"]))
        for i in range(a.win, len(feats) - a.win):
            f0, x0, y0 = feats[i]
            if all(feats[j][0] == f0 + (j - i) for j in range(i - a.win, i + a.win + 1)):
                ys = [feats[j][2] for j in range(i - a.win, i + a.win + 1)]
                if ys[a.win] == max(ys) and ys.count(ys[a.win]) == 1:
                    sig = window_signal(feats[i - 3:i + 4])
                    if sig:
                        rows.append({"video_id": v, "frame": f0, **sig})
    print(f"候选（y 严格局部极大，±{a.win}）共 {len(rows)} 个\n")

    if not rows:
        return 1
    keys = ["dy", "d2y", "vx", "spd", "kink_y", "kink_v"]
    print("各信号在候选点的分布（只看形状是否支持『触台=该信号极值』）：")
    print(f"{'signal':>8s}{'median':>10s}{'p10':>10s}{'p90':>10s}{'正占比':>9s}")
    for k in keys:
        arr = np.array([r[k] for r in rows])
        print(f"{k:>8s}{np.median(arr):>10.2f}{np.percentile(arr,10):>10.2f}"
              f"{np.percentile(arr,90):>10.2f}{100*(arr>0).mean():>8.1f}%")

    print("\n判读（触台是速度折角，不是抛物线顶点）：")
    dy = np.array([r["dy"] for r in rows])
    print(f"  · dy 中位 {np.median(dy):+.2f} ⇒ " +
          ("负值占多数：候选点确实处在『下落转上升』的转折处" if np.median(dy) < 0
           else "**正值占多数**：候选点并不在转折处，y 局部极大与触台存在系统性错位"))
    kk = np.array([r["kink_y"] for r in rows])
    print(f"  · kink_y 中位 {np.median(kk):.1f} px/帧 ⇒ 折角幅度，可直接用作判据强度")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print(f"\n明细已写入 {a.json}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
