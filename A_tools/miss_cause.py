"""训练集漏检成因分析：检出率 / 置信度 **是球速的函数吗**？（154 段视频、20846 个球标注帧）

═══════════════════════════════════════════════════════════════════════════════
为什么问这个问题（它决定下一步该改什么）
═══════════════════════════════════════════════════════════════════════════════
已知（`cache_train_summary.json`）：
    · 逐帧检出率 **95.4%**（19880/20846）
    · 坐标误差中位 **1.23px**、p90 2.33px（训练集是 720p）
    · 无检测帧占全部帧的 **14.3%**（3396/23690）

而验证集上的丢分主要是**漏报触台**（31 个 FN 里有 26 个是"检测看见了球、规则没判出"）。
两者之间可能的桥梁是：**高速运动模糊帧**上检测器置信度塌陷 ⇒ 该帧被判"无检测" ⇒
轨迹在触台附近出现缺口 ⇒ 触台规则拿不到判定所需的证据。

若上述成立，则：
    · 检出率应随球速**单调下降**；
    · 漏检应集中在**低置信度**区间，且这些帧的球速显著高于被检出的帧；
    · ⇒ 改进方向是"**在高速帧上恢复弱检出**"（软解码 / 降阈值 / 时序多帧融合），
      而不是继续调事件规则的阈值。

若不成立（检出率与球速无关），则应把注意力放回事件判据本身。

⚠ 口径注意：本分析用的是**训练集**（720p、154 段、含逐帧 ball 标注）。
  它回答的是**检测层**的性质，与落点事件无关，因此**不存在对公开验证集的过拟合风险**。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "pingpang" / "train_data"
CACHE_TRAIN = REPO / "A_tools" / "cache" / "pingpang_train"
CONF_GE = 0.75


def load_ball() -> dict[str, dict[int, tuple[float, float]]]:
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


def main() -> int:
    ap = argparse.ArgumentParser(description="训练集漏检成因：检出率/置信度 vs 球速")
    ap.add_argument("--json", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    ball = load_ball()
    files = sorted(CACHE_TRAIN.rglob("*.jsonl"))
    if a.limit:
        files = files[: a.limit]
    print(f"训练集 {len(files)} 段视频缓存 / {len(ball)} 段球标注\n")

    # 逐帧记录：球速（由标注算）、是否检出、检出置信度、坐标误差
    spd_all: list[float] = []
    det_flag: list[bool] = []
    conf_all: list[float] = []
    err_all: list[float] = []
    n_gt = 0

    for p in files:
        with p.open(encoding="utf-8") as f:
            head = json.loads(f.readline())
            rows = {r["fid"]: r for r in (json.loads(l) for l in f if l.strip())}
        b = ball.get(head["video_id"])
        if not b:
            continue
        # 球速：用**标注**的相邻帧位移（不受检测噪声影响），只取相邻帧都在标注里的
        for fid in sorted(b):
            if fid not in rows:
                continue
            r = rows[fid]                       # 缓存第 fid 行 ≈ 真实帧 fid-1
            real = fid - 1
            if real not in b or (real + 1) not in b:
                continue
            x0, y0 = b[real]
            x1, y1 = b[real + 1]
            spd = float(np.hypot(x1 - x0, y1 - y0))
            n_gt += 1
            spd_all.append(spd)
            det = not r.get("none")
            det_flag.append(det)
            if det:
                conf_all.append(r["conf"])
                err_all.append(float(np.hypot(r["x"] - b[real][0], r["y"] - b[real][1])))
            else:
                conf_all.append(0.0)
                err_all.append(np.nan)

    spd = np.array(spd_all)
    det = np.array(det_flag)
    conf = np.array(conf_all)
    print(f"参与统计的球标注帧 {n_gt}；整体检出率 {100*det.mean():.1f}%\n")

    print("── 检出率 & 置信度 **按球速分档** ──")
    print(f"{'球速档(px/帧)':>16s}{'帧数':>8s}{'占比':>8s}{'检出率':>9s}"
          f"{'conf中位':>10s}{'坐标误差中位':>13s}")
    edges = [0, 2, 5, 10, 20, 35, 60, 100, 1e9]
    rows_out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (spd >= lo) & (spd < hi)
        if not m.any():
            continue
        c = conf[m]
        e = err_all
        ee = np.array([x for x, mm in zip(e, m) if mm and np.isfinite(x)])
        tag = f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}"
        print(f"{tag:>16s}{int(m.sum()):>8d}{100*m.mean():>7.1f}%{100*det[m].mean():>8.1f}%"
              f"{np.median(c):>10.3f}{(np.median(ee) if len(ee) else float('nan')):>13.2f}")
        rows_out.append({"speed_lo": lo, "speed_hi": hi, "n": int(m.sum()),
                         "det_rate": float(det[m].mean()),
                         "conf_median": float(np.median(c))})

    # 关联强度
    if len(spd) > 100:
        rho = float(np.corrcoef(np.argsort(np.argsort(spd)), det.astype(float))[0, 1])
        print(f"\n球速（秩）与『是否检出』的相关系数: {rho:+.3f}")
        md = np.median(spd[det]); mm = np.median(spd[~det])
        print(f"被检出帧的球速中位 {md:.1f} px/帧；**漏检帧的球速中位 {mm:.1f} px/帧**"
              f"（比值 {mm/max(md,1e-6):.2f}×）")

    print("\n── 漏检帧的置信度/球速对照 ──")
    miss = ~det
    print(f"漏检帧 {int(miss.sum())} 个（{100*miss.mean():.1f}%）")
    if miss.any() and det.any():
        print(f"  漏检帧球速 p10/p50/p90: "
              f"{np.percentile(spd[miss],10):.1f} / {np.median(spd[miss]):.1f} / {np.percentile(spd[miss],90):.1f}")
        print(f"  检出帧球速 p10/p50/p90: "
              f"{np.percentile(spd[det],10):.1f} / {np.median(spd[det]):.1f} / {np.percentile(spd[det],90):.1f}")
        # 高速档里的检出率（这才是"高速是否真的更差"的直接答案）
        for th in (20, 30, 40, 50):
            m = spd >= th
            if m.sum() >= 50:
                print(f"  球速≥{th:>2d} px/帧的帧数 {int(m.sum()):>6d}，检出率 {100*det[m].mean():5.1f}%")
        for th in (10, 20, 30):
            m = spd < th
            if m.sum() >= 50:
                print(f"  球速 <{th:>2d} px/帧的帧数 {int(m.sum()):>6d}，检出率 {100*det[m].mean():5.1f}%")

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(
            {"n_gt": n_gt, "det_rate": float(det.mean()), "bins": rows_out},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
