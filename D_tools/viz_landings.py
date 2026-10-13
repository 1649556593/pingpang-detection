"""落点可视化：把球轨迹、预测落点、GT 落点叠加到同一帧上。

为什么需要它（团队文档 4.5 的交付物要求）：
    官方 validate.py 只查"合法不合法"，不看对错；eval_detection.py 只给数字。
    要判断"这个 FP 到底是球没检测到、还是触台规则判错了"，必须把轨迹和两类落点
    画在同一帧上肉眼对照。本脚本只读数据、不改算法，因此任何版本的
    predictions.jsonl 都能拿来前后对照。

三种模式（输出默认写在 out\\mine\\viz\\）：
    curve    每个视频一张 x(t)/y(t) 曲线图    —— 秒级，不解码视频
    frames   在落点帧导出 PNG                  —— 单帧精查
    video    叠加信息导出 MP4                  —— 给队友看 / 答辩用

用法（在仓库根目录执行）：
    .venv\\Scripts\\python -m D_tools.viz_landings --mode curve
    .venv\\Scripts\\python -m D_tools.viz_landings --mode frames --videos v000001,v000095
    .venv\\Scripts\\python -m D_tools.viz_landings --mode video  --videos v000001

颜色约定（与团队口径一致）：
    绿  = 命中 TP（预测点与某个 valid GT 在 ±1 帧 / 50px 内一对一匹配上）
    红  = 误报 FP（预测点没匹配上任何 valid GT）
    橙  = 漏报 FN（valid GT 没被任何预测点匹配上）
    黄  = GT 中 valid=False 的干扰点（官方标注为"不算落点"，预测报它算 FP）
    蓝点 + 青线 = 该帧的球检测与最近轨迹（取自 A 的检测缓存，不重新推理）

踩坑提示（已在本脚本内补偿）：
    A 的检测缓存里第 fid 条记录对应真实的第 fid-1 帧（三帧栈取中间帧）。
    若忘记这个 1 帧滞后，所有轨迹会整体偏移一帧、看起来"总是晚一点"。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# 让中文输出在 Windows GBK 控制台也不炸（A 的脚本曾因此崩在 print 上）
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PUBLIC = REPO / "pingpang" / "public_data"
CACHE = REPO / "A_tools" / "cache" / "pingpang_val"
DEFAULT_PRED = REPO / "out" / "mine" / "baseline_cached" / "predictions.jsonl"
DEFAULT_OUT = REPO / "out" / "mine" / "viz"

# BGR
COLOR_TP = (0, 200, 0)        # 绿
COLOR_FP = (0, 0, 255)        # 红
COLOR_FN = (0, 165, 255)      # 橙
COLOR_INVALID = (0, 215, 255)  # 黄
COLOR_BALL = (255, 160, 0)    # 蓝
COLOR_TRAIL = (255, 255, 0)   # 青


# ── 读取 ────────────────────────────────────────────────────────────────────
def load_manifest() -> list[dict]:
    return json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))["videos"]


def load_gt() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    with open(PUBLIC / "gt_public.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["video_id"]].append(r)
    for rows in out.values():
        rows.sort(key=lambda r: r["frame_id"])
    return out


def load_preds(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d["video_id"]].append(
                {"frame_id": int(d["frame_id"]), "x": float(d["x"]), "y": float(d["y"])}
            )
    for rows in out.values():
        rows.sort(key=lambda r: r["frame_id"])
    return out


def load_cache(cache_root: Path, video_id: str) -> dict[int, tuple[float, float, float]]:
    """返回 {真实帧号: (x, y, conf)}；已补偿缓存的 1 帧滞后。"""
    hits = sorted(Path(cache_root).glob(f"*/{video_id}.jsonl"))
    if not hits:
        return {}
    out: dict[int, tuple[float, float, float]] = {}
    with open(hits[0], encoding="utf-8") as f:
        f.readline()  # HEAD
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            fid = r.get("fid")
            if fid is None or r.get("none"):
                continue
            out[int(fid) - 1] = (float(r["x"]), float(r["y"]), float(r.get("conf", 0.0)))
    return out


def label_events(preds: list[dict], gts_all: list[dict]) -> tuple[set[int], set[int]]:
    """用官方口径的口径给对方事件打标：返回 (TP 的预测下标集合, TP 的 GT 下标集合)。

    直接复用 A 的 `eval_detection.match_events`（±1 帧 / 50px / 一对一），
    避免自己再实现一套、导致图和表口径不一致。
    """
    from A_tools.eval_detection import match_events

    gts_valid = [g for g in gts_all if g.get("valid", True)]
    if not preds or not gts_valid:
        return set(), set()
    m = match_events(preds, gts_valid, method="hungarian")
    tp_pred = {int(x["pred"]) for x in m["matches"]}
    tp_gt = {id(gts_valid[int(x["gt"])]) for x in m["matches"]}
    return tp_pred, tp_gt


# ── 画帧 ────────────────────────────────────────────────────────────────────
def _put(img, text: str, xy, color, scale: float = 0.6) -> None:
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(img, text, (x + 2, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3,
                cv2.LINE_AA)
    cv2.putText(img, text, (x + 2, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1,
                cv2.LINE_AA)


def draw_overlay(img, t: int, video_id: str,
                 cache: dict, preds: list[dict], gts_all: list[dict],
                 tp_pred: set[int], tp_gt_ids: set[int],
                 trail: int = 12, window: int = 0):
    """在帧上叠加轨迹与落点。返回画好的图。"""
    h, w = img.shape[:2]

    # 轨迹（只连真实检测点，断点自然断开）
    pts = [cache[f][:2] for f in range(t - trail, t + 1) if f in cache]
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 COLOR_TRAIL, 2, cv2.LINE_AA)

    # 当前帧球点
    if t in cache:
        x, y, c = cache[t]
        cv2.circle(img, (int(x), int(y)), 7, COLOR_BALL, 2, cv2.LINE_AA)
        _put(img, f"ball {c:.2f}", (x, y), COLOR_BALL, 0.5)

    # 落点（只有落在 [t-window, t+window] 内才画，避免满屏标记）
    for i, p in enumerate(preds):
        if abs(p["frame_id"] - t) > window:
            continue
        color = COLOR_TP if i in tp_pred else COLOR_FP
        tag = "PRED-TP" if i in tp_pred else "PRED-FP"
        cx, cy = int(p["x"]), int(p["y"])
        cv2.circle(img, (cx, cy), 14, color, 3, cv2.LINE_AA)
        cv2.drawMarker(img, (cx, cy), color, cv2.MARKER_TILTED_CROSS, 22, 2, cv2.LINE_AA)
        _put(img, f"{tag} #{p['frame_id']}", (cx, cy), color)

    for g in gts_all:
        if abs(g["frame_id"] - t) > window:
            continue
        valid = g.get("valid", True)
        if not valid:
            color, tag = COLOR_INVALID, "GT-invalid"
        elif id(g) in tp_gt_ids:
            color, tag = COLOR_TP, "GT-TP"
        else:
            color, tag = COLOR_FN, "GT-FN"
        cx, cy = int(g["x"]), int(g["y"])
        cv2.circle(img, (cx, cy), 9, color, 2, cv2.LINE_AA)
        _put(img, f"{tag} #{g['frame_id']}", (cx, cy - 14), color)

    cv2.rectangle(img, (0, 0), (w - 1, 34), (0, 0, 0), -1)
    cv2.putText(img, f"{video_id}  frame={t}  t={t/25.0:.2f}s", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ── 三种模式 ────────────────────────────────────────────────────────────────
def pick_videos(meta_by_id: dict, wanted: str | None) -> list[str]:
    if wanted:
        ids = [v.strip() for v in wanted.split(",") if v.strip()]
        bad = [v for v in ids if v not in meta_by_id]
        if bad:
            raise SystemExit(f"未知 video_id: {bad}")
        return ids
    return [m["video_id"] for m in meta_by_id.values()]


def do_curve(video_id, meta, cache, preds, gts_all, tp_pred, tp_gt_ids, out_dir) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    frames = sorted(cache)
    xs = [cache[f][0] for f in frames]
    ys = [cache[f][1] for f in frames]

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(frames, xs, "-", color="#1f77b4", lw=1.2, label="ball x (cache)")
    axes[1].plot(frames, ys, "-", color="#2ca02c", lw=1.2, label="ball y (cache, down=+)")

    for i, p in enumerate(preds):
        c = "#2ca02c" if i in tp_pred else "#d62728"
        for ax in axes:
            ax.axvline(p["frame_id"], color=c, ls="--", lw=1.0, alpha=0.8)

    for g in gts_all:
        valid = g.get("valid", True)
        c = "#2ca02c" if id(g) in tp_gt_ids else ("#ff7f0e" if valid else "#bcbd22")
        for ax in axes:
            ax.axvline(g["frame_id"], color=c, ls=":", lw=1.4, alpha=0.9)

    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], color="#2ca02c", ls="--", label="pred TP"),
        Line2D([0], [0], color="#d62728", ls="--", label="pred FP"),
        Line2D([0], [0], color="#2ca02c", ls=":", label="GT matched"),
        Line2D([0], [0], color="#ff7f0e", ls=":", label="GT missed (FN)"),
        Line2D([0], [0], color="#bcbd22", ls=":", label="GT invalid (not a landing)"),
    ]
    axes[0].legend(handles=legend, loc="upper right", fontsize=8, ncol=2)
    axes[0].set_ylabel("x (px)")
    axes[1].set_ylabel("y (px)")
    axes[1].set_xlabel("frame")
    axes[0].set_title(f"{video_id}  {meta['angle']}  {meta['n_frames']} frames  "
                      f"| pred={len(preds)} GT={len(gts_all)}")
    fig.tight_layout()
    path = out_dir / f"{video_id}_curve.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _open_cap(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频：{video_path}")
    return cap


def do_frames(video_id, meta, cache, preds, gts_all, tp_pred, tp_gt_ids, out_dir, window) -> list[Path]:
    src = PUBLIC / meta["path"]
    cap = _open_cap(src)
    frames = sorted({p["frame_id"] for p in preds} | {g["frame_id"] for g in gts_all})
    frames = [f for f in frames if 0 <= f < meta["n_frames"]]
    written = []
    vdir = out_dir / video_id
    vdir.mkdir(parents=True, exist_ok=True)
    for t in frames:
        for tt in range(t - window, t + window + 1):
            if tt < 0 or tt >= meta["n_frames"]:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, tt)
            ok, img = cap.read()
            if not ok:
                continue
            img = draw_overlay(img, tt, video_id, cache, preds, gts_all,
                               tp_pred, tp_gt_ids, window=window)
            path = vdir / f"frame_{tt:05d}.png"
            cv2.imwrite(str(path), img)
            written.append(path)
    cap.release()
    return written


def do_video(video_id, meta, cache, preds, gts_all, tp_pred, tp_gt_ids, out_dir, window) -> Path:
    src = PUBLIC / meta["path"]
    cap = _open_cap(src)
    fps = float(meta.get("fps") or 25)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    path = out_dir / f"{video_id}_overlay.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        vw.write(draw_overlay(img, t, video_id, cache, preds, gts_all,
                              tp_pred, tp_gt_ids, window=window))
        t += 1
    cap.release()
    vw.release()
    return path


# ── CLI ────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="落点可视化（轨迹 + 预测 + GT）")
    ap.add_argument("--mode", choices=("curve", "frames", "video"), default="curve")
    ap.add_argument("--videos", default=None, help="逗号分隔的 video_id；默认全部")
    ap.add_argument("--pred", default=str(DEFAULT_PRED), help="predictions.jsonl 路径")
    ap.add_argument("--cache", default=str(CACHE), help="检测缓存根目录")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出根目录")
    ap.add_argument("--window", type=int, default=0, help="落点标记显示的时间容差（帧）")
    ap.add_argument("--trail", type=int, default=12, help="轨迹回溯帧数（仅 frames/video）")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_by_id = {m["video_id"]: m for m in load_manifest()}
    gt = load_gt()
    preds_all = load_preds(Path(a.pred))
    if not preds_all:
        print(f"⚠ 预测文件为空或不存在：{a.pred}")

    print(f"模式={a.mode}  预测={a.pred}")
    total = 0
    for vid in pick_videos(meta_by_id, a.videos):
        meta = meta_by_id[vid]
        cache = load_cache(Path(a.cache), vid)
        gts_all = gt.get(vid, [])
        preds = preds_all.get(vid, [])
        tp_pred, tp_gt_ids = label_events(preds, gts_all)
        n = len(preds)
        tp = len(tp_pred)
        print(f"  {vid} {meta['angle']:<4} pred={n:<3} TP={tp:<3} FP={n - tp:<3} "
              f"GT={len(gts_all):<3} 球点={len(cache)}")

        if a.mode == "curve":
            do_curve(vid, meta, cache, preds, gts_all, tp_pred, tp_gt_ids, out_dir)
            total += 1
        elif a.mode == "frames":
            files = do_frames(vid, meta, cache, preds, gts_all, tp_pred, tp_gt_ids,
                              out_dir, a.window)
            total += len(files)
        else:
            do_video(vid, meta, cache, preds, gts_all, tp_pred, tp_gt_ids, out_dir, a.window)
            total += 1

    print(f"\n完成：{total} 个产物 -> {out_dir}")
    print("颜色：绿=TP 红=FP 橙=FN(漏报) 黄=GT-invalid(干扰点) 蓝=该帧球检测")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
