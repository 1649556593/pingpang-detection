"""热力图原图缓存：把每帧的 **(3,288,512) 概率热图** 落盘，供"在已有热力图之下更准"的解码实验复用。

═══════════════════════════════════════════════════════════════════════════════
为什么需要它（与 cache_detections.py 的区别）
═══════════════════════════════════════════════════════════════════════════════
`cache_detections.py` 缓存的是**解码之后**的 `(x, y, conf)`：它只能回答
"官方那套解码（阈值 0.7 的 blob 加权质心）给出什么"，**无法**回答
"换一种解码会不会更准"——因为热图已经被丢掉了。

本文件缓存的是**热图本身**。有了它，下面这些问题全部变成"几秒的离线实验"，
而不需要每次重跑 45 分钟的 CPU 推理：

  · Soft-Argmax（全图 / 局部窗口 / 不同温度）vs 官方 blob 质心，哪个亚像素更稳？
  · 多峰帧（干扰点 + 球同时高响应）下，取"离预测位置最近的峰"还是"全局最大峰"？
  · 3 个输出通道（旧/中/新三帧）联合解码，能不能把 1 帧滞后变成 0 帧？
  · 热图方差/峰值形状能不能当作**置信度**，喂给轨迹关联真正需要的权重？

═══════════════════════════════════════════════════════════════════════════════
存储格式（刻意用旁挂 .bin，不用 base64 塞进 JSONL）
═══════════════════════════════════════════════════════════════════════════════
    <cache>/pingpang_heat/val/<video_id>.jsonl   每行一帧的元信息（小，可读/可 diff）
    <cache>/pingpang_heat/val/<video_id>.bin     原始热图，(n_frames, 3, 288, 512) int16

量化：int16，`q = round(heat * Q)`，`Q = 20000`。
    · float32 sigmoid 输出值域 [0,1]，量化步长 5e-5 —— 比热图自身的数值噪声低一个量级，
      对 Soft-Argmax / 高斯拟合的亚像素结果影响 < 1e-3 热图像素（= 3.75e-3 原图像素）；
    · 相对 float16 的好处：**确定**。float16 在 1e-3 量级会丢有效位，而软解码恰恰
      依赖这些小权重的相对大小；int16 是均匀量化，不会在小值区域突然变成 0 或台阶。
    · 体积：288*512*3*2 = 884 KB/帧 → 2109 帧 ≈ **1.8 GB**。所以只对公开验证集生成，
      并且默认不重复生成（`--overwrite` 才重建）。

═══════════════════════════════════════════════════════════════════════════════
⚠ 合规（与 cache_detections.py 完全同一套红线）
═══════════════════════════════════════════════════════════════════════════════
    · **只对公开集生成**（复用 `guard_public_only`），隐藏测试集不缓存；
    · 缓存放在 `A_tools/cache/`，**不参与提交**、不进镜像；
    · 评测路径（`participant.solution:Solution`）不读任何缓存文件。

═══════════════════════════════════════════════════════════════════════════════
用法（在仓库根目录）
═══════════════════════════════════════════════════════════════════════════════
    # 1) 先干跑 1 条，确认能跑通、看清单条耗时（不写文件）
    .venv\\Scripts\\python -m A_tools.cache_heatmaps --limit 1 --dry-run

    # 2) 正式生成验证集热图缓存（可 Ctrl+C；重跑跳过已完成的）
    .venv\\Scripts\\python -m A_tools.cache_heatmaps

    # 3) 校验 bin 长度与 jsonl 帧数是否自洽
    .venv\\Scripts\\python -m A_tools.cache_heatmaps --verify

    # 4) 试验解码器（吃本缓存，零推理）
    .venv\\Scripts\\python -m A_tools.decode_lab --compare
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# 复用 cache_detections 里已经验证过的合规守卫/预处理/枚举，避免两份实现漂移
from A_tools.cache_detections import (
    IN_H,
    IN_W,
    ONNX,
    PUBLIC,
    TRAIN,
    _normalize,
    enum_train,
    enum_val,
    guard_public_only,
    make_session,
    onnx_key,
    ort_version,
)

REPO = Path(__file__).resolve().parent.parent
CACHE_ROOT = REPO / "A_tools" / "cache"
CACHE_VERSION = 1

QUANT = 20000.0          # int16 量化尺度：值域 [0,1] → [0, 20000]
Q_MAX = 32767
OUT_CH = 3               # 模型输出 (3, 288, 512)：3 帧栈的 [旧, 中, 新]
HEAT_SHAPE = (OUT_CH, IN_H, IN_W)
FRAME_BYTES = int(np.prod(HEAT_SHAPE)) * 2   # int16 = 2 字节


def heat_dir(set_name: str, group: str | None = None) -> Path:
    """热图缓存目录：`<root>/pingpang_heat/<set>[/<group>]`。

    为什么要按 set 分（2026-10-11 训练集加入）：验证集 15 条只有 1.8 GB，
    训练集 154 条约 **21 GB**；再按 group 分 25 个子目录，避免单目录塞 154×2 个文件。
    """
    base = CACHE_ROOT / "pingpang_heat" / set_name
    return base / group if group else base


def heat_paths(set_name: str, video_id: str, group: str | None = None) -> tuple[Path, Path]:
    d = heat_dir(set_name, group)
    return d / f"{video_id}.jsonl", d / f"{video_id}.bin"


def find_heat(video_id: str, set_name: str = "val") -> tuple[Path, Path] | None:
    """在 `<set>` 下（含各 group 子目录）找一条视频的 (jsonl, bin)。找不到返回 None。"""
    base = heat_dir(set_name)
    if not base.is_dir():
        return None
    for jl in sorted(base.glob(f"*/{video_id}.jsonl")) + sorted(base.glob(f"{video_id}.jsonl")):
        bp = jl.with_suffix(".bin")
        if bp.exists():
            return jl, bp
    return None


# ── 单视频 ──────────────────────────────────────────────────────────────────
def run_one(item: dict, sess, overwrite: bool, dry_run: bool,
            provider: str = "CPUExecutionProvider",
            set_name: str = "val") -> dict:
    import av

    vid = item["video_id"]
    group = item.get("group")
    jl_path, bin_path = heat_paths(set_name, vid, group)
    out_dir = jl_path.parent

    if jl_path.exists() and bin_path.exists() and not overwrite:
        try:
            head = json.loads(jl_path.open(encoding="utf-8").readline())
            if (head.get("onnx_key") == onnx_key() and head.get("quant") == QUANT
                    and head.get("n_frames") == bin_path.stat().st_size // FRAME_BYTES):
                return {"video_id": vid, "skipped": True,
                        "n_frames": head["n_frames"], "path": str(jl_path),
                        "head_device": head.get("device"),
                        "device_changed": bool(head.get("device")
                                               and head.get("device") != provider)}
        except Exception:  # noqa: BLE001
            pass

    container = av.open(str(item["path"]))
    stream = container.streams.video[0]
    w = stream.codec_context.width
    h = stream.codec_context.height

    blank = _normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
    buf = [blank, blank]
    sess_in = sess.get_inputs()[0].name

    rows: list[dict] = []
    heats: list[np.ndarray] = []
    t_dec = t_pre = t_inf = 0.0
    t0 = time.perf_counter()
    for fid, frame in enumerate(container.decode(stream)):
        a = time.perf_counter()
        rgb = frame.to_ndarray(format="rgb24")
        b = time.perf_counter()
        buf.append(_normalize(rgb))
        buf = buf[-3:]
        inp = np.concatenate(buf, axis=0)[None].astype(np.float32)
        c = time.perf_counter()
        heat = sess.run(None, {sess_in: inp})[0][0]          # (3, 288, 512) float32
        d = time.perf_counter()
        t_dec += b - a
        t_pre += c - b
        t_inf += d - c
        heats.append(np.rint(np.clip(heat, 0.0, 1.0) * QUANT).astype(np.int16))

        # 每帧只存**小元信息**：整帧的统计量与全局峰值位置（便于快速筛查，不替代原图）
        rows.append({
            "fid": fid,
            "hmax": float(heat.max()),
            "hmean": float(heat.mean()),
            "argmax_ch": int(np.unravel_index(int(heat.reshape(OUT_CH, -1).argmax()),
                                              (OUT_CH, IN_H * IN_W))[0]),
        })
    container.close()
    elapsed = time.perf_counter() - t0

    if dry_run:
        return {"video_id": vid, "dry_run": True, "n_frames": len(rows),
                "sec": round(elapsed, 2), "w": w, "h": h,
                "decode_sec": round(t_dec, 2), "prep_sec": round(t_pre, 2),
                "infer_sec": round(t_inf, 2)}

    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.stack(heats, axis=0)                            # (N, 3, 288, 512) int16
    tmp_bin = bin_path.with_suffix(".bin.tmp")
    arr.tofile(tmp_bin)
    tmp_bin.replace(bin_path)

    head = {
        "cache_version": CACHE_VERSION, "kind": "heatmap", "set": set_name,
        "video_id": vid, "group": item["group"],
        "src": str(item["path"]),
        "n_frames": len(rows), "w": w, "h": h,
        "shape": list(HEAT_SHAPE), "quant": QUANT, "dtype": "int16",
        "onnx_key": onnx_key(), "out_channel_semantics": "[old, mid, new]",
        "device": provider, "ort_version": ort_version(),
        "lag_note": "第 fid 条记录 = 处理第 fid 帧时模型输出；ch1(中) 对应真实第 fid-1 帧",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sec": round(elapsed, 2),
        "decode_sec": round(t_dec, 2), "prep_sec": round(t_pre, 2),
        "infer_sec": round(t_inf, 2),
    }
    tmp_jl = jl_path.with_suffix(".jsonl.tmp")
    with tmp_jl.open("w", encoding="utf-8") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_jl.replace(jl_path)

    return {"video_id": vid, "n_frames": len(rows), "sec": round(elapsed, 2),
            "fps": round(len(rows) / elapsed, 3) if elapsed else None,
            "mb": round(bin_path.stat().st_size / 1e6, 1), "path": str(jl_path),
            "decode_sec": round(t_dec, 2), "prep_sec": round(t_pre, 2),
            "infer_sec": round(t_inf, 2)}


# ── 读取端（给 decode_lab / build_review / 后续分析用）──────────────────────
def load_heat(video_id: str, set_name: str = "val") -> tuple[dict, np.ndarray]:
    """返回 (head, heat) —— heat 形状 (N, 3, 288, 512) float32，已反量化。

    float32 而不是继续用 int16：反量化后的值仍精确（Q=20000 时 5e-5 步长），
    但后续的 exp/卷积在 float32 下不会有意外的整型提升问题。
    `set_name`：val（公开验证集，平铺）或 train（训练集，按 group 分子目录）。
    """
    hit = find_heat(video_id, set_name)
    if hit is None:
        raise FileNotFoundError(
            f"热图缓存未命中：{video_id}（set={set_name}；先跑 "
            f"A_tools.cache_heatmaps --set {set_name}）")
    jl_path, bin_path = hit
    head = json.loads(jl_path.open(encoding="utf-8").readline())
    n, c, hh, ww = head["n_frames"], *head["shape"]
    raw = np.fromfile(bin_path, dtype=np.int16)
    if raw.size != n * c * hh * ww:
        raise RuntimeError(f"{bin_path} 长度不自洽：{raw.size} != {n * c * hh * ww}")
    return head, raw.reshape(n, c, hh, ww).astype(np.float32) / np.float32(head["quant"])


def _verify(set_name: str = "val") -> int:
    out_dir = heat_dir(set_name)
    files = sorted(out_dir.glob("*.jsonl")) + sorted(out_dir.glob("*/*.jsonl"))
    if not files:
        print(f"没有热图缓存：{out_dir}")
        return 2
    bad = 0
    total_mb = 0.0
    print(f"{'video':10s}{'frames':>8s}{'bin_ok':>8s}{'MB':>8s}{'hmax_med':>10s}")
    for jl in files:
        head = json.loads(jl.open(encoding="utf-8").readline())
        bp = jl.with_suffix(".bin")
        n = head["n_frames"]
        ok = bp.exists() and bp.stat().st_size == n * FRAME_BYTES
        if not ok:
            bad += 1
        mb = bp.stat().st_size / 1e6 if bp.exists() else 0.0
        total_mb += mb
        hmax = np.median([json.loads(l)["hmax"]
                          for l in jl.open(encoding="utf-8").readlines()[1:] if l.strip()])
        print(f"{head['video_id']:10s}{n:>8d}{('OK' if ok else 'BAD'):>8s}{mb:>8.1f}{hmax:>10.4f}")
    print(f"\n合计 {total_mb:.1f} MB / 异常 {bad} 条")
    return 1 if bad else 0


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="热力图原图缓存生成器（只吃公开集）")
    ap.add_argument("--set", choices=["train", "val"], default="val",
                    help="val=公开验证集（15 条 1.8 GB）；train=公开训练集（154 条约 21 GB）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（调试用）")
    ap.add_argument("--groups", default=None, help="train 专用：只跑某些组，逗号分隔，如 00,01")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                    help="推理后端。默认 cpu；cuda 需 .venv-gpu（RTX 5060）")
    ap.add_argument("--dry-run", action="store_true", help="不写文件，只报耗时")
    ap.add_argument("--overwrite", action="store_true", help="已存在也重建")
    ap.add_argument("--verify", action="store_true", help="只校验已有缓存")
    ap.add_argument("--allow-unknown-input", action="store_true")
    a = ap.parse_args()

    if a.verify:
        return _verify(a.set)

    target = TRAIN if a.set == "train" else PUBLIC
    guard_public_only(target, a.allow_unknown_input)
    groups = [g.strip() for g in a.groups.split(",")] if a.groups else None
    items = (enum_train(groups, a.limit) if a.set == "train" else enum_val(a.limit))
    if not items:
        print("没有匹配的视频")
        return 2
    print(f"热图缓存（set={a.set}）：{len(items)} 条公开视频 → {heat_dir(a.set)}")
    if not a.dry_run:
        print(f"预计体积 ≈ {len(items) * 0.13:.1f} GB（按每条约 130 帧 × 884 KB 估）")

    try:
        sess = make_session(ONNX, a.device)
    except Exception as e:  # noqa: BLE001
        print(f"✗ 建会话失败（device={a.device}）：{e}")
        return 3
    provider = sess.get_providers()[0]
    print(f"device={a.device}  provider={provider}  ort={ort_version()}")
    t0 = time.perf_counter()
    tot = {"decode": 0.0, "prep": 0.0, "infer": 0.0}
    n_frames = 0
    n_mb = 0.0
    for i, it in enumerate(items, 1):
        r = run_one(it, sess, a.overwrite, a.dry_run, provider, a.set)
        for k in tot:
            tot[k] += float(r.get(f"{k}_sec") or 0.0)
        n_frames += int(r.get("n_frames") or 0)
        n_mb += float(r.get("mb") or 0.0)
        tag = "跳过" if r.get("skipped") else ("干跑" if r.get("dry_run") else "完成")
        extra = ""
        if r.get("skipped") and r.get("device_changed"):
            extra = f"  ⚠ 该缓存由 {r['head_device']} 生成"
        print(f"[{i}/{len(items)}] {r['video_id']:22s} {tag} "
              f"frames={r.get('n_frames')} sec={r.get('sec')} mb={r.get('mb')}{extra}",
              flush=True)
    wall = time.perf_counter() - t0
    print(f"\n总耗时 {wall:.1f}s / 共 {n_frames} 帧 / 新写 {n_mb/1000:.2f} GB"
          + (f" / {n_frames/wall:.2f} fps" if wall > 0 else ""))
    if any(tot.values()):
        print("分项（新算部分）：" + "  ".join(
            f"{k}={v:.0f}s({100*v/max(wall,1e-9):.0f}%)" for k, v in tot.items()))
        print(f"  ⇒ 只有 infer 那 {100*tot['infer']/max(wall,1e-9):.0f}% 会被 GPU 加速；"
              f"解码/预处理换卡也不会变快")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
