"""E1/E4 本地可执行实验：解码阈值敏感度 + 坐标往返一致性 + CPU 推理时延标定。

    py -3.11 -m A_tools.verify_detector                    # 合成帧，无需任何数据集
    py -3.11 -m A_tools.verify_detector --real <某视频路径> # 额外跑真实视频(需 av + numpy)

为什么要先做这个：
    1. 训练集还没下完，但 ball.onnx 已在仓库里 —— 检测层 90% 的结论（输入输出语义、
       坐标反变换、阈值行为、CPU 时延）都不需要数据集就能拿到；
    2. 拿到"CPU 单帧时延"后才能定量回答"本地能砍多少测试集"，而不是拍脑袋；
    3. 这是 A 的第一份交付物（检测器分析文档）的原始数据来源。

铁律（对应团队文档 4.2）：一次只改一个变量。本脚本只扫 SCORE_TH，其它一律固定。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .io_utils import describe_onnx

REPO = Path(__file__).resolve().parent.parent
ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"
IN_H, IN_W = 288, 512
SIZE = (1920, 1080)  # 评测分辨率；用等比合成便于判定坐标误差

# 与 ball_detector.py 完全一致的预处理（刻意复制而非 import，避免 import 时
# 触发 solution.py 里的 TRT 依赖）
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(frame_rgb: np.ndarray) -> np.ndarray:
    import cv2

    x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    x = x.astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def make_session(onnx_path: Path, threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
    return sess, providers


# ── 合成帧：在纯色背景上画一个已知像素位置的实心圆 ──────────────────────────
def synth_frame(cx: float, cy: float, r: int = 6, bg: int = 40, fg: int = 250) -> np.ndarray:
    import cv2

    f = np.full((SIZE[1], SIZE[0], 3), bg, np.uint8)
    cv2.circle(f, (int(round(cx)), int(round(cy))), r, (fg, fg, fg), -1)
    return f


def decode(heat: np.ndarray, th: float, out_channel: int = 1):
    """复刻 ball_detector.detect 的解码段（热图值加权质心 + mask 最大值当置信度）。"""
    h = heat[out_channel]
    mask = h > th
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    w = h[ys, xs].astype(np.float64)
    total = w.sum()
    return {
        "cx": float((xs * w).sum() / total),
        "cy": float((ys * w).sum() / total),
        "conf": float(h[mask].max()),
        "mask_px": int(mask.sum()),
    }


def run_stack(sess, frames: list[np.ndarray]) -> np.ndarray:
    """按 ball_detector 的 3 帧滑动栈语义跑一遍，返回最后一次推理的热图 (C,H,W)。"""
    blank = normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
    buf = [blank, blank]
    out = None
    for f in frames:
        buf.append(normalize(f))
        buf = buf[-3:]
        inp = np.concatenate(buf, axis=0)[None].astype(np.float32)
        name = sess.get_inputs()[0].name
        out = sess.run(None, {name: inp})[0][0]
    return out


# ── E4：坐标往返一致性 ─────────────────────────────────────────────────────
def e4_roundtrip() -> int:
    """不依赖模型：只验证 `x = cx * orig_w / IN_W` 这条映射在 1920x1080 下是否自洽。

    做法：把一个已知原图坐标 (X,Y) 映射到热图坐标 (cx,cy)，再按 ball_detector 的
    公式映射回来，检查是否回到 (X,Y)。同时给出热图 1 px 对应的原图像素数。
    """
    print("── E4 坐标往返一致性 ──────────────────────────────────")
    W, H = SIZE
    ok = True
    for X, Y in [(0.0, 0.0), (10.0, 20.0), (960.0, 540.0), (1919.0, 1079.0),
                 (123.456, 987.654)]:
        cx, cy = X * IN_W / W, Y * IN_H / H
        bx = cx * W / IN_W
        by = cy * H / IN_H
        err = max(abs(bx - X), abs(by - Y))
        print(f"   原图({X:>8.3f},{Y:>8.3f}) -> 热图({cx:>7.3f},{cy:>7.3f}) -> 回原图"
              f"({bx:>8.3f},{by:>8.3f})  往返误差 {err:.3e} px")
        ok &= err < 1e-9
    sx, sy = W / IN_W, H / IN_H
    print(f"   量化粒度：热图 1px = 原图 {sx:.4f} px (x) / {sy:.4f} px (y)"
          f"；x y 比例 {'相同' if abs(sx - sy) < 1e-9 else '不同！需分别处理'}")
    print(f"   结论：{'往返无误差（映射实现正确）' if ok else '存在误差，需检查'}"
          f"；热图量化本身是 {sx:.2f}px 级别的下界，比 50px 容差小一个量级，不是主要误差源")
    return 0 if ok else 1


# ── ONNX 元信息 ───────────────────────────────────────────────────────────
def show_onnx(onnx_path: Path, sess) -> None:
    print("── ball.onnx 真实输入/输出（ONNX Runtime 视角）──────────")
    for i in sess.get_inputs():
        print(f"   IN  name={i.name!r} shape={i.shape} type={i.type}")
    for o in sess.get_outputs():
        print(f"   OUT name={o.name!r} shape={o.shape} type={o.type}")
    try:
        info = describe_onnx(onnx_path)
        print(f"   opset={info['opset']} producer={info['producer']!r} "
              f"n_nodes={info['n_nodes']} Sigmoid x{info['n_sigmoid']}")
        print(f"   tail ops: {info['last_nodes']}")
        top = sorted(info["op_types"].items(), key=lambda kv: -kv[1])[:8]
        print(f"   主要算子: {top}")
    except ImportError:
        print("   （未装 onnx 包，跳过图结构检查；onnxruntime 已给出足够的 shape 信息）")
    except Exception as e:  # noqa: BLE001
        print(f"   （onnx 图结构检查失败：{type(e).__name__}: {e}）")


# ── E1 + 时延标定 ─────────────────────────────────────────────────────────
def e1_threshold(sess, ths: list[float]) -> dict:
    print("\n── E1 解码阈值敏感度（合成帧：球心已知，背景干净）───────")
    W, H = SIZE
    points = [(480.0, 300.0), (960.0, 540.0), (1440.0, 800.0)]
    frames = [synth_frame(x, y) for x, y in points]

    heat = run_stack(sess, frames)
    print(f"   热图 shape={heat.shape} dtype={heat.dtype} "
          f"值域=[{heat.min():.4f}, {heat.max():.4f}]")
    if heat.ndim == 3:
        for c in range(heat.shape[0]):
            ch = heat[c]
            print(f"     ch{c}: max={ch.max():.4f} mean={ch.mean():.6f} "
                  f">>0.7 像素数={int((ch > 0.7).sum())}")

    rows = []
    for th in ths:
        d = decode(heat, th)
        if d is None:
            rows.append((th, None))
            print(f"   SCORE_TH={th:<4} → 无输出（mask 全空）")
            continue
        px, py = d["cx"] * W / IN_W, d["cy"] * H / IN_H
        # 与最后一个合成点比较（栈语义下 ch1 对应"中间帧"，此处只做量级判断）
        ref = points[-1]
        err = ((px - ref[0]) ** 2 + (py - ref[1]) ** 2) ** 0.5
        rows.append((th, d, px, py, err))
        print(f"   SCORE_TH={th:<4} → mask {d['mask_px']:>5}px  质心原图"
              f"({px:>8.2f},{py:>8.2f})  conf={d['conf']:.4f}  距参考点 {err:>8.2f}px")
    n_found = sum(1 for r in rows if r[1] is not None)
    print(f"   小结：{n_found}/{len(ths)} 个阈值下能解出点；"
          f"阈值越高 mask 越小 → 质心越易被单个高响应区主导")
    # 注意：rows 里的 (th, d, px, py, err) 必须一并落盘，否则 E1 阈值敏感度
    # 只剩屏幕输出、JSON 无法复算（曾漏掉过一次，勿删）。
    return {
        "heat_stats": {
            "shape": list(heat.shape),
            "min": float(heat.min()), "max": float(heat.max()),
            "per_channel": [
                {"ch": c, "max": float(heat[c].max()), "mean": float(heat[c].mean()),
                 "gt_0_7_px": int((heat[c] > 0.7).sum())}
                for c in range(heat.shape[0])
            ] if heat.ndim == 3 else [],
        },
        "e1_thresholds": [
            {"th": r[0],
             "mask_px": r[1]["mask_px"],
             "cx_heat": r[1]["cx"], "cy_heat": r[1]["cy"],
             "conf": r[1]["conf"],
             "x_orig": r[2], "y_orig": r[3], "err_px": r[4]}
            if r[1] is not None else {"th": r[0], "result": None}
            for r in rows
        ],
    }


def bench_latency(sess, n: int = 30, threads: int | None = None) -> dict:
    print(f"\n── CPU 推理时延标定（{n} 次，线程={threads or '默认'}）──────────")
    inp = np.zeros((1, 9, IN_H, IN_W), np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(3):  # warmup：ORT 首次会做图优化/内存池分配
        sess.run(None, {name: inp})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {name: inp})
        ts.append(time.perf_counter() - t0)
    ts.sort()
    med = ts[len(ts) // 2]
    res = {"n": n, "mean_ms": 1000 * sum(ts) / n, "median_ms": 1000 * med,
           "p90_ms": 1000 * ts[int(0.9 * (n - 1))], "model_only_fps": 1.0 / med,
           "threads": threads}
    print(f"   纯模型前向：中位 {res['median_ms']:.2f} ms/帧  "
          f"均值 {res['mean_ms']:.2f} ms  p90 {res['p90_ms']:.2f} ms  "
          f"→ 上限 {res['model_only_fps']:.1f} fps（不含预处理/解码/IO）")
    print("   ⚠ 这是本地 CPU 数字，不能当官方 FPS；官方口径见 run_status.performance")
    return res


def real_video_probe(sess, path: Path, max_frames: int, th: float) -> None:
    print(f"\n── 真实视频抽帧探测：{path.name} ───────────────────────")
    try:
        import av
    except ImportError:
        print("   av 未安装，跳过")
        return
    container = av.open(str(path))
    stream = container.streams.video[0]
    W, H = stream.codec_context.width, stream.codec_context.height
    print(f"   {W}x{H} fps={stream.average_rate} frames≈{stream.frames or '?'}")
    blank = normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
    buf = [blank, blank]
    name = sess.get_inputs()[0].name
    n, hit, confs = 0, 0, []
    for frame in container.decode(stream):
        if n >= max_frames:
            break
        rgb = frame.to_ndarray(format="rgb24")
        buf.append(normalize(rgb))
        buf = buf[-3:]
        inp = np.concatenate(buf, axis=0)[None].astype(np.float32)
        heat = sess.run(None, {name: inp})[0][0]
        d = decode(heat, th)
        n += 1
        if d is not None:
            hit += 1
            confs.append(d["conf"])
    container.close()
    print(f"   跑 {n} 帧：SCORE_TH={th} 下 {hit} 帧有输出（{100.0 * hit / max(n, 1):.1f}%），"
          f"conf 中位 {np.median(confs) if confs else float('nan'):.4f}")
    print("   ⚠ 合成帧会明显高估检出率；这里只用来验证『真实输入能跑通 + 时延量级』")


def main() -> int:
    ap = argparse.ArgumentParser(description="A 的检测层本地验证（无需数据集）")
    ap.add_argument("--onnx", default=str(ONNX))
    ap.add_argument("--th", default="0.5,0.6,0.7,0.8,0.9",
                    help="E1 扫描的 SCORE_TH 列表")
    ap.add_argument("--bench", type=int, default=30, help="时延标定次数，0 表示跳过")
    ap.add_argument("--threads", type=int, default=None, help="ORT intra_op 线程数")
    ap.add_argument("--real", default=None, help="可选：真实视频路径")
    ap.add_argument("--real-frames", type=int, default=200)
    ap.add_argument("--out", default=None, help="把结果 JSON 写到该路径")
    a = ap.parse_args()

    onnx_path = Path(a.onnx)
    if not onnx_path.exists():
        print(f"找不到权重：{onnx_path}")
        return 2

    sess, providers = make_session(onnx_path, a.threads)
    print(f"ONNX Runtime {__import__('onnxruntime').__version__}  providers={providers}")
    print(f"权重 {onnx_path.name}  {onnx_path.stat().st_size / 1e6:.2f} MB\n")

    show_onnx(onnx_path, sess)
    rc = e4_roundtrip()
    ths = [float(t) for t in a.th.split(",") if t.strip()]
    result: dict = {"onnx": str(onnx_path), "providers": providers}
    result.update(e1_threshold(sess, ths))
    if a.bench:
        result["latency"] = bench_latency(sess, a.bench, a.threads)
    if a.real:
        real_video_probe(sess, Path(a.real), a.real_frames, ths[len(ths) // 2])

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False),
                               encoding="utf-8")
        print(f"\n结果已写入 {a.out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
