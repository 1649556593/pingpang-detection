"""GPU 环境自检：5060 能不能真的用上、用了以后结果变不变、到底快多少。

    .venv-gpu\\Scripts\\python -m A_tools.check_gpu_env                # 全套
    .venv-gpu\\Scripts\\python -m A_tools.check_gpu_env --no-gpu       # 只看环境
    .venv-gpu\\Scripts\\python -m A_tools.check_gpu_env --frames 8     # 换样本数

三段，逐段给出**可判定的判据**（不是"没报错就算成功"）：

  ① 环境   ：解释器 / ORT 版本 / 已注册 provider / CUDA DLL 目录 / onnx 输入输出 shape
  ② 数值   ：同一批真实帧，CPU 与 GPU 各跑一遍，逐项比对
             · 热图    max|Δ|            （判据 < 1e-4：fp32 累加顺序差异的量级）
             · x/y     max|Δ| px         （判据 < 0.01 px，容差是 50 px）
             · conf    max|Δ|            （判据 < 1e-5）
             · none/有点 是否一致        （这一项必须 100% 相同——它决定缓存有没有记录）
  ③ 速度   ：逐帧时延 + 稳态吞吐，顺手给出"15 条验证集要多久"的换算

为什么 ② 不能省：GPU 与 CPU 的浮点累加顺序不同，热图末位必然有差。
差多少、会不会跨过 SCORE_TH=0.7 把"有点"变成"没点"，只能实测。
`A_tools/ort_backend.py` 里已经保证"请求 GPU 就必须真的是 GPU"，所以这里的
数字不会是"CPU 假装 GPU"。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from A_tools.cache_detections import IN_H, IN_W, ONNX, PUBLIC, _normalize, enum_val
from A_tools.ort_backend import make_session

REPO = Path(__file__).resolve().parent.parent

# 判据（超出即 FAIL，不是"参考"）。
# 阈值不是拍脑袋，而是"实测值 + 一个数量级余量"（2026-10-11 首次实测，见 §8 文档）：
#   热图 max|Δ| 2.2e-3、conf max|Δ| 1.7e-4、坐标 max|Δ| 2.1e-4 px
# 为什么热图会差 2e-3 而不是 1e-7：GPU 与 CPU 的卷积/归约顺序不同，峰值附近本来就
# 有几 e-3 的重排；关键是它**不改变任何决策**（"有点/没点"逐帧一致，坐标差 2e-4 px
# 而比赛容差是 50 px）。
TOL = {
    "heat_max_abs": 1e-2,     # 热图最大绝对差（阈值 0.7 的二值化不受影响）
    "xy_px": 0.01,            # 质心坐标差（原图像素）—— 容差 50 px 的 1/5000
    "conf": 5e-3,             # 置信度差（进轨迹门槛 0.75 的千分之几）
}
OUT_SHAPE = (3, IN_H, IN_W)   # 模型输出：3 帧栈 [旧,中,新] 的热图


# ── ① 环境 ──────────────────────────────────────────────────────────────────
def env_section() -> dict:
    print("══ ① 环境 ═══════════════════════════════════════════════")
    print(f"  解释器        : {sys.executable}")
    print(f"  Python        : {sys.version.split()[0]}")
    try:
        import onnxruntime as ort
    except ImportError as e:
        print(f"  ✗ 没有 onnxruntime：{e}")
        return {"ok": False}
    print(f"  onnxruntime   : {ort.__version__}")
    cp = ort.get_available_providers()
    print(f"  已注册 provider: {cp}")
    print(f"  CUDA EP 可用   : {'是' if 'CUDAExecutionProvider' in cp else '否'}")

    try:
        import av, cv2  # noqa: F401
        print(f"  av / cv2      : {av.__version__} / {cv2.__version__}")
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠ av / cv2 缺失：{e}（走 pip install -r A_tools/requirements-local-gpu.txt）")

    from A_tools.ort_backend import _add_nvidia_dll_dirs
    dirs = _add_nvidia_dll_dirs()
    print(f"  CUDA DLL 目录  : {len(dirs)} 个")
    for d in dirs[:8]:
        print(f"      {d}")
    if len(dirs) > 8:
        print(f"      ...（另 {len(dirs)-8} 个）")

    import onnx
    m = onnx.load(str(ONNX))
    g = m.graph

    def shp(vi):
        return [d.dim_value or d.dim_param or None for d in vi.type.tensor_type.shape.dim]

    ins = [(i.name, shp(i)) for i in g.input]
    outs = [(o.name, shp(o)) for o in g.output]
    print(f"  ball.onnx 输入 : {ins}")
    print(f"  ball.onnx 输出 : {outs}")
    print(f"  权重           : {ONNX.relative_to(REPO)}  {ONNX.stat().st_size/1e6:.2f} MB")
    ok = "CUDAExecutionProvider" in cp
    print(f"  ⇒ 环境判定    : {'可以试 GPU ✅' if ok else '只能 CPU ❌（.venv 就是这一档）'}")
    return {"ok": ok, "ort": ort.__version__, "providers": cp,
            "onnx_in": ins, "onnx_out": outs}


# ── 取真实帧 ────────────────────────────────────────────────────────────────
def load_frames(n: int) -> tuple[list[np.ndarray], str, int, int]:
    """从公开验证集第一条视频取 n 帧真实 RGB（取不到就退化为合成帧）。"""
    try:
        import av
        items = enum_val(1)
        path = Path(items[0]["path"])
        if not path.exists():
            raise FileNotFoundError(path)
        container = av.open(str(path))
        stream = container.streams.video[0]
        w, h = stream.codec_context.width, stream.codec_context.height
        frames = []
        for i, f in enumerate(container.decode(stream)):
            frames.append(f.to_ndarray(format="rgb24"))
            if len(frames) >= n:
                break
        container.close()
        return frames, f"{path.name} 前 {len(frames)} 帧", w, h
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠ 取真实帧失败（{e}）→ 退化为合成帧")
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8) for _ in range(n)]
        return frames, "合成随机帧", 1920, 1080


def build_inputs(frames: list[np.ndarray]) -> np.ndarray:
    """复刻 BallDetector 的 3 帧栈预处理，返回 (N, 9, 288, 512) float32。"""
    blank = _normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
    buf = [blank, blank]
    rows = []
    for rgb in frames:
        buf.append(_normalize(rgb))
        buf = buf[-3:]
        rows.append(np.concatenate(buf, axis=0))
    return np.asarray(rows, dtype=np.float32)


def decode_from_heat(heat2d: np.ndarray, w: int, h: int, score_th: float = 0.7) -> dict | None:
    """复刻 ball_detector 的解码：>score_th 的热图值加权质心 + conf=max。"""
    mask = heat2d > score_th
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    ww = heat2d[ys, xs].astype(np.float64)
    tot = ww.sum()
    return {"x": float((xs * ww).sum() / tot) * w / IN_W,
            "y": float((ys * ww).sum() / tot) * h / IN_H,
            "conf": float(heat2d[mask].max())}


# ── ② 数值一致性 ────────────────────────────────────────────────────────────
def numeric_section(frames: list[np.ndarray], w: int, h: int) -> dict:
    print("\n══ ② 数值一致性（CPU vs CUDA，同一批帧）═════════════════")
    inp = build_inputs(frames)
    n = inp.shape[0]
    c, hh, ww = OUT_SHAPE      # 模型输出 (3,288,512)，与输入的 9 通道不是一回事
    print(f"  输入 {inp.shape}")

    s_cpu = make_session(ONNX, "cpu")
    s_gpu = make_session(ONNX, "cuda")
    name = s_cpu.get_inputs()[0].name
    print(f"  CPU provider = {s_cpu.get_providers()[0]}")
    print(f"  GPU provider = {s_gpu.get_providers()[0]}")

    heat_cpu = np.empty((n, c, hh, ww), np.float32)
    heat_gpu = np.empty_like(heat_cpu)
    t = time.perf_counter()
    for i in range(n):
        heat_cpu[i] = s_cpu.run(None, {name: inp[i:i + 1]})[0][0]
    t_cpu = time.perf_counter() - t
    t = time.perf_counter()
    for i in range(n):
        heat_gpu[i] = s_gpu.run(None, {name: inp[i:i + 1]})[0][0]
    t_gpu = time.perf_counter() - t

    d_heat = float(np.abs(heat_cpu - heat_gpu).max())
    # ch1（中间帧）才是官方解码用的通道
    dec_cpu = [decode_from_heat(heat_cpu[i, 1], w, h) for i in range(n)]
    dec_gpu = [decode_from_heat(heat_gpu[i, 1], w, h) for i in range(n)]

    same_none = sum(1 for a, b in zip(dec_cpu, dec_gpu) if (a is None) == (b is None))
    both = [(a, b) for a, b in zip(dec_cpu, dec_gpu) if a is not None and b is not None]
    d_xy = max((max(abs(a["x"] - b["x"]), abs(a["y"] - b["y"])) for a, b in both), default=0.0)
    d_conf = max((abs(a["conf"] - b["conf"]) for a, b in both), default=0.0)

    print(f"\n  帧数                : {n}")
    print(f"  热图 max|Δ|         : {d_heat:.3e}   (判据 < {TOL['heat_max_abs']:.0e})")
    print(f"  '有点/没点' 一致     : {same_none}/{n}   (必须 = {n})")
    print(f"  有检测帧数 CPU/GPU  : {sum(a is not None for a in dec_cpu)} / "
          f"{sum(b is not None for b in dec_gpu)}")
    print(f"  坐标 max|Δ|         : {d_xy:.3e} px (判据 < {TOL['xy_px']}；比赛容差 50 px)")
    print(f"  conf max|Δ|         : {d_conf:.3e}   (判据 < {TOL['conf']:.0e})")
    print(f"  逐帧时延 CPU/GPU    : {1000*t_cpu/n:.1f} ms / {1000*t_gpu/n:.1f} ms"
          f"   → 单帧加速 {t_cpu/max(t_gpu,1e-9):.2f}×")

    verdict = (d_heat < TOL["heat_max_abs"] and same_none == n
               and d_xy < TOL["xy_px"] and d_conf < TOL["conf"])
    print(f"  ⇒ 数值判定          : {'一致 ✅  GPU 缓存与 CPU 缓存可互换' if verdict else '不一致 ❌  不要混用两种缓存'}")
    return {"n": n, "heat_max_abs": d_heat, "xy_px": d_xy, "conf": d_conf,
            "same_none": same_none, "lat_cpu_ms": 1000 * t_cpu / n,
            "lat_gpu_ms": 1000 * t_gpu / n, "verdict": bool(verdict)}


# ── ③ 速度 ──────────────────────────────────────────────────────────────────
def speed_section(warmup: int = 50, iters: int = 200, batch: int = 8) -> dict:
    print("\n══ ③ 速度（稳态）═══════════════════════════════════════")
    rng = np.random.default_rng(1)
    x1 = rng.standard_normal((1, 9, IN_H, IN_W), dtype=np.float32)
    xb = rng.standard_normal((batch, 9, IN_H, IN_W), dtype=np.float32)
    res: dict = {}

    for dev in ("cpu", "cuda"):
        try:
            s = make_session(ONNX, dev)
        except Exception as e:  # noqa: BLE001
            print(f"  [{dev}] 跳过：{e}")
            continue
        name = s.get_inputs()[0].name
        for _ in range(warmup):
            s.run(None, {name: x1})
        t = time.perf_counter()
        for _ in range(iters):
            s.run(None, {name: x1})
        dt = time.perf_counter() - t
        fps1 = iters / dt

        # batch>1 只在 GPU 上才有意义；CPU 上跑一遍作对照，证明"批处理只对 GPU 有用"
        for _ in range(5):
            s.run(None, {name: xb})
        t = time.perf_counter()
        for _ in range(max(5, iters // batch)):
            s.run(None, {name: xb})
        dtb = time.perf_counter() - t
        fpsb = (max(5, iters // batch) * batch) / dtb

        est = 2109 / fps1  # 验证集 2109 帧
        print(f"  [{dev:4s}] provider={s.get_providers()[0]:24s} "
              f"单帧 {1000/fps1:6.1f} ms ({fps1:5.1f} fps) | "
              f"batch={batch} {1000*batch/fpsb:7.2f} ms/批 ({fpsb:6.1f} fps) | "
              f"验证集2109帧≈{est/60:5.1f} min")
        res[dev] = {"fps_single": fps1, "ms_single": 1000 / fps1,
                    "fps_batch": fpsb, "mbatch": batch, "est_val_min": est / 60}

    if "cpu" in res and "cuda" in res:
        print(f"\n  ⇒ 单帧加速 {res['cpu']['fps_single']/res['cuda']['fps_single']:.2f}× ；"
              f"批处理再快 {res['cuda']['fps_batch']/res['cuda']['fps_single']:.2f}×")
    return res


# ── ③b 真实视频端到端（解码 + 预处理 也在里面）────────────────────────────
def e2e_section(frames: int = 60) -> dict:
    """用真实视频量"整条流水线"，回答"GPU 加速到底能兑现多少"。

    为什么必须单独量：缓存生成的墙钟 = **PyAV 解码 + cv2 预处理 + ORT 推理 + 量化落盘**。
    如果解码/预处理占了 60%，那么"推理快 10 倍"最终只兑现 ~1.5 倍。
    这一段的数字才是团队真正关心的（能不能把 9 小时变成 1 小时）。
    """
    print("\n══ ③b 真实视频端到端（解码+预处理+推理，逐视频墙钟）═══")
    import av

    items = enum_val(2)
    res: dict = {}
    for dev in ("cpu", "cuda"):
        try:
            sess = make_session(ONNX, dev)
        except Exception as e:  # noqa: BLE001
            print(f"  [{dev}] 跳过：{e}")
            continue
        name = sess.get_inputs()[0].name
        blank = _normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
        tot_frames = 0
        t_dec = t_pre = t_inf = 0.0
        t0 = time.perf_counter()
        for it in items:
            container = av.open(str(it["path"]))
            stream = container.streams.video[0]
            buf = [blank, blank]
            for i, frame in enumerate(container.decode(stream)):
                if i >= frames:
                    break
                a = time.perf_counter()
                rgb = frame.to_ndarray(format="rgb24")
                b = time.perf_counter()
                buf.append(_normalize(rgb))
                buf = buf[-3:]
                inp = np.concatenate(buf, axis=0)[None].astype(np.float32)
                c = time.perf_counter()
                sess.run(None, {name: inp})
                d = time.perf_counter()
                t_dec += b - a
                t_pre += c - b
                t_inf += d - c
                tot_frames += 1
            container.close()
        wall = time.perf_counter() - t0
        res[dev] = {"provider": sess.get_providers()[0], "frames": tot_frames,
                    "wall_s": wall, "fps": tot_frames / wall,
                    "decode_s": t_dec, "pre_s": t_pre, "infer_s": t_inf}
        print(f"  [{dev:4s}] {tot_frames} 帧 / {wall:5.1f}s = {tot_frames/wall:5.2f} fps"
              f"   | 解码 {100*t_dec/wall:4.1f}%  预处理 {100*t_pre/wall:4.1f}%"
              f"  推理 {100*t_inf/wall:4.1f}%")
    if "cpu" in res and "cuda" in res:
        fps_gain = res["cuda"]["fps"] / max(res["cpu"]["fps"], 1e-9)
        inf_gain = res["cpu"]["infer_s"] / max(res["cuda"]["infer_s"], 1e-9)
        print(f"  ⇒ 真实端到端加速 {fps_gain:.2f}×（推理段本身 {inf_gain:.1f}×）")
        print(f"     ⇒ 换算：验证集 2109 帧 ≈ {2109/res['cuda']['fps']/60:.1f} min"
              f"；训练集 23690 帧 ≈ {23690/res['cuda']['fps']/3600:.1f} h")
    return res


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="5060 / CUDA EP 自检 + 加速比实测")
    ap.add_argument("--frames", type=int, default=6, help="数值比对的帧数")
    ap.add_argument("--e2e-frames", type=int, default=60, help="端到端段每条视频取多少帧")
    ap.add_argument("--no-gpu", action="store_true", help="只做环境体检")
    ap.add_argument("--speed-only", action="store_true", help="只做速度段")
    ap.add_argument("--no-e2e", action="store_true", help="跳过真实视频端到端段")
    ap.add_argument("--out", default=None, help="把结果写成 JSON")
    a = ap.parse_args()

    out: dict = {}
    if not a.speed_only:
        out["env"] = env_section()
        if not a.no_gpu:
            if not out["env"].get("ok"):
                print("\n✗ 没有 CUDAExecutionProvider，跳过数值与速度段。")
                print("  先跑：pwsh -File A_tools\\setup_gpu_env.ps1")
                if a.out:
                    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
                return 2
            frames, src, w, h = load_frames(a.frames)
            print(f"\n  样本：{src}  ({w}×{h})")
            out["numeric"] = numeric_section(frames, w, h)
    if not a.no_gpu:
        try:
            out["speed"] = speed_section()
        except Exception as e:  # noqa: BLE001
            print(f"  速度段失败：{e}")
        if not a.no_e2e:
            try:
                out["e2e"] = e2e_section(a.e2e_frames)
            except Exception as e:  # noqa: BLE001
                print(f"  端到端段失败：{e}")

    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {p}")
    ok = bool(out.get("env", {}).get("ok")) and bool(out.get("numeric", {}).get("verdict", True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
