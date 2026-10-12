"""onnxruntime 会话构建 + 执行后端（CPU / RTX 5060 CUDA）选择。

╔═══════════════════════════════════════════════════════════════════════════════╗
║ 为什么需要这个文件（读懂这 20 行，胜过读十篇教程）                             ║
╚═══════════════════════════════════════════════════════════════════════════════╝
本机 RTX 5060 是 Blackwell **sm_120**，而官方契约的 `onnxruntime-gpu==1.18.1` 是
CUDA 11.8 构建（只编到 sm_90）⇒ CUDAExecutionProvider **加载失败**。
更坑的是：ORT 对"provider 加载失败"的处理是**静默回退 CPU**——
`ort.get_available_providers()` 里能看到 'CUDAExecutionProvider'，但真正
`InferenceSession(...)` 时会打一行 warning 然后用 CPU 跑完。于是"以为在用显卡、
其实在跑 CPU"是最容易发生的错误。

所以本模块的立场是：
  1. **显式声明后端**（cpu / cuda / auto），不猜；
  2. session 建好后**回读 `sess.get_providers()[0]`**，与请求不一致就抛错，
     而不是让调用方拿着 CPU 的结果当 GPU 的速度；
  3. CUDA 走 pip 轮子（`nvidia-*-cu12`）时，**必须先把 DLL 目录挂进搜索路径**，
     否则报的是 `LoadLibrary failed with error 126`（找不到 cudnn/cublas）。

CPU 后端行为与改造前**逐位一致**（同样的 SessionOptions、同样不设线程数），
所以 .venv（ORT 1.18.1）与 .venv-gpu（ORT 1.22.0）生成的缓存可以直接比对。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"

# 允许的后端名 → ORT provider
PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}


def _add_nvidia_dll_dirs() -> list[str]:
    """把 site-packages/nvidia/*/bin 与 */lib 挂进 DLL 搜索路径（Windows 必需）。

    为什么不能只靠 pip：`nvidia-cudnn-cu12` 这类轮子把 DLL 放在
    `<site-packages>/nvidia/cudnn/bin/`，这个目录**不在** PATH 里，
    Windows 的 LoadLibrary 不会去 site-packages 里翻，于是 ORT 报 error 126。
    Python 3.8+ 在 Windows 上默认不再搜 PATH 里的 DLL（`os.add_dll_directory` 才是正路），
    所以两个都要做：add_dll_directory（给 ORT 的 LoadLibrary）+ 前置 PATH（给 nvrtc/cudnn
    这类会**自己再去 LoadLibrary 兄弟 DLL** 的组件）。

    顺序：先加所有目录再 import onnxruntime —— 反过来就晚了。
    """
    added: list[str] = []
    if sys.platform != "win32":
        return added
    try:
        import site

        roots = []
        for sp in list(site.getsitepackages()) + [site.getusersitepackages()]:
            roots.append(Path(sp) / "nvidia")
    except Exception:  # noqa: BLE001
        roots = []
    # 兜底：直接按当前解释器位置推（venv 下 site.getsitepackages 偶尔不全）
    roots.append(Path(sys.prefix) / "Lib" / "site-packages" / "nvidia")

    for root in roots:
        if not root.is_dir():
            continue
        for pkg in sorted(root.iterdir()):
            if not pkg.is_dir():
                continue
            for sub in ("bin", "lib"):
                d = pkg / sub
                if d.is_dir() and (any(d.glob("*.dll"))):
                    s = str(d)
                    try:
                        os.add_dll_directory(s)
                    except OSError:
                        pass
                    os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
                    if s not in added:
                        added.append(s)
    return added


def make_session(onnx_path: str | Path = ONNX, device: str = "cpu",
                 log_severity: int = 3):
    """建 ORT 会话。device ∈ {cpu, cuda, auto}。

    · cpu  ：与改造前完全一致（不设 intra_op_num_threads —— 实测默认最快）
    · cuda ：挂 CUDA EP；**失败即抛错**，不静默回退
    · auto ：能上 GPU 就上，否则 CPU（并在返回值上标明实际后端）

    返回 InferenceSession；`sess.get_providers()[0]` 即真实后端。
    """
    device = (device or "cpu").lower()
    if device not in ("cpu", "cuda", "auto"):
        raise ValueError(f"device 只能是 cpu/cuda/auto，收到 {device!r}")

    import onnxruntime as ort

    if device == "cuda":
        dirs = _add_nvidia_dll_dirs()
        if dirs:
            print(f"  [ort] 已挂 {len(dirs)} 个 CUDA DLL 目录", file=sys.stderr)

    so = ort.SessionOptions()
    so.log_severity_level = int(log_severity)

    avail = ort.get_available_providers()
    if device == "cpu":
        wanted = ["CPUExecutionProvider"]
    elif device == "cuda":
        if "CUDAExecutionProvider" not in avail:
            raise RuntimeError(
                "当前解释器没有 CUDAExecutionProvider —— 你在用 CPU 版 onnxruntime。\n"
                f"  解释器：{sys.executable}\n"
                f"  已装 provider：{avail}\n"
                "  修法：用 .venv-gpu（见 A_tools/requirements-local-gpu.txt / A_tools/setup_gpu_env.ps1）")
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:  # auto
        wanted = ([p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
                  or ["CPUExecutionProvider"])

    try:
        sess = ort.InferenceSession(str(onnx_path), so, providers=wanted)
    except Exception as e:
        if device == "cuda":
            raise RuntimeError(
                f"CUDAExecutionProvider 装载失败：{e}\n"
                "  最常见原因：没挂 nvidia-*-cu12 的 DLL 目录，或缺 cuDNN/cuBLAS。\n"
                "  自检：.venv-gpu\\Scripts\\python -m A_tools.check_gpu_env") from e
        raise

    real = sess.get_providers()[0]
    if device != "auto" and real != PROVIDERS[device]:
        raise RuntimeError(
            f"请求 {PROVIDERS[device]} 但实际生效的是 {real}（ORT 静默回退了 CPU）。\n"
            f"  已装 provider：{avail}\n"
            "  绝不能在 CPU 上跑出数字却当成 GPU 的加速比 —— 所以这里直接失败。")
    return sess


def describe_session(sess) -> str:
    """一行描述：真实 provider + 输入输出 shape。"""
    ins = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    outs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    return f"provider={sess.get_providers()[0]} in={ins} out={outs}"
