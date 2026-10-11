"""本地依赖 / 能力自检（成员 A）。

    py -3.11 -m A_tools.check_local_env

只报告，不安装。CPU/GPU 能力分开判定：本地只要求"能跑 A 的离线实验"，
不要求复现官方 GPU 全流程。
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# 官方契约版本（仅 numpy / onnxruntime 在本地可校验；torch/trt 本地不装）
EXPECTED = {
    "numpy": "1.26.4",
    "onnxruntime": "1.18.1",
}

# name -> (用途, 是否"没有就跑不了 A 的本地实验")
REQUIRED = {
    "numpy": ("预处理/数值（官方契约 1.26.4）", True),
    "cv2": ("ball_detector._normalize 的 resize", True),
    "av": ("core/decoder.py CPU 解码路径", False),
    "onnx": ("读取 ball.onnx 的图结构", False),
    "onnxruntime": ("本地 CPU 跑 ball.onnx", True),
    "matplotlib": ("轨迹/热图可视化", False),
    "scipy": ("拟合/插值/局部极值", False),
    "pandas": ("实验对照表", False),
    "tqdm": ("进度条", False),
    "PIL": ("图片读写", False),
}

# 本地预期缺失，缺失不算问题
EXPECTED_ABSENT = {
    "torch": "本地无 sm_120 轮子；A 的本地实验不需要",
    "tensorrt": "仅远端服务器 + 8.6 契约",
    "pycuda": "仅篮球参考实现使用",
}


def probe(mod: str) -> tuple[bool, str]:
    try:
        m = importlib.import_module(mod)
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    return True, str(getattr(m, "__version__", "?"))


def main() -> int:
    print(f"python  : {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        print("  ⚠ 官方镜像基础镜像是 p3.10，本机 3.11 属可接受的本地近似；"
              "但 numpy==1.26.4 要求 <3.12，不要用 3.13。")

    hard_missing: list[str] = []
    print("\n── A 的本地依赖 ─────────────────────────────────────────")
    for mod, (why, needed) in REQUIRED.items():
        ok, info = probe(mod)
        mark = "OK  " if ok else ("MISS" if needed else "miss")
        print(f"  {mark} {mod:<14} {info:<28} {why}")
        if not ok and needed:
            hard_missing.append(mod)
        if ok and mod in EXPECTED and info != EXPECTED[mod]:
            print(f"       ⚠ 契约版本应为 {EXPECTED[mod]}，实际 {info}"
                  f"（本地实验影响小，但结论不能当官方数据）")

    print("\n── 预期本地缺失（不算失败）────────────────────────────")
    for mod, why in EXPECTED_ABSENT.items():
        ok, info = probe(mod)
        if ok:
            print(f"  OK   {mod:<14} {info:<28} 已装（{why}）")
        else:
            print(f"  --   {mod:<14} {'未装':<28} {why}")

    print("\n── 外部能力 ────────────────────────────────────────────")
    ff = shutil.which("ffmpeg")
    print(f"  {'OK  ' if ff else 'MISS'} ffmpeg            {ff or 'PATH 里没有（只有 CPU 解码路径需要它）'}")

    print("\n── 权重与数据 ──────────────────────────────────────────")
    w = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"
    print(f"  {'OK  ' if w.exists() else 'MISS'} ball.onnx         "
          f"{w.stat().st_size if w.exists() else '缺失'} bytes")
    for name, p in (
        ("验证集 public_data", REPO / "pingpang" / "public_data"),
        ("验证集 manifest", REPO / "pingpang" / "public_data" / "manifest.json"),
        ("训练集 train_data", REPO / "pingpang" / "train_data"),
    ):
        print(f"  {'OK  ' if p.exists() else 'MISS'} {name:<18} {p}")
        if p.suffix == ".json" and p.exists():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict) and isinstance(doc.get("videos"), list):
                    print(f"        └ 比赛 schema，{len(doc['videos'])} 条视频")
                else:
                    print(f"        └ 非比赛 schema，顶层键: {list(doc)[:8]}")
            except Exception as e:  # noqa: BLE001
                print(f"        └ 读取失败: {e}")

    print()
    if hard_missing:
        print(f"结论：本地还不能开工，缺少 {hard_missing}")
        print("      安装： py -3.11 -m venv .venv")
        print("             .venv\\Scripts\\python -m pip install -r requirements-local.txt")
        return 1
    print("结论：A 的本地实验环境就绪（无需 GPU）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
