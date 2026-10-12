"""多线程把 requirements 里要用的 wheel 直接下到本地目录（pip 在本机会空转 CPU）。

背景（2026-10-11 实测）：这台机器上 `pip install` 下 CUDA 轮子时，
进程 CPU 跑满而日志 20 分钟不前进（镜像实测 6 MB/s，但 pip 就是不走）。
同一条网络用 `urllib` 顺序下是 6.2 MB/s、多线程更快。所以：

    ① 先把这个脚本跑完（约 1~2 分钟拿全 1.2 GB 轮子）
    ② 再用 `pip install --no-index --find-links wheels/gpu <wheel 文件名...>` 离线装

好处：离线安装不碰网络；`wheels/gpu/` 留在本地，断网/镜像抽风也能重建 `.venv-gpu`。

    .venv\\Scripts\\python -m A_tools.fetch_wheels --index https://pypi.tuna.tsinghua.edu.cn/simple
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO / "wheels" / "gpu"

# (包名, 版本, 文件名片段或 None) —— 与 A_tools/requirements-local-gpu.txt 一一对应。
# 文件片段用来在"同版本多平台"里选中 Windows/cp311 的那个轮子。
WANTED: list[tuple[str, str, str | None]] = [
    ("numpy", "1.26.4", "cp311-cp311-win_amd64"),
    ("opencv-python", "4.10.0.84", "win_amd64"),
    ("av", "12.3.0", "cp311-cp311-win_amd64"),
    ("onnx", "1.16.2", "cp311-cp311-win_amd64"),
    ("scipy", "1.14.1", "cp311-cp311-win_amd64"),
    ("tqdm", "4.66.5", "py3-none-any"),
    ("Pillow", "10.4.0", "cp311-cp311-win_amd64"),
    ("pandas", "2.2.3", "cp311-cp311-win_amd64"),
    ("matplotlib", "3.9.2", "cp311-cp311-win_amd64"),
    ("onnxruntime-gpu", "1.22.0", "cp311-cp311-win_amd64"),
    ("nvidia-cuda-runtime-cu12", "12.4.127", "win_amd64"),
    ("nvidia-cuda-nvrtc-cu12", "12.4.127", "win_amd64"),
    ("nvidia-cublas-cu12", "12.4.5.8", "win_amd64"),
    ("nvidia-cufft-cu12", "11.2.1.3", "win_amd64"),
    ("nvidia-curand-cu12", "10.3.5.147", "win_amd64"),
    ("nvidia-cudnn-cu12", "9.8.0.87", "win_amd64"),
    # 传递依赖（pip 解析出来的）：缺了装不上
    ("coloredlogs", "15.0.1", "py3-none-any"),
    ("humanfriendly", "10.0", "py3-none-any"),
    ("flatbuffers", "25.2.10", None),
    ("packaging", "25.0", "py3-none-any"),
    ("protobuf", "6.31.1", None),
    ("sympy", "1.14.0", "py3-none-any"),
    ("mpmath", "1.3.0", "py3-none-any"),
    ("python-dateutil", "2.9.0.post0", "py3-none-any"),
    ("pytz", "2025.2", "py3-none-any"),
    ("tzdata", "2025.2", "py3-none-any"),
    ("six", "1.17.0", "py3-none-any"),
    ("contourpy", "1.3.3", "cp311-cp311-win_amd64"),
    ("cycler", "0.12.1", "py3-none-any"),
    ("fonttools", "4.59.0", "cp311-cp311-win_amd64"),
    ("kiwisolver", "1.4.8", "cp311-cp311-win_amd64"),
    ("pyparsing", "3.2.3", "py3-none-any"),
]


def index_of(base: str, pkg: str) -> list[str]:
    u = urljoin(base, pkg + "/")
    with urllib.request.urlopen(u, timeout=60) as r:
        return re.findall(r'href="([^"]+)"', r.read().decode("utf-8", "replace"))


def pick(base: str, pkg: str, ver: str, frag: str | None) -> str | None:
    links = index_of(base, pkg)
    cands = [l for l in links if f"-{ver}-" in l or f"_{ver}-" in l or f"/{ver}/" in l]
    if not cands:
        return None
    if frag:
        narrowed = [c for c in cands if frag in c]
        if narrowed:
            cands = narrowed
    else:
        win = [c for c in cands if "win_amd64" in c or "any" in c]
        if win:
            cands = win
    return urljoin(urljoin(base, pkg + "/"), cands[0])


def fetch(url: str, dest: Path, chunk: int = 1 << 20) -> tuple[str, int, float]:
    name = url.split("/")[-1].split("#")[0]
    out = dest / name
    t0 = time.perf_counter()
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(chunk)
            if not b:
                break
            f.write(b)
    tmp.replace(out)
    return name, out.stat().st_size, time.perf_counter() - t0


def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="多线程下载 .venv-gpu 需要的 wheel")
    ap.add_argument("--index", default="https://pypi.tuna.tsinghua.edu.cn/simple")
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"index = {a.index}\ndest  = {dest}\n")

    jobs: list[tuple[str, str]] = []
    missing: list[str] = []
    for pkg, ver, frag in WANTED:
        try:
            u = pick(a.index, pkg, ver, frag)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {pkg}=={ver} 索引失败：{e}")
            missing.append(f"{pkg}=={ver}")
            continue
        if not u:
            print(f"  ✗ {pkg}=={ver} 找不到匹配轮子（frag={frag}）")
            missing.append(f"{pkg}=={ver}")
            continue
        jobs.append((u, pkg))

    print(f"待下载 {len(jobs)} 个轮子（{a.workers} 线程）")
    t0 = time.perf_counter()
    total = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch, u, dest): pkg for u, pkg in jobs}
        for fut in futs:
            pkg = futs[fut]
            try:
                name, size, dt = fut.result()
                total += size
                print(f"  ok {pkg:26s} {size/1e6:8.1f} MB  {dt:5.1f}s  "
                      f"{size/1e6/max(dt,1e-9):5.2f} MB/s  {name}")
            except Exception as e:  # noqa: BLE001
                print(f"  ✗ {pkg}: {e}")
                missing.append(pkg)

    wall = time.perf_counter() - t0
    print(f"\n合计 {total/1e9:.2f} GB / {wall:.0f}s / 平均 {total/1e6/max(wall,1e-9):.2f} MB/s")
    if missing:
        print(f"缺 {len(missing)} 个：{missing}")
    print("\n下一步（离线安装）：")
    print(f'  .venv-gpu\\Scripts\\python -m pip install --no-index --find-links "{dest}" '
          "numpy opencv-python av onnx scipy tqdm Pillow pandas matplotlib "
          "onnxruntime-gpu nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 "
          "nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cudnn-cu12")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
