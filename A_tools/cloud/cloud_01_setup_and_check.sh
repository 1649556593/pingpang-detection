#!/usr/bin/env bash
# 成员 A｜云端阶段 1：装依赖 + 目录形态 + 官方环境自检（给队长/云端执行）
#
# 用法（在云端机器上，工程根目录下）：
#     cd /participant && bash A_tools/cloud/cloud_01_setup_and_check.sh
#
# 设计原则：
#   1. 与官方《赛题详情.md》方式一第 3、4 步**逐字一致**，不自创安装步骤；
#   2. 幂等：重复执行不会叠加软链、不会因为"已安装"而报错退出；
#   3. 不升级/不替换 torch、numpy、onnxruntime、tensorrt（赛题红线）；
#   4. 失败就明确失败——不做"看起来通过了"的掩盖。
set -uo pipefail

PY="${PY:-python3}"          # 镜像里 PATH 已指向 conda_env(py3.10)
ROOT="${ROOT:-/participant}"

echo "══ [1/4] 基础校验：位置 / Python / 关键包版本 ══════════════════════"
echo "工程根目录 : $ROOT"
if [ ! -f "$ROOT/pingpang/run.py" ]; then
  echo "✗ 找不到 $ROOT/pingpang/run.py —— 请确认工程已解压到 $ROOT（对应容器内 /participant）"
  exit 1
fi
"$PY" - <<'EOF'
import sys
print("Python     :", sys.version.split()[0], sys.executable)
assert sys.version_info[:2] == (3, 10), \
    f"镜像契约是 Python 3.10，实际 {sys.version.split()[0]}；请确认是否用错解释器"
try:
    import torch
    print("torch      :", torch.__version__, "cuda可用 =", torch.cuda.is_available())
    assert torch.__version__ == "2.1.2+cu118", f"torch 漂移: {torch.__version__}"
except ImportError:
    print("✗ torch 不可导入 —— 基础镜像异常，请勿自行升级安装")
    raise SystemExit(1)
try:
    import numpy, onnxruntime, tensorrt
    print("numpy      :", numpy.__version__)
    print("onnxruntime:", onnxruntime.__version__)
    print("tensorrt   :", tensorrt.__version__)
    assert numpy.__version__ == "1.26.4",   f"numpy 漂移: {numpy.__version__}"
    assert onnxruntime.__version__ == "1.18.1", f"ort 漂移: {onnxruntime.__version__}"
    assert tensorrt.__version__.startswith("8.6."), f"trt 漂移: {tensorrt.__version__}"
except ImportError as e:
    print("✗ 基础组件缺失:", e, "—— 请勿自行升级安装，先反馈队长")
    raise SystemExit(1)
print("✓ 基础组件版本全部命中契约")
EOF
[ $? -ne 0 ] && { echo "✗ 基础校验失败，后续步骤已跳过"; exit 1; }

echo
echo "══ [2/4] 安装工程依赖（官方文档方式一第 3 步）════════════════════"
apt-get update -qq && apt-get install -y -qq ffmpeg || echo "⚠ apt 安装 ffmpeg 失败（镜像可能已自带，继续）"
# 注意：numpy==1.26.4 与镜像一致，属"确认"而非"升级"
"$PY" -m pip install --no-cache-dir \
    av==12.3.0 numpy==1.26.4 opencv-python-headless scipy \
    onnx==1.16.2 onnxruntime-gpu==1.18.1 \
    tensorrt-libs==8.6.1 tensorrt-bindings==8.6.1 \
    --extra-index-url https://pypi.nvidia.com || {
      echo "✗ pip 安装失败。常见原因：网络/镜像源。重试前先确认没有改动基础组件版本。"; exit 1; }
"$PY" -m pip install --no-cache-dir tensorrt==8.6.1 --no-build-isolation || {
      echo "✗ tensorrt==8.6.1 安装失败（必须无 build isolation）；不再继续。"; exit 1; }

echo
echo "══ [3/4] 组织评测形态输入目录（幂等软链）════════════════════════"
cd "$ROOT" || exit 1
mkdir -p input
# -n 保证重复执行只覆盖软链本身，不会把源目录嵌套进去
ln -sfn ../pingpang/public_data  input/pingpang
ln -sfn ../basketball/public_data input/basketball
ls -l input/

echo
echo "══ [4/4] 官方环境自检（唯一权威判据）════════════════════════════"
"$PY" pingpang/scripts/check_env.py
rc=$?
echo
if [ $rc -eq 0 ]; then
  echo "✅ 阶段 1 通过。下一步（按需二选一）："
  echo "   · 便宜的先跑：ORT CUDA 探测（见 A_tools/cloud/README.md §阶段 2，几秒）"
  echo "   · 官方端到端  ：python3 pingpang/run.py --input /participant/input/pingpang \\"
  echo "                     --output /participant/output/pingpang_cpu_probe \\"
  echo "                     --solution participant.solution:Solution --decoder gpu"
  echo "   ⚠ 端到端首跑含 engine 构建（约 5 分钟），计入【任务启动起全程计时】的 7200 s 上限。"
else
  echo "❌ 阶段 1 未通过（check_env.py 退出码 $rc）。请按上面 FAIL 行定位："
  echo "   · av/opencv 或 ORT CUDA EP FAIL → 依赖没装全，重跑本脚本第 [2/4] 步"
  echo "   · torch/numpy/TensorRT FAIL    → 基础组件被改动，回退，切勿升级"
  exit $rc
fi
