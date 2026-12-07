# PingPang Detection

**多视角乒乓球触台检测项目** · Python / ONNX / TensorRT

本项目分析乒乓球比赛视频，找出球触及球台的时刻，并输出对应的**视频帧号和画面坐标**。它先从连续画面中定位球心，再从运动轨迹寻找触台候选，最后结合拍摄视角和球台位置筛选结果。适合展示视频目标定位、轨迹事件识别和推理加速的完整工程流程。

## 项目做了什么

- **在视频中定位乒乓球**：`ball.onnx` 读取连续三帧组成的 9 通道输入，生成球心热力图，再从热力图计算球心坐标。这里的球检测模型是热力图模型，**不是 YOLO**。
- **从轨迹寻找触台**：基础规则寻找球心纵坐标的局部极大值；速度拐折和放宽峰值规则补充不同机位下的候选。
- **结合球台判断落点**：独立的 YOLOv8n ONNX 模型检测球台框，仅在候选帧运行，帮助剔除明显不在球台附近的事件。
- **按视角清理结果**：对 0°、45°、90° 等机位应用对应的运动规则，并对过近、跳变或重复的候选做筛选。
- **输出整段视频结果**：逐帧积累轨迹和候选，视频结束后统一筛选并写入 `predictions.jsonl`。这一 Event-Hold 设计让已输出的误报仍可在最终阶段被移除。

项目起源于乒乓球落点检测赛题。仓库同时保留了赛事运行器、验证工具及独立的篮球附加题；这些内容服务于运行和实验，不属于乒乓球触台功能。

## 处理流程

```mermaid
flowchart LR
    A[比赛视频] --> B[视频解码<br/>FFmpeg/NVDEC 或 PyAV]
    B --> C[三帧 RGB 预处理<br/>Ring Buffer]
    C --> D[ball.onnx<br/>球心热力图]
    D --> E[球心轨迹]
    E --> F[局部极大值候选]
    E --> G[速度拐折补充]
    F --> H[视频结束统一筛选]
    G --> H
    B --> I[候选帧]
    I --> J[YOLOv8n ONNX<br/>球台框]
    H --> K[视角、去重和球台校验]
    J --> K
    K --> L[触台帧号与画面坐标]
```

球模型输入为 `(1, 9, 288, 512)`，由三帧 RGB 图像组成；输出通道对应中间帧，结果有一帧时序偏移。`BallDetector` 使用预分配的 Ring Buffer 复用帧栈，减少逐帧归一化和拼接产生的内存分配。

`Solution.prepare()` 加载模型；`process_frame()` 解码球心并累积轨迹；`finish_video()` 合并基础候选和拐折候选，执行视角、轨迹连续性与球台位置检查。球台模型只负责球台框，球心由 `ball.onnx` 提供。

## 实现与目录

| 部分 | 实现 |
| --- | --- |
| 视频解码 | GPU 路径由 FFmpeg 调用 NVDEC；CPU 路径使用 PyAV |
| 球模型推理 | TensorRT GPU，或 `PINGPANG_BACKEND=cpu` 时使用 ONNX Runtime CPU |
| 球台框推理 | YOLOv8n ONNX，ONNX Runtime CPU |
| 图像与轨迹 | OpenCV、NumPy、视角相关触台规则 |

```text
pingpang/
├── participant/
│   ├── solution.py          # 推理生命周期与最终事件输出
│   ├── ball_detector.py     # 三帧预处理、热力图球心解码
│   ├── bounce_detector.py   # 触台候选与视角过滤
│   ├── table_detector.py    # 球台框检测
│   └── weights/             # ball.onnx、table_detector_yolov8n.onnx
├── core/                    # 解码、运行器、TensorRT 适配与结果写入
├── run.py                   # 单任务运行入口
└── validate.py              # 输出格式检查
A_tools/、C_tools/、D_tools/  # 实验与评估工具
basketball/                 # 独立的赛事附加题
```

## 运行项目

准备 Python、NumPy、OpenCV、ONNX Runtime 和 PyAV。GPU 模式还需匹配的 NVIDIA 驱动、CUDA、TensorRT、FFmpeg/NVDEC。仓库没有通用依赖锁定文件，需按本机后端配置环境。输入目录需要包含符合 `pingpang/core/dataset.py` 定义的 `manifest.json` 和视频；仓库中的 `pingpang/public_data/` 目前只有占位文件。

在仓库根目录运行：

```bash
# 本地 CPU 调试
PINGPANG_BACKEND=cpu python pingpang/run.py \
  --input /path/to/input --output /path/to/output \
  --solution participant.solution:Solution --decoder cpu

# TensorRT + GPU 解码
PINGPANG_BACKEND=trt python pingpang/run.py \
  --input /path/to/input --output /path/to/output \
  --solution participant.solution:Solution --decoder gpu
```

在 Windows PowerShell 中可先执行 `$env:PINGPANG_BACKEND='cpu'`，再运行同一 Python 命令。运行器在输出目录生成 `predictions.jsonl`、状态文件和日志。仓库已包含两个 ONNX 权重；TensorRT 引擎由运行时为当前环境构建并缓存。

## 效果与评估

本仓库留有公开验证集上的团队自测脚本和结果。评估应明确使用的预测文件、代码版本、匹配容差及数据划分；它不等同于赛事官方成绩。现有材料中 F1 `0.9379` 与源码注释的 `0.9326` 无法对齐，因此这里不将任何一个数字作为当前项目的确定成绩。

Ring Buffer 的源码注释记录了公开验证视频上预处理阶段约 `5.18 → 1.05 ms/帧` 的团队自测；该数据只衡量预处理，不代表整条视频流水线的速度。相关复核脚本见 `A_tools/bench_prep_land.py`。

目前的事件判断需要完整视频轨迹，无法在每帧立即给出最终判定；遮挡、漏检和新机位也会影响结果，部署到其他帧率或分辨率前应重新验证。

## 展示画面

可在此补充获得使用授权的示例：原始视频帧、球心热力图、候选触台帧及最终落点叠加图。

## 致谢与许可

感谢赛事框架与数据提供者，以及参与模型、轨迹规则和性能优化的贡献者。仓库目前没有统一的 `LICENSE` 文件；如需复用代码或权重，请向维护者确认授权。
