# PingPang Detection

**多视角乒乓球触台事件检测** · Python · ONNX · TensorRT

从比赛视频中定位乒乓球的触台帧与画面坐标。项目将球心热力图检测、运动轨迹分析和球台位置校验串成一条可运行的推理流程。仓库源于乒乓球落点检测赛题，保留了赛事运行器和验证工具；这些是工程的运行与评估接口，并非面向用户的产品功能。

> 当前实现输出视频中的触台事件，不提供实时裁判判罚、三维落点重建或跨相机标定。

## 功能特点

- **三帧球心检测**：`ball.onnx` 接收连续 3 帧 RGB 图像组成的 `(1, 9, 288, 512)` 张量，输出热力图；对中间帧的热力图区域计算加权球心。球检测器不是 YOLO。
- **双路径候选生成**：球心纵坐标的局部极大值提供基础候选，轨迹速度拐折和放宽的峰值规则补充可能漏掉的触台事件。
- **整段视频后处理**：逐帧阶段暂存候选；`finish_video` 在完整轨迹上合并、去重和筛选后统一返回结果（Event-Hold）。
- **按视角筛选**：根据视频元数据中的视角应用相应阈值与运动规则，并结合球台几何位置过滤候选。
- **可选推理后端**：球模型支持 TensorRT GPU 与 ONNX Runtime CPU；球台框使用独立的 YOLOv8n ONNX 模型，经 ONNX Runtime CPU 推理。
- **解码与预处理**：运行器提供 GPU/CPU 解码选择；GPU 路径通过 FFmpeg 调用 NVDEC，CPU 路径使用 PyAV。预分配 Ring Buffer 复用归一化后的帧栈，减少逐帧数组分配。

## 系统架构

```mermaid
flowchart LR
    A[视频与 manifest] --> B[PyAV 解码<br/>GPU: FFmpeg/NVDEC<br/>CPU: PyAV]
    B --> C[RGB 帧预处理<br/>Ring Buffer 三帧栈]
    C --> D[ball.onnx<br/>9 通道热力图]
    D --> E[热力图加权球心]
    E --> F[轨迹与基础峰值候选]
    E --> G[速度拐折补充候选]
    F --> H[Event-Hold]
    G --> H
    H --> I[多视角规则与去重]
    B --> J[候选帧图像]
    J --> K[YOLOv8n ONNX<br/>球台框]
    K --> L[球台位置校验]
    I --> L
    L --> M[触台帧与坐标<br/>predictions.jsonl]
```

## 核心流程

1. `Solution.prepare()` 加载球模型，选择 `PINGPANG_BACKEND=trt` 或 `cpu`，并初始化检测器。
2. `process_frame()` 将当前帧压入三帧缓冲，解码热力图球心、更新轨迹，将基础候选暂存而不立即写出。
3. `finish_video()` 从完整轨迹补充速度拐折候选，应用视角相关的去重与过滤规则。
4. 对留下的事件在相应帧运行球台框检测，并检查落点位置与轨迹连续性，输出事件。

球台检测只在最终候选帧执行。它提供位置约束，不负责检测乒乓球。

## 技术栈与目录

| 层 | 实现 |
| --- | --- |
| 视频与运行器 | Python、FFmpeg/PyAV、OpenCV、`pingpang/core/` |
| 球心模型 | `ball.onnx`，三帧九通道热力图，TensorRT 或 ONNX Runtime |
| 球台模型 | `table_detector_yolov8n.onnx`，YOLOv8n ONNX，ONNX Runtime CPU |
| 事件逻辑 | NumPy 轨迹、局部极大值、速度拐折、视角过滤 |

```text
pingpang/
├── participant/
│   ├── solution.py          # 生命周期、Event-Hold、最终筛选
│   ├── ball_detector.py     # 三帧热力图预处理与球心解码
│   ├── bounce_detector.py   # 补充候选及多视角过滤
│   ├── table_detector.py    # 球台框检测
│   └── weights/             # 两个 ONNX 权重
├── core/                    # 视频解码、运行器、TensorRT 适配、输出
├── run.py                   # 单任务入口
└── validate.py              # 输出格式校验
A_tools/、C_tools/、D_tools/  # 实验、审计与评估脚本
basketball/                 # 同一赛事仓库中的独立附加题
```

## 环境与运行

项目未提供通用 `requirements.txt` 锁定安装。运行需要与所选后端匹配的 Python、NumPy、OpenCV、PyAV、ONNX Runtime；GPU 模式另需 NVIDIA 驱动、CUDA/TensorRT 与可用的 NVDEC。具体兼容版本应以实际运行环境为准。仓库中的 `sport-base:v1` 是赛事环境镜像名称，并非本仓库提供的公开镜像。

准备带有 `manifest.json` 及视频文件的输入目录后，在仓库根目录运行：

```bash
# CPU 球模型 + CPU 视频解码，便于本地调试
PINGPANG_BACKEND=cpu python pingpang/run.py \
  --input /path/to/input --output /path/to/output \
  --solution participant.solution:Solution --decoder cpu

# TensorRT 球模型 + GPU 视频解码
PINGPANG_BACKEND=trt python pingpang/run.py \
  --input /path/to/input --output /path/to/output \
  --solution participant.solution:Solution --decoder gpu
```

Windows PowerShell 可先设置 `$env:PINGPANG_BACKEND='cpu'`，再执行 `python pingpang/run.py ...`。输出目录包含 `predictions.jsonl`、运行状态和日志。输入格式以 `pingpang/core/dataset.py` 及赛事数据 manifest 为准；仓库的 `pingpang/public_data/` 仅有占位文件，需自行准备合法视频数据。

## 模型权重

仓库已包含 `pingpang/participant/weights/ball.onnx` 和 `table_detector_yolov8n.onnx`。前者生成球心热力图，后者检测球台边框；请勿互换。TensorRT 引擎由运行时按本机环境构建并缓存到输出目录，不是跨设备通用权重。仓库未说明这两个权重的训练数据和单独授权条款，二次分发或商用前需向权利人确认。

## 性能与评估

仓库包含公开验证集上的团队自测记录，**不是官方成绩，也不能推断隐藏测试集表现**。现存记录口径不一致：`bounce_detector.py` 注释写 F1 `0.9326`，另有 `0.9379` 的说法，而 `A_tools/out/eval_c_final.json` 对其所指预测文件记录 F1 `0.8125`。这些记录无法在同一模型版本、预测文件与评估脚本下对齐，因此此处不公布统一 F1。复现时应同时记录代码提交、模型权重、数据划分、预测文件及匹配规则（时间容差、距离容差和一对一匹配方式）。

`ball_detector.py` 注释记录了公开验证视频上 Ring Buffer 预处理从约 `5.18 ms/帧` 降到 `1.05 ms/帧` 的团队自测；这是**预处理阶段**的数据，不是完整视频推理速度，亦非跨硬件保证。可参考 `A_tools/bench_prep_land.py` 复核。

## 局限性

- 当前事件统一在视频结束时输出，不适合要求立即判罚的低延迟直播场景。
- 候选质量依赖球心检测；球被遮挡或完全漏检时，轨迹规则无法恢复真实触台。
- 视角阈值及位置余量基于特定视频尺度和公开验证集调试，换相机、帧率或分辨率需重新验证。
- 球台框是矩形近似，不能代替精确台面分割或三维几何判断。

## 项目画面

暂无可确认授权的演示截图。后续可在此加入“视频帧 → 热力图球心 → 触台候选 → 最终落点”的可视化图，并标注素材来源与测试视频授权。

## 背景、致谢与许可

本项目保留了乒乓球落点检测赛题的运行框架与参考接口，感谢赛事数据和框架提供者，以及参与模型、规则和性能优化的贡献者。`basketball/` 是赛事中的独立附加题，不属于本项目的乒乓球功能。

仓库当前未提供根目录 `LICENSE` 文件，也没有可确认的统一开源许可。使用、修改或分发前请先联系仓库维护者确认授权。
