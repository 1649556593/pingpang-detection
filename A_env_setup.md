# 成员 A｜本地环境搭建与数据放置说明（v1.0）

> 负责人：成员 A（乒乓球检测算法及模型，分支 `feat/detection`）
> 目的：把"配环境 + 放数据 + 本地能跑什么"一次说清，避免反复试错。
> 关联文件：`requirements-local.txt`（本地）、`requirements-remote.txt`（远端契约）、
> `A_tools/`（本地分析工具）、`A_detector_source_notes.md`（源码事实笔记）。

---

## 1. 结论先行

| 项 | 结论 |
|---|---|
| Python 版本 | **3.11**（本机已有 `C:\...\Python311\python.exe`）。
本机默认 `python` 是 **3.13**，而 `numpy==1.26.4` 要求 `<3.12`，**必须显式用 `-3.11`** |
| 本地要装的库 | 见 `requirements-local.txt`，分三组：核心运行 / 官方 runner / 分析工具 |
| 本地**故意不装** | `torch`、`tensorrt`、`onnxruntime-gpu`、`pycuda`（理由见 §3） |
| 本地能做的 GPU 活 | **没有**。本机 RTX 5060 是 Blackwell **sm_120**，cu118/cu124 官方轮子不支持；
A 的本地工作**全部走 CPU**，这符合"减少 GPU 依赖"的要求 |
| 需要 GPU 的活 | TensorRT 后端验证、真实 FPS、球检测模型训练 → 统一**向队长申请**远端时段，不自己开机 |

安装命令（**由你来执行**，我不代跑）：

```powershell
cd E:\work111\pingpang-detection
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements-local.txt

# 自检（装完立刻跑，30 秒内出结果）
.venv\Scripts\python -m A_tools.check_local_env
```

成功标志：结尾出现 `结论：A 的本地实验环境就绪（无需 GPU）。`

---

## 2. 要装的库，以及"为什么是这些"

### 2.1 核心运行依赖（版本被官方硬约束，不能动）

| 库 | 版本 | 为什么必须有 |
|---|---|---|
| `numpy` | **1.26.4** | `scripts/check_env.py` 第 38 行 `assert numpy.__version__ == "1.26.4"`，是官方契约 |
| `opencv-python` | 4.10.0.84 | `ball_detector.py` 唯一的外部图像库：`cv2.resize(...)`、`np.nonzero` |

**numpy 是最容易配错的一个**：用 `python`（3.13）装会拿到 numpy 2.x，
虽然本地能跑，但结论不能直接外推到评测环境，且 `cv2` 的行为在 numpy 2.x 下可能有差异。

### 2.2 本地跑通官方 runner 需要（只走 CPU 解码路径）

| 库 | 版本 | 用途 |
|---|---|---|
| `av`（PyAV） | 12.3.0 | `core/decoder.py` 的 **cpu 模式**用 PyAV 解码；gpu 模式才需要 ffmpeg `-hwaccel cuda` |
| `onnxruntime` | 1.18.1 | 本地用 **CPU 版**跑 `ball.onnx`（官方 GPU 版是 `onnxruntime-gpu==1.18.1`） |

> 本地之所以能跑：`run.py` 支持 `--decoder cpu`，`check_solution.py` 也走同一条路。
> 只有 `core/trt.py` 的 `TrtModel.__init__` 才 `import torch`，而 `import core.trt` 本身**不导入 torch**（它是函数内导入），
> 所以本地不装 torch 也能 import 整个框架。

### 2.3 A 的实验/分析工具（不参与评测，只为出结论）

| 库 | 版本 | 用途 |
|---|---|---|
| `onnx` | 1.16.2 | 读 `ball.onnx` 的**真实** input/output name、shape、输出通道语义（A 的待确认清单第 1 项） |
| `matplotlib` | 3.9.2 | 轨迹 `x(t)/y(t)` 曲线、热图可视化（交付物要求"错误/成功可视化案例"） |
| `scipy` | 1.14.1 | 局部极值、拟合/插值；也是 B/C 对接会用到的基础 |
| `pandas` | 2.2.3 | 实验对照表（PR 模板里的指标表）、`conf` 分布统计 |
| `tqdm` | 4.66.5 | 逐视频/逐帧进度 |
| `Pillow` | 10.4.0 | 图片读写（本机已装 12.1.0，会按 10.4.0 覆盖） |

### 2.4 可选：ffmpeg

本地 `PATH` 里**没有** `ffmpeg`。
- 只有 **cpu 解码路径不需要** ffmpeg（PyAV 自带解码器），所以**暂时可以不装**。
- 若想本地量测"解码 + 检测"的端到端耗时，再装 Windows 版 ffmpeg 并加进 `PATH`。
- 需要提醒：`check_env.py` 会断言 `ffmpeg -hwaccels` 含 `cuda` —— 那是**评测容器**的检查项，
  本地 Windows 永远 FAIL，**不要试图在本地让它 PASS**。

---

## 3. 本地故意不装的库，以及理由

| 库 | 为什么不装 |
|---|---|
| `torch` / `torchvision` | 官方契约是 `2.1.2+cu118`，**不支持 sm_120**；能装上的版本（cu128+）又违反"不升级 torch"的红线。
而 A 的本地实验（预处理复现、ONNX CPU 推理、坐标一致性）**完全不需要 torch** |
| `tensorrt` | 只在远端服务器、且限定 `8.6.x` 契约下使用。Windows 本地装 TRT 是纯负债 |
| `onnxruntime-gpu==1.18.1` | 1.18 的 CUDA EP 不支持 sm_120，装了也会静默回退 CPU。**装 CPU 版更干净** |
| `pycuda` | 只有篮球参考实现用到，乒乓球主赛题不需要 |
| `pyyaml` / `pyarrow` | 当前代码里没有使用点，需要时再加 |

> 如果以后确实想在本地用 5060 加速，唯一可行的路线是 `onnxruntime-gpu >= 1.20`（含 sm_120 的 CUDA 12.x 构建），
> 但那是**独立的本地实验环境**，与官方契约版本不一致，**不得**作为提交依据。
> 需要走这条路时先跟队长报备，不要直接覆盖当前 venv。

---

## 4. 数据放置位置（**当前两个数据集都不在仓库里**）

`.gitignore` 第 7–11 行已排除 `**/public_data/`、`*.mp4`、`*.zip`，所以数据不会进 Git。

### 4.1 测试/验证集 —— 已下好的那个放这里

| 项 | 值 |
|---|---|
| 名称 | 官方公开验证集 **`public_data`**（15 段视频 + `manifest.json` + GT） |
| 放置路径 | **`E:\work111\pingpang-detection\pingpang\public_data\`** |
| 放置后应存在 | `pingpang\public_data\manifest.json`（**必须有**，`core/dataset.py` 靠它解析）、各 `*.mp4`、GT 文件 |
| 为什么是这里 | `core/dataset.py:32` 的第二个候选路径就是 `<repo>/pingpang/public_data/manifest.json`，框架**开箱即测**，不用额外参数 |
| 校验方式 | `.venv\Scripts\python -m A_tools.check_local_env` 会打印"比赛 schema，15 条视频" |
| 视角分布 | 应覆盖 0°/45°/90°，是 `A_detector_source_notes.md` 里 E1–E5 实验的唯一评测源 |

> 如果你手上的压缩包解压后**多套了一层目录**（例如 `public_data/public_data/manifest.json`），
> 请把**内层**内容直接放到 `pingpang\public_data\` 下，保证 `manifest.json` 与 `*.mp4` 同级。

### 4.2 训练集 —— 还没下完的那个放这里

| 项 | 值 |
|---|---|
| 名称 | **`pp_train_data.zip`**（团队文档 §1.3 记录：154 段回合视频 + 逐帧球/球员/球台 bbox；140 段 720p + 14 段 1080p） |
| 放置路径 | `E:\work111\pingpang-detection\pingpang\` 下解压（即 zip 放 `pingpang\` 再解压） |
| 预期解压后 | `pingpang\train_data\`（**目录名待你解压后确认**：官方**打包用的** `manifest.json` 是 `name/counts/entries` schema，**没有** `videos` 键，与比赛 schema 不同，所以**不能**直接当 runner 的 `--input`） |
| 用途 | 只在"要训练/微调球检测模型"时用；**触台事件标签不假定存在** |
| 与评测的差异 | 训练集以 **720p** 为主，评测输入是 **1080p** → 坐标必须用传入的 `orig_w/orig_h` 反变换，不能硬编码 1920/1080 |

> ⚠ 这个名称 `pp_train_data.zip` 来自**团队文档的既有记录**。
> 如果你下载页面上写的是**另一个文件名**（例如带日期/版本号的包），请以你看到的为准并告诉我，
> 我会把 `A_env_setup.md` 和自检脚本里的名字改掉，避免团队后续找不到。

---

## 5. 配完库之后立刻能做的三件事（不需要任何数据集）

```powershell
# ① 依赖与数据自检
.venv\Scripts\python -m A_tools.check_local_env

# ② ball.onnx 真实输入输出 + 坐标往返一致性(E4) + 阈值敏感度(E1) + CPU 时延标定
#    纯合成帧，无需数据集；输出可直接进 A 的第一份分析文档
.venv\Scripts\python -m A_tools.verify_detector --out A_tools\out\detector_baseline.json

# ③ 有视频后：真实抽帧探测（验证真实输入能跑通 + 时延量级）
.venv\Scripts\python -m A_tools.verify_detector --real pingpang\public_data\<某个>.mp4 --real-frames 200
```

第 ② 步能顺带回答两个卡住全队的接口问题：

1. `ball.onnx` 的 input/output **name 与 shape**（`A_detector_source_notes.md` §12 第 1 项）；
2. 输出的 3 个通道分别是什么、最后是否已含 Sigmoid（官方注释声称"已含"，需实测确认）。

以及一个直接影响**本地测试策略**的数字：**CPU 单帧时延**。
拿到它才能定量决定"本地要砍掉多少视频/多少帧"，而不是拍脑袋。

---

## 6. 本地不该做的事（避免浪费 GPU 额度和时间）

- ❌ 不要在本地试图复现官方 `check_env.py` 全 PASS（TensorRT / CUDA EP / ffmpeg cuda 本地必然 FAIL）。
- ❌ 不要把本地 CPU 的 FPS 当官方速度分依据；官方口径是 `run_status` 的 `performance` 段。
- ❌ 不要为了本地训练去装 torch cu128；训练一律走远端申请。
- ❌ 不要修改 `core/`、`run.py`、`validate.py`、`integrity.py`、`scripts/`（完整性校验不过直接无成绩）。

---

## 7. 待办（环境层面的未决问题）

- [ ] 训练集压缩包内**真实解压目录名**与标注文件结构（等你下完解压后我适配）。
- [ ] 训练集是否真的名为 `pp_train_data.zip`（以你下载页为准）。
- [ ] `public_data` 解压后是否扁平、`manifest.json` 是否与 mp4 同级。
- [ ] 是否需要本地 ffmpeg（取决于是否要量测端到端解码耗时）。
