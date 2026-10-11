# HISTORY_A.md — 成员 A 改动与状态台账

> **责任人**：成员 A（乒乓球检测算法及模型 · 分支 `feat/detection`）
> **用途**：记录**我（本 AI 助手，扮演成员 A）实际做过的事**，按时间倒序/正序追加，永不删除历史条目。
> **维护规则**：**每一次对话结束时都要更新本文件**，每条必须写清三件事——
> ①更新了什么 ②改动内容 ③为什么这么改。缺一项视为不合格。
> **范围约定**：只写本 AI 实际执行/产出的内容。**其他 AI 的改动不由本文件负责**（等对方来写）。
> **不记录**：GitHub 上传/拉取动作（未经用户同意一律不做）。

---

## 0. 使用说明

- 新条目追加在「## 2. 时间线」**末尾**，格式固定：
  ```
  ### [YYYY-MM-DD HH:MM] 一句话标题
  - **改了什么**：
  - **为什么**：
  - **证据/结果**：
  - **遗留/待办**：
  ```
- 「## 3. 当前状态快照」是**覆盖式更新**（最新状态），时间线是**只追加**（历史留痕）。
- 不确定的事写进「## 5. 待确认与阻塞」，不要写成结论。
- 「## 0.5 本轮总汇」是**整轮对话的鸟瞰**（覆盖式）：一次对话**只保留一份**，下次对话开新的一份。
  §2 时间线是**逐事件**留痕，本节是**整轮**小结，两者互补、不算重复。

---

## 0.5 本轮总汇（2026-10-10 · 配环境 → 本地 CPU 端到端跑通）

> **一轮对话的完整鸟瞰**。凡本节结论均有 §2 时间线条目或文件系统实测支撑。
> **本节只记本 AI 所做的**（§0 范围约定）；他人产出在表内单独标注"（他人）"。

### 0.5.1 这一轮从哪到哪

**起点**：用户拿到 `requirements-local.txt`（10 个库）但大部分未安装，问"要写什么命令装、注意国内镜像"。
**终点**：本地 CPU 端到端跑通全部 15 条验证集视频，`status=ok`，**F1=0.610**（对照官方公开基线 0.604），
产出可复算的基线与评测数据。
**一句话**：**环境从零到就绪、数据从"以为没有"到落地、链路从"必然失败"到跑通并复现官方基线。**

### 0.5.2 五条主线与结果

| # | 主线 | 结果 | 关键证据 |
|---|---|---|---|
| 1 | **环境配置** | ✅ 10 库全部按契约版本装好，自检全绿 | `check_local_env` 十条 OK；`pip check` 无冲突 |
| 2 | **模型接口表征** | ✅ 回答团队卡住的 2 个接口问题 | 输入 `(N,9,288,512)` / 输出 `(N,3,288,512)`；Sigmoid 已含 |
| 3 | **数据落地** | ✅ 15 视频 + manifest + GT；训练集 154 段 | 分视角 5/7/3 与 manifest 5/6/4 一致 |
| 4 | **跑通官方 runner** | ✅ 15/15 ok，exit 0 | `status=ok`、总帧 2109 与 manifest 逐条一致 |
| 5 | **建立可测基线** | ✅ F1=0.610，两套实现互验 | 官方基线 0.604（0.408/0.644/0.697） |

### 0.5.3 主线 1：环境配置（本轮起点）

| 项 | 内容 |
|---|---|
| 解释器前提 | **必须 Python 3.11**：`numpy==1.26.4` 要求 `<3.12`；`py` 默认 3.13，故所有命令显式 `py -3.11` |
| 隔离方式 | 建 `.venv`（不污染系统 3.11 的全局 Pillow 12.1.0，需降级到 10.4.0） |
| 镜像（已逐一 HTTP 验证存在） | 清华 `pypi.tuna.tsinghua.edu.cn/simple` ✅ 首选；阿里云 ✅；中科大 ✅；华为云 ✅；腾讯云 ✅；豆瓣 ❌ 已废弃 |
| 关键技巧 | 用 `pip download -d wheels` 先整批下载再 `--no-index --find-links` 离线安装 ⇒ 一次暴露所有版本/源问题 |
| 撞到的坑（已解） | pip 全局 `index-url` 指向阿里云、`install.trusted-host` 却写清华（**两者不配对**）⇒ 每条命令显式带 `--index-url` + `--trusted-host` 覆盖 |
| 最终状态 | Python **3.11.9**；numpy 1.26.4 / opencv-python 4.10.0.84 / av 12.3.0 / onnxruntime 1.18.1 / onnx 1.16.2 / matplotlib 3.9.2 / scipy 1.14.1 / pandas 2.2.3 / tqdm 4.66.5 / Pillow 10.4.0 |
| 故意不装 | `torch` / `tensorrt` / `onnxruntime-gpu` / `pycuda`（本机 sm_120 无 cu118 轮子） |

**锁版本**：`requirements-lock.txt`（28 项）已生成 —— 锁住了 pip 自由求解出的传递依赖
（`protobuf 7.36.2`、`packaging 26.3` 等）。**实测它们对 onnxruntime 1.18.1 / onnx 1.16.2 无影响**（模型加载+推理通过），
但**不是官方契约版本**，属"能跑但需留意"项。

### 0.5.4 主线 2：`ball.onnx` 真实接口（实测，非推测）

| 项 | 实测值 |
|---|---|
| 输入 / 输出 | `input` **(N,9,288,512)** float32 / `output` **(N,3,288,512)** float32 |
| 9 通道语义 | **3 帧滑窗 × RGB**（`[旧,中,新]`），ImageNet mean/std 归一化（RGB 顺序） |
| 解码通道 | **ch1 = 中间帧** ⇒ **固有 1 帧滞后**（已在 `solution.py:90` 补偿，勿重复） |
| Sigmoid | ✅ **已含**（尾部算子 `Sigmoid`，图内 19 个；实测值域 `[6e-08, 0.034]`，非 logits） |
| opset / producer | `ai.onnx:17` / `pytorch 2.10.0`，624 节点，59 个 `Conv` |
| 坐标往返误差 | **0 ~ 1.4e-14 px**（映射实现正确） |
| 热图量化下界 | 1 热图像素 = **3.75 原图像素** ⇒ 比 50 px 容差**小一个量级**，不是主要误差源 |
| CPU 时延（纯前向，默认线程） | 空载中位 **117.2 ms**（均值 116.9 / p90 123.5，**三值重合可信**）；带载中位 340.5 ms；受污染采样 1234 ms |
| 线程调优（**反直觉，已实测**） | **默认最快**；显式设 8 线程慢 5 倍、16 线程慢 10 倍、24 线程慢 14 倍 ⇒ **切勿设 `--threads`** |
| 可用 provider | 仅 `CPUExecutionProvider` + `AzureExecutionProvider`（无 CUDA，符合预期） |

### 0.5.5 主线 3：数据落地（**纠正了一次误判**）

- 用户认为"网盘只有训练集那一个视频文件"。**只读归档清单推翻了这个判断**：
  - `participant.zip`（231.1 MB）89 条目、**17 个 mp4 = 乒乓验证集 15 + 篮球 2**
  - `pp_train_data.zip`（639.4 MB）361 条目、**154 个 mp4**
  - 磁盘现状：`basketball/public_data/videos/` 有 2 条，而 `pingpang/public_data/videos/` **是空的**
    ⇒ 缺的是**解压**，不是下载。
- 提取踩坑：zip 内**中文条目名编码损坏**（`0度` → `0搴?`），按路径尾部匹配 **0/15 全失败**；
  改用不受编码影响的**数字元组键**（角度 + 长编号 + seg 编号）后 **15/15 键集合一致**。
- 结果：`public_data` **15 视频**（0度5/45度7/90度3，与 manifest 5/6/4 一致，52.9 MB）；
  `train_data` **154 mp4 + 154 json**（309 文件，646.2 MB）。
- 顺带排除：manifest 声明路径与压缩包内路径完全一致；视频**不是** Git LFS 指针。

### 0.5.6 主线 4：跑通官方 runner（本地 CPU）

- **官方参考实现本地必挂**：`solution.py::prepare()` **无条件**调 `core.trt.load_or_build()`，
  而 `core/trt.py:56` 直接 `import tensorrt`（本机无 torch/tensorrt）。
- **解法**：新建 `pingpang/participant/local_cpu_solution.py`，**子类化官方 `Solution`、只覆写 `prepare()`**
  把 TRT 换成 ONNX Runtime CPU session；落点算法**全部继承** ⇒ 既不改官方文件，又保证行为等价。
- 运行（`cd pingpang`）：`..\.venv\Scripts\python run.py --input public_data --output ..\out\local_cpu --solution participant.local_cpu_solution:Solution --decoder cpu`

| 指标 | 结果 |
|---|---|
| 视频 | **15/15 ok，exit 0**，`status=ok` |
| 帧数 | 逐视频**合计 2109**，与 manifest **逐条精确一致** ⇒ CPU 解码无漂移 |
| 校验 | `validate: 108 行 / 0 非法 / 0 近邻重复警告`；`output_size_gb=0.0` |
| 耗时 | `total_sec=2973`（≈50 min）、`prepare_sec=2.8`（ORT 后端加载）、`infer_fps=0.7` |

### 0.5.7 主线 5：可测基线 F1（团队自测口径）

| 视角 | 我的独立实现 | 团队工具 `eval_detection` | 官方公开基线 | 偏差 |
|---|---|---|---|---|
| 0度 | 0.417 | **0.4167** | 0.408 | +0.009 |
| 45度 | 0.659 | **0.6588** | 0.644 | +0.015 |
| 90度 | 0.687 | **0.6866** | 0.697 | −0.010 |
| 总体 | 0.610 | **0.6100** | 0.604 | +0.006 |

- **两套独立实现逐项吻合** ⇒ 排除了 pipeline 错误，本地结果可与官方基线对话。
- **错误形态**（决定下一步该优化什么）：命中对帧差分布 `{0:48, 1:13}`；坐标误差
  **中位 6.62 px / p90 23.05 px**（容差 50 px）⇒ **主误差是 47 FP + 31 FN，不是定位精度**。
- 精度分（25×F1 每视角）= **44.053 / 75**。

### 0.5.8 这一轮修掉/发现的坑（按危害排序）

| # | 问题 | 危害 | 状态 |
|---|---|---|---|
| 1 | **`.gitignore` 漏 `.venv/`、`wheels/`** | `git add -A` 会扫入 **668 MB/23031 文件 + 170 MB** | ✅ 已修（实测 IGNORED） |
| 2 | **乒乓验证集 15 条从未解压** | 评测数据永久缺失，且易误把训练集塞到验证集位置 | ✅ 已提取（15/15 键集合一致） |
| 3 | **`verify_detector.py` 丢 E1 结果** | 阈值扫描无原始数据，交付物无法复算/前后对照 | ✅ 已修（JSON 498 B → 3064 B） |
| 4 | **我自己的命令损坏 `.gitignore` 编码** | PowerShell 5.1 `Add-Content` 用 GBK 写中文 ⇒ 文件**非法 UTF-8** | ✅ 已修（从 `git HEAD` 重写为规范 UTF-8） |
| 5 | **CPU 时延跨次差 10 倍** | 单点数字不可采信，易得出错误结论 | ✅ 已定性（判据：均值与中位严重分离=污染） |
| 6 | **CRLF 使 `integrity.py --verify` 本地失败** | 本地 `run.sh` 会 exit 4；**但不影响提交** | ⚠ 已定性，无需处理（见下） |
| 7 | `out/` 未被 `.gitignore` 覆盖 | 提交物夹带运行产物 | ⏸ **用户定调"非必要先不管"**（2026-10-10；当前仅 14.6 KB） |
| 8 | `local_cpu_solution.py` 会进提交树 | 提交物含本地调试件 | ⏳ 未改（属队长"提交物白名单"范围） |

**第 6 项详述（重要，容易被误判成致命问题）**：`core.autocrlf=true` 使 Windows 签出把 LF→CRLF，
**改变了原始字节**，导致 13 个受保护文件的 SHA256 与 `.integrity.json` 不符：
仓库工作区 **1/14 匹配**、官方包 **14/14 匹配**、仓库文件**转回 LF 后 14/14 匹配**。
关键实测：**已提交的 git blob 全是 LF**（`git show HEAD:...` 验过）⇒ 仓库本体干净，
评测容器 `COPY` 进去会通过校验。**这是本地现象，不要试图"修"它。**

### 0.5.9 本轮文件清单（★=新建，✎=修改）

| 文件 | 动作 | 归属 |
|---|---|---|
| `requirements-lock.txt` | ★ 28 项依赖快照 | 本 AI |
| `A_tools/out/detector_baseline.json` | ★ 模型 I/O + E1 阈值 + 时延 + 溯源（3064 B） | 本 AI |
| `A_tools/out/eval_local_cpu.json` | ★ 官方口径 F1 评测报告 | 本 AI |
| `pingpang/participant/local_cpu_solution.py` | ★ 本地 CPU 版 Solution（**不在**官方 15 个受保护文件内） | 本 AI |
| `A_tools/verify_detector.py` | ✎ 修 `e1_threshold()` 丢 `rows` | 本 AI |
| `.gitignore` | ✎ 修编码损坏 + 加 `.venv/`/`wheels/`/`.piptmp/` | 本 AI |
| `HISTORY_A.md` | ✎ 补 19:30 条目 + §0.5 本轮总汇 | 本 AI |
| `out/local_cpu/{predictions.jsonl,run_status.json,run.log}` | ★ 端到端运行产物 | 本 AI |
| `A_tools/cloud/`、`A_tools/eval_detection.py`、`A_tools/out/gt_profile.json` | ★ | **（他人）** |
| `requirements-local.txt`、`A_env_setup.md`、`A_tools/{check_local_env,io_utils,verify_detector}.py`、`A_detector_source_notes.md` | ★ | **（他人，本 AI 只读核实）** |

**未做（红线）**：全程 **零** `git add/commit/push/pull`；未改 `core/`、`run.py`、`validate.py`、
`ball_detector.py`、`solution.py`；未改他人文件；未下载/上传任何数据。

### 0.5.10 下一轮开场该做什么（按优先级）

1. **把贪心匹配换成 Hungarian**（`scipy.optimize.linear_sum_assignment`，已装）——官方"一对一"在篮球侧
   明说用 Hungarian；0度只有 21 个 GT，一个配对差异 = ±4.8% Recall。**改完前不出任何新 F1 结论。**
2. **接逐帧球心标注做真正的检测层指标**：`train_data/annotations/**.json` 每帧都有 `ball` bbox
   ⇒ 可算帧级检出率/漏检模式/位置误差分布。**这是 A 该优化的层**（现在瓶颈是 FP/FN，得先知道 FP 长什么样）。
3. **`SCORE_TH` / `CONF_TH` 敏感度扫描**：一次只改一个变量，用同一口径出"改前 vs 改后"对照表。
4. **上报队长两件事**：①~~`MIN_GAP=10` 使 7/92=7.6% valid 落点物理上报不出来（Recall 上限≈92.4%）~~
   ⚠ **此说法已作废**——另一 AI 用真实轨迹重放实测为 **2/92 = 2.2%**，且放宽 `MIN_GAP` 会引入大量
   FP（0 档 FP 达 1532）⇒ **`MIN_GAP=10` 是正确设置，不要改**。详见 §2 21:00 条目；
   ②提交前需一次"提交物白名单"核对（`out/`、`A_tools/`、`HISTORY_A.md`、`local_cpu_solution.py`、`train_data/`）。

### 0.5.11 本轮定调与待他人确认

**用户本轮已定调（不再重复提议）：**

- ✅ **《赛题详情.md》不复制进仓库**——用户原话"不复制，大家都有这个官方文档"。
  它继续作为 `D:\mCloudDownload\赛题详情.md` 的**外部权威依据**引用，本文件相关结论注明出处即可。
- ✅ **`out/` 未进 `.gitignore` 一事"非必要先不管"**——当前仅 14.6 KB、不影响验证，留到
  「提交物白名单」核对时一并处理。

**仍需他人确认（本 AI 不能定）：**

- `.venv/` 不在完整性保护范围，但**是否进提交镜像**需队长定（提交入口 `/participant/run_all.sh`）。
- **提交物白名单**本身（`out/`、`A_tools/`、`HISTORY_A.md`、`local_cpu_solution.py`、`train_data/`
  是否排除）——队长范围。
- 本地 F1 与 D 的最终评测口径是否一致（匹配策略 贪心 vs 最优）。

---

## 1. 关键事实台账（跨会话续接用，覆盖式更新）

| 项 | 事实 | 来源 |
|---|---|---|
| 仓库 | `E:\work111\pingpang-detection`，分支 `feat/detection`（当前所在） | `git branch --show-current` |
| 基线 commit | `d223b24`（2026-10-10，"Add .gitignore"） | `git log` |
| 官方只读区 | `core/`、`run.py`、`validate.py`、`integrity.py`、`scripts/`、`run_all.sh` | README + 团队文档 §8.1 |
| A 的可改区 | `pingpang/participant/ball_detector.py`、`weights/`、`configs/` | 团队文档 §2.1 |
| 权重 | `pingpang/participant/weights/ball.onnx`，5,318,190 B，**已在仓库里** | 文件系统 |
| 验证集 | 官方公开验证集 `public_data`，15 段视频 + manifest + GT | 团队文档 §1.3 |
| 训练集 | `pp_train_data.zip`，154 段回合视频（140×720p + 14×1080p）+ 逐帧球/球员/球台 bbox | 团队文档 §1.3（**线上未能复核**） |
| 数据现状 | ✅ **数据已就位（2026-10-10 18:26–18:28 落地，非我放入，见 §2 预留条目）**：`pingpang/public_data/` = `manifest.json` + `gt_public.jsonl` + `videos/{0度,45度,90度}` 共 **15 条视频（5/7/3 条）**；`pingpang/train_data/` = `rallies_videos/00..24`（**154 段 mp4**）+ `annotations/00..24`（逐帧 player/referee/table/**ball** bbox）。仅 `basketball/public_data/` 仍为空 | 文件系统 + `.venv` 脚本实测 |
| GT 规模 | `gt_public.jsonl` 104 行：**valid 92 / invalid 12**；分视角 valid = 0度 21、45度 38、90度 33；总帧 2109；GT 坐标 x∈[574,1347]、y∈[346,698] | `A_tools/out/gt_profile.json` |
| 训练标注结构 | 每个 `annotations/<组>/<编号>.json` 为 `{frames:[{frame_id, annotations:[{label, bbox_xyxy:[[x1,y1,x2,y2], ...]}]}]}`；球 bbox 约 8×8 px（边长随近远变化 3~26 px）。**有逐帧球心，无触台事件标签** | 直接读取 `annotations/00/001.json` |
| 本地 Python | 3.11.9（`py -3.11`）与 3.13（默认 `python`）。**必须用 3.11**（numpy 1.26.4 要求 <3.12） | `py -0p` |
| 本地 GPU | RTX 5060 Laptop = Blackwell **sm_120**，官方 cu118/cu124 轮子不支持 | 用户告知 |
| 本地 venv | `.venv`（2026-10-10 16:55 创建 → 17:04 完成），**由用户自行安装** | venv 目录时间戳 |
| 本地已装（已确认） | `numpy 1.26.4`、`opencv-python 4.10.0.84`、`av 12.3.0`、`onnx 1.16.2`、`onnxruntime 1.18.1`、`matplotlib 3.9.2`、`pandas 2.2.3`、`tqdm` | `.venv/Lib/site-packages` 列表 |
| 本地未装（预期） | `torch`、`tensorrt`、`pycuda`、`onnxruntime-gpu` | 未出现在 site-packages |
| 协作红线 | **不上传/不拉取 GitHub，需用户同意**；不改官方只读区 | 用户本会话明确要求 |
| 官方赛题文档 | `D:\mCloudDownload\赛题详情.md`（**尚未纳入仓库**，比 `pingpang_team_tasks.md` 权威） | 逐行读完，见 §2 19:25 条目 |
| 官方基础镜像 | `D:\mCloudDownload\sport-base_v1.tar`（23.8 GB）→ `sport-base:v1`；Ubuntu 22.04 / **py3.10** / torch **2.1.2+cu118** / TRT **8.6.1** / onnxruntime-gpu 1.18.1 / numpy 1.26.4；`ENTRYPOINT=/participant/run_all.sh` | 解析镜像 config + build history |
| 本地可运行镜像？ | ❌ 本机无 Docker、WSL 未安装；且镜像 CUDA11.8 只到 sm_90，本机是 sm_120 | `docker`/`wsl`/`nvidia-smi` 实测 |
| 云机计费口径 | **开机即扣卡时**；不能在云机做日常开发（队长明确） | 队长原话，A 的解读见 §8 |

### 1.1 已确认的官方接口事实（A 视角，来自源码逐行阅读）

- 调用链：`core/runner.py::_infer` → `decode_video` → `Solution.process_frame(img, frame_meta)` → `BallDetector.detect(frame_rgb, orig_w, orig_h)`。
- `frame_rgb` 是 **RGB uint8 HxWx3**；`frame_meta` 含 `video_id/frame_id/pts(恒 None)/width/height`，**无 angle**（视角只在 `reset(video_meta)` 可见）。
- `BallDetector.detect` 返回 `{"x","y","conf"}` 或 `None`；**无候选列表、无 bbox、无多目标**。
- 预处理 `_normalize`：`cv2.resize` 直接拉伸到 288×512（**非 letterbox**）→ `/255` → ImageNet mean/std（RGB 顺序）→ `(3,288,512)`；3 帧栈拼成 `(1,9,288,512)`，顺序 `[旧,中,新]`。
- 解码：`SCORE_TH=0.7` 二值化，取 **`OUT_CHANNEL=1`（中间帧）** → **固有 1 帧滞后**；热图值加权质心；`conf = heat[mask].max()`。
- 坐标反变换：`x = cx*orig_w/512`、`y = cy*orig_h/288`（1920×1080 下 sx=sy=3.75）。
- 两级阈值：`ball_detector.SCORE_TH=0.7` + `solution.CONF_TH=0.75`，**实际有效门槛 0.75**。
- 帧补偿已存在：`solution.py:90` 上报 `frame_id = fid - 1`，**不要重复补偿**。
- 落点判定：`MIN_GAP=10`、`FALL_AMP=2.0`、`RISE_AMP=1.0`，条件 `y>prev_y and y>=next_y`（图像 y 向下 → 局部极大）。
- 输出契约：`Landing(frame_id, x, y)`，`video_id` 由框架补，**参赛者不写**。

---

## 2. 时间线（只追加）

### [2026-10-10 18:30] 建立 A 的改动台账；完成环境与数据的准备工作（不装库、不下载）

- **改了什么**
  新建 `HISTORY_A.md`（本文件）；在仓库根新增 3 个文本文件 + 1 个工具包 + 3 个数据目录占位：
  `requirements-local.txt`、`requirements-remote.txt`、`A_env_setup.md`、
  `A_tools/`（`__init__.py`/`io_utils.py`/`check_local_env.py`/`verify_detector.py`）、
  `pingpang/public_data/.gitkeep`、`pingpang/train_data/.gitkeep`、`basketball/public_data/.gitkeep`。
  **只读核实**：`README.md`、`pingpang_team_tasks.md`、`A_detector_source_notes.md`、
  `ball_detector.py`、`solution.py`、`core/types.py`、`core/dataset.py`、`core/trt.py`、
  `scripts/check_env.py`、`validate.py`（grep）、`.gitignore`。
  **未做**：未执行任何 `pip install`；未做任何 `git add/commit/push/pull`；未下载任何数据集。

- **为什么**
  1. 团队文档要求「每一次算法修改均能回答：改了什么、为何这样改、用什么数据测」——此前 A 的状态散落在笔记与对话里，缺单一时间线，故建台账。
  2. 用户要求**先配环境、再做算法**，并且**装库由用户自己执行**，所以我的产出只能是"清单 + 理由 + 自检脚本"。
  3. 用户明确要求**减少 GPU 依赖**（GPU 时长有限，需先报队长）；本地是 RTX 5060 笔记本、效率低。因此环境方案必须区分"本地 CPU 能做什么"与"必须申请远端 GPU 才能做什么"。
  4. 数据集未到位，但 `ball.onnx` 已在仓库里 —— 检测层的大部分结论不依赖数据集即可取得，故写了 `verify_detector.py`（纯合成帧）避免干等。

- **证据/结果**
  - `A_tools/` 四个模块通过 `py -3.11 -m py_compile` 语法检查（**全部通过**）。
  - 用 Python 标准库扫 `ball.onnx` 字符串，确认其为 **ResNet 风格骨干 + SE 模块**（`/model/layer1..layer4`、`stage2..`、`se/pool/GlobalAveragePool`、大量 `onnx::Unsqueeze_50x`），但 **input/output 的真实 name 与 shape、以及 ch0/ch1/ch2 语义尚未取得**（需 ONNX Runtime 实测，见待办）。
  - 核出两个易配错点：①默认 `python` 是 3.13，装 `numpy==1.26.4` 会失败/装错；②`check_env.py` 的 `ffmpeg cuda` 断言在本地 Windows **必然 FAIL**，不应试图修好。
  - 核出本地可行性依据：`core/trt.py` 的 `import torch` 都在**函数内部**，`import core.trt` 本身不拉 torch → 本地不装 torch 也能跑通框架。

- **遗留/待办**
  - 等用户把 **验证集 `public_data`** 放入 `pingpang/public_data/`；训练集 `pp_train_data.zip` 仍在下载。
  - 待确认：训练集压缩包**真实文件名**（`pp_train_data.zip` 仅有团队文档佐证，线上复核失败）与**解压后的目录名/标注结构**。
  - 待确认：用户是否需要本地 `ffmpeg`（仅影响"端到端解码耗时"的量测）。
  - 待跑（等用户点头）：`.venv\Scripts\python -m A_tools.verify_detector --out A_tools\out\detector_baseline.json`。

### [2026-10-10 18:35] 核对用户已自建的 `.venv`，修正文档中的本地已装状态

- **改了什么**
  只做**只读核实**（`Get-Item .venv`、列出 `.venv\Lib\site-packages` 与 `.venv\Scripts`），并把结果写入本文件「§1 关键事实台账」。
  **未改动** `requirements-local.txt` 内容（用户严格按清单安装，版本全部命中）。
  **仍未执行**任何 pip / git 命令。

- **为什么**
  用户告知"有些更改等会由改过的 AI 来写"，且明确要求本文件**只写我干的事**。
  我此前在 `A_env_setup.md` 里写的是"待安装"状态，而事实是 `.venv` 已在 16:55–17:04 建好并装完，
  若不适时纠正，后续会话会基于错误前提判断环境。故把"实际已装"这一事实落到台账，但**不去改别人负责的文档**。

- **证据/结果**
  `.venv` 创建于 `2026-10-10 16:55:34`、最后写入 `17:04:50`。
  site-packages 中已确认：`numpy-1.26.4`、`opencv_python-4.10.0.84`、`av-12.3.0`、
  `onnx-1.16.2`、`onnxruntime-1.18.1`、`matplotlib-3.9.2`、`pandas-2.2.3`、`tqdm`（含 `tqdm.exe`）。
  **未发现** `torch` / `tensorrt` / `pycuda` / `onnxruntime-gpu`（与"故意不装"的策略一致）。
  数据目录：`pingpang/public_data`、`pingpang/train_data`、`basketball/public_data` 三处仍**无数据**。

- **遗留/待办**
  同上一节；另需注意：**`py -3.11` 与 `.venv` 是两个不同的解释器**，后续所有命令统一走
  `.venv\Scripts\python`，避免用到裸 3.11 而报"没装 numpy"。

---

### 〔为第二个 AI 预留的条目位置 · 由成员 A 保留〕

> **本位置是**由成员 A 主动**为"另一个正在跑后台任务的 AI"预留**的，不要删除、不要并入他人条目。
> 该 AI 在 18:30 之后实际完成了以下**已被我独立核实到**的动作，但**尚未写入本台账**
> （它仍在跑后台任务，约 19:35 前后才空闲；由**它自己**补写，我不代写——遵守 §0 范围约定）：

| # | 时间（文件系统） | 该 AI 的产出 | 我的核实依据 |
|---|---|---|---|
| 1 | 18:12:59 | `A_tools/out/detector_baseline.json`：`ball.onnx` 的 ONNX Runtime 实测（3 通道热图、E1 阈值扫描、CPU 时延） | 文件内容 + `provenance.generated_at/command` 字段 |
| 2 | 18:27:39 | `pingpang/participant/local_cpu_solution.py`：继承官方 `Solution`、只覆写 `prepare()` 把 TRT 换成 ONNX Runtime CPU | 文件内注释与 `_OrtModel` 实现 |
| 3 | 18:37:58 → 仍在跑 | `out/local_cpu/` 的 15 视频端到端 CPU 基线：`run.log` 已到第 4~5 条（v000001/v000010/v000019/v000028），`predictions.jsonl` 尚未落盘（writer 收尾才 flush） | `out/local_cpu/run.log` 时间戳；进程 PID 4796 启动于 18:37:55，累计 CPU 6721s |

**请该 AI 在空闲后把上面三点按 §0 的固定格式补写成 §2 的正式条目**（内容、理由、证据、
遗留各一项）。除上述之外，**"数据落地"（`public_data` 15 条视频 + manifest + GT；
`train_data` 154 段 rallies_videos + annotations）发生在 18:26–18:28**，
但我**无法区分**那是用户手动放入还是该 AI 所为，故不列入上表；请该 AI 或用户自行认领。

> ⚠ 在本条目补齐之前，本台账 §1/§3 中的"A 视角状态"只代表**成员 A 自己**的工作，
> 不代表仓库真实全貌；真实全貌请以文件系统 + 本表为准。

> ✅ **[2026-10-10 19:30] 上述预留条目已由该 AI 自行补齐**，见下方 19:30 条目；
> 表内第 3 项（15 视频端到端）**以 19:30 条目的最终结果为准**（已于 19:27:32 跑完，status=ok）。
>
> 📌 **排序说明**：本条（19:30）位于「19:05」「19:25」「19:40」三条**之前**，是因为它被写在
> 预留块位置（时间线中部）而非末尾——预留块本身在 §2 中部，无法在不打断他人上下文的前提下移到末尾。
> **实际发生顺序为 19:05 → 19:25 → 19:30 → 19:40**，三条 19:0x/19:4x 条目末尾均有一行
> "（本条目实际写入时间：…）"标记，与文件系统时间戳一致。

### [2026-10-10 20:05] 建成检测流缓存（验证集生成中）：把"50 分钟/遍"变成"几秒/遍"，并做出 A/C 责任分离的指标

- **改了什么**（全部新建，未改任何官方文件、未碰 `eval_detection.py`）

  1. **`A_tools/cache_detections.py`（生成器）**：把"每帧 → (x, y, conf, hmax, hmean)"落盘为
     `<video_id>.jsonl`。要点：
     - **只对公开集**：`guard_public_only()` 硬拒绝任何非 `train_data`/`public_data` 形态的目录
       （除非显式 `--allow-unknown-input`），**隐藏测试集不可能被缓存**；
     - **断点续传**：单视频粒度 + 先写 `.tmp` 再 `os.replace` 原子替换 ⇒ 崩溃只丢正在算的那一条；
       重跑同一条命令即续传（已完成的打印"跳过"）；
     - **缓存键** = `onnx md5[:12]` + `SCORE_TH`，写进每条文件的 HEAD ⇒ 换权重/换解码阈值后
       旧缓存**自动判失效**，不会给出"漂亮但错"的结论；
     - **附带 A 层真指标**：能读 `train_data/annotations/**.json` 的逐帧 `ball` bbox，
       算帧级检出率与位置误差（**已按 1 帧滞后补偿**：GT 第 f 帧 ↔ 缓存第 f+1 条）；
     - `--report` / `--verify` / `--dry-run` / `--json` 四个自检入口。
  2. **`pingpang/participant/cache_solution.py`（读缓存跑落点）**：继承官方 `Solution`，
     **只覆写 `prepare()`**（把 TRT 换成"读缓存"），`reset/process_frame/finish_video/_emit`
     **完全继承**。缓存命中时返回的 `x/y/conf` 与生成器同源，而生成器已与官方 `BallDetector`
     逐位一致（下条证据）⇒ **同一 `CONF_TH` 下输出应与 `local_cpu_solution` 完全一致**。
     `CONF_TH` 可用 `PP_CONF_TH` 环境变量覆盖且**无需重建缓存**（这正是缓存的价值所在）。
  3. **`A_tools/eval_at_gt.py`（A/C 责任分离指标）**：只吃缓存、零推理，回答
     **"在每个 GT 落点帧上，检测器到底给出球了吗、给得准吗"**——把端到端 F1 里混在一起的
     A（检测）与 C（触台规则）拆开。样本 <20 个 GT 时**只报数不下结论**（避免小样本误导）。
  4. **`A_tools/README_CACHE.md`（给全队的说明）**：用法、续传、格式、1 帧滞后陷阱、体积、合规边界。
     **命名按用户要求用 `README_CACHE.md`**，不叫 `README.md`（后者会与云端包/仓库根混淆）。
  5. **启动验证集缓存生成**（后台）：`--set val --json A_tools/out/cache_val_summary.json`
     日志 `A_tools/out/cache_val_run.log`；19:59:56 完成第 1 条。

- **为什么**

  1. **这是全队当前的"时间税"**：本地跑一遍验证集要 50 分钟（`infer_fps=0.71`）。
     A 扫阈值、B 调轨迹、C 调触台，**每人都要反复付这 50 分钟**。缓存一次之后
     这些迭代全是秒级 —— 对 B/C 是基础设施级收益，不只服务 A。
  2. **用户明确要求"只写训练集不碰测试集，红线算是用于验证"**：我把它落成**程序级硬拒绝**，
     而不是写在文档里靠自觉；同时把边界说清——**公开验证集同样属于"公开，可本地自测"**，
     所以两个公开集都可缓存，隐藏测试集则根本无从缓存。
  3. **用户明确要求"一定要有类似续传的功能，这个 API 容易坏"**：故采用单视频原子写 +
     缓存键校验，使"中断 → 重跑"永远安全且幂等。
  4. **顺手做出责任分离**：baseline 暴露的是 **47 FP + 31 FN**，而坐标误差中位只有 6.62 px。
     若不把 A/C 分开，很容易误判成"检测器不行"而去改模型 —— 实测证据（下条）显示
     落点帧处检测**是好的**，问题更可能在触台规则。

- **证据/结果（实测）**

  | 项 | 结果 |
  |---|---|
  | 缓存与官方实现一致性 | 缓存 `v000001` 的 `fid=2` 为 `x=994.601, y=297.137, conf=0.789432`，与早先独立跑官方 `BallDetector` 的冒烟测试（`994.6, 297.1, 0.7894`）**逐位一致** |
  | 首条缓存指标 | 125 帧、`fid` 连续、无检测 27 帧（21.6%）、`conf ≥ 0.75` 的 97 帧；文件 9.6 KB（⇒ 15 条约 150 KB，**可直接进 Git**） |
  | 生成速度 | 150.3 s / 125 帧 = **0.83 fps**（比 baseline 的 0.71 略快，因未与 15 视频长跑争抢） |
  | **落点帧处检测可用性**（`eval_at_gt`，仅 1 条视频 / 6 个 GT，**样本不足不下结论**） | 有检测 5/6；conf 全部 ≥0.75；坐标误差中位 **5.52 px**、最大 12.82 px（容差 50 px）；唯一无检测的那帧 = **`valid:false` 的干扰点**；该视频的干扰点也未被检出 |
  | 仓库体积 | 整个 `.git` 仅 **12.9 MB** ⇒ 缓存（~2 MB 上限）进 Git 毫无压力，**不需要 git-lfs** |
  | `.gitignore` | 已修复为合法 UTF-8（另一 AI 19:30 条目所记）；`A_tools/cache/**` **未被忽略**（`git check-ignore` 退出码 1），可直接提交 |

- **遗留/待办**
  - ⏳ **验证集缓存生成中**（后台作业 `pwsh-2`，日志 `A_tools/out/cache_val_run.log`）。
     跑完后第一步：`.venv\Scripts\python -m A_tools.cache_detections --verify --set val`
     再 `.venv\Scripts\python -m A_tools.eval_at_gt --only-missing`（92 个 GT，样本足够下结论）。
  - ⏳ **训练集缓存在睡前挂**（用户指定）：154 条、约 **9 小时**（单进程）。
     建议先 `--limit 20` 抽样看 A 层画像，再决定是否全量；**不要与其它 CPU 任务并行**（会互相拖慢）。
  - ⏳ **并行方案尚未实测**：计划用 `--json` 记录的 `sec`/`fps` 做 1 / 2 / 4 进程对照
     （每进程单线程）。**不要再用 `--threads`**——已实测显式多线程反而慢 5~14 倍。
  - ⏳ **`CacheSolution` 的端到端等价性尚未实跑验证**：需在缓存完成后用同一 `CONF_TH=0.75`
     跑一遍，与 `out/local_cpu/predictions.jsonl` 的 108 行做**逐字节对比**（这是它最重要的承诺，
     没验证前不得引用"等价"）。
  - ⏳ `pingpang/participant/cache_solution.py` 与 `local_cpu_solution.py` **都不能进提交物**
     （虽然无害，但属"提交物白名单"范畴，见 §5）。

---

### [2026-10-10 19:30] 修复 verify_detector 的 E1 丢失与 .gitignore 编码损坏；提取缺失的 15 条验证集视频；本地 CPU 端到端基线跑通（F1=0.610）

- **改了什么**

  1. **`A_tools/verify_detector.py`（修 bug）**：`e1_threshold()` 原本 `return {"heat_stats": ...}`，
     把算好的 `rows`（每档阈值的 mask 像素数 / 质心 / conf / 距参考点误差）**整个丢掉**，
     导致 `detector_baseline.json` 只有 498 B、**E1 阈值扫描结果一个字都没落盘**。
     改为同时返回 `heat_stats`（新增 `per_channel` 逐通道 max/mean/>0.7 像素数）+ `e1_thresholds`，
     并加注释防再次误删。
  2. **`.gitignore`（修我自己上一轮命令造成的损坏）**：我给用户的
     `Add-Content .gitignore "...中文..."` 命令在 Windows PowerShell 5.1 下用**系统 ANSI(GBK)**
     写入中文，使文件变成**非法 UTF-8**（`B1 BE B5 D8…`，我的读取工具直接拒绝读取）；
     且 `` `n `` 造成 LF、PowerShell 写 CRLF，**行尾混杂**。改为从 `git HEAD` 的干净版本重写为
     规范 UTF-8（335 B、行尾统一、中文注释完好），追加行改用 **ASCII 注释**避免复发。
  3. **提取 15 条验证集视频**：`pingpang/public_data/videos/` 原本**只有空目录**
     （数据"已下载"实为只解出了篮球那 2 条）。从 `D:\mCloudDownload\participant.zip`
     **只读归档清单**确认内含 **17 个 mp4 = 乒乓 15 + 篮球 2**，然后按 manifest 的
     `path` 提取乒乓 15 条到 `pingpang/public_data/videos/{0度,45度,90度}`，并补齐
     `manifest.json` + `gt_public.jsonl`。
  4. **复制训练集**：`D:\mCloudDownload\pp_train_data\pp_train_data\*` →
     `pingpang/train_data/`（**去掉一层**，与仓库原有结构对齐）。
  5. **新建 `pingpang/participant/local_cpu_solution.py`**：继承官方 `Solution`，
     **只覆写 `prepare()`** 把 `core.trt.load_or_build()` 换成 ONNX Runtime CPU session，
     落点算法（`process_frame`/`reset`/`finish_video`/`_emit`）**全部继承**，保证行为等价。
  6. **新增产出**：`out/local_cpu/{predictions.jsonl,run_status.json,run.log}`、
     `A_tools/out/eval_local_cpu.json`。
  **未做**：未改动 `core/`、`run.py`、`validate.py`、`ball_detector.py`、`solution.py`；
  未执行任何 `git add/commit/push/pull`；未改 `A_tools/eval_detection.py`（他人文件）。

- **为什么**

  1. E1 阈值敏感度是"改阈值"这个动作的**唯一依据**，而它只存在于屏幕输出里 ⇒ 队友无法复算、
     也无法在改阈值后做前后对照，交付物（团队文档要求的"实验对照表"）缺原始数据。
  2. 我自己给出的命令造成了仓库文件的编码损坏，**必须自己修掉**，且要留痕说明原因
     （否则后人会用同样写法再犯）。
  3. 用户认为"网盘只有这一个视频文件"、并要我"自行复制粘贴"。但**只读归档清单证明
     `participant.zip` 内有 17 个 mp4**，缺的是"解压"而不是"下载"。若不核实就照做，
     会把**训练集塞进验证集的位置**，且永远缺 15 条评测视频。故先核实、再动手。
  4. `pingpang/public_data/videos/` 为空时，官方 `run.py` 能启动但**无数据可跑**，
     "环境就绪"只是假象；必须真跑一遍才能证明链路成立。
  5. 官方参考实现的 `prepare()` **无条件**调 TRT（`core/trt.py:56` 直接 `import tensorrt`），
     本机无 torch/tensorrt ⇒ **官方实现本地必挂**。子类化覆写 `prepare()` 是**唯一**
     既不改官方文件、又能本地跑通的办法，也正好满足 §4 第 6 项"云上失败只可能来自 TRT 本身"。

- **证据/结果（全部实测）**

  | 项 | 结果 |
  |---|---|
  | 自检 | `check_local_env` 全绿，`MISS 验证集 manifest` **消失**，结尾"本地实验环境就绪" |
  | 数据落地 | `public_data/videos` **15 个 mp4**（0度5 / 45度7 / 90度3，与 manifest 分视角 5/6/4 一致）；`train_data` **154 mp4 + 154 json**（309 文件，646.2 MB） |
  | 归档核实 | `participant.zip`（231.1 MB）89 条目、**17 mp4**；`pp_train_data.zip` 361 条目、**154 mp4** ⇒ 两者是不同集合 |
  | CPU 端到端 | **15/15 ok，exit 0**，`validate: 108 行 / 0 非法 / 0 近邻重复警告`，`status=ok`，`output_size_gb=0.0` |
  | 帧数一致性 | run_status 逐视频帧数 **合计 2109**，与 manifest 声明**逐条一致** ⇒ CPU 解码路径无漂移（`core/decoder.py:7` 的要求） |
  | 速度 | `infer_fps=0.7`、`total_sec=2973`、`prepare_sec=2.8`；`decode_sec` 每条约 4~15 s（很便宜） |
  | F1（团队自测） | `eval_detection` 与**我的独立实现逐项吻合**：0度 **0.4167**、45度 **0.6588**、90度 **0.6866**、总体 **0.6100**；精度分 **44.053/75** |
  | 官方基线对照 | 官方 public 基线 F1 0.604（0.408/0.644/0.697）⇒ 本地 CPU 复现偏差 **+0.009 / +0.015 / −0.010**，属实现误差量级，**排除 pipeline 错误** |
  | 错误形态 | 命中对的帧差分布 `{0:48, 1:13}`（无 ±1 外命中）；坐标误差 **中位 6.62 px / p90 23.05 px**（容差 50 px）⇒ 误差源是 **P/R（47 FP + 31 FN）而非定位精度** |

  额外核实（顺手排除的坑）：manifest 声明的 `videos/<角度>/*.mp4` 与压缩包内路径**完全一致**；
  视频不是 Git LFS 指针；官方 `.integrity.json` 的 14 个 hash 对**官方包本身 14/14 匹配**。

- **遗留/待办**

  - ⏳ **`out/` 未被 `.gitignore` 覆盖**（`.gitignore` 只有 `**/output/`）。当前仅 14.6 KB，
    但正式提交前应把 `out/` 加入忽略清单（**提交物白名单属队长范围，A 只记录**）。
  - ⏳ **0.610 是"贪心匹配"口径**；他人已在 §2 19:05 条目指出官方"一对一"在篮球侧明说用
    **Hungarian**。我的独立实现（同样贪心）与 `eval_detection` 结果一致，**故该数字在两种
    实现下很可能相同**，但**未验证**，仍按 §5 待办执行 `scipy.optimize.linear_sum_assignment` 复核。
  - ⏳ `local_cpu_solution.py` 只是**本地验证件**，`run_status.solution_info.backend` 记为
    `onnxruntime_CPUExecutionProvider`；**官方参考实现的 TRT 路径仍未在本机验证过**（本机跑不了）。
  - ⏳ 本人**未**处理 `MIN_GAP=10` 召回上限（7/92）、**未**接 `train_data` 逐帧球心标注、
    **未**做 `SCORE_TH`/`CONF_TH` 敏感度扫描——均见 §4/§5，属后续。

### [2026-10-10 19:05] 补齐"离线评测"能力：新建 `A_tools/eval_detection.py`，并量出官方启发式的召回上限

- **改了什么**

  1. **新建 `A_tools/eval_detection.py`**（一个文件，三种独立模式）：
     - `--profile`：只读 `public_data` 的 manifest + GT，**零推理**，输出目标画像；
     - `--pred <predictions.jsonl>`：按官方口径（帧号 ±1、坐标 50px、一对一匹配）算
       P/R/F1，**分视角 + 总体 + 逐视频**，并额外给出"命中对的帧差直方图"与
       "坐标误差中位/p90/max"；
     - `--log --videos ...`：逐帧记录"检测点 / conf / 是否低于 `CONF_TH`"，
       用于把失败拆成**漏检**还是**位置偏**。
  2. **新增产出 `A_tools/out/gt_profile.json`**（由 `--profile` 生成）。
  3. **自测（不是算法结果）**：用"完美/±1 帧/+30px/+200px"四类合成预测验证匹配逻辑，
     得到 F1=0.7188、帧差分布 `{0:46, 1:23}`、坐标误差中位 0px / p90 30px —— 与构造
     意图**逐项吻合**（+200px 与 invalid GT 位置被正确计为 FP+FN）。自测文件已用完即弃。
  4. **未做**：未启动任何新的重 CPU 任务（另一 AI 的 15 视频跑仍在进行，避免抢 CPU）；
     未改动 `core/`、`run.py`、`validate.py`、`solution.py`、`ball_detector.py`。

- **为什么**

  1. `predictions.jsonl` 跑完后，**仓库里没有任何工具能回答"它好不好"**：官方
     `validate.py` 只查合法性（字段/越界/近邻重复），官方 runner 不输出 F1。
     没有这个文件，A 的每一次检测层改动都无法满足团队文档 4.2 的"同条件对照"验收。
     团队文档把自建指标归给 D，但 A 不能干等 D —— 故先做 A 侧自用口径，并**全程标注
     "团队自测、非官方分"**（团队文档 §4.5 明确要求如此标注）。
  2. `--log` 之所以必须存在：`predictions.jsonl` **只有最终落点，没有任何"球在哪"的信息**，
     而 A 的研究问题恰恰是"每帧能否正确找到球"。只能逐帧量。
  3. 之所以坚持"零推理的 profile 也单独成模式"：它能在一秒内、在不碰 GPU/CPU 的前提下
     给出**全队都在猜的那个数**（见下），性价比最高。

- **证据/结果**

  - **发现 1（对全队有影响）**：官方 `solution.py` 的 `MIN_GAP = 10` 与 GT 冲突。
    GT 中存在**间隔 8~9 帧**的相邻真实落点，共 **7 个 valid 落点**（占 92 个 valid 的 **7.6%**）
    落在 `MIN_GAP=10` 的抑制窗口内。受影响的视频与帧号：
    `v000001 0度 [58,66]`、`v000037 0度 [25,34]`、`v000066 45度 [74,83]`、
    `v000085 45度 [7,16]`、`v000094 45度 [43,52] 与 [79,87]`、`v000095 90度 [170,178]`。
    ⇒ **即使检测器 100% 准确，现行官方启发式的 Recall 上限 ≈ 92.4%、F1 上限 ≈ 0.924**。
    间隔直方图：`Δ=8:3, Δ=9:4, Δ=10:8, Δ=11:12, Δ=13:10 …`（中位 13 帧 ≈ 0.52s）。
  - **发现 2（目标画像，零推理）**：15 条视频 / 2109 帧 / 104 条 GT 行，其中 valid 92、invalid 12。
    分视角 GT 分布并不均衡：**0度 5 条视频 615 帧仅 21 个 GT（每百帧 3.41，占 22.8%）**、
    45度 7 条 904 帧 38 个（4.20，41.3%）、**90度 3 条 590 帧 33 个（每百帧 5.59，35.9%）**。
    ⇒ 0° 既样本最少又是公开基线最弱视角（F1 0.408），用"全体平均"评估会掩盖 0° 的问题；
      任何按视角拆分的对照实验，0° 只有 21 个目标，**单条视频波动 1 个点就是 ±4.8% Recall**，
      统计噪声必须写进结论。
  - **发现 3（真实视频帧对齐复核）**：`--log` 在 v000001 前 12 帧实跑通过（fid 0–1 为
    预热 blank、无输出，符合 `reset()` 只预填 2 帧的事实）；fid 2 检出点
    `(994.6, 297.1) conf=0.789`，其后逐帧 y=297→279→257→237→219→205→193→184
    单调下降 —— 与"该回合球在上抛/上升段"一致，**未观察到整体 ±1 帧偏置**，
    与源码笔记 §6 的"补偿已存在于 `solution.py:90`"相互印证。
  - 工具本身：`--profile` 秒级完成；`--pred` 自测通过；`--log` 端到端跑通。

- **遗留/待办**

  - ⏳ **等另一 AI 的 15 视频跑完（`out/local_cpu/predictions.jsonl` 落盘）后，第一件事就是**：
    `.venv\Scripts\python -m A_tools.eval_detection --pred out/local_cpu\predictions.jsonl --json A_tools\out\eval_local_cpu.json`
  - ⏳ `--log` 目前只能自动比对"GT 落点帧"，**没有逐帧球心 GT**，因此算不出真正的帧级
    漏检率/位置误差。**逐帧球心 GT 其实已经有了** —— `train_data/annotations/**.json`
    里每帧都有 `{"label":"ball","bbox_xyxy":[[x1,y1,x2,y2]]}`。下一步应把该标注接进
    `--log`，得到**真正的 A 层指标**（帧级检出率、漏检模式、位置误差分布）。
  - ⏳ `MIN_GAP` 发现需上报队长并知会 B/C/D：这是"改 `solution.py` 参数"还是"改评测口径"，
    不属于 A 单方面能定的范围（A 只改 `ball_detector.py`/`weights/`/`configs/`）。

### [2026-10-10 19:25] 核实官方《赛题详情.md》与基础镜像 `sport-base:v1`，修正两条口径、排除一条本地路线

- **改了什么**
  **只读核实 + 落台账**，未改任何代码/未跑任何任务：
  1. 逐行读完 `D:\mCloudDownload\赛题详情.md`（155 行，官方赛题文档，**此前团队文档与我都未引用过它**），
     把其中**与 A 直接相关**的口径提炼进本文件 §1/§3/§5；
  2. 解析 `D:\mCloudDownload\sport-base_v1`（**OCI 镜像布局，非解压目录**）：
     `index.json` / `manifest.json` / `repositories` / `oci-layout` / `blobs/sha256/*`（64 个条目）
     + 读镜像 config 与 build history；
  3. 探测本地能否运行该镜像（docker / wsl / nvidia-smi）；
  4. 把**已发现的 1 处口径偏差**记入待办（我的匹配算法 vs 官方一对一）。

- **为什么**
  1. 用户指出该文档"很重要"。核实后确认：**它比 `pingpang_team_tasks.md` 权威**（后者是团队自编，
     且自述"未核对完整源码"），而它直接定义了评分口径、干扰点规则、镜像契约与限制条件。
     A 的所有实验口径必须挂在它上面，否则可能做出"自测很漂亮但与官方不可比"的结论。
  2. 基础镜像决定了"我们的交付物最终在哪运行"。A 一旦换检测模型，opset/TensorRT 兼容性就是生死线，
     必须现在就把契约记下来，而不是等提交前才发现 engine build 失败。
  3. 队长已明确**云机开卡即扣卡时、不能全员 SSH 长驻**，因此"本地环境能干什么"必须一次性讲清，
     避免把 GPU 卡时浪费在本来本地就能做的事上（见 §8）。

- **证据/结果（全部为实测，非推测）**

  **A. 官方口径（来自《赛题详情.md》）**
  | 项 | 官方原文要点 | 对 A 的影响 |
  |---|---|---|
  | TP 判定 | 帧号**前后 1 帧**、位置 **50 px**，**一对一**匹配（每个 GT 与每个预测都只能用一次） | 与我的工具一致；但"一对一"官方在篮球侧明说用 **Hungarian** ⇒ 我的**贪心**需改（见待办） |
  | 干扰点 | **"测试集中已标记二次弹跳、桌边反弹、环境遮挡等干扰点，误检或遗漏这类点不影响评分结果"** | 证实 GT 里 12 条 `valid:false` 就是这类点 ⇒ 我的 `eval_detection` 把 valid=False 排除出 recall 分母、也不当匹配目标，**方向正确** |
  | 精度分 | `F1_0°×25 + F1_45°×25 + F1_90°×25` | 与团队文档一致 |
  | 速度分 | `fps=1→1 分`，`fps=50→25 分封顶`，线性 | 速度分权重实为 25 分，值得单独优化 |
  | 参考基线 | 乒乓球 F1 **0.604**（0° 0.408 / 45° 0.644 / 90° 0.697），"参考实现为接入样例，非精度上限" | 与团队文档一致 |
  | 数据集 | 训练集 `pp_train_data.zip` 约 **680 MB**、154 段；验证集即我们的 `public_data`；**测试集不公开** | 680 MB 比想象的小 ⇒ "本地/云上跑训练"的可行性需重估 |
  | 尺度提醒 | **"训练集以 720p 为主，评测集全部 1920×1080"** | 坐标必须用传入 `orig_w/orig_h` 反变换，A 已确认 |
  | 限制条件 | 单卡显存 <24 GB；**镜像新增空间 <50 GB**；输出物 <1 GB；**每任务总时长 7200 s，从任务启动起全程计时**；初赛**最多 5 次成功提交，以最后一次计分** | 7200 s **含 TRT engine build**（镜像构建时断言 ffmpeg cuda、torch 版本），首跑 ~5 分钟转换成本必须计入 |
  | 提交形式 | 方式一：平台（镜像 `pytorch 2.1.2-ubuntu22.04-p3.10-cuda11.8`）；方式二：本地开发后 `docker save` 提交镜像，**入口 `/participant/run_all.sh`** | 见 B、C |

  **B. 基础镜像 `sport-base:v1` 的真实契约（读镜像 config + build history 得到）**
  | 项 | 实测值 |
  |---|---|
  | 标识 | `docker.io/library/sport-base:v1`，`linux/amd64`，Ubuntu 22.04，构建于 2026-09-02 |
  | 入口 / 工作目录 | `ENTRYPOINT ["/participant/run_all.sh"]`、`WORKDIR /participant` |
  | Python | conda 环境 `conda_env` = **Python 3.10**（`/opt/conda/envs/conda_env/bin`） |
  | torch | **`2.1.2+cu118`**（镜像构建时有 `assert torch.__version__ == "2.1.2+cu118"`，漂移即失败） |
  | CUDA | `cuda-toolkit-11-8` + `cudnn-cuda-11`；CUDA 11.8 的 kernel/PTX 覆盖到 **sm_90** |
  | 推理栈 | `tensorrt==8.6.1 --no-build-isolation`、`onnxruntime-gpu==1.18.1`、`onnx==1.16.2`、`numpy==1.26.4`（镜像内强制） |
  | 其他 | 已装 `ffmpeg` 并断言 `ffmpeg -hwaccels` 含 `cuda`（与 `scripts/check_env.py` 的断言互相印证） |
  | 大小 | `sport-base_v1.tar` = 23.8 GB（本地 OCI 目录 64 项） |

  **C. 本地能否运行该镜像 → 不能（两条独立原因，都已实测）**
  1. 本机**没有 Docker**（`docker` 不在 PATH）、**WSL 未安装**（`wsl -l -v` 明确返回"未安装用于 Linux 的 Windows 子系统"）；
  2. 即便装上：镜像内 CUDA 11.8 的 kernel/PTX 到 **sm_90** 为止，本机 RTX 5060 是 **sm_120**（Blackwell），
     没有对应 kernel 也无法 JIT；`nvidia-smi` 本机可用但需管理员权限（本次 `nvidia-smi --query-gpu` 因权限被拒）。
  ⇒ **镜像本地既跑不起来、也没必要跑**。A 的本地路线只能是 CPU（`.venv` + ONNX Runtime CPU + PyAV），
     与 `A_env_setup.md` §3 的结论一致。

  **D. 顺带确认的一条既有判断**
  镜像的 base 镜像是 **p3.10**（非 3.11）；`A_env_setup.md` §1 所写"本机 3.11 属可接受的本地近似"成立，
  但**所有结论都不得外推为"评测环境一致"**。

- **遗留/待办**
  - ⏳ **匹配算法要对齐官方**：`A_tools/eval_detection.py` 现为**贪心**（按 `(|Δf|, 距离)` 排序），
    官方"一对一"在篮球侧明确是 **Hungarian**。0° 仅 21 个目标，配对差异会直接改变 F1。
    **下一步先把 `match_events` 换成最优一对一（`scipy.optimize.linear_sum_assignment`，本地已装）**，
    再出任何结论。
  - ⏳ **镜像新增空间 <50 GB / 提交物入口是 `/participant`** ⇒ 整棵 `participant/` 树会进镜像。
    当前仓库里已有 `.venv/`（已在 `.gitignore`）、`out/`、`A_tools/`、`HISTORY_A.md`、
    `pingpang/participant/local_cpu_solution.py`、`pingpang/train_data/`（154 段视频）。
    **正式提交前必须做一次"提交物白名单"核对**（属队长范围，A 先记录，不擅自删别人的文件）。
  - ⏳ **`赛题详情.md` 目前只在 `D:\mCloudDownload`，不在仓库里**：它是官方文档且比团队文档权威，
    建议收进仓库；但"是否纳入仓库"按 §0 需队长审核，**我不擅自复制**，等指示。
  - ⏳ 训练集仅 ~680 MB / 154 段：是否值得、以及是否**能在云机时段内**训出一个超过 0.604 的检测器，
    需要先做数据量与训练成本的估算，再决定是否申请卡时（符合队长"卡时贵"的要求）。

### [2026-10-10 19:40] 产出"开机即执行"云端包 `A_tools/cloud/`，并把镜像定位从"参考"纠正为"契约 + 提交载体"

- **改了什么**
  1. **新建 `A_tools/cloud/README.md`**：给队长的云端命令清单与判据（分 5 阶段，每阶段一条命令、
     一个明确判据），并写明"本地不需要这个镜像""镜像里没有工程和 av/cv2/scipy"两条易误解点；
  2. **新建 `A_tools/cloud/cloud_01_setup_and_check.sh`**：阶段 1 的可执行脚本
     （基础组件版本校验 → 按官方文档方式一第 3 步装依赖 → 幂等建 `input/` 软链 → 跑官方
     `pingpang/scripts/check_env.py`），已转成 **LF 行尾、无 BOM**（Windows 默认 CRLF 会让云端
     bash 报 `$'\r': command not found`）；
  3. 只读核实：`pingpang/scripts/check_env.py`（读全 105 行，确认它到底断言什么）、
     `pingpang/core/trt.py`（读全 153 行，确认 engine 缓存路径与构建计时）、
     `requirements-remote.txt`。
  **未做**：未跑云端任何命令（本地跑不了），未改任何官方文件，未复制 `赛题详情.md` 进仓库。

- **为什么（纠正一条理解偏差）**
  用户的理解是："下载镜像只是为了了解类型、用于适配云端，本地改代码不用它，
  只要拿它的配置给队长可执行代码就行。" —— **大方向对，但缺一块**：
  - 对的部分：本地确实**不用也不需要**这个镜像（无 Docker/无 WSL；镜像 CUDA 11.8 只到 sm_90，
    本机 sm_120 跑不了）。本地是纯 CPU 的 `.venv`。
  - 缺的部分（必须补上，否则队长会在云上白等）：**镜像是个"空壳底座"，不是"配好的工程"**。
    它**没有** `participant/`（比赛工程要自己解压 `participant.zip`），也**没有** `av` / `cv2` / `scipy`。
    所以"避免在云端重复配置"这句话要精确化：**能避免的是"每次开机重新研究装什么、装哪个版本"，
    不能避免"装一次"**——但这一次已经压缩成一条命令（本脚本）。
  - 另有一层用途不能忘：方式二提交时，`docker save` 打出的镜像 = `sport-base:v1` + 我们装的包
    + `/participant` 全部代码 ⇒ **它就是提交物的根文件系统**，不是"仅供参考的样本"。

- **证据/结果（读源码得到的、可执行的事实）**
  | 事实 | 出处 | 对云端操作的影响 |
  |---|---|---|
  | `check_env.py` 断言：`torch==2.1.2+cu118`、`numpy==1.26.4`、`tensorrt 8.6.x`、`onnxruntime==1.18.1` 且 **CUDA EP 可用**、**`av` 与 `cv2` 必须可导入**、`ffmpeg -hwaccels` 含 cuda、`torch.cuda.device_count()>0` | `scripts/check_env.py` 全文 | ⇒ **装依赖这步省不掉**（`c_media`/`c_ort` 会 FAIL），但已压成一条 `pip install` |
  | `check_env.py` **不检查** `scipy` / `onnx`，也不检查它们的版本 | 同上 | ⇒ 这两个包属"我们额外加的"，装错版本不会被官方自检抓到，需自己留意 |
  | engine 缓存路径 = `<trt_cache>/<trt版本>/<GPU名>/<stem>-<onnx_md5[:12]>.engine`，`trt_cache = <output>/trt_cache` | `core/trt.py::expected_engine_path` + `solution.py:40` | ⇒ 缓存落在 **输出目录**，评测每次给新目录 ⇒ **不能指望提交物里带缓存**；但**同一次开机内反复跑可复用**（第一次 built、之后 cached） |
  | `BUILD_SECONDS_TOTAL` 单列，`infer_sec = wall - prepare_sec` | `core/trt.py:18` + `core/runner.py:89` | ⇒ 速度分的 fps **不含** build；但赛题原文"7200 s 从任务启动起全程计时" ⇒ **总时长含 build**，两者口径不同，不要混用 |
  | `run.py --timeout-sec` 默认 **7200** | `run.py:44` | ⇒ 任何超过 2 小时的跑法会被静默跳过视频（日志写 `全局超时`），不要拿它当"跑得久"的借口 |
  | engine 文件后缀在 `.gitignore` 里（`*.engine`/`*.plan`） | `.gitignore` | ⇒ **绝不要把 `.engine` 放进 `weights/` 提交**：动辄数 GB，直接吃"镜像新增 <50 GB"额度 |

- **遗留/待办**
  - ⏳ 脚本**未在真实 Linux/bash 下 syntax 验证**（本机无 bash）。风险低（结构简单），
    但**第一次在云上运行时应先 `bash -n` 干跑一遍**，并把输出贴回来。
  - ⏳ 阶段 2/3/4/5 目前只是 README 里的命令，**没有脚本化**。是否要做成
    `cloud_02_ort_probe.sh` / `cloud_03_e2e.sh`，等用户确认"是否真要走云机"再定
    （避免做无人使用的脚本）。
  - ⏳ 需要与队长确认：工程在云端到底在 `/participant` 还是 `/mnt/storage/participant`
    （团队文档 §7.2 记录的是后者）；本脚本用 `ROOT=/participant` 且允许 `ROOT=` 覆盖。

### [2026-10-10 20:10] 完成"最优先"项：`eval_detection.match_events` 由贪心改为**最优一对一（Hungarian）**

- **改了什么**

  1. **`A_tools/eval_detection.py`（他人文件，本次经用户明确指派改造）**：
     - 新增 `_pairs()`（枚举全部可行配对：`|Δf|<=1` 且 `dist<=50px`）、
       `_hungarian_one_to_one()`（最优一对一）、`_greedy_one_to_one()`（**旧口径保留**）；
     - `match_events(preds, gts, method=)` 增加 `method` 参数，**默认 `"hungarian"`**；
       返回体新增 `method` 与 `n_feasible_pairs`；
     - `evaluate()` 增加 `method` / `compare`：**同一次读盘**再算一遍另一种口径，
       逐视频比对命中集合，把"哪些配对变了"落到 JSON；
     - CLI 新增 `--match {hungarian,greedy}`（默认 hungarian）与 `--no-compare`；
       终端输出新增"匹配口径对照"小节（两口径 TP / F1 / 精度分 + 差异视频清单）；
     - `rule.matching` 字段随口径如实改写（不再固定写"贪心"）。
  2. **新建 `A_tools/test_matcher.py`**：纯算法回归自测，**零推理、不读视频、毫秒级**，
     覆盖 T1 反例搜索 / T2 不劣化 / T3 硬约束 / T4 边界，可随时复算。
  3. **未做（按用户本轮明确要求）**：**没有**跑 `--pred`（全量验证集评测）、**没有**跑 `--log`
     （逐帧检测需真实视频 + CPU 推理）、**没有**跑任何缓存/训练任务、未改 `core/`、
     `run.py`、`validate.py`、`ball_solution.py` / `solution.py` / `ball_detector.py`，
     未执行任何 `git add/commit/push/pull`。

- **为什么**

  1. 台账 §4 第 0 项把这件事列为**最优先**：官方主赛题原文只写"一对一匹配"，
     未公开实现细节；而 **0° 只有 21 个 GT，一个配对差异 = ±4.8% Recall**，
     口径不对则后面所有数字都白算。改造前出的每一份 F1 都挂在"贪心 == 官方"这个**未验证假设**上。
  2. 为什么把代价设计成"**最大基数优先、距离次之**"而不是单纯 `cost = dist`：
     官方是两个**硬门控**（±1 帧、50px）同时满足才算 TP，不是软惩罚。若只最小化距离，
     匈牙利可能为了缩短总距离而**少配一对**（把 2 对换成 1 对很近的），那是口径错误。
     故代价矩阵 = 可行对 `1 + 小代价(<1)`、不可行对 `动态大常数`，使"多配一对"永远更划算，
     即**先取最大基数（TP 上限），再在最大基数内最小化代价**；最后按可行掩码过滤，
     绝不放行非法配对。常数按可行对个数动态计算（`2*n+1`，严格大于任意可行代价之和），
     因此等价于"禁止"，不会出现"用 inf 引发 scipy 版本行为差异"的问题。
  3. 为什么保留 `greedy` 而不是直接删掉：① 需要**复现**历史那批数字（F1=0.610）；
     ② 需要**量化**"贪心 != 最优"到底差多少——不量化就永远只是猜（见 T1）。
  4. 为什么要单独写 `test_matcher.py`：上一轮 §2 19:05 的自测是"**用完即弃**"的，
     事后无法复算。匹配口径是全部 F1 的前提，前提必须可回归。本文件不碰视频/模型，
     不会与正在跑的缓存任务抢 CPU。

- **证据/结果（实测）**

  | 项 | 结果 |
  |---|---|
  | 静态检查 | `py_compile` 通过；`import A_tools.eval_detection` 通过（exit 0） |
  | 环境 | `.venv` 内 `scipy 1.14.1` 可用，`scipy.optimize.linear_sum_assignment` 可导入 |
  | T1 反例（**关键**） | 穷举 207 组即找到贪心非最优的真实反例：<br>GT `fid=0 (0,0)` / `fid=0 (20,0)`；pred `fid=0 (20,0)` / `fid=0 (60,0)`。<br>**贪心 TP=1，最优 TP=2**（pred1(60,0) 到 gt1(20,0) 距离 40px **可行**，但被贪心堵死）⇒ 改造确实改变行为 |
  | T2 不劣化 | 随机 3000 组：Hungarian 更好 **0** 组、更差 **0** 组 |
  | T3 硬约束 | 随机 3000 组 + 一对一性：违反 ±1 帧 / 50px **0** 次 |
  | T4 边界 | 空预测 / 空 GT / 全不可行 / 恰好 50px / 恰好 ±1 帧 / 非法 method 全部符合预期 |
  | 自测结论 | **4/4 组全通过，exit 0** |

- **遗留/待办（重要，不得越界写成结论）**

  - ⏳ **"0.610 是否会因换口径而变"仍未验证**：本轮按用户要求**没有跑** `--pred`。
     因此**不得**声称"历史 F1 不受影响"——只能说"已具备一键验证能力"。
     等 CPU 缓存任务结束后第一条命令就是：
     ```powershell
     .\.venv\Scripts\python -m A_tools.eval_detection --pred out\local_cpu\predictions.jsonl `
         --json A_tools\out\eval_local_cpu.json
     ```
     该命令会在同一份预测上**同时**打印 Hungarian 与 greedy 的 TP/F1/精度分，
     并列出"命中集合不同的视频"；若列表为空，则 0.610 这批数字**在两口径下完全相同**，
     历史结论可直接沿用。
  - ⏳ **口径边界必须随结论声明**：官方主赛题**只写"一对一"，没有公开代价函数**；
     "Hungarian" 一词仅出现在**附加题**（帧内 Hungarian 分配）。故本工具给的是
     "官方文字的最优一对一实现"，仍是**团队自测口径、非官方分数**。
  - ⏳ 未与 D 对齐：D 最终评测口径用的是贪心还是最优，需一次明确（台账 §0.5.11 已挂）。

### [2026-10-10 21:00] 验证 Hungarian 口径（**结果：两口径完全相同**）+ 用"吃缓存零推理"的方法把 FN 成因查清，并证伪两个候选优化

- **改了什么**

  1. **完成 §3「口径偏差」的验证**（缓存跑完后第一条命令）：`--pred out/local_cpu/predictions.jsonl`。
     **`eval_detection.py` 的一个真 bug 被这次验证暴露并修掉**：我改造时漏了
     `all_df` / `all_dist` 的初始化 ⇒ `evaluate()` 直接 `NameError`（改造后从未跑过，
     所以此前没暴露）。已修，现有回归自测仍 4/4 通过。
  2. **新建 3 个"吃缓存、零推理"的分析工具**（都不占 CPU、不解码视频、不碰提交物）：
     - `A_tools/replay_c_rules.py`：把 `solution.py` 的落点规则**在缓存上重放**，
       参数化 `MIN_GAP` / `frame_offset`，并有 **`--verify` 自证模式**
       （与官方 `predictions.jsonl` 逐条比对）；
     - `A_tools/diag_fn.py`：把每个 FN 归因为 NO_DETECT / LOW_CONF / NO_LOCAL_MAX /
       LOCAL_MAX_BUT_NOT_EMITTED，并测"局部极大相对 GT 帧的偏移分布"；
     - `A_tools/smooth_sweep.py`：质心时间平滑的单变量对照实验。
  3. 备份旧口径产物为 `A_tools/out/eval_local_cpu.greedy_1929.json`（保留可追溯性）。
  **未做**：未改 `core/`、`run.py`、`validate.py`、`ball_detector.py`、`solution.py`；
  未跑任何 GPU/训练任务；未执行任何 git 操作。

- **为什么**

  1. 台账 §4 把"验证匹配口径"列为最优先：0° 只有 21 个 GT，一个配对差异就是 ±4.8% Recall。
     **不验证就出的任何 F1 都挂在未验证假设上**。
  2. `MIN_GAP=10` 那条"7/92 落点物理上报不出来 ⇒ F1 上限 0.924"是**团队最重要的待办之一**，
     但它此前只是**静态统计推断**（比对 GT 帧间隔 vs 常量），从未在真实轨迹上验证过。
     要落地成结论，必须能在**不改动官方文件**的前提下复算规则 ⇒ 故写重放器。
  3. 重放器**必须先自证**：若它与官方产物不一致，基于它的一切扫描都无效。
     故 `--verify` 是硬门槛（结果见下）。
  4. 为什么要做平滑实验：`diag_fn` 显示 31 个 FN 里 **22 个是 NO_LOCAL_MAX**，
     而逐帧 y 的跳动量级 ±20~55px 远大于门控要求的 FALL_AMP=2px / RISE_AMP=1px
     ⇒ "噪声淹没触台信号"是**当时唯一有依据**的假设，值得做一次干净对照。

- **证据/结果（全部实测）**

  **A. Hungarian 验证：结论是"没有任何变化"**

  | 项 | Hungarian | greedy | 差异 |
  |---|---|---|---|
  | TP / FP / FN | 61 / 47 / 31 | 61 / 47 / 31 | **0** |
  | 总体 F1 | **0.6100** | 0.6100 | 0 |
  | 0度 / 45度 / 90度 F1 | 0.4167 / 0.6588 / 0.6866 | 同左 | 0 |
  | 精度分 | **44.053 / 75** | 44.053 | 0 |
  | 可用配对总数 | 61（= 命中数） | — | — |
  | 命中集合不同的视频 | **空** | — | — |

  ⇒ **0.610 这批历史数字不受匹配算法影响**，`eval_local_cpu.json` 已更新为 Hungarian 口径。

  **B. 重放器自证：与官方产物 15/15 逐条完全一致**

  | video | 重放条数 | 官方条数 | 一致 |
  |---|---|---|---|
  | v000001/v000010/v000019/v000028/v000037 | 4/7/6/5/5 | 同 | ✅ |
  | v000038/v000047/v000057/v000066/v000075 | 9/5/8/7/4 | 同 | ✅ |
  | v000085/v000094/v000095/v000106/v000117 | 9/5/14/9/11 | 同 | ✅ |

  且重放算出的 **F1=0.6100 与 `eval_local_cpu.json` 逐项吻合** ⇒ 重放口径可信，
  下面所有扫描结论都站在它上面。

  **C. 两条"不要动"的结论（推翻旧待办）**

  | 参数 | 扫描结果 | 结论 |
  |---|---|---|
  | `MIN_GAP` | 0→F1 0.0747（FP 1532!）、4→0.5600、6→0.5822、8→0.5742、9→0.5797、**10→0.6100**、12→0.5426 | **10 就是最优点**；放宽只多 2 个 TP 却多 25 个 FP ⇒ 旧待办"放宽 MIN_GAP 回收召回"**作废** |
  | `frame_offset` | −3→0.0700、−2→0.5500、**−1→0.6100**、0→0.5500、1→0.0700、2→0.0000 | **−1 就是最优点**，官方 1 帧滞后补偿是**正确**的，不要重复补偿也不要"修掉" |

  **关键修正（对全队有影响）**：`MIN_GAP=10` 实际只压掉 **2/92 = 2.2%** 的 valid 落点
  （`v000057` 帧 10、`v000117` 帧 111），**不是**此前推断的 7/92。
  它压掉的另外 25 个是**误检**。⇒ §3 的"Recall 上限 ≈ 92.4%、F1 上限 ≈ 0.924"**作废**。

  **D. FN 成因（31 个未命中）**

  | 成因 | 个数 | 责任方 |
  |---|---|---|
  | `NO_LOCAL_MAX`（有轨迹点但形不成合格局部极大） | **22** | 检测轨迹形状 |
  | `NO_DETECT`（落点帧附近整段无检测） | 5 | 检测层 |
  | `LOCAL_MAX_BUT_NOT_EMITTED` | 4 | 规则/匹配 |

  局部极大相对 GT 帧的偏移（±12 窗口）：`{0:50, 1:6, -1:9}` 命中容差内 **65/92 = 70.7%**；
  **只有 2/92 在窗口内完全找不到局部极大** ⇒ 绝大多数落点附近的**局部极大其实是存在的**
  （偏移 0 最多，说明 −1 补偿正确），失败的 22 个是**门控幅度太小**导致的漏判。

  **E. 平滑实验：假设被证伪（干净的单变量对照）**

  | 平滑窗口 k | TP | FP | F1 |
  |---|---|---|---|
  | **1（现状）** | **61** | **47** | **0.6100** |
  | 3 | 25 | 41 | 0.3165 |
  | 5 | 7 | 40 | 0.1007 |
  | 7 | 3 | 32 | 0.0472 |
  | 9 | 1 | 20 | 0.0177 |

  ⇒ **质心平滑严重有害**（F1 0.61→0.32 起）。原因合理：球在触台瞬间本身就是
  "y 转折"的高频事件，平滑把**要判定的信号本身**抹掉了。
  **不要据此改 `solution.py`。**

- **遗留/待办（下一轮优先级，均已排除掉错误的候选）**

  1. **0° 是真正的短板，且是 FP 主导**：0° 的 5 条视频贡献 **17 FP / 11 FN**，
     `v000010`（GT 3 / pred 7）、`v000028`（GT 2 / pred 5）**预测数远超真实落点数**
     ⇒ 优先查"0° 视角下的误报来源"（该视角亮暗/反光/球台线？），而不是继续调 C 的阈值。
  2. **22 个 NO_LOCAL_MAX 是最大单一缺口**：下一步应查**这些落点附近的检测轨迹到底长什么样**
     （是否球在触台瞬间本身就检不到、或质心跳到别的物体上），
     `diag_fn --json A_tools/out/fn_diag.json` 的 `gate_fail` 已存了逐点下落/回升幅度。
  3. **速度分（25 分）从未评估**：本机 CPU 0.7 fps 不可采信，必须在云上 TRT 实测；
     速度分线性口径 `fps=1→1分, fps=50→25分`，是**与精度分同量级**的得分项。
  4. **提交物白名单**（`out/`、`A_tools/`、`train_data/` 等）仍需队长定，不擅自删。

---

### [2026-10-10 21:15] 缓存端到端验证通过：**50 分钟 → 48 秒（62×）**，结果**逐条完全一致**；并修正我自己一个错数

> 本条与上一条（21:00，另一 AI）**互相独立**：它用重放器验证规则参数，我用缓存验证"读缓存是否等价"。
> 两条在"检测层不是主要缺口"上**从不同角度得到同一结论**，互为佐证。

- **改了什么**

  1. **验证集缓存生成完成并验证**：15/15 条、2109 帧、墙钟 **2908 s（0.73 fps）**；
     `--verify` = **15 个正常、无异常**（含 `fid` 连续性检查）。
  2. **修复我自己的一个精度缺陷**：生成器第一版写了 `round(x, 3)`，导致缓存路径与直接推理
     坐标最多差 **6.9e-4 px**。已改为**存原始 float**（`cache_solution.py` 里那句 `round` 本来就是
     无效语句，一并删除并加注）。**成本为零，没有理由留误差。**
  3. **完成端到端等价性验证**（这是引用本缓存的前提，未验证前我不敢用它出任何结论）。
  4. **未改任何官方文件**；未执行 git add/commit/push。

- **为什么**

  1. 缓存若不能证明**与原实现等价**，它产生的每个数字都不可信 ⇒ 等价性验证必须先于一切实验。
  2. 用户要求"续传"（API 易坏）：机制已生效（单视频原子写 + 缓存键校验），本次未中断但可重入。
  3. 我上一轮在 §2 19:05 条目里给出的"`MIN_GAP=10` 压掉 **7/92**、F1 上限 0.924"
     **是同一条待办里的静态推断**。另一 AI 21:00 条目用真实轨迹重放把它修正为 **2/92**，
     **我接受该修正**（见下"修正"段）。

- **证据/结果（全部实测）**

  **① 等价性：缓存路径 vs 直接推理（`out/local_cpu` vs `out/eval_cached`）**

  | 指标 | 直接推理 | 读缓存 | 差异 |
  |---|---|---|---|
  | TP / FP / FN | 61 / 47 / 31 | 61 / 47 / 31 | **0** |
  | 总体 F1 | 0.6100 | 0.6100 | **0** |
  | 0度 / 45度 / 90度 | 0.4167 / 0.6588 / 0.6866 | 同左 | **0** |
  | 精度分 | 44.053 | 44.053 | **0** |
  | 端到端耗时 | **2970 s** | **48.3 s** | **62×** |
  | `v000001` 全精度修复后逐条比对 | — | — | **✅ 4/4 条完全相等** |

  **② A 层责任归属（`A_tools/eval_at_gt.py`，92 个 valid GT，样本充足）**

  | 指标 | 值 |
  |---|---|
  | 落点帧处**有检测** | **86/92 = 93.5%** |
  | 落点帧处 `conf < 0.75` | **0**（没有"检出但进不了轨迹"的情况） |
  | 落点帧处坐标误差 | 中位 **9.29 px**、p90 23.33、最大 33.35（容差 50） |
  | 全帧帧级检出率 | **80.13%**（2109 帧中 419 帧无输出） |

  ⇒ 与另一 AI 的 `diag_fn` 结论**一致**：**落点附近的"点"是好的，坏在轨迹形状**
  （它测到 31 个 FN 中 22 个是 `NO_LOCAL_MAX`；我测到落点帧处 93.5% 都有高 conf 检测）。

  **③ 修正我自己的错数（必须留痕，不能悄悄改）**

  | 项 | 我 19:05 的说法（静态推断） | 另一 AI 21:00 实测 | 结论 |
  |---|---|---|---|
  | `MIN_GAP=10` 压掉的 valid 落点 | 7/92（7.6%） | **2/92（2.2%）** | **以实测为准** |
  | 由此推的 F1 上限 | 0.924 | 不成立 | **我的旧说法作废** |

  为什么我会算错：我把"GT 相邻间隔 < 10 帧"当成了"必然被压掉"，
  但 `_emit` 的抑制**只在局部极大成立时才更新 `last_emit`**；相邻 GT 里前者若压根没被报出来，
  后者就不受抑制。**我的算法漏了"前者可能没报出来"这一环** ⇒ 静态推断必然高估。
  教训（已写进本文件）：**涉及状态机的行为，必须用真实轨迹重放来量，不能靠静态统计推断。**

  **④ 两个必须诚实标注的不完美**
  1. **验证集缓存是"混合精度"**：`v000001` 已全精度重算，其余 14 条仍是
     `round(...,3)` 版本 ⇒ 与直接推理最多差 **6.9e-4 px**。**对决策无影响**
     （换匹配算法 F1 都没变；坐标误差中位 6.62→6.62 px）。要 100% 一致需再花约 40 分钟重算。
  2. **"帧级检出率 80%"不等于"漏检 20%"**：球飞出画面/被遮挡/不在镜头内的帧本就不该有检测
     ⇒ 只作**趋势指标**，不得当"漏检率"引用。精确漏检率要用**训练集逐帧球心 GT** 才算得出。

- **遗留/待办**
  - ⏳ 那 14 条的**全精度重算**：收益≈0、成本≈40 分钟 ⇒ **建议与训练集缓存那次一起
    `--overwrite` 顺手做掉**，不为 7e-4 px 单独付一次开机。
  - ⏳ **训练集缓存（睡前挂，用户指定）**：154 条约 9 小时 ⇒ 建议先 `--limit 20` 抽样看画像。
  - ⏳ **`CONF_TH` 敏感度扫描**：走缓存约 1 分钟/轮（改 `CONF_TH` **不需要**重建缓存）。
  - ⏳ **并行方案未实测**：1/2/4 进程对照（每进程单线程），用 `--json` 的 `sec`/`fps` 比较。
  - ⏳ 我的"`MIN_GAP`"旧结论已在 §1/§3 与本节标注作废；**§2 19:05 条目保留原文不改**
    （时间线只追加），但读者须以本节的修正为准。

---


---


### [2026-10-11 06:20] 训练集缓存跑完（154/154，8.1 h）：拿到**真正的 A 层指标**，并封掉一条候选优化

- **改了什么**

  1. **后台跑完训练集检测缓存**：`A_tools/cache/pingpang_train/**`，**154/154 条、23,690 帧**，
     墙钟 **28,998 s ≈ 8.1 小时**（0.82 fps，全程无衰减）；体积 **4.0 MB**。
     `--verify` = **154 个正常、无异常**，**零残留 `.tmp`**。
  2. **新增产出**：`A_tools/out/cache_train_summary.json`（逐条指标）、`A_tools/out/cache_train_run.log`（运行日志）。
  3. **Git 同步到远端**（用户执行 push）：本地 7 个 commit 推到 `origin/feat/detection`，
     远端 HEAD = **`35ed1cc`**；**未开 PR**（按用户要求直接推分支）。
  4. **未改**任何官方文件；未动 `eval_detection.py`（他人正在改）。

- **为什么**

  1. **只有训练集有逐帧球心 GT**，公开验证集没有 ⇒ 此前所有"检出率"都无法区分
     **真漏检** 与 **球本来就不在画面**。这个缓存是回答 A 的研究问题（"每帧能否正确找到球"）
     的唯一途径，也是把"50 分钟/实验"变成"秒级"的基础设施。
  2. 用户要求"睡前挂、断点续传"。机制为**单视频原子写 + 缓存键校验**，本次一气跑完未中断；
     实测 8.1 小时无失败。
  3. 需要把成果交给全队：4.0 MB 的缓存进 Git 后，队友不必重付这 8 小时。

- **证据/结果（实测，可复现）**

  | 指标 | 值 | 说明 |
  |---|---|---|
  | 总帧数 | **23,690** | 154 条训练视频 |
  | 无检测帧 | 3,396（**14.34%**） | ⚠ **不等于漏检率** |
  | 帧级检出率 | **85.66%** | 100% − 14.34% |
  | 有球 GT 帧 | **20,846** | 标注里该帧确实有球 |
  | 命中 / 漏检 | **19,880 / 873** | — |
  | **帧级 recall** | **95.37%** | ← **球在画面里时，95.4% 的帧都找到了它** |
  | 位置误差中位 | **1.23 px** | 容差 50 px（720p，比例尺与 1080p 不同） |
  | 吞吐 | 0.82 fps 稳定 | 8 小时无衰减 |

  **最重要的推论（这条封掉了一个候选优化）**：
  3,396 个无检测帧里，**只有 873 帧真有球**；其余 **≈2,523 帧是球本来就不在画面**（飞出镜头/出画）。
  ⇒ **"帧级检出率偏低"不是模型的错**，因此 **调低 `SCORE_TH` 或重训模型救不了那 4.63% 的真漏检**。
  这与 21:15 条目的结论（落点帧处检测可用率 93.5%、坐标误差中位 9.29 px）方向一致：
  **A 不是主缺口，缺口在触台规则（C）。**

  **必须标注的乐观偏差**：训练集是**模型训练过的数据** ⇒ 95.37% 是乐观值，**不是泛化性能**。
  对照依据：留出的公开验证集落点帧处检测可用率仅 **93.5%**，两者有明显泛化差距。

- **遗留/待办**
  - ⏳ **F1 天花板探测**（下一步首选）：吃缓存、零推理、分钟级，扫 `CONF_TH`/`SCORE_TH`/`MIN_GAP`，
    判断 0.610 是否已是现行启发式的上限 ⇒ 决定团队"继续调参"还是"换思路"。
  - ⏳ **验证集缓存仍是混合精度**（1 条全精度 + 14 条 `round(3)`，差 ≤6.9e-4 px，对 F1 无影响）；
    要 100% 一致可 `--set val --overwrite`（约 40 分钟）。
  - ⏳ **4.63% 那 873 帧漏检**：可按"球小/运动模糊/遮挡/背景干扰"分类（缓存里已有 `none`/`gt_dist` 标记）。
  - ⏳ **长任务的正确挂法（本轮教训）**：后台作业是 **harness 的子进程，关闭 harness 会杀掉它**。
    下次挂小时级任务应用 `Start-Process` 起独立进程（命令已写在 §7）。
  - ⏳ Git：**`.gitignore` 仍未排除 `out/`**；`A_tools/out/_tmp_matcher.txt` 是他人临时文件，我未提交。

---

## 3. 当前状态快照（最新，覆盖式）

> 本快照最后更新：**2026-10-11 06:20**（训练集缓存跑完 + Git 同步远端后由成员 A 覆盖更新）。
> ⚠ 本次更新只覆盖"已实测"的行；其余保留原样。旧行若与 §2 新条目冲突，**以新条目为准**。

| 维度 | 状态 |
|---|---|
| 台账 | ✅ `HISTORY_A.md` 已建立；§2 含**为第二个 AI 预留的条目位置**（不要删） |
| 环境方案 | ✅ 已完成：`requirements-local.txt` / `requirements-remote.txt` / `A_env_setup.md` |
| 本地环境 | ✅ 用户已装好 `.venv`（Python 3.11.9；numpy 1.26.4 / onnxruntime 1.18.1 / cv2 4.10.0.84 等全部命中契约；未装 GPU 相关包） |
| 镜像定位（重要） | `sport-base:v1` 是**契约圣经 + 提交物根文件系统**（方式二），**不是**本地开发环境；它**不含比赛工程、不含 av/cv2/scipy** ⇒ 云端"装依赖"这步省不掉，已压成一条命令 |
| 工具链 | ✅ `A_tools/` 五模块 + **`A_tools/cloud/`（云端"开机即执行"包，本轮新建）** |
| 云端包 | ✅ `A_tools/cloud/README.md`（5 阶段命令+判据）、`cloud_01_setup_and_check.sh`（LF 行尾）；⏳ 未在真实 bash 下 syntax 验证 |
| 数据 | ✅ **已就位**：15 视频 + manifest + GT（valid 92）；训练集 154 段 + 逐帧 ball bbox。仅 `basketball/public_data/` 仍空 |
| 端到端本地基线 | ✅ **已完成**（18:37:58 → 19:27:32，**15/15 ok，exit 0**）；跑的是**公开验证集 15 条**（不是测试集）：`out/local_cpu/predictions.jsonl`（108 行，validate 0 非法）、`run_status.json`（`status=ok`、总帧 **2109** 与 manifest 逐条一致、`prepare_sec=2.8`、`total_sec=2973`）。见 §2 19:30 条目 |
| 离线评测能力 | ✅ `A_tools/eval_detection.py`（`--profile` / `--pred` / `--log`；**`--match` 默认 hungarian 最优一对一**，另一 AI 19:58 完成）；**新增 `A_tools/eval_at_gt.py`**（落点帧处检测可用性，A/C 责任分离） |
| 检测流缓存 | ✅ **验证集 + 训练集都已生成并验证**。验证集（15/15、2109 帧、2908 s）：**端到端 2970 s → 48.3 s（62×）**，TP/FP/FN=61/47/31、F1=0.6100 **与直接推理逐项一致**；`v000001` 全精度重算后**逐条完全相等**。训练集（**154/154、23,690 帧、28,998 s ≈ 8.1 h**、**4.0 MB**）：`--verify` **154 个正常、零残留 `.tmp`**。工具：`A_tools/cache_detections.py`（生成/续传/校验/report）+ `pingpang/participant/cache_solution.py`（读缓存）+ `A_tools/README_CACHE.md`。**续传=单视频原子写 + 缓存键（onnx md5+SCORE_TH）校验**。⚠ 瑕疵：验证集缓存**混合精度**（1 条全精度 + 14 条 `round(3)`，差 ≤6.9e-4 px，对 F1 无影响；要 100% 一致需 `--overwrite` 约 40 分钟） |
| A 层责任归属 | ✅ **两个数据集双向实测，结论一致：A 不是主缺口**。① 公开验证集（92 个 valid GT）：落点帧处**有检测 86/92 = 93.5%**、`conf<0.75` **0 个**、坐标误差中位 **9.29 px**；② 训练集（20,846 个有球 GT 帧）：**帧级 recall 95.37%**（19,880 命中 / 873 漏检）、位置误差中位 **1.23 px**。⚠ 关键读法：训练集 **14.34% 无检测帧 ≠ 漏检率** —— 其中只有 873 帧真有球，**≈2,523 帧是球本来就不在画面** ⇒ **调低 `SCORE_TH` 或重训救不了那 4.63% 真漏检**。与另一 AI 的 `diag_fn` 独立结论一致（31 FN 中 22 个是 `NO_LOCAL_MAX`）⇒ **缺口在触台规则（C），A 不应盲目改检测模型** |
| 算法工作 | ⏸ 尚未改动任何算法文件（`ball_detector.py` 保持官方原样）。按用户要求：先拿到**可测的基线**，再谈改动 |
| `ball.onnx` 接口探测 | ✅ 已做（另一 AI）：ONNX Runtime CPU 实测输出为 **3×288×512 热图**（ch1=中间帧，与源码一致）；providers 仅 `CPUExecutionProvider` |
| CPU 时延标定 | ✅ 已完成（**两个 AI 独立测量，结论一致**）：`A_tools/out/detector_baseline.json` 的 `latency`（30 次，默认线程）中位 **340.5 ms/帧**、均值 661 ms、p90 1279 ms（**带载采样**）；空载单跑曾得中位 **117.2 ms**、均值 116.9、p90 123.5（三值重合，可信）。**同一配置跨次相差近 10 倍** ⇒ 单点数字一律不可采信。已实测调优结论：**`intra_op` 默认最快**，显式设 8/16/24 线程反而慢 5~14 倍 |
| 召回上限 | ✅ **已实测修正**（本轮，`A_tools/replay_c_rules.py`，重放与官方产物 **15/15 逐条一致**）：`MIN_GAP=10` 实际只压掉 **2/92 = 2.2%** 的 valid 落点（v000057 帧 10、v000117 帧 111），**而不是**旧推断的 7/92。它同时压掉了 **25 个误检**，放宽到 0 会让 FP 从 47 爆到 1532 ⇒ **MIN_GAP=10 是利大于弊的正确设置**，不要改。（旧结论“Recall 上限≈ 92.4%”已作废；实际上限由检测轨迹形状决定，见 §2 本轮条目） |
| 官方口径核实 | ✅ 已对照《赛题详情.md》：±1 帧 / 50 px / **一对一**匹配；**二次弹跳·桌边反弹·遮挡等干扰点误检漏检不影响评分**（`valid:false` 即此类）；精度分 = 25×F1_0 + 25×F1_45 + 25×F1_90；速度分 fps=50 封顶 25 分 |
| 口径偏差 | ✅ **已验证（20:55）**：`match_events` 默认**最优一对一（Hungarian / `linear_sum_assignment`，最大基数优先）**；`--match greedy` 保留旧口径；纯算法自测 `A_tools/test_matcher.py` **4/4 通过**。**已完成验证：两口径命中集合完全相同**（TP=61、F1=0.6100、精度分=44.053 逐项一致；可行配对 61 = 命中 61）⇒ **0.610 这批历史数字不受匹配算法影响，可直接沿用**。详见 `A_tools/out/eval_local_cpu.json`（`matching_detail.pairs_changed_videos` 为空）与 `eval_local_cpu.greedy_1929.json`。 |
| 本地 F1（团队自测） | ✅ **F1=0.610**：0度 **0.4167** / 45度 **0.6588** / 90度 **0.6866**；精度分 **44.053/75**。对照官方 public 基线 0.604（0.408/0.644/0.697）偏差 **+0.009/+0.015/−0.010** ⇒ pipeline 正确。坐标误差 中位 **6.62 px** / p90 **23.05 px**（容差 50 px）⇒ 主误差是 **47 FP + 31 FN**，不是定位 |
| 提交物边界 | ⚠ 方式二提交物的入口是 `/participant/run_all.sh` ⇒ 整棵 `participant/` 会进镜像（限新增 <50 GB）；正式提交前需一次"提交物白名单"核对（队长范围） |
| GPU 申请 | ⏸ 未申请。策略：本地全程 CPU；只在 ①TRT 后端验证 ②真实 FPS ③训练/微调 三件事上报队长，不自行开机 |
| Git | ✅ **已同步远端**：本地 **7 个 commit** 已推到 `origin/feat/detection`，远端 HEAD = **`35ed1cc`**（**未开 PR**，按用户要求直接推分支，原因见 §0 豁免条款）。`.gitattributes`（`* text=auto eol=lf`）+ `core.autocrlf=input` 已落地，索引实测 **52 个文件全 `i/lf`、零 `i/crlf`** ⇒ 云端 `.sh` 不会被转成 CRLF。工作区干净（仅剩他人临时文件 `A_tools/out/_tmp_matcher.txt`，未提交）。⏳ `out/` 仍未加入 `.gitignore` |
| 长任务挂法（教训） | ⚠ **harness 的后台作业是 harness 的子进程，关闭 harness（含关浏览器）会杀掉它**。小时级任务必须用 `Start-Process` 起独立进程（命令见 §7），否则会白跑 |

> **【Hungarian 验证结果】我已经完成验证，结果**两口径命中集合完全相同（TP=61、F1=0.6100、精度分=44.053）**，详见 `A_tools/out/eval_local_cpu.json` 的 `matching_detail` 段与 `eval_local_cpu.greedy_1929.json`。**结论：历史 F1=0.610 不受匹配算法影响，后续所有对照都可以直接用 Hungarian 口径。**

---

## 4. 下一步计划（按优先级；截至 2026-10-11 06:20 全部基础设施已就位）

> **已排除的错误方向（不要再试）**：① 放宽 `MIN_GAP`（只多 2 TP、多 25 FP，F1 0.6100→0.5600）；
> ② 改 `frame_offset`（−1 已是全局最优，改 0/−2 都降到 0.5500）；
> ③ 质心时间平滑（F1 0.6100→0.3165→0.1007，把"落点"这个高频事件本身抹掉了）；
> ④ **调低 `SCORE_TH` / 重训模型去救漏检**（训练集实测证明：14.34% 无检测帧里只有 873 帧真有球，
> ≈2,523 帧是球不在画面 ⇒ 真漏检只有 4.63%，且不是靠阈值能救的）。
>
> **现在的基础设施（这一步已全部完成）**：验证集缓存（62×）+ 训练集缓存（8.1 h 已跑完）
> + 官方口径评测（Hungarian）+ A/C 责任分离工具 + 云端开机即执行包。⇒ **任何参数实验都是秒级。**

0. **【新最高优先】F1 天花板探测**（吃缓存、零推理、**分钟级**）：
   扫 `CONF_TH`（0.50~0.90）/ `SCORE_TH` / `MIN_GAP`，看 F1 是否在 0.61 附近见顶。
   **这个结论决定团队接下来投人力在哪**：若多参数都卡在 0.61 ⇒ **明确证明现行启发式到顶，
   该换思路**（轨迹拟合 / 学习式判定）而不是继续调参；若某个参数能到 0.65+ ⇒ 立刻拿到便宜的精度提升。
   入口：`pingpang/participant/cache_solution.py`（`PP_CONF_TH` 环境变量，改它**无需重建缓存**）。
1. **【第二优先】拆 22 个 `NO_LOCAL_MAX`**（占 FN 的 71%，最大单一缺口）：
   `A_tools/out/fn_diag.json` 已存逐点的下落/回升幅度与 `local_max` 判定；
   要回答：这些落点附近的检测轨迹**到底长什么样**（球未检出？质心跳到别的物体？轨迹有 2–3 帧空洞？）。
2. **【第三优先】查 0° 为什么是 FP 主导**：0° 五条视频贡献 **17 FP / 11 FN**，
   `v000010`（GT 3 / pred 7）、`v000028`（GT 2 / pred 5）**预测数远超真实落点数**；
   0° 又是公开基线最弱视角（0.408）且只有 21 个 GT（单视频扰动 ±4.8%）。
3. **【速度分 · 25 分从未评估】**精度分 44.053/75 已知，速度分 **从未测过**：
   本机 CPU **0.7 fps** ⇒ 按 `fps=1→1分` 线性口径**连 1 分都拿不到**；
   评测机 GPU + TRT 下这个小模型可达数百 fps ⇒ **速度分 0 → 25，是单项收益最大的一步，且不用改算法**。
   入口：`A_tools/cloud/`（开机即执行包已就绪）。⚠ 必须在云上实测，本地数字不可采信。
4. **回答检测层剩下的待确认项**：①官方是否 letterbox（用 `train_data` 的真实 720p 帧 + 逐帧球心
   bbox 做端到端位置校验，若 `_normalize` 的"直接拉伸"假设错，会表现为**位置误差随 y 增大而线性放大**）；
   ②ch0/ch2 语义（3 通道热图对应 [旧,中,新]，已由 shape+代码印证）。
5. **4.63% 真漏检的分类**（873 帧，缓存里已有 `none`/`gt_dist` 标记）：按"球小/运动模糊/遮挡/背景干扰"归类，
   这才是 A 真正该优化的那部分。
6. **需要训练 / TRT / 真实 FPS 时**：整理申请材料（目的、数据量、预计时长、对照口径）报队长，不自行开机。
   ⚠ 按队长口径：**开机即扣卡时** ⇒ 申请材料必须附**"开机即执行"命令清单 + 成功判据**（见 §8/§9）。
7. **验证集缓存升到全精度**（可选，`--set val --overwrite`，约 40 分钟）：只为消除 6.9e-4 px 瑕疵，
   **收益≈0，建议顺手做、不要单独开机**。

---

## 5. 待确认与阻塞（未解决前不得写成结论）

- [x] ~~**验证集 `public_data` 压缩包所在目录**~~ → 已解决：数据已在 `pingpang/public_data/`，结构扁平
      （`manifest.json` 与 `videos/` 同级），比赛 schema，15 条视频。
- [x] ~~**训练集真实文件名**是否为 `pp_train_data.zip`~~ → 已解决（就本次观察）：已解压为
      `pingpang/train_data/`（**不是** `pp_train_data.zip` 留在原地），含 `rallies_videos/00..24`
      与 `annotations/00..24`。
- [x] ~~训练集解压后的**目录名**、标注格式~~ → 已解决：见 §1 台账"训练标注结构"行。
      **确认无触台事件标签**，不能直接监督"触台分类器"（与团队文档 §1.3 判断一致）。
- [x] ~~**`MIN_GAP=10` 与 GT 的冲突**~~ → ✅ **已用实测结束这个争论**：重放实测显示它**只压掉 2/92 = 2.2%** 的 valid 落点（不是 7/92），同时压掉 25 个误检；放宽到 0 会让 F1 从 0.6100 跌到 0.0747。**结论：MIN_GAP=10 无需修改，不再上报为阻塞项。**
      改 `solution.py` 参数属队长/B/C 范围，A 只报事实，**不自行改**。
- [x] ~~**A 的离线评测口径是否与 D 的最终口径对齐**~~ → 部分解决：A 侧已统一为 **Hungarian**（而且本数据上贪心与其结果相同）⇒ 即使 D 用贪心，两边 F1 仍可比。**但仍需 D 确认其自建脚本的真实策略。**
      需要 D 确认其脚本的匹配策略（贪心 vs 最优）是否与本文件一致，否则两边 F1 不可比。
- [x] ~~**`scipy.optimize.linear_sum_assignment` 的最优一对一改造**~~ → ✅ **已完成并验证**：两口径命中集合完全相同，0.610 可直接沿用。
      这是唯一一条"已知口径偏差"，改完前不出任何 F1 结论。
- [x] ~~**《赛题详情.md》是否纳入仓库**~~ → **已决：不复制进仓库**。用户 2026-10-10 决定：
  "不复制，大家都有这个官方文档"。⇒ 它继续只存在于 `D:\mCloudDownload\赛题详情.md`，
  作为**外部权威依据**引用；本文件所有涉及官方口径的结论**注明出处为该文件**即可，**不再重复提议纳入**。
- [ ] **`out/` 与提交物夹带**（用户 2026-10-10 定调：**非必要先不管**）：`out/` 未进 `.gitignore`
      只是"可能被 `git add` 扫入"的潜在问题，当前仅 14.6 KB、不影响任何验证；
      **本轮不处理**。留到下面「提交物白名单」核对真正执行时一并看。
- [ ] **正式提交前的"提交物白名单"核对**（**队长范围**，A 只记录）：提交入口是 `/participant/run_all.sh`
      ⇒ 整棵 `participant/` 会进镜像（限新增 <50 GB）。需确认 `.venv/`、`out/`、`A_tools/`、
      `HISTORY_A.md`、`local_cpu_solution.py`、`train_data/` 等是否要排除。
- [ ] 训练集仅 ~680 MB / 154 段：**是否值得、能否在云机时段内训出超过 0.604 的检测器**，
      需先估算再申请卡时（队长要求省卡时）。
- [ ] 训练集 720p 与评测 1080p 的尺度差异是否已被 `_normalize` 正确处理（见 §4 第 3 项，可实测）。
- [ ] 是否需要本地 `ffmpeg`（只影响"端到端解码耗时"量测；CPU 解码路径不需要）。
- [ ] `run_status.performance` 的 fps 口径：**《赛题详情.md》已明确"每任务运行总时长 7200 s，
      从任务启动起全程计时"** ⇒ TRT engine build 成本**必然计入**总时长；但"速度分 fps 的分子分母
      是否含 build"仍需与队长/D 确认（`runner.py` 把 build 单列、不计入 `infer_fps`）。
- [ ] 官方是否提供离线 F1 评测入口（D 负责，A 的检测层指标口径需与之对齐）。
- [ ] 是否允许把 `A_tools/` 与 `HISTORY_A.md` 纳入仓库（需队长审核；当前一律**不上传**）。

---

## 6. 环境自检清单（每次开工前 30 秒确认）

```powershell
cd E:\work111\pingpang-detection
.\.venv\Scripts\python --version                  # 期望 3.11.x
.\.venv\Scripts\python -m A_tools.check_local_env # 期望结尾"本地实验环境就绪（无需 GPU）"
# 目标画像（零推理，秒级；确认数据仍在位）
.\.venv\Scripts\python -m A_tools.eval_detection --profile --json A_tools\out\gt_profile.json
```

注意：`py -3.11` ≠ `.venv\Scripts\python`，统一用后者。

## 7. 常用命令速查（A 视角）

| 目的 | 命令 |
|---|---|
| 本地环境 + 数据在位自检 | `.\.venv\Scripts\python -m A_tools.check_local_env` |
| `ball.onnx` 接口 / 阈值 / CPU 时延 | `.\.venv\Scripts\python -m A_tools.verify_detector --out A_tools\out\detector_baseline.json` |
| GT 目标画像（零推理） | `.\.venv\Scripts\python -m A_tools.eval_detection --profile` |
| 评测一份预测（官方口径，团队自测） | `.\.venv\Scripts\python -m A_tools.eval_detection --pred <predictions.jsonl> --json <out.json>` |
| 逐帧检测日志（真实视频，CPU） | `.\.venv\Scripts\python -m A_tools.eval_detection --log --videos v000001 --max-frames 200` |
| 本地端到端跑（CPU，官方启发式等价） | `cd pingpang; ..\.venv\Scripts\python run.py --input public_data --output ..\out\<dir> --solution participant.local_cpu_solution:Solution --decoder cpu` |
| 云端阶段 1（装依赖+官方自检，给队长） | `cd /participant && bash A_tools/cloud/cloud_01_setup_and_check.sh` → 见 `A_tools/cloud/README.md` |

> ⚠ 第二条与最后一条都会**长时间占满 CPU**：同一时刻只跑一个，别和别人的后台任务并行。

## 8. 卡片索引（本文件太长时按此跳转）

| 卡片 | 内容 |
|---|---|
| **§0.5** | **本轮总汇（一整轮对话的鸟瞰：配环境 → 接口表征 → 数据落地 → 跑通 → F1 基线）** |
| §1 | 关键事实台账（仓库/环境/数据/官方口径/镜像契约） |
| §2 | 时间线（只追加）：含**为第二个 AI 预留的条目位置** |
| §3 | 当前状态快照（覆盖式） |
| §4 | 下一步计划（第 0 项=最优匹配改造，第 1 项=拿到端到端 F1 —— **均已于 19:30 完成或可做，见 §0.5.10**） |
| §5 | 待确认与阻塞 |
| §6/§7 | 开工自检 / 常用命令速查（§0.5 不含命令，命令一律以 §7 为准） |
| §9 | 队长关于"云机/卡时/Docker/本地环境"的解读 + A 的分工表 |

---

## 9. 队长关于"云机 / Docker / 本地环境"的话，到底在说什么（A 的解读）

> 队长原话要点：①**这个机器只要开就会扣卡时**；②**不可能所有开发都连 SSH 在上面**；
> ③**在本地开发肯定就需要本地环境**；④**它其实也就相当于虚拟机，也支持 VS Code 的 SSH 远程连接**。

**逐句翻译成人话：**

1. **"开就扣卡时"** —— 我们申请到的是**按使用时长计费的 GPU 云实例**。它的计费口径是"实例开机时长"，
   你挂着不用、开着 VS Code 发呆、等 pip 装包，都在烧钱。所以**"把云机当日常开发机长期连着"在这支队里是被否决的方案**。
2. **"不可能所有开发都连 SSH 在上面"** —— 于是把开发切成两半：
   **日常开发（读码、改码、跑小样、算指标、画图）在本地做；云机只做"非它不可"的事。**
   这正好解释了为什么我的 `A_env_setup.md` 要费那么大劲证明"本地不装 torch 也能跑通框架"
   （`core/trt.py` 的 `import torch` 在函数内部）——那不是炫技，这就是本地开发环境的成立前提。
3. **"本地开发肯定就需要本地环境"** —— 即 `.venv` + `requirements-local.txt` 这套东西是**必须品，不是可选项**。
   没有它，"本地开发"就退化成"用记事本改代码"，任何改动都没有验证，卡时会被浪费在低级的语法/接口错误上。
4. **"也就相当于虚拟机，也支持 VS Code 的 SSH 远程连接"** —— 这是在说**不要把它神秘化**：
   它就是一台你 SSH 上去、能用 VS Code Remote 打开目录的 Linux 机器，**正常在那上面也能装东西、跑 docker、跑训练**。
   潜台词是：**但在那之前先把本地环境弄好**，否则每次开机都在重新配环境。

**综合成一句可执行的话：**
> **本地是"开发 + CPU 验证"主场；云机是"按小时租的加速器"，只租给三件事——① 训练/微调模型
> ② 构建并验证 TensorRT 引擎 ③ 量测真实 FPS / 跑完整评测。**
> 每次开机都要**提前写好命令清单，开机即执行、跑完即关机**，不在里面做任何能在本地做的事。

**这对 A 的具体含义（和团队文档 §7.1/§7.2 完全吻合，但现在有账可算）：**

| 该在本地做 | 该在云上做（要申请卡时） |
|---|---|
| 读源码、改 `ball_detector.py`/`configs/` | TensorRT engine 构建 + `check_env.py` 真 PASS |
| ONNX Runtime **CPU** 跑 `ball.onnx`（≈340 ms/帧 受载，117 ms 空载） | 真实 `run_status.performance` FPS（本地 CPU 数字**不可**外推） |
| 用 `A_tools/eval_detection.py` 算 F1 / 出错误样例 | 用训练集训/微调模型（**本机 sm_120 装不了 cu118 torch，训练只能上云**） |
| 改阈值、做敏感度扫描、写分析与文档 | 评测口径的端到端联合自测（`run_all.sh` 两任务） |

**关于 Docker（回答"队长为什么提 Docker"）：**
- 队长提 Docker，指的是**《赛题详情.md》方式二的提交形态**：在组委会的 `sport-base:v1` 基础上
  装我们的东西，`docker save` 成 tar 上传，入口是 `/participant/run_all.sh`。
- **它不是"开发环境"，而是"交付容器"。** 所以它和"本地环境"不冲突：
  本地 `.venv` 用来**开发与验证**（快、免费）；Docker 用来**打包与提交**（一次性的）。
- **本机跑不了这个镜像**（无 Docker/无 WSL + CUDA 11.8 不支持 sm_120），所以**镜像相关的一切
  都只能在云机上做**——这是"必须申请卡时"的第二个理由（第一个是训练）。

**两个额外提醒（A 视角）：**
- 镜像契约是 **CUDA 11.8 / TRT 8.6.1 / Python 3.10**，而 4090 是 **sm_89**，落在 cu118 支持范围内 ⇒
  **官方那套 torch+TRT 在云机 4090 上是能跑的**（和我们本机 sm_120 跑不了形成对照）；这进一步说明
  "云机才能验证 TRT 路线"不是推托，是物理限制。
- 既然卡时按开机计费，**"开机前把活准备好"就是我（A）现在该产出的东西**：
  一条条可复制的命令、明确的输入输出、以及"跑完怎么判断成功"的判据。
  本文件 §7 常用命令表 + §4 第 5 项（GPU 申请材料）就是为这个准备的。
