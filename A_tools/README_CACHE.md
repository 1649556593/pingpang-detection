# README_CACHE —— 检测流缓存（A 侧，给全队用）

> 维护：成员 A ｜ 2026-10-10（2026-10-11 增补 §11「用本机 5060 加速」）
> 相关文件：`A_tools/cache_detections.py`（生成/校验/汇总）、`pingpang/participant/cache_solution.py`（读缓存跑落点）
> 说明：本文件**不是** `README.md`（那是给队长的云端命令包，在 `A_tools/cloud/README.md`）。

---

## 1. 一句话：它是什么

把「每一帧 → 球的坐标与置信度」**只算一次**，存成小文件；之后改阈值、改落点规则、
改轨迹、改触台判定，**都不用再跑模型**。

**为什么值得**：本地 CPU 跑一遍 15 条公开验证集要 **50 分钟**（`infer_fps = 0.71`）。
缓存之后，同样一遍的"改参数再评估"变成 **48 秒**。

**已实测（2026-10-10，可复现）**：

| | 没有缓存 | 有缓存 |
|---|---|---|
| 端到端跑一遍（含解码） | **2970 s** | **48.3 s**（**62×**） |
| 结果一致性 | — | **TP/FP/FN = 61/47/31、F1 = 0.6100 逐项完全相同** |
| `v000001` 逐条比对 | — | **4/4 条完全相等**（全精度） |

> ⚠ 生成端第一版有 `round(x, 3)`，与直接推理最大差 **6.9e-4 px**（远小于 50 px 容差，
> 实测对 F1 无影响）。**已修**为存原始 float；但**已生成的验证集缓存里仍有 14 条是旧精度**
> （`v000001` 已重算）。要 100% 精确一致，重跑一次加 `--overwrite` 即可
> （15 条约 40 分钟；**只为 7e-4 px 不值得单独跑**，可与训练集缓存一起做掉）。

---

## 2. ⚠ 合规边界（先读这段，再读用法）

赛题原文：不得"写死视频 ID、帧号、落点坐标形成查表算法"。本缓存**不是**那种东西：

- **只对公开数据生成**：`pingpang/public_data/`（官方验证集）与 `pingpang/train_data/`（官方训练集）——
  赛题明确写着这两个是"公开，用于本地自测/训练"；
- **隐藏测试集没有也不可能有缓存**：它是评测时才挂载到 `/participant/input/pingpang` 的，
  我们从未见过它，**没有输入就无从缓存**；
- 程序层面有**硬拒绝**：`cache_detections.py` 的 `guard_public_only()` 只认这两种公开目录形态，
  其它路径一律报错退出（除非显式 `--allow-unknown-input`），**不靠自觉**；
- **不参与提交**：评测跑的是 `participant.solution:Solution`，它只调模型、不读任何缓存文件。
  本缓存只服务于**开发期的对照实验**。

---

## 3. 用法（三种角色）

### 3.1 只想"改个阈值/规则，看分数变化"（B、C 最常用）

```powershell
cd pingpang
..\.venv\Scripts\python run.py --input public_data --output ..\out\eval_cached `
    --solution participant.cache_solution:Solution --decoder cpu
```

- `CONF_TH`（进轨迹的置信门槛）用环境变量改，**不需要重建缓存**：
  `$env:PP_CONF_TH="0.70"` 然后再跑上面那条；
- `SCORE_TH`（解码二值化阈值）**改了就必须重建缓存**（它影响的是"有没有点、点在哪"），
  程序会检测到并**直接报错**，而不是悄悄给你错的结论。

### 3.2 结果评估（团队自测口径）

```powershell
.\.venv\Scripts\python -m A_tools.eval_detection --pred ..\out\eval_cached\predictions.jsonl `
    --json A_tools\out\eval_cached.json
```

`--match` 默认 `hungarian`（最优一对一，官方口径）；`--match greedy` 仅供复现旧数字。

### 3.3 A 专用：落点帧处检测到底可不可用（回答"该不该改模型"）

```powershell
.\.venv\Scripts\python -m A_tools.eval_at_gt --cache A_tools\cache\pingpang_val --only-missing
```

它把 **A（检测）** 和 **C（触台规则）** 的责任分开：若"有检测 + conf 够 + 坐标准"的比例接近 1，
那落点报不出来就是**规则**的问题，改模型是白费力气。

---

## 4. 生成 / 续传 / 校验（**断了直接重跑同一条命令**）

```powershell
# 生成验证集缓存（15 条，约 50 分钟）
.\.venv\Scripts\python -m A_tools.cache_detections --set val

# 生成训练集缓存（154 条，单进程约 9 小时；建议分批或睡前挂）
.\.venv\Scripts\python -m A_tools.cache_detections --set train
.\.venv\Scripts\python -m A_tools.cache_detections --set train --groups 00,01,02   # 分批

# 看进度 / 汇总指标 / 校验完整性
.\.venv\Scripts\python -m A_tools.cache_detections --report --set val
.\.venv\Scripts\python -m A_tools.cache_detections --verify --set val
```

### 断点续传怎么保证的（因为 API/进程随时可能挂）

1. **以"每条视频"为粒度**：每条视频算完，先写 `xxx.jsonl.tmp`，再**原子替换**成 `xxx.jsonl`
   ⇒ 崩溃**只会丢掉正在算的那一条**，已完成的 14 条不会损坏；
2. **重跑同一条命令即续传**：已存在且"缓存键匹配"的视频会打印 `跳过（已缓存 N 帧）`；
3. **缓存键 = `onnx 文件 md5[:12]` + `SCORE_TH`**，写在每个文件的 HEAD 行里。
   换了权重或阈值 ⇒ 旧缓存被判**失效**，`--verify` 会列出来、`CacheSolution` 会拒绝使用
   （而不是拿旧答案给出漂亮但错误的结论）；
4. `--verify` 还会检查 **fid 是否连续**，能抓出"文件被截断"这类隐藏损坏。

> 建议：长时间生成时用
> `... --set train --json A_tools\out\cache_train_summary.json 2>&1 | Tee-Object A_tools\out\cache_train.log`
> 这样日志与汇总都留在磁盘上，便于事后核对。

### 4.1 睡前挂训练集缓存（154 条约 9 小时）——推荐配方

```powershell
cd E:\work111\pingpang-detection

# ① 先抽样 20 条（约 1 小时）：确认能跑通、并先拿到 A 层画像
.\.venv\Scripts\python.exe -u -m A_tools.cache_detections --set train --limit 20 `
    --json A_tools\out\cache_train_probe.json 2>&1 | Tee-Object A_tools\out\cache_train_probe.log
.\.venv\Scripts\python.exe -m A_tools.cache_detections --report --set train

# ② 确认无误后挂全量（后台；断了就重跑同一条，会自动跳过已完成的）
.\.venv\Scripts\python.exe -u -m A_tools.cache_detections --set train `
    --json A_tools\out\cache_train_summary.json 2>&1 | Tee-Object A_tools\out\cache_train.log
```

**睡醒后的三件事**（按顺序）：

```powershell
# 1) 完整性校验（查 fid 连续性 + 缓存键是否失效）
.\.venv\Scripts\python -m A_tools.cache_detections --verify --set train

# 2) A 层真指标：帧级检出率 / 位置误差 —— 这是训练集独有的价值
#    （公开验证集没有逐帧球心 GT，训练集有；且它不依赖落点规则）
.\.venv\Scripts\python -m A_tools.cache_detections --report --set train

# 3) 顺手把验证集缓存升到全精度（可选，为 7e-4 px）
.\.venv\Scripts\python -m A_tools.cache_detections --set val --overwrite
```

> ⚠ **不要与其它 CPU 任务并行**：单进程已用约 7 核；再叠一个解码/推理任务两边都变慢，
> 且帧率数字不可比。夜里让它独占最好。

---

## 5. 文件格式（想看/想自己解析的话）

每个 `<video_id>.jsonl`：**第 1 行是 HEAD（JSON），之后每行一帧**。

```jsonc
// 第 1 行（HEAD）
{"cache_version":1,"set":"val","video_id":"v000001","group":"public",
 "src":"pingpang/public_data/videos/0度/....mp4","n_frames":125,"w":1920,"h":1080,
 "onnx_key":"85e496496855","score_th":0.7,"out_channel":1,
 "lag_note":"第 fid 条记录对应真实第 fid-1 帧（ch1=3帧栈中间帧）",
 "generated_at":"2026-10-10T19:59:56+0800","stats":{...}}
// 之后每行（帧）
{"fid":2,"x":994.601,"y":297.137,"conf":0.789432,"hmax":0.789432,"hmean":0.00040946}
{"fid":0,"none":1}          // 该帧无输出（mask 全空）
```

**⚠ 1 帧滞后（最容易踩的坑）**：`fid` 是**处理序号**，其检测结果属于真实第 **`fid-1`** 帧
（解码固定取 ch1 = 3 帧栈的中间帧）。所以"真实第 f 帧"要读 `fid == f+1` 那一行。
`eval_at_gt.py` 已按此补偿。

`hmax` = 热图峰值、`hmean` = 热图均值。后者反映**整帧背景响应强度**，用于区分
"球真的不在"与"背景把热图弄脏了"。这两个字段是 A 额外加的，**不影响 `x/y/conf`**。

---

## 6. 体积与分享

| 项 | 大小 |
|---|---|
| 验证集缓存（15 条 / 2109 帧） | **约 150 KB** |
| 训练集缓存（154 条 / ≈23100 帧） | **约 2 MB** |

⇒ **直接提交进 Git 即可，不需要 git-lfs、不需要微信传压缩包。**
分享顺序建议：**脚本先进**（`cache_detections.py` / `cache_solution.py` / 本文件），
**缓存产物跟随**（`A_tools/cache/**`）。队友即使拿不到缓存产物，也能用同一条命令自己生成。

> 注意：**本地缓存对云端没有价值**。云端是 GPU + TensorRT，浮点累加顺序不同，
> 坐标会有微小差异；这是"本地开发专用的时间机器"，不要指望带上去省云机卡时。

---

## 7. 已知局限（别当成万能）

- 缓存固定了**模型 + `SCORE_TH` + 视频**这三样。任何一样变了就得重建；
- 它只替代**推理**，不替代**解码**：读缓存的 `CacheSolution` 仍会解码视频（每条约 4~15 秒），
  因此"几秒一遍"指的是相对那 50 分钟的推理而言；
- 缓存里**没有逐帧球心 GT**（公开验证集不提供）。要做真正的帧级指标，
  需要 `--set train`（训练集标注里有 `ball` bbox）。

---

## 8. 用本机 5060 加速缓存生成（`--device cuda`）

> 这一节解决的是**时间**问题：验证集 15 条 50 分钟、训练集 154 条约 9 小时，
> 全压在 CPU 上。本机有一块 **RTX 5060 Laptop（Blackwell sm_120）**，
> 但**官方契约的 `onnxruntime-gpu==1.18.1` 用不了它**（CUDA 11.8 只编到 sm_90）。

### 8.1 为什么以前"5060 不适配"——以及它其实适配

| 事实 | 说明 |
|---|---|
| `.venv` 里是 `onnxruntime==1.18.1`（**CPU 版**） | `get_available_providers()` 只有 `Azure/CPU`，**根本没有 CUDA EP** |
| 官方 GPU 版 `onnxruntime-gpu==1.18.1` | CUDA 11.8 构建，最高 sm_90；5060 是 **sm_120** ⇒ 装上也用不了 |
| 更要命的坑 | ORT 遇到"CUDA EP 装载失败"会**静默回退 CPU**：`get_available_providers()` 里**看得到** `CUDAExecutionProvider`，但真跑起来是 CPU |
| 可行路线 | `onnxruntime-gpu >= 1.20`（CUDA 12 线）才有 sm_120 kernel |

所以"5060 不适配"**不是硬件结论，是版本结论**：适配的版本存在，只是它**不能进 `.venv`**
（那会破坏官方契约）。做法是**另开一个 venv**，只用于本地生成缓存：

```powershell
# 一次性（约 1.2 GB 下载：onnxruntime-gpu + CUDA/cuDNN 轮子，不装 CUDA Toolkit）
powershell -ExecutionPolicy Bypass -File A_tools\setup_gpu_env.ps1
#   ⚠ 本机只有 Windows PowerShell 5.1，没有 pwsh；脚本默认走清华源（实测 6.2 MB/s，
#     而全局配置的阿里源对 CUDA 轮子只有 0.4 MB/s ⇒ 1.2 GB 要 50 分钟）

# 先体检：能不能真上 GPU + 与 CPU 的数值差多少 + 快多少
.\.venv-gpu\Scripts\python -m A_tools.check_gpu_env --out A_tools\out\gpu_env.json
```

**实测判据（2026-10-11，见 `A_tools/out/gpu_env.json`）**：

| 项 | 实测 | 判据 | 结论 |
|---|---|---|---|
| provider | `CUDAExecutionProvider` | 必须不是 CPU | ✅ 真上卡 |
| 热图 `max\|Δ\|` | **2.15e-3** | < 1e-2 | ✅ 二值化阈值 0.7 不受影响 |
| 坐标 `max\|Δ\|` | **2.08e-4 px** | < 0.01 px | ✅ 比赛容差 50 px 的 1/240000 |
| `conf max\|Δ\|` | **1.68e-4** | < 5e-3 | ✅ 轨迹门槛 0.75 的千分之几 |
| "有点/没点" | **6/6 完全一致** | 必须 100% | ✅ 缓存条数不会变 |

> 为什么热图会差 2e-3 而不是 1e-7：GPU 与 CPU 的卷积/归约顺序不同，**峰值附近**本来就会
> 有几 e-3 的重排。关键是它不改变任何决策 —— 所以容差按"实测值 + 一个数量级"设，
> 而不是按"浮点末位"设。

> ⚠ 本机 5060 若处于**笔记本节能/混合输出**状态，需要你在品牌控制中心手动切
> **「独显直连 / dGPU only」+ 插电 + 最佳性能**，否则驱动可能拒绝创建 CUDA 上下文。
> 这只能由你手动做，脚本不会替你改电源策略。

### 8.2 生成缓存（GPU）

```powershell
# 热力图原图缓存（15 条，1.78 GB；以前 CPU 要 ~35 分钟）
.\.venv-gpu\Scripts\python -m A_tools.cache_heatmaps --device cuda

# 检测流缓存：验证集
.\.venv-gpu\Scripts\python -m A_tools.cache_detections --set val --device cuda

# 检测流缓存：训练集 154 条（以前 CPU 8.1 小时 → 见下面实测）
.\.venv-gpu\Scripts\python -m A_tools.cache_detections --set train --device cuda `
    --json A_tools\out\cache_train_gpu.json
```

**CPU 路径完全没变**：`--device` 默认就是 `cpu`，不传参时逐位等价于改造前。
所以老命令照抄照跑，输出解释器仍是 `.venv`。

**实测加速（2026-10-11，同一台机器、同一权重）**：

| 任务 | CPU（改造前，实测） | GPU 5060（实测） | 加速 |
|---|---|---|---|
| 检测缓存 · 验证集 15 条 / 2109 帧 | **2902 s**（≈48 min） | **75~128 s**（22~28 fps） | **23~39×** |
| 检测缓存 · **训练集 154 条 / 23690 帧** | **28998 s**（8.06 h） | **857 s（14.3 min）**，27.65 fps | **33.8×** |
| 热图缓存 · 15 条 / 2109 帧（1.78 GB） | 2500~5600 s（实测 159 s/125 帧） | **94 s** | **27~60×** |
| 真实端到端（解码+预处理+推理，80 帧） | 4.96 fps | **28.5 fps** | **5.7×**（推理段本身 7.4×） |
| 纯推理（batch=1） | ~122 ms/帧 | **~21 ms/帧** | ≈6× |

**分项耗时（GPU 上的新瓶颈）**——`--time` 打印：

| 阶段 | CPU 上占比 | GPU 上占比 | 说明 |
|---|---|---|---|
| PyAV 解码 | 2% | **6~7%** | 不变的那部分，占比被动升高 |
| `cv2.resize` + 归一化 + 3 帧栈 | 4% | **18~20%** | ← **新的第二大开销**，纯 CPU |
| ONNX 推理 | 91% | **47~61%** | 已被 GPU 压下去 |

**但"预处理占 18%"要读细一点**（`A_tools.bench_prep` 实测，125 帧 1080p）：

| 实现 | ms/帧 | 相对现状 | 逐位一致 |
|---|---|---|---|
| 现状 `_normalize`（resize→/255→归一化→transpose→ascontiguous） | 4.83 | 1.00× | — |
| 复用缓冲 + 原地归一化（省掉 transpose 的大分配） | **0.83** | **5.80×** | ✅ **max\|Δ\|=0** |
| 再把 `/255 -mean /std` 合成一次 scale+shift | 0.69 | 6.98× | ⚠ 4.8e-7（跨过"逐位一致"） |

⇒ 结论：**归一化本身只值 ~1 ms，那 6 ms 里大部分是每帧新分配的 `np.concatenate`
与 `astype(np.float32)` 的拷贝**。真要抠这 18%，落地 B（逐位一致、5.8×），端到端大约再快 12%。
**属于可选优化，不是必需**：现在瓶颈已经回到 CPU 侧的解码+拷贝，模型已经很轻。

> ⚠ 这台笔记本 **GPU 功耗墙只有 50 W**（`nvidia-smi` 实测），负载持续后 SM 时钟会从
> ~1600 MHz 掉到 ~915 MHz、GPU 利用率仅 20~30% ⇒ 吞吐会在 **12~30 fps** 之间浮动，
> 此时瓶颈重新回到 CPU 侧的预处理/解码。**给训练集估时请用偏保守的 20 fps。**

**批处理实测无效**：`batch=8` 在 GPU 上 41.5 fps，`batch=1` 是 46~49 fps
（模型太小，kernel 已打满，批处理只剩搬运开销）⇒ **不要为它改脚本**。

> ⇒ 训练集 154 条（23690 帧）按 25~30 fps 估算约 **15~20 分钟**，
> 相对 CPU 的 8.1 小时是两个数量级的改善。

### 8.3 生成完必须做的三件事

```powershell
# ① 缓存完整性 + 后端一致性（后者能揪出"一半 CPU 一半 GPU"的混用缓存）
.\.venv-gpu\Scripts\python -m A_tools.cache_detections --verify --set train --expect-device cuda
.\.venv-gpu\Scripts\python -m A_tools.cache_heatmaps --verify

# ② 指标汇总
.\.venv-gpu\Scripts\python -m A_tools.cache_detections --report --set train

# ③ 逐条比对两份缓存（CPU 参考 vs GPU 新生成）—— 判据不是"看着差不多"
.\.venv\Scripts\python -m A_tools.cmp_cache A_tools\cache\pingpang_val_cpu A_tools\cache\pingpang_val
.\.venv\Scripts\python -m A_tools.cmp_cache A_tools\cache\pingpang_train_cpu A_tools\cache\pingpang_train
```

`cmp_cache` 的判据：**p99 坐标差 ≤ 0.05 px、conf/hmax 差 ≤ 5e-3**；出现"有点/没点"翻转时，
只允许它发生在 `hmax` 距 `SCORE_TH` ≤ 5e-3 的**阈值边界**上（那才是浮点重排的必然结果）。
超了返回退出码 1，并打印"坐标差 >0.5px 的帧数"与那几帧的 `hmax`。

**实测比对结果（2026-10-11，`A_tools/out/gpu_regen_cmp_*.log`）**：

| | 验证集 15 条 / 2109 帧 | 训练集 154 条 / 23690 帧 |
|---|---|---|
| "有点/没点" 翻转 | **0** | **4**，且 4/4 都在阈值 ±2.6e-3 内（边界效应） |
| 坐标差 p99 | 0.034 / 0.018 px | 0.0018 / 0.0015 px |
| 坐标差 max | 4.52 px（6/1690 帧 >0.5px） | 2.50 px（12/20293 帧 >0.5px） |
| `conf`/`hmax` max 差 | 1.1e-3 | 2.8e-3 |

> ⚠ **诚实的边界说明**：坐标 max 差 ~4.5 px 出现在**极少数帧**（0.3%），容差是 **50 px**，
> 所以不影响评分；但它**不是**"hmax 贴阈值"那一种边界效应（最大那帧 hmax=0.857，离阈值 0.16），
> 而是"blob 边缘有若干像素跨过 0.7、进了/出了加权质心集合"。这一点没有继续深挖，
> 留给后面需要亚像素级一致性的人（`--tol-xy` 可自己调）。

**指标层已闭环（最硬的判据）**：把两份缓存各自跑一遍官方解码 + 评分
（`participant.cache_solution` + `A_tools.eval_detection`）：

| 缓存 | TP / FP / FN | F1 | 精度分 |
|---|---|---|---|
| GPU 生成 | 61 / 47 / 31 | **0.6100** | **44.053 / 75** |
| CPU 参考 | 61 / 47 / 31 | **0.6100** | **44.053 / 75** |

⇒ **逐项相同**。产物在 `out/cache_gpu/`、`out/cache_cpu/`，评分在
`A_tools/out/eval_cache_{gpu,cpu}.json`。

HEAD 行现在多两个字段：`"device"`（如 `CUDAExecutionProvider`）与 `"ort_version"`。
**缓存键仍然是 `onnx md5 + SCORE_TH`**——因为上面两条（推理层 2e-4 px、指标层逐项相同）
已经证明两种后端可以互换，不值得再造一套缓存目录。
对照用的 CPU 版缓存留档在 `A_tools/cache/pingpang_val_refcpu`、`pingpang_train_cpu`、
`pingpang_heat_cpu`。

### 8.4 纪律：不要把本地 GPU 数字带进任何提交依据

- 评测环境是 `sport-base:v1`（py3.10 / torch 2.1.2+cu118 / **onnxruntime-gpu 1.18.1** /
  TRT 8.6.1 / **2×4090**）。`.venv-gpu` 的一切**只服务本地开发期**；
- ❌ 不要用 `.venv-gpu` 跑 `run.py --solution participant.solution:Solution` 去"提前验证"评测速度；
- ❌ 不要把 `.venv-gpu` 的版本写进 `requirements-local.txt` / 提交流程；
- ✅ 可以用它把**训练集缓存**从 9 小时压到几十分钟，从而把 A 层真指标（帧级 recall）当天拿到手。
