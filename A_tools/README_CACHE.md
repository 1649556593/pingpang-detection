# README_CACHE —— 检测流缓存（A 侧，给全队用）

> 维护：成员 A ｜ 2026-10-10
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
