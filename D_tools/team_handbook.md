# 乒乓球队 · 评测与提交流程操作手册

> 整理：成员 D ｜ 2026-10-11 ｜ 版本 v1.0
> 适用分支：`feat/evaluation`（基线来自 `origin/feat/detection` @ `35ed1cc`）
> 本手册整合了"回归规程"与"队长操作清单"，是这两件事的唯一出处；
> 展开依据见 `report_three_angles.md`（精度）、`report_runtime.md`（性能）。
> 所有指标均为**团队自测口径，非官方分数**。

---

## 0. 一页速查（只想抄命令的话看这一节就够）

```powershell
# 1) 每次 PR 回归（改落点规则 / 参数 / 轨迹后处理 —— 约 12 秒）
.venv\Scripts\python -m D_tools.experiments --run --id pr-123 --module C --params "改了什么"
.venv\Scripts\python -m D_tools.experiments --list

# 2) 如果改的是检测器 / 权重 / SCORE_TH —— 先重建缓存再跑第 1 条（约 50 分钟）
.venv\Scripts\python -m A_tools.cache_detections --set val --overwrite

# 3) 完整性校验（在 main 上跑，必须无 FATAL）
cd pingpang; ..\.venv\Scripts\python integrity.py --verify; cd ..

# 4) 打基线 tag（确认基准可复现之后再打）
git tag -a baseline-v1 -m "官方参考实现基线：总体 F1 0.6100"
git push origin baseline-v1

# 5) 合并后确认官方保护文件还在（必须看到 2 行）
git ls-tree -r --name-only origin/main | Select-String "\.integrity\.json"
```

**四条铁律**

1. 只从 `main` 构建提交镜像，**不要**从 `feat/*` 分支构建。
2. 提交入口必须是 `participant.solution:Solution`（TRT 版）。
3. 本地 CPU 的 FPS **不能**当官方速度分。
4. 官方框架文件（`core/`、`run.py`、`validate.py`、`integrity.py`、`scripts/`）一个都不许改。

---

## 1. 当前事实（2026-10-11 实测）

| 项 | 值 | 核对命令 |
|---|---|---|
| 现有 tag | **一个都没有** | `git tag` |
| `origin/main` | `fb08067`，73 个文件 | `git log --oneline -1 origin/main` |
| `origin/feat/detection`（A） | `35ed1cc`，**408 个文件** | `git log --oneline -1 origin/feat/detection` |
| `origin/tracking`（B） | 未合并 | `git branch -a` |
| D 的 `feat/evaluation` | 基于 `35ed1cc`（**站在 A 未合并的分支上**） | `git branch --show-current` |
| 检测缓存键（权重指纹） | `85e496496855` | `A_tools/cache/pingpang_val/public/*.jsonl` 首行 |

### 1.1 最危险的一点：`.integrity.json`

| 分支 | 该文件 | 直接构建提交镜像的后果 |
|---|---|---|
| `main` | **2 个** 通过 | 正常 |
| `origin/feat/detection` | **0 个** 缺失 | 完整性校验 fail（退出码 4） |
| `feat/evaluation` | **0 个** 缺失 | 同上 |

实测报错：

```text
FATAL: .integrity.json 不存在，镜像可能未通过 build.sh 正规构建
exit code = 4
```

按团队文档，退出码 4 = 官方框架完整性检查失败 = **无成绩**。

正常合并**不会**删掉 main 上这两份文件（分支只是"没有"，不是"删除"），
但合并后必须验证（见 4.3 节）。`pingpang/run.sh` 第 17 行本来也会调用
`integrity.py --verify`，所以这条在正式运行路径上也会被强制检查。

---

## 2. 基线 `baseline-v1`

### 2.1 身份（冻结后不许改）

| 项 | 值 |
|---|---|
| Git | `35ed1cc`（建议打 tag `baseline-v1`） |
| 模型 | `ball.onnx`，指纹 `85e496496855` |
| 参数 | `MIN_GAP=10, CONF_TH=0.75, FALL_AMP=2.0, RISE_AMP=1.0` |
| 数据 | `pingpang/public_data` 15 条（0度 5 / 45度 7 / 90度 3） |
| 口径 | ±1 帧 / 50px / `valid==True` / 一对一 Hungarian |

已核验：`ball.onnx` 与官方包**字节一致**；`solution.py`、`ball_detector.py`、
`base_solution.py`、`run.py`、`core/*`、`run_all.sh` **一字未改**。
43 个官方文件里 42 个原样，唯一改动是 `.gitignore`（团队可维护文件）。

### 2.2 基准成绩

| 视角 | 视频 | GT(valid) | TP | FP | FN | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0度 | 5 | 21 | 10 | 17 | 11 | 0.3704 | 0.4762 | **0.4167** |
| 45度 | 7 | 38 | 28 | 19 | 10 | 0.5957 | 0.7368 | **0.6588** |
| 90度 | 3 | 33 | 23 | 11 | 10 | 0.6765 | 0.6970 | **0.6866** |
| **总体** | 15 | 92 | 61 | 47 | 31 | 0.5648 | 0.6630 | **0.6100** |

精度分 = 25×F1_0 + 25×F1_45 + 25×F1_90 = **44.05 / 75**。

> 对照官方公开基线（0° 0.408 / 45° 0.644 / 90° 0.697 / 总体 0.604），
> 我们的复现口径与官方接近，数字可信。

---

## 3. 每个 PR 的回归流程

### 3.1 两类 PR，两条命令

**A 类：改落点规则 / 阈值 / 轨迹后处理（B、C 的工作）**

检测结果没变，可复用检测缓存，一条命令约 12 秒：

```powershell
.venv\Scripts\python -m D_tools.experiments --run --id pr-123 --module C ^
    --params "改了 xxx" --notes "结论 xxx"
.venv\Scripts\python -m D_tools.experiments --list
```

**B 类：改检测器 / 权重 / 预处理 / `SCORE_TH`（A 的工作）**

检测结果会变，缓存失效（`CacheSolution` 会直接报错拒绝使用），必须先重建：

```powershell
# 1) 重建验证集缓存（约 50 分钟）
.venv\Scripts\python -m A_tools.cache_detections --set val --overwrite
# 2) 再执行 A 类同一条命令
.venv\Scripts\python -m D_tools.experiments --run --id pr-123 --module A --params "..."
```

若改动会影响**坐标精度**（换权重、改预处理、改输入尺寸），必须跑真实推理：

```powershell
cd pingpang
..\.venv\Scripts\python run.py --input public_data --output ..\out\mine\pr-123 ^
    --solution participant.local_cpu_solution:Solution --decoder cpu
cd ..
.venv\Scripts\python -m D_tools.experiments --add ^
    --pred out\mine\pr-123\predictions.jsonl --id pr-123 --module A
```

### 3.2 判据（通过 / 不通过）

1. **硬门槛**：`0度 / 45度 / 90度 / 总体` 四个 F1 都不低于基线（允许 ±0.005 噪声）。
2. **单条视频主导要说明**：90° 只有 3 条视频，一条就能左右整个视角；
   某视角变化超过 0.02 时必须指出是哪些视频引起的。
3. **不许拆东墙补西墙**：某视角涨、另一视角明显掉，必须写清取舍理由，由队长裁定。
4. **速度不许悄悄恶化**：改了算法顺手记耗时（速度分占 25）。

### 3.3 记录位置

| 内容 | 位置 |
|---|---|
| 实验台账（每跑一次加一行） | `D_tools/experiments.csv` |
| 台账自动备份 | `D_tools/experiments_history/` |
| 三视角明细（逐 FP/FN） | `out/mine/angle_report.json` |
| 性能分段 | `out/mine/profile_runtime.json` |
| 可视化错误样例 | `out/mine/viz/`（已 gitignore，不入库） |

---

## 4. 队长操作清单

### 4.1 审核并合并 D 的 PR

**PR 的 base 必须选 `feat/detection`（A 的分支），不是 `main`。**

原因：D 的 `feat/evaluation` 是从 `origin/feat/detection`（`35ed1cc`）拉出来的，
而 A 的分支**尚未合并进 main**（实测：共同祖先是 `d223b24`）。

| PR base 选谁 | PR 里会显示多少文件 | 效果 |
|---|---:|---|
| `main` | **约 352 个**（A 的 340 + D 的 12） | 队长分不清哪些是 D 的交付 |
| **`feat/detection`** | **只有 12 个** | 干净，队长只看 D 的产出 |

D 的工具依赖 `A_tools/`（评测口径、检测缓存），所以本就该站在 A 的分支上。
等 A 的 PR 合并进 main 后，GitHub 会**自动**把本 PR 的 base 改成 `main`，diff 依然只有 12 个文件。

> 补充：合并**不会**删掉 main 上的 `.integrity.json`。实测共同祖先 `d223b24` 里没有该文件，
> 它是之后由 main 的 `c202ba2` 单独加入的；分支只是"没有它"，不是"删除它"。

队长审核只看四处：

| 检查 | 期望 |
|---|---|
| `Files changed` 是否含 `core/`、`run.py`、`validate.py`、`integrity.py`、`scripts/` | **一个都不该有** |
| `.gitignore` 改动 | 只新增 `/out/mine/`（防止 73MB 可视化产物入库） |
| `D_tools/experiments.csv` | 应有 `baseline-v1`、`exp-conf070` 两行 |
| 是否夹带视频 / PNG / MP4 | 不应该有 |

合并方式用 merge commit 或 squash 都可以，关键是**不要用会强制覆盖 main 树的做法**。

### 4.2 合并 A 的 `feat/detection`

它比 main 多约 335 个文件，绝大部分是检测缓存和文档。合并前先确认官方框架文件未被改：

```powershell
git diff --name-only origin/main origin/feat/detection -- pingpang/core pingpang/run.py pingpang/validate.py pingpang/integrity.py run_all.sh
```

**期望空输出**。合并后做 4.3。

### 4.3 合并后验证官方保护文件还在（10 秒，不能省）

```powershell
git fetch origin --prune
git ls-tree -r --name-only origin/main | Select-String "\.integrity\.json"
git ls-tree -r --name-only origin/main | Select-String "pingpang/\.gitignore"
```

**期望**：`.integrity.json` 看到 **2 行**（basketball + pingpang），`.gitignore` 看到 1 行。
少了任何一行就**停下**，从 main 历史里找回那两个文件，别继续。

### 4.4 在 main 上跑官方完整性校验（决定性一步）

```powershell
git switch main
git pull origin main
cd pingpang
..\.venv\Scripts\python integrity.py --verify
cd ..
```

| 输出 | 含义 | 处理 |
|---|---|---|
| 无 FATAL / OK | 通过 | 继续 |
| `FATAL: .integrity.json 不存在` | 4.3 没做干净 | 回到 4.3 |
| 某文件哈希不匹配 | **有人改了官方框架文件** | 查清楚再继续，否则无成绩 |

### 4.5 冻结 `baseline-v1`

先在 main 上复现基准（约 12 秒）：

```powershell
.venv\Scripts\python -m D_tools.experiments --run --id baseline-freeze ^
    --module baseline --notes "冻结前确认：在 main 上复现基准"
```

**期望**：`TP 61 / FP 47 / FN 31`，四个 F1 = `0.4167 / 0.6588 / 0.6866 / 0.6100`。
对不上就先查原因，**不要打 tag**。

确认后：

```powershell
git tag -a baseline-v1 -m "官方参考实现基线：总体 F1 0.6100（0.4167/0.6588/0.6866），本地 CPU 复现"
git push origin baseline-v1
```

**为什么必须打 tag**：这是全队唯一公认的尺子。有了它，任何人任何时候都能
`git switch baseline-v1` 回到这一版重新量，不靠记忆和聊天记录。

最后在群公告或 PR 模板里加一句：

> 每个 PR 合并前，按 `D_tools/team_handbook.md` 第 3 节跑一次回归，
> 三个视角 F1 都不低于 `baseline-v1`，并把 `experiments.csv` 的新行贴进 PR 描述。

### 4.6 云端 GPU 性能实测（本地测不了，必须做）

本地是纯 CPU（7.0 fps），速度和显存只能在云端测：

```bash
cd /participant
bash A_tools/cloud/cloud_01_setup_and_check.sh     # 判据：ENV CHECK ALL PASSED
mkdir -p input output
ln -sfn ../pingpang/public_data input/pingpang
ln -sfn ../basketball/public_data input/basketball
./run_all.sh input output
python3 -c "import json;print(json.load(open('output/pingpang/run_status.json'))['performance'])"
```

**判据与记录**

- 目标 50 fps 满分，1 fps 得 1 分，中间线性。
- 把 `infer_fps` 记进台账，设备栏写云端型号：
  `.venv\Scripts\python -m D_tools.experiments --add --pred <产物> --id cloud-gpu-1 --module baseline --fps <infer_fps> --device "云端 2xRTX4090"`
- 同时核对**显存**：每卡 < 24 GB（两张卡不能合并使用）。

### 4.7 提交前最终检查（十项）

任何一项不过就不要提交：

| # | 检查项 | 判据 |
|---|---|---|
| 1 | 提交分支是 main | `git branch --show-current` |
| 2 | 完整性校验通过 | `integrity.py --verify` 无 FATAL |
| 3 | **入口用官方 TRT 版** | `run_all.sh` 第 21 行 `SOLUTION="${SOLUTION:-participant.solution:Solution}"` |
| 4 | 解码器用 gpu | `run_all.sh` 第 22 行 `DECODER="${DECODER:-gpu}"` |
| 5 | 基线没退步 | `experiments.csv` 最新一行四个 F1 不低于 `baseline-v1` |
| 6 | 输出体积 | `run_status.json` 的 `output_size_gb` < 1 |
| 7 | 预测合法 | `run.log` 里 `validate: N 行, 0 非法` |
| 8 | 总时长 | < 7200 秒 |
| 9 | 显存 | 云端核对每卡 < 24 GB |
| 10 | 依赖未升级 | 未动 torch / numpy / onnxruntime / tensorrt |

> 正式提交由**队长统一执行**，最多 5 次成功提交，以最后一次为准。
> 建议把前几次当成验证机会，用在第 2/5/6/7 项上。

---

## 5. 三个必须避开的坑

1. **别从 `feat/*` 分支构建提交镜像**。那两个分支没有 `.integrity.json`，
   校验会以退出码 4 失败 = 无成绩。镜像一律从 `main` 构建。
2. **别把 `--solution` 改成 CPU 版或缓存版**。评测容器里会退化成 CPU 推理，
   本地实测 7 fps，速度分几乎归零（50 fps 满分）。
3. **别拿本地 CPU 数字当官方速度分**。速度分只认 GPU 环境的
   `run_status.performance.infer_fps`。

---

## 6. 队友工具与产物一览

| 文件 | 说明 |
|---|---|
| `report_three_angles.md` | 三视角错误分析报告（正式交付物） |
| `report_runtime.md` | 运行时分段剖析 + 部署检查（正式交付物） |
| `report_round1_summary.md` | 第一轮群发简报（可直接复制到群里） |
| `team_handbook.md` | **本文件**：评测与提交流程操作手册 |
| `angle_report.py` | 三视角分析（责任表 + 逐 FP/FN 明细） |
| `viz_landings.py` | 落点可视化（curve / frames / video 三种模式） |
| `profile_runtime.py` | 运行时分段剖析（解码/预处理/推理/后处理/规则） |
| `experiments.py` + `experiments.csv` | 实验台账（一行一次实验，指标自动算） |

用法见 `README.md`；可视化产物在 `out/mine/`（已 gitignore，不入库）。

---

## 7. 数字出处（供复核）

| 数字 | 出处 | 复现命令 |
|---|---|---|
| 基准 F1 / TP/FP/FN | `out/mine/eval_baseline.json` | `python -m D_tools.angle_report` |
| 误报画像（隔离 / 同帧远偏） | `out/mine/angle_report.json` | 同上 |
| 漏检成因（`NO_LOCAL_MAX` 等） | `A_tools/out/fn_diag.json` | `python -m A_tools.diag_fn` |
| 落点处检测可用率 93.48% | `A_tools/out/at_gt_val.json` | `python -m A_tools.eval_at_gt --cache A_tools/cache/pingpang_val --only-missing` |
| `MIN_GAP` 扫描、135 到 108 到 27 | `A_tools/out/min_gap_sweep.json` | `python -m A_tools.replay_c_rules` |
| 运行时分段（7.0 fps、0.015 ms） | `out/mine/profile_runtime.json` | `python -m D_tools.profile_runtime` |
| 43 个官方文件 42 个原样 | 与 `pingpang-detection-main.zip` 全量比对 | 见 2.1 节 |

> 比对基准是团队仓库快照（本机没有官方 `participant.zip` 原件），
> 最终定论请以 main 上的 `integrity.py --verify` 为准。

---

## 8. 五个已知坑（复现时最容易踩）

1. **改了权重或 `SCORE_TH` 却复用旧缓存** —— 程序会报错拦住你；看到报错就重建，别绕过。
2. **`py -3.11` 在本机不可用** —— 用 `D:\Tools\Python 311\python.exe` 或仓库里的
   `.venv\Scripts\python.exe`。
3. **控制台编码** —— 脚本输出含中文和符号，先 `$env:PYTHONIOENCODING="utf-8"`
   （部分脚本已内部兜底）。
4. **检测缓存的 1 帧滞后** —— 第 `fid` 条记录对应真实第 `fid-1` 帧；
   工具已补偿，自己写脚本时别忘。
5. **把可视化产物提交进仓库** —— `out/mine/` 已 gitignore；只有台账 CSV 需要入库。
