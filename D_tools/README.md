# D_tools —— 成员 D 的工具包

> 维护：成员 D ｜ 2026-10-11
> 配套：`A_tools/`（A 的检测缓存与评测口径）、`pingpang/participant/`（参赛者代码区）

本目录只放**开发期分析工具**：只读公开数据与检测缓存，不改算法，不参与评测提交。

**文件一览**

| 文件 | 类型 | 说明 |
|---|---|---|
| `team_handbook.md` | **手册** | **评测与提交流程操作手册（主文档：回归规程 + 队长清单 + 一页速查）** |
| `report_three_angles.md` | 报告 | 三视角错误分析（正式交付物） |
| `report_runtime.md` | 报告 | 运行时分段剖析 + 部署检查（正式交付物） |
| `report_round1_summary.md` | 报告 | 第一轮群发简报（可直接复制到群里） |
| `angle_report.py` | 工具 | 三视角分析，产出 `out/mine/angle_report.json` |
| `viz_landings.py` | 工具 | 落点可视化（curve / frames / video） |
| `profile_runtime.py` | 工具 | 运行时分段剖析 |
| `experiments.py` + `experiments.csv` | 工具 + 台账 | 实验对照表，一行一次实验 |
| `ablation.py` | 工具 | 消融：`filters`（过滤器 4 组合）/ `arules`（A 的规则候选叠加） |
| `instr_solution_ablation.py` | 临时件 | 埋点版 Solution，仅为跑消融；**不是提交物** |

---

## 1. angle_report.py —— 三视角错误分析

把评测结果拆成 0° / 45° / 90° 三张"责任表"，并给出每个 FP / FN 的明细，
用来回答"这一分该由 A（检测）、B（轨迹）还是 C（触点判定）来背"。

```powershell
.venv\Scripts\python -m D_tools.angle_report
```

产物：`out\mine\angle_report.json`（结构化明细）+ 终端打印的 Markdown 表格。

分析结论见 **[report_three_angles.md](report_three_angles.md)**（正式交付物）。
三条最重要的结论：

1. 0° 视角是唯一"烂"的（F1 0.4167），且 17 个误报**全是凭空多出来的事件**，不是坐标标偏。
2. 检测层不是瓶颈：GT 落点处检测可用率 93.48%，31 个漏检里只有 5 个能归到"没检测到"。
3. **`MIN_GAP` 不要调小**：从 10 调到 4，F1 全线下降（0.6100 → 0.5600），
   因为它挡掉的 27 个候选里只有 2 个是真落点。

---

## 2. viz_landings.py —— 落点可视化

把球轨迹、预测落点、GT 落点画在同一帧上，用来肉眼判断一个 FP/FN 到底是
"球没检测到"还是"触台规则判错了"。

```powershell
# ① 曲线图：每个视频一张 x(t)/y(t)，秒级
.venv\Scripts\python -m D_tools.viz_landings --mode curve

# ② 单帧精查：在每个落点帧导出 PNG
.venv\Scripts\python -m D_tools.viz_landings --mode frames --videos v000001,v000095

# ③ 叠加视频：给队友看 / 答辩用
.venv\Scripts\python -m D_tools.viz_landings --mode video --videos v000001
```

**颜色约定**

| 颜色 | 含义 |
|---|---|
| 绿 | 命中 TP |
| 红 | 误报 FP |
| 橙 | 漏报 FN |
| 黄 | GT 中 `valid=False` 的干扰点（报它算 FP） |
| 蓝点 + 青线 | 该帧球检测与最近轨迹（取自 A 的检测缓存，不重新推理） |

**参数**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--pred` | `out\mine\baseline_cached\predictions.jsonl` | 要分析的预测文件 |
| `--cache` | `A_tools\cache\pingpang_val` | A 的检测缓存 |
| `--out` | `out\mine\viz` | 输出目录 |
| `--window` | `0` | 落点标记的时间容差（帧） |
| `--trail` | `12` | 轨迹回溯帧数（frames/video 模式） |

---

## 3. profile_runtime.py —— 运行时分段剖析

把"一帧花多少毫秒"拆到每一段上，回答"50 fps 的 20 ms 预算被谁吃掉了"。

```powershell
.venv\Scripts\python -m D_tools.profile_runtime
```

做法：先用官方 `Runner` 跑真实 Solution 拿 `decode / solution / write` 分段，
再把 `solution` 拆成 预处理 / ONNX 前向 / 热图解码 / 触台规则 四段，
并用 `BallDetector.detect()` 逐帧比对保证拆的不是另一套算法。

产物：`out\mine\profile_runtime.json`。
结论见 **[report_runtime.md](report_runtime.md)**，要点：

- 本地 CPU 端到端 **6.9~7.0 fps**；`solution` 段 137.6 ms/帧，其中**推理占 96.2%**。
- **落点规则只花 0.015 ms/帧** —— 不是瓶颈，别为性能改它。
- **预处理 4.76 ms、后处理 0.42 ms 是纯 CPU 操作，换 GPU 不会变小**，
  已锁定 20 ms 预算的约 26%。
- 提醒：`participant/` 下有 3 个 `Solution`（TRT / CPU / 缓存），
  **提交必须是 `participant.solution:Solution`**。

> ⚠ 本地无 GPU，本工具的数字**不能**当官方 FPS；官方速度分必须在云端实测。

---

## 4. experiments.py —— 实验对照表

团队文档要求"每一次算法修改都能回答：改了什么、为何改、用什么数据测、成绩是否改善"。
本工具把这件事变成一次命令：指标从 `predictions.jsonl` 自动算，commit 自动取，
人手只填结论；每次写入前自动留一份带时间戳的备份。

```powershell
# ① 已有预测文件 -> 直接记一行
.venv\Scripts\python -m D_tools.experiments --add ^
    --pred out\mine\baseline_cached\predictions.jsonl ^
    --id baseline-v1 --module baseline --fps 7.0 --device "本地 CPU ONNX Runtime"

# ② 想立刻试一组参数 -> 用缓存跑一遍（约 12 秒）、评估、自动记一行
.venv\Scripts\python -m D_tools.experiments --run ^
    --id exp-conf070 --module C --params "CONF_TH=0.70" --env PP_CONF_TH=0.70

# ③ 打印成 Markdown（直接贴周报 / PR）
.venv\Scripts\python -m D_tools.experiments --list
```

台账在 `D_tools\experiments.csv`，备份在 `D_tools\experiments_history\`。

当前已有记录：

| 实验 | 总体 F1 | 结论 |
|---|---:|---|
| `baseline-v1` | 0.6100 | 官方参考实现复现，与 A 的记录一致 |
| `exp-conf070` | 0.5970 | 把 `CONF_TH` 从 0.75 降到 0.70，**更差**（45° 从 0.6588 掉到 0.6279） |

---

## 5. 输出目录规范（重要）

**实验产物一律写到 `out\mine\` 下面**，不要写进 `out\eval_cached\` 或
`A_tools\out\` —— 那些路径在分支里是队友提交过的正式文件，同名会挡切分支
（git 拒绝覆盖未提交的同名文件），也会让你的实验结果和别人的混在一起。

```text
out\mine\
├── baseline_cached\      # 你的基线预测（predictions.jsonl / run_status.json / run.log）
├── eval_baseline.json    # 你的评测结果
└── viz\                  # 可视化产物（曲线图 / PNG / MP4）
```

> 大文件（PNG / MP4）不要提交进 Git；`out\` 里已有队友提交的小体积结果 JSON
> 作为对照，你自己的产物默认留在本地。

---

## 6. 已知环境坑

1. **控制台编码**：脚本里有中文和符号输出，Windows 控制台默认 GBK 会
   `UnicodeEncodeError`。先设 `$env:PYTHONIOENCODING="utf-8"`（本脚本已内部兜底，
   但 A 的旧脚本没有）。
2. **`py -3.11` 不可用**：本机 `py` 启动器只认 3.9，必须用
   `D:\Tools\Python 311\python.exe` 或直接用仓库里的 `.venv\Scripts\python.exe`。
3. **检测缓存的 1 帧滞后**：缓存第 `fid` 条记录对应真实第 `fid-1` 帧。
   `viz_landings.py` 与 `A_tools/eval_at_gt.py` 都已补偿；自己写脚本时别忘。
