# 第一轮评测汇报（群发简报）

> 作者：成员 D ｜ 日期：2026-10-11 ｜ 分支：`feat/evaluation` @ `35ed1cc`
> 用途：直接复制下面"正文"一节到群里；详细依据见
> `report_three_angles.md`（精度）与 `report_runtime.md`（性能）。
> 本简报中的数字均为**团队自测口径**，不是官方分数。

---

## 正文（从下一行开始复制）

【D 的第一轮评测结果汇报】2026-10-11

一、结论
官方基线在公开验证集（15 条）上的成绩已独立复现，数字与 A 的记录完全一致：
  总体 F1 = 0.6100（TP61 / FP47 / FN31）
  0° = 0.4167 ｜ 45° = 0.6588 ｜ 90° = 0.6866 ｜ 精度分 44.05/75
所有分析都跑在**未改动的官方模型与官方参考算法**上（ball.onnx 与官方包字节一致，
solution.py / ball_detector.py / core/ / run.py 一字未改，43 个官方文件里 42 个原样）。
所以这不是"我们的成绩"，而是"官方基线在哪儿丢分"的体检报告。

二、最关键的三条发现
1. 问题集中在触台判定，不在球检测。
   落点处检测可用率 93.48%（92 个 GT 里 86 个有检测，0 个低置信，坐标误差中位 9.29px）；
   31 个漏检里只有 5 个能归因到"球没检测到"，22 个（71%）是"轨迹没形成局部极值"。
2. 误报不是"标偏了"，是"凭空多出来"。
   47 个误报里 46 个（97.9%）在时间上找不到对应的真实事件，离最近 GT 的距离中位 231.7px。
   → 需要的是**否决型判据**，不是优化坐标。
3. 0° 是唯一真正烂的视角：F1 0.4167，误报 17 > 命中 10。
   它只占三分之一的数据量却贡献了最多误报，是目前最大的分数池。

三、按人分工建议
▶ C：优先级最高
  · 先攻 0° 的 17 个孤立误报，重点看 v000010(5个)、v000028(4个)
  · 别调小 MIN_GAP：把它从 10 调到 9/8/6/4，F1 全部下降
    （0.6100 → 0.5797 / 0.5742 / 0.5822 / 0.5600）。
    它压掉的 27 个候选里只有 2 个是真落点，其余 25 个都是误报，是净收益。
  · 90° 的 v000117 单独查：一条视频贡献了 90° 的 7/11 个误报（它自己 F1 0.4444）；
    剔掉它 90° 的 F1 从 0.6866 升到 0.7755。
▶ B：
  · NO_LOCAL_MAX 占漏检 71%，请重点看落点帧附近的轨迹覆盖（断点还是插值抹平了拐点）
  · 0° 设为主调试视角
  · 任何插值改动都要复核帧对齐（当前 -1 补偿是最优，偏 1 帧 F1 从 0.61 掉到 0.07）
▶ A：优先级最低
  · 落点处检测已达标，只有 5 个 FN 与检测相关，靶子已精确列出（6 个具体 video+帧号）
  · 改模型最多回收 16% 的漏检，性价比低，建议先不动
▶ 队长：
  · 请把 baseline-v1 冻结为多视角基准，后续每个 PR 用同一条命令回归

四、已被数据证伪的方向（请大家别重复走）
✗ 调小 MIN_GAP（见上）
✗ 把 CONF_TH 从 0.75 降到 0.70：总体掉到 0.5970（45° 从 0.6588 → 0.6279）
✗ 曲线平滑（k=1/3/5/7/9 全试过，永远是不平滑最好）
✗ 换匹配算法（Hungarian 与贪心命中集合完全相同）

五、性能侧
本地纯 CPU：端到端 7.0 fps；solution 段 137.6 ms/帧，其中推理占 96.2%。
但**触台规则每帧只花 0.015 毫秒**——它不是瓶颈，不要为性能去改落点规则。
非推理开销（解码+预处理+后处理）合计 12.8 ms/帧，已占 50fps 预算(20ms)的 64%，
其中预处理 4.75ms 是纯 CPU 操作，换 GPU 也不会变小，这是本地能给出的最有价值优化靶子。
（本地无 GPU，不能当官方 FPS，GPU 分段必须云端实测）

六、⚠ 请队长注意一个合规问题
官方完整性校验在 feat/detection 分支上直接失败：
  FATAL: .integrity.json 不存在（exit code 4 = 完整性检查失败 = 无成绩）
main 上有这两个文件（pingpang + basketball），但 feat/detection 和 feat/evaluation 都没有。
→ 合并到 main 时 main 上那份不会被删，所以问题可控；
→ 但**绝对不要直接从 feat/detection 或 feat/evaluation 构建提交镜像**，
   必须在合并后的 main 上做，并在 main 上跑一次 pingpang/integrity.py --verify。

七、产物位置
分支 feat/evaluation（待开 PR，指定队长 review）：
  D_tools/report_three_angles.md   三视角错误分析报告
  D_tools/report_runtime.md        运行时分段剖析 + 部署检查
  D_tools/experiments.csv          实验台账（后续每跑一次实验自动加一行）
  D_tools/angle_report.py          三视角分析（可复现）
  D_tools/viz_landings.py          落点可视化（曲线图 / 单帧 PNG / 叠加视频）
  D_tools/profile_runtime.py       运行时分段剖析
  D_tools/experiments.py           实验台账工具
  .gitignore（新增忽略 /out/mine/，避免把 73MB 可视化产物提交进仓库）
复现命令与用法都写在 D_tools/README.md 里，任何人都能重跑。

## 正文结束

---

## 附：这份简报里的数字从哪来（供复核，不用发群）

| 数字 | 出处 | 复现命令 |
|---|---|---|
| 总体/分视角 F1、TP/FP/FN | `out/mine/eval_baseline.json` | `python -m D_tools.angle_report` |
| 误报画像（隔离/同帧远偏、集中视频） | `out/mine/angle_report.json` | 同上 |
| 漏检成因（NO_LOCAL_MAX 等） | `A_tools/out/fn_diag.json` | `python -m A_tools.diag_fn` |
| 落点处检测可用率 93.48% | `A_tools/out/at_gt_val.json` | `python -m A_tools.eval_at_gt --cache A_tools/cache/pingpang_val --only-missing` |
| MIN_GAP 扫描、135→108→27 的压制统计 | `A_tools/out/min_gap_sweep.json` | `python -m A_tools.replay_c_rules`（A 的工具） |
| 平滑无收益 | `A_tools/out/smooth_sweep.json` | `python -m A_tools.smooth_sweep`（A 的工具） |
| CONF_TH=0.70 更差 | `D_tools/experiments.csv` 第 2 行 | `python -m D_tools.experiments --run --id exp-conf070 --module C --env PP_CONF_TH=0.70` |
| 运行时分段（7.0fps、0.015ms、12.8ms） | `out/mine/profile_runtime.json` | `python -m D_tools.profile_runtime` |
| 90° 去掉 v000117 = 0.7755 | 由 `angle_report.json` 逐视频数字重算 | 见 `report_three_angles.md` §3.3 |
| 43 个官方文件 42 个原样 | 与 `pingpang-detection-main.zip` 全量比对 | 见本文件"结论"一节 |

> ⚠ 本简报第六节的合规问题需要**在 main 上复核后**再对外确认，
> 因为本机没有官方 `participant.zip` 原件，比对基准是团队仓库快照。
