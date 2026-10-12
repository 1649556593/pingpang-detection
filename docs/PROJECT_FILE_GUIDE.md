# 项目文件整理索引

本索引记录 2026-10-13 对 `participant/` 的整理结果。比赛原有的 `pingpang/`、`basketball/` 两套结构及正式入口保持原位。

## 正式提交路径

- `run_all.sh`、`pingpang/run.py`、`basketball/run.py` 是入口；各任务的 `core/`、`integrity.py`、`.integrity.json` 和 `scripts/` 属比赛框架。
- `pingpang/participant/solution.py`、`bounce_detector.py`、`table_detector.py`、`ball_detector.py` 及 `weights/` 是当前参赛实现，不能把实验候选覆盖到这里。
- `pingpang/public_data/`、`basketball/public_data/` 是本地验证数据；`.gitkeep` 保留目录，实际数据依现有忽略规则保存在本机。

## 工具和证据

| 位置 | 用途 | 处理决定 |
|---|---|---|
| `A_tools/`、`A_audit/` | 检测、缓存、审计、人工判读 | 保持路径，脚本有固定引用；九份人工标签受版本控制 |
| `C_tools/`、`D_tools/` | 候选分析、评测、可视化和团队流程 | 保持路径 |
| `matrix_exp/` | A 的阈值与补球矩阵汇总 | 保持路径；`A_audit` 脚本、报告及 `docs/A/HISTORY_A.md` 均引用它；逐帧 CSV 不在版本控制中 |
| `docs/A/HISTORY_A.md`、`A_audit/docs/首帧补球实验.md`、`A_tools/docs/预处理数组创建减少优化.md` | A 的原始台账与报告 | 已归档到对应目录，并更新使用路径 |
| `A_tools/out/`、`out/mine/angle_report.json` | 小型、已跟踪的评测证据 | 保留，不当作缓存删除 |
| `results/`、`output/` | 本机基线、预测、日志、复核图像 | 保留；两目录被忽略，其中 `results/` 含基线与人工复核材料，未经逐项确认不删除 |

本次只删除可重建的 `__pycache__/` 和 `*.pyc`。`results/` 内图片虽然可见大量实验图，但其中含球台标注和误报复核图，不能仅按扩展名判断为无用。后续若要缩减本地占用，应先为每一批核对生成脚本、人工标注和备份，再单独处理。

`A_tools/requirements-local-gpu.txt` 是本地 GPU 实验环境的依赖清单，安装入口 `A_tools/setup_gpu_env.ps1` 已同步更新。

## 交接与口径

给成员 D 的详细任务书位于 `D:\乒乓球项目成果与D验证任务.md`。历史 F1 与分数均为团队本地自测估算，不能当作正式平台成绩；性能数字应注明 CPU/GPU、模型后端和计时范围。
