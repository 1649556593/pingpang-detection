"""成员 D 的工具包：评测、可视化、性能剖析。

目前包含：
    angle_report.py         三视角错误分析（0°/45°/90° 责任表 + FP/FN 明细）
    viz_landings.py         把球轨迹 / 预测落点 / GT 落点叠加到帧上（curve / frames / video）
    profile_runtime.py      运行时分段剖析（解码 / 预处理 / 推理 / 后处理 / 规则）
    experiments.py          实验对照表（一行一次实验，指标自动算、commit 自动取）
    experiments.csv         实验台账（持续更新）
    report_three_angles.md  三视角错误分析报告（正式交付物，2026-10-11）
    report_runtime.md       运行时分段剖析与部署检查报告（正式交付物，2026-10-11）
    report_round1_summary.md  第一轮群发简报（可直接复制到团队群）
    ablation.py               消融工具（filters / arules）
    instr_solution_ablation.py  埋点版 Solution（仅实验用，非提交物）
    team_handbook.md          操作手册（主文档：回归规程 + 队长清单 + 一页速查）

说明：本包只读公开数据与检测缓存，不改任何算法，不参与评测提交。
"""
