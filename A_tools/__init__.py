"""成员 A 本地分析工具包（不参与评测，不放进 pingpang/participant/）。

为什么单独建包：
    core/ 与 run.py 是官方只读框架，不能改；而 pingpang/ 下再放同名模块容易和官方
    模块名冲突（core/、scripts/ 都是官方名字）。放在仓库根的 A_tools/ 里，用
    `python -m A_tools.xxx` 调用，导入 pingpang/core 时由 sys.path 显式注入，
    对官方工程零侵入。

内容：
    io_utils        — manifest 读取、predictions.jsonl 读写、预测校验
    check_local_env — 本地依赖/能力自检（不装任何东西）
    verify_detector — E4 坐标往返一致性 + E1 解码阈值敏感度（纯合成帧，无需数据集）
"""
