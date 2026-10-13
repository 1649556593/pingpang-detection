# out/c_final_1013/ —— 70.51 对应的端到端产物（证据文件）

这是 `feat/bounce` 定稿算法用**官方入口**（`run.py --solution participant.solution:Solution`）
跑公开验证集 15 条视频的产物。

补这份文件的原因：成员 D 在 2026-10-13 的复核里指出，仓库里原有的
`out/c_final/predictions.jsonl` 是**中间状态**，不是定稿分数的证据（见下"两者区别"）。

## 文件

`predictions.jsonl` —— **85 行**，格式 `{"video_id", "frame_id", "x", "y"}`

## 评测（团队自测口径：±1 帧 / 50px / `valid==True` / 一对一 Hungarian）

| 视角 | TP | FP | FN | P | R | F1 | 得分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0° | 19 | 0 | 2 | 1.0000 | 0.9048 | 0.9500 | 23.75 / 25 |
| 45° | 33 | 1 | 5 | 0.9706 | 0.8684 | 0.9167 | 22.92 / 25 |
| 90° | 31 | 1 | 2 | 0.9688 | 0.9394 | 0.9538 | 23.85 / 25 |
| **总体** | **83** | **2** | **9** | 0.9765 | 0.9022 | 0.9379 | **70.51 / 75** |

`validate`：85 行 / 0 非法 / 0 近邻重复警告。

历史上这一份是 86 行 / 83-3-9 / 70.20；2026-10-13 晚加了"弹道一致性"规则
（`bounce_detector.DEFAULT_CFG["filters"]["zigzag"]`）后删掉 1 个误报（v000085 帧 154，
见 `C_tools/probes/zigzag_probe.py` 与 `zigzag_independent.py`），TP 一个没丢。

## 复现

```powershell
cd pingpang
$env:PINGPANG_BACKEND="cpu"
D:\python\python.exe run.py --input public_data --output D:\code\_c_run\zigzag_1013 `
    --solution participant.solution:Solution --decoder cpu
cd ..
D:\python\python.exe -m A_tools.eval_detection --pred D:\code\_c_run\zigzag_1013\predictions.jsonl
# 或离线秒级复现（结果逐条一致）
D:\python\python.exe C_tools\probes\eval_off.py
```

## 校验判据用哪个：**用行数 + TP/FP/FN，不要用 sha256**

同一份算法、同样的行数与指标，在不同推理运行时下**逐字节哈希不同**：
坐标是浮点数，onnxruntime 版本/线程数会在 1e-3 像素量级改变热图质心，足以改变字节，
但远小于 50px 判定容差，不改变任何一次匹配。

| 复跑者 | 文件 sha256 | 评测结果 |
|---|---|---|
| C（本机 `D:\python` 3.13 + onnxruntime 1.31） | `38AE0F07A13DD8E37B8A5A179830A06939A79C475E54C5CCAA30F6BB701798F8` | 85 行 / 83-2-9 / 70.51 |
| D（独立副本，仓库 `.venv`，加规则前那一版） | `b16caa9ce12ad7efb048d22c3f9b3451a128344c024858f4af71feec74d4777a` | 86 行 / 83-3-9 / 70.20 |

**结论：判据写成"85 行 + 83/2/9"；sha256 只能作为"同一台机器同一次运行"的指纹。**

## 与 `out/c_final/predictions.jsonl` 的区别

| 文件 | 行数 | TP/FP/FN | 精度分 | 是什么 |
|---|---:|---|---:|---|
| `out/c_final/predictions.jsonl` | 99 | 78 / 21 / 14 | **62.21** | 流水线在**台面核验 + 缺帧跳变过滤之前**的中间产物（`C_tools/c_pipeline.py` 的链） |
| `out/c_final_1013/predictions.jsonl` | 85 | 83 / 2 / 9 | **70.51** | **官方入口端到端**产物，含上述两道过滤与弹道一致性规则（`solution.py` + `bounce_detector.py`） |

## 附：这份配置对坐标噪声有多敏感（`C_tools/probes/noise_robustness.py`）

给缓存里每个检测点加独立高斯噪声后重放整条流水线（σ=0 即原值）：

| σ（px） | 总分 / 75 | 0° F1 |
|---:|---:|---:|
| 0.00 | 70.51 | 0.9500 |
| 0.01 | **70.51** | 0.9500 |
| 0.05 | **70.51** | 0.9500 |
| 0.10 | 70.32（最低 69.39） | 0.9500 |
| 0.25 | 68.90（最低 68.21） | 0.9276 |
| 0.50 | 67.53（最低 65.72） | 0.8976 |

整体平移 0.5px 以内分数不变；平移 1.0px 时 70.20。
实测的 CPU↔GPU 坐标差是 **0.01px** 量级（`A_tools/check_gpu_env.py` 的判据），
在这个量级上分数一分不掉。**敏感性预算：官方后端要保持 ≥70 分，坐标差需在 0.1px 以内；
放宽到 0.25px 会掉到 68.9 分。**
