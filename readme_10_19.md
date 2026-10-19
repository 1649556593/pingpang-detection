# 2026-10-19 交接说明（A/B 线 → 队长）

> 分支：feat/detection（只提交本分支，未开 PR、未合并 main、未动其他分支）
> 内容：论文 arXiv:2509.18387（BlurBall）落地的 A 位置精修 + B 轨迹重建，以及最新 C 的合入。

## 1. 一句话结论

最新 C + 本轮 A/B 在公开验证集、本地 ORT CUDA（RTX 5060）自测口径：

**TP 83 / FP 2 / FN 9，F1 0.9379，精度分 70.513 / 75**（分视角 0° 0.9500 / 45° 0.9167 / 90° 0.9538）。

A/B 前后 **85 个事件的 (video_id, frame_id) 完全相同**；82 个坐标被精修，中位 2.53px、最大 36.3px。
即：**A/B 没有改 F1/分数，收益是落点坐标余量**（中位 8.77→8.28px、p90 27.81→24.81px、max 49.87→46.11px）。
分数从旧记录的 62.211 涨到 70.513，主要来自**最新 C**，不是 A/B。

> 口径：公开集 GT、±1 帧 / 50px、Hungarian、本地 ORT GPU；不是官方隐藏集/TRT 分数。

## 2. A：小球位置判断

关键发现：官方 weights/ball.onnx **就是 BlurBall 权重**——官方只在 ONNX 末尾加了 sigmoid；
随机输入下 sigmoid(blurball.onnx) 与官方输出相关 0.99999987、最大差 6e-6。
所以论文的“拖影中心标注 + 全拖影热图”已经在基线模型里，A 只能改解码/后处理。

本轮 A 的做法：

1. **轨迹点不动**：x/y/conf 仍用官方全图 mask 加权质心 + max，保证 C 的事件集合逐条不变。
2. **论文式属性**：另取包含峰值的连通域，PCA 得到拖影半长 blur_l / 方向 blur_theta；
   对数抛物线高斯拟合得到亚像素 x_fine/y_fine；同时保留 conf_mean。
3. **落点精修**：finish_video 在**球台/缺帧过滤之后**用 x_fine 精修坐标；
   位移 >20px 视为不可靠，交给 B 的两侧二次拟合兜底。
   （顺序很关键：先过滤再精修，才不会因为坐标移动而凭空增删事件。）

训练集 5083 个球心定位：官方中位 1.244px / p90 2.585px；新解码 1.245 / 2.589，定位不退化；
PCA 半长中位 7.7px。

## 3. B：轨迹重建

新增 pingpang/participant/trajectory.py：

- 按真实帧号索引；跳点剔除；缺口/可能触台标记；分段。
- 论文 Eq.8-10 的“位置 + 模糊速度”二次拟合：
  P'(t)=l·(cosθ,sinθ)/t_exp，J=Σ位置² + 0.2·Σ速度²；
  t_exp 一维网格 + 线性最小二乘闭式解，不依赖 scipy。
- 默认**不插值**：实测补 gap/despike 会让 C 掉分（83/15/9 → 81/19/11 等），
  所以 B 在运行时只做“A 高斯不可靠时的事件坐标兜底”。

训练集 25 条 / 401 段 / 4010 个预测点（前 3 帧拟合、预测后 10 帧）：

| 方法 | MAE 均值 | 中位 | p90 |
|---|---:|---:|---:|
| 只用位置 | 80.86 px | 36.86 | 184.03 |
| 位置 + 模糊 | **51.00 px** | **23.43** | **122.59** |

2659/4010 个点改善，与论文 84.4→53.0 的趋势一致。

## 4. C：最新算法合入

从 origin/feat/bounce 57f10cf 取的最新 C（**没有修改 feat/bounce 分支**）：

- zigzag 弹道一致性
- 0° dx_max=0、fold_gap_after=2、kink_min=7.0
- 所有像素量纲阈值的分辨率缩放

离线 C 补丁层（不含球台过滤）：TP 83 / FP 15 / FN 9、F1 0.8737、65.85。
全量端到端因球台框过滤把 FP 15→2，得到 83/2/9、F1 0.9379、70.513。

## 5. 本次提交的文件

新增：

- pingpang/participant/blurball_decode.py — BlurBall 热图解码（连通域/PCA/高斯/均值置信度）
- pingpang/participant/trajectory.py — B 轨迹重建 + 论文式二次拟合
- A_tools/blurball_eval.py — A/B/C 三口径离线评测（吃热图缓存，零推理）
- A_tools/ort_solution.py — 本地 ORT GPU 验证入口（**仅开发，不进提交物**）
- A_tools/out/blurball_a.json、blurball_b.json、blurball_c.json — 本轮评测证据
- readme_10_19.md — 本文件

修改：

- pingpang/participant/ball_detector.py — 官方轨迹口径不变；新增 x_fine/blur_l/blur_theta/conf_mean
- pingpang/participant/solution.py — A 精修 + B 兜底；精修放在球台过滤之后
- pingpang/participant/bounce_detector.py — 最新 C
- C_tools/c_regression.py — 最新 C 的回归期望值

未提交（有意留在本地）：

- pingpang/participant/weights/blurball.onnx：与官方 ball.onnx 是同一模型（只差 sigmoid），提交会重复 5MB
- backup/20261018_pre_blurball/：回退用备份，不进仓库
- ref/、out/、out/_*.py：参考仓库/实验产物
- README.md 的 §3.4 已在工作区写好，但工作区 README 还含别人未提交的台账合并，**没有一起打包进本次 commit**

## 6. 复现命令

    # 全量公开集（本地 ORT CUDA，约 3 分钟）
    $env:PYTHONPATH=(Get-Location).Path
    .\.venv-gpu\Scripts\python.exe pingpang\run.py --input pingpang\public_data --output out\blurball_val_gpu_final --solution A_tools.ort_solution:Solution --decoder cpu

    # 评分
    .\.venv\Scripts\python.exe A_tools\eval_detection.py --pred out\blurball_val_gpu_final\predictions.jsonl

    # A/B/C 离线证据
    .\.venv\Scripts\python.exe -m A_tools.blurball_eval --mode a --limit 40
    .\.venv\Scripts\python.exe -m A_tools.blurball_eval --mode b --limit 25
    .\.venv\Scripts\python.exe -m A_tools.blurball_eval --mode c

A/B 开关（默认都开）：

- PP_A_FINE=0：关闭 A 高斯坐标精修
- PP_B_REFINE=0：关闭 B 兜底

## 7. 回归与已知问题

- C_tools/c_regression.py 的所有 C 指标/A/B 断言 **PASS**：
  TP 83 / FP 15 / FN 9、F1 0.8737、65.85。
- 唯一 FAIL 是“复现器与官方产物逐条一致 1/15”：out/local_cpu/predictions.jsonl
  是旧 CPU 产物，与当前缓存有 0.001px 级后端差异；与本轮代码无关。
- 本地 CPU 全量在 10-19 早上出现 8× 变慢（首视频 147s vs 17s），所以全量改用 ORT CUDA；
  官方 TRT/云机仍未复核。
- 没有开 PR、没有合并 main、没有动 feat/bounce/origin/main。

## 8. 回退

    # 只回退 A/B，保留最新 C
    Copy-Item backup\20261018_pre_blurball\ball_detector.py pingpang\participant\ball_detector.py -Force
    Copy-Item backup\20261018_pre_blurball\solution_from_C_57f10cf.py pingpang\participant\solution.py -Force

    # 连最新 C 一起回退
    Copy-Item backup\20261018_pre_blurball\solution.py pingpang\participant\solution.py -Force
    Copy-Item backup\20261018_pre_blurball\bounce_detector.py pingpang\participant\bounce_detector.py -Force

新增文件不回退也不会被调用（PP_A_FINE=0 PP_B_REFINE=0 可完全关闭）。
