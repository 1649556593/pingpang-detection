# tracking 分支说明（成员 B：轨迹重建、漏检补偿、异常点处理）

> 日期：2026-10-12　分支：`tracking`　数据口径：团队自测（帧号 ±1、距离 ≤50px、一对一匹配）

## 一、这个分支有什么

6 个提交、净新增 4 个文件（都在 `pingpang/participant/` 内，**未动任何官方框架文件**）：

| 提交 | 内容 |
|---|---|
| `9c1747f` | 轨迹模块第一版（帧号对齐、缺口清单、跳点剔除、状态标记） |
| `6f183ff` | 候选点体检 `filter_candidates()` + 三种缺口补法 + 镜头切换保护 |
| `f43e0ce` | 命令行可直接读 A 的检测缓存（自动识别格式、fid→真实帧自动换算） |
| `509b32a` | 三处修复：`x_residual` 健壮性、剔跳点改用 x 连续性、像素阈值按画面高度归一化 |
| `1e47a60` | 补上可移植的自测脚本 `selftest_tracking.py` |
| 本次提交 | 新增本分支说明文档 `TRACKING_BRANCH.md` |

最终文件：

- `pingpang/participant/tracking.py` —— 模块本体（约 660 行，纯标准库，无第三方依赖）
- `pingpang/participant/TRACKING_INTERFACE.md` —— 给 C 的接口文档（12 节）
- `pingpang/participant/selftest_tracking.py` —— 8 项单元测试（clone 后随处可跑）
- `pingpang/participant/TRACKING_BRANCH.md` —— 本分支说明（本文档）

## 二、怎么用（给 C / 队长）

```python
from participant.tracking import filter_candidates

cands = filter_candidates(cands, self.pts)   # 一行接入，落点规则不改
```

或命令行（吃 A 的检测缓存，纯 CPU）：

```bash
python pingpang/participant/tracking.py --log <A的缓存目录> --out track.jsonl
```

自测：`python pingpang/participant/selftest_tracking.py`（8 项全过）

## 三、验证到什么程度

| 指标 | 结果 |
|---|---|
| 候选点体检（官方规则上） | +1.40 分（44.26 → 45.66，真实管线 run.py + 交叉验证两半都涨） |
| 候选点体检（C 的规则上） | **已被 C 覆盖**（见第四节） |
| 剔跳点精度 | 154 条训练视频上 10% → 25%（旧 chord 判据会误删"球的飞行最高点"，已修） |
| 插值精度 | 20846 个标注帧：直线最准（中位 1.2~4.1px） |
| 坐标对齐 | 叠加视频放大特写：轨迹点准确压在球上（帧号/缩放都正确） |
| 分辨率 | 阈值按画面高度归一化，与 C 一致；1080p 行为已验证不变 |

## 四、⚠ 与 C 的关系（务必先读）

**我早期的 +1.40（候选点体检）已经被 C 的规则覆盖了。** C 的 `bounce_detector.py`
自带"速度连续性"过滤，和我的"x 连续性"判据抓的是同一现象，而且更全。

独立复现：C 的定稿在公开验证集上是 **F1 0.8125 / 精度分 62.01/75**
（他报 0.8168 / 62.21，差 1 个 FP，来自缓存 round 精度）。

**所以：**

1. 如果团队采用 C 的规则，我的 `filter_candidates` 可以不用（不冲突，也无增益）
2. 我这份代码的价值主要在：**轨迹模块本体 + 接口文档 + 大样本验证 + 被否掉的方向清单**
3. 剩下最值得做的分数活（约 +2~3 分）：**C 的 `filter_events` 会误删 4 个真落点**
   （v000001 帧 45/87 被 conf 过滤删、帧 58 被 env 规则删），建议 C 查一下豁免条件

## 五、被数据否掉的方向（别重复走）

| 方向 | 结论 | 依据 |
|---|---|---|
| 调小 MIN_GAP | ❌ 10 就是最优 | 扫描 0/4/6/8/9/10/12 |
| 分视角帧号偏移 | ❌ 0 已最优 | 两边偏都掉分且对称 |
| 抛物线插值 | ❌ 直线更准 | 20846 帧大样本 |
| apex 峰重建 | ⚠️ 机制有效(0.6%→48.7%)但端到端掉分 | 默认关闭，留给 C 选 |
| 用 y 速度拐点补漏检 | ❌ 分不开 | C 用分视角阈值解决了，我全局统计没看出 |
| 降 kink 阈值 / gap_on_survive_only=True | ❌ 都是净亏 | 在 C 的规则上实测 −2.3 / −4.8 |
| 尺度通道单独用 | ❌ 无判别力 | C 已验 |
| 补轨迹洞救 C 的 10 个 LOST_GAP（方向二） | ❌ 全是死路 | 10 个里 0 个能被插值救回；真正卡住的是 C 的门控与视频开头缺数据（详见 TRACKING_INTERFACE.md §13） |

## 六、没提交进仓库的东西（有意的）

- 本地分析工具（测量台、叠加视频生成器、诊断脚本）：留在本地 `D:\pingpang_tools\`，
  因为**写死了本机路径**，别人 clone 下来跑不了
- 可视化产物（15 条叠加视频 + 特写 + 对比图，约 100MB）：按团队规矩大文件不进 GitHub

## 七、建议队长怎么处理

1. `tracking.py` + `selftest_tracking.py` + `TRACKING_INTERFACE.md` 三个文件是自洽的，
   可以直接合，**默认参数不会改变任何现有行为**；`TRACKING_BRANCH.md` 是纯说明，不影响运行
2. `filter_candidates()` 是否接入，取决于是否采用 C 的规则——两个都留，给 C 自己选
3. 分支落后 main 若干提交，合并前建议先 `merge main`（我只新增文件，冲突风险低）
