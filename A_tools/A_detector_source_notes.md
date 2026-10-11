# 成员 A｜检测层源码核实笔记（官方接口事实）

> 版本：v1.0｜2026-10-10
> 依据：仓库 commit `d223b24`（origin/main），已逐行阅读
> `pingpang/participant/ball_detector.py`、`solution.py`、`base_solution.py`、
> `pingpang/core/types.py`、`core/decoder.py`、`core/runner.py`
> 目的：把 MD 第 11 节"待核对的未知信息"落成事实，作为 A/B/C/D 接口讨论的唯一依据。
> **本地笔记，暂不提交仓库**（按 MD 6.5，正式纳入需队长审核）。

---

## 1. 检测层真实调用链

```text
core/runner.py::_infer
  └─ decode_video(meta, input_dir, mode)  →  yield (frame_id: int, rgb: uint8 HxWx3)
       └─ solution.process_frame(img, frame_meta)     frame_meta = {video_id, frame_id, pts=None, width, height}
            └─ BallDetector.detect(frame_rgb, orig_w, orig_h) → {"x","y","conf"} | None
```

| 事实 | 内容 |
|---|---|
| 帧格式 | **RGB uint8**，由 `decoder.py` 保证（gpu 路径 ffmpeg `-pix_fmt rgb24`；cpu 路径 PyAV `format="rgb24"`） |
| `frame_meta` 字段 | `video_id` / `frame_id` / `pts`(**恒为 None**) / `width` / `height` |
| `frame_meta` **没有** `angle` | 视角只在 `VideoMeta.angle`，即 `reset(video_meta)` 时可见 → 要按视角切换检测策略，必须在 `reset` 里存下来 |
| 帧数契约 | 解码帧数必须精确等于 `manifest.n_frames`，否则该视频直接 fail（`DecoderError`） |

## 2. `BallDetector` 真实接口（外部契约）

```python
class BallDetector:
    def __init__(self, infer_fn, onnx_path: str | Path) -> None   # infer_fn 由 solution.prepare 注入
    def reset(self) -> None                                       # 每个视频开始时调用
    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int) -> dict | None
        # 返回 {"x": float, "y": float, "conf": float} 或 None
```

- **`BallDetector` 不加载模型**。ONNX 路径只是被存下来，推理函数 `infer_fn` 由 `solution.prepare` 从 TRT 注入：
  `model, how = load_or_build(onnx_path, trt_cache, input_name="input", shape=(1,9,288,512))` → `BallDetector(model.infer, ...)`。
- 返回值只有 **单个点 + 单个置信度**，**没有候选列表、没有 bbox、没有多目标**。`detect` 内部用一个 blob 的加权质心代表整帧的球。
- 这意味着：**"候选筛选"在当前结构里不存在可筛选的对象**；误检只能通过置信度阈值或后处理轨迹层面的方法处理。

## 3. 预处理（`_normalize`）

| 步骤 | 真实实现 | 风险 |
|---|---|---|
| 缩放 | `cv2.resize(frame_rgb, (512, 288), INTER_LINEAR)` —— **直接拉伸，不是 letterbox** | 假设训练也这样做；若官方模型训练时保持长宽比+padding，则坐标会系统性偏移 |
| 数值 | `/255` → ImageNet mean `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]` | 均值是 **RGB 顺序**，与解码器输出 RGB 一致 ✔ |
| 通道 | `transpose(2,0,1)` → `(3,288,512)` | — |
| 帧栈 | 历史 buffer 保留 3 帧，`concatenate` → `(1,9,288,512)` | 9 通道 = 3 帧 × 3 通道，**顺序为 [旧, 中, 新]** |
| 预热 | `reset()` 只预填 **2** 帧 blank | 视频前两帧的 9 通道输入是"blank+blank+当前帧" |

## 4. 解码（`detect`）

| 项目 | 真实实现 | 影响 |
|---|---|---|
| 阈值 | `SCORE_TH = 0.7`（热图二值化） | 硬编码在 `ball_detector.py` |
| 输出通道 | `OUT_CHANNEL = 1` → ch1 = **3 帧栈的中间帧** | ⚠ **固有 1 帧滞后**：处理第 f 帧时拿到的坐标属于第 f-1 帧 |
| 后处理 | `mask = heat > 0.7`；对 mask 内像素做**热图值加权质心** | 多球/多候选会被**平均成一个点**；质心偏向 blob 中心而非球心 |
| 置信度 | `conf = heat[mask].max()`（热图最大值） | 不是模型原始 logit，已含 sigmoid |
| 坐标还原 | `x = cx * orig_w / 512`，`y = cy * orig_h / 288` | **等比缩放，无 padding 偏移**；x/y 缩放因子不同（1920/512=3.75，1080/288=3.75，本数据集恰好相同） |
| 热图分辨率 | 288×512 | 热图 1 px ≈ 原图 3.75 px |

## 5. 层级阈值：不是 0.7，有效门槛是 0.75

```text
ball_detector.py:  SCORE_TH = 0.7   → 热图二值化（决定有没有点、质心范围）
solution.py:       CONF_TH  = 0.75  → if det["conf"] >= CONF_TH 才进轨迹
```

两级串联，**实际进入轨迹的有效门槛是 0.75**。调阈值时必须说清调哪一级、另一级保持不动。

## 6. 帧对齐链（对 C 至关重要）

```text
物理球位在帧 f
  → detect() 内部输出 ch1（中间帧）＝ 帧 f-1 的球位
  → solution 把检测点记为 (fid=f, x, y, conf)   ← 标注错位 1 帧
  → _emit 命中局部极大后上报 Landing(frame_id = fid - 1)   ← solution.py 第 90 行做了补偿
```

- **补偿已经存在**：`solution.py` 第 88–90 行注释与代码明确写了这点。不要重复补偿，也不要贸然"修掉"。
- 官方容差是 **±1 帧**，这 1 帧滞后已经吃掉了一半容差预算。
- **任何新检测器若改变输出通道或帧栈语义，必须同步通知 C 和队长**，否则落点帧号会整体偏 1。

## 7. 轨迹与事件判定的真实逻辑（现行参考实现）

```python
self.traj: list[tuple[int, float, float, float]]   # (frame_id, x, y, conf)
if det and det["conf"] >= CONF_TH:  self.traj.append((fid, x, y, conf))
return self._emit(need_future=2)         # process_frame
return self._emit(need_future=1)         # finish_video（尾帧降级）
```

判定条件（`_emit`，每帧重扫整个 `traj`，O(n²) 总量）：

| 参数 | 值 | 真实作用 |
|---|---|---|
| `MIN_GAP` | 10 | 两次落点最小帧间隔（`fid - last_emit < 10` 则跳过）→ 相邻重复报点的唯一抑制手段 |
| `CONF_TH` | 0.75 | 轨迹点置信门槛 |
| `FALL_AMP` | 2.0 px | 极大值点相对前一点的**最小下落幅度** |
| `RISE_AMP` | 1.0 px | 极大值点相对后一点的**最小反弹幅度** |
| 局部极大 | `y > prev_y and y >= next_y` | 图像 y 向下 → "下落转上升" = y 的局部极大 |

循环边界是 `range(1, n - need_future)`，最后 `need_future` 个点不参与判定。

## 8. 输出契约（不可违反）

```python
Landing(frame_id: int, x: float, y: float)   # core/types.py
```

- `frame_id` 是**落点实际所属帧**，允许比当前处理帧早若干帧（框架明示支持延迟输出）。
- **`video_id` 由框架补**，参赛者不要写。
- `to_dict()` 输出 `{"frame_id": int, "x": float, "y": float}`。
- 合法性：`0 ≤ frame_id < n_frames`、`0 ≤ x < width`、`0 ≤ y < height`；不允许 NaN/Inf。
- 训练集 720p、评测 1080p → `orig_w/orig_h` 由 `frame_meta` 给出，**永远用传入值算，不要硬编码 1920/1080**。

## 9. 性能观测点（与 D 的分工）

`runner.py` 已经给出**现成的分层计时**，A 做性能对比时直接用，不要再自己插桩：

| 字段 | 含义 |
|---|---|
| `prepare_sec` / `engine_build_sec` | TRT engine 转换（首跑约 5 分钟，有缓存）；`run_status` 里**单列** |
| `decode_sec` / `solution_sec` / `write_sec` | 每视频分段计时，`solution_sec` 就是检测层总耗时（含 CPU 预处理） |
| `infer_fps` / `avg_video_fps` / `p50` / `p90` | `performance` 段，口径 = 总帧数 / `infer_sec` |

⚠ **口径未核实**：`infer_sec = 总墙钟 - prepare_sec`，而速度分 25 分对应的 fps 定义是否包含 engine build，需向队长/D 确认（MD 8.3 说 7200 s 总时长含转换成本）。

## 10. 本地（Windows）可做 / 不可做

- ✅ 可做：读源码、`cv2`+`numpy` 预处理与解码逻辑复现、用 ONNX Runtime CPU 跑 `ball.onnx`、坐标还原一致性测试、错误样例整理、可视化。
- ❌ 不可做：`core/trt.py` 的 TensorRT 路径（需 Linux + CUDA + TRT）、ffmpeg `-hwaccel cuda` 解码、完整 FPS 指标。
- 前置：本机 Python 3.11 暂无 `numpy/cv2/onnx/onnxruntime`，需先装（建议独立 venv，**不要动官方依赖版本要求**）。

## 11. 第一批可立即执行的实验（不改接口）

| # | 实验 | 变量 | 观测指标 |
|---|---|---|---|
| E1 | 解码阈值敏感度 | `SCORE_TH` 0.5/0.6/0.7/0.8/0.9 | 检出帧数、质心偏移、`conf` 分布 |
| E2 | 轨迹门槛敏感度 | `CONF_TH` 0.6/0.7/0.75/0.85 | 进入轨迹的点数、落点数量 |
| E3 | 帧对齐验证 | 对同一视频比对"上报 fid" vs "真实触台帧"的分布 | 是否存在整体 ±1 偏置 |
| E4 | 坐标一致性 | `_normalize` + 反变换往返误差 | 往返误差应 < 1 px |
| E5 | 多候选合并影响 | 统计 mask 内是否存在多连通域 | 多球帧占比（佐证"平均成一个点"的影响面） |

**铁律**：一次只改一个变量；同一视频、同一权重、同配置对照（MD 4.2）。

## 12. 待确认清单（第一次会议用）

- [ ] `ball.onnx` 的真实输入/输出名、shape、输出通道语义（ch0/ch2 是什么）→ A 用 ONNX Runtime 探测
- [ ] 训练是否使用保持长宽比的 letterbox？（若否则坐标映射假设成立，若是则当前 `_normalize` 有系统性偏移风险）
- [ ] `core/trt.py` 的 `infer` 是否已含 sigmoid（`ball_detector.py` 注释称"已含"）
- [ ] 速度分 fps 口径是否含 engine build 时间
- [ ] 官方是否提供离线 F1 评测入口（D 负责）
- [ ] `origin/*` 五条分支目前均等于 `d223b24`，PR 流程何时真正启用
