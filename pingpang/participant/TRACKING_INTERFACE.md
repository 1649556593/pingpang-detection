# tracking.py 接口说明（B → C）

> 负责人：成员 B（轨迹重建）　使用方：成员 C（触台事件判定）
> 本文件与 `tracking.py` 同目录，接口若有改动会同步更新这里。

## 1. 这个模块做什么、不做什么

**做**：把 A 输出的逐帧球检测点，整理成一条**按真实帧号索引、带状态标记**的可信轨迹；补短时漏检；剔除跳点；把跨不过去的缺口明确标出来。

**不做**：判断触台事件。`tracking.py` 里没有任何"落点"概念，它只交出一条轨迹和一份"异常清单"。

## 2. 数据流

```
A 的逐帧检测  ──►  tracking.py  ──►  TrackResult  ──►  C 的 bounce_detector
   (frame,x,y,conf)     (B)            points / gaps        (判定触台)
```

## 3. 输入

逐帧检测，每帧一条。没检测到球时 `observed=false`、不带 `x/y`
（**不要用 (0,0) 冒充有效检测**）：

```json
{"video_id":"v000001","frame_id":122,"x":951.2,"y":514.7,"conf":0.91,"observed":true}
{"video_id":"v000001","frame_id":123,"observed":false}
```

`frame_id` 为 0 基，且**已经做过 1 帧滞后校正**（官方 `BallDetector` 取 3 帧栈的
中间通道，天然滞后 1 帧）。`x,y` 一律是**原始 1080p 画面**像素坐标，原点左上、y 向下。

## 4. 输出

```python
res = TrajectoryBuilder(video_id, n_frames).finalize()
```

### `res.points` — `list[TrackPoint]`，按帧号升序

| 字段 | 类型 | 含义 |
|---|---|---|
| `frame` | int | 帧号（0 基） |
| `x`, `y` | float | 原图像素坐标 |
| `conf` | float | 置信度（插值点为两侧较小值的 0.5 倍，用来提示"这不是实测"） |
| `source` | str | `"observed"` 模型实测 / `"interp"` 插值估计 |
| `segment` | int | 第几段连续轨迹。**跨 segment 的两个点时间上不连续**，不能当相邻帧用 |

### `res.gaps` — `list[Gap]`，缺口清单

| 字段 | 含义 |
|---|---|
| `prev_frame`, `next_frame` | 缺口两端实测帧 |
| `length` | 中间缺了几帧 |
| `possible_bounce` | **缺口内可能藏着触台**（缺口前在"下落"、缺口后在"上升"） |
| `filled` | 是否已用线性插值补上 |
| `reason` | 人可读的原因说明 |

### `res.rejected` — `list[dict]`，被判为跳点而剔除的原始检测

含 `frame_id / x / y / dist_to_chord / reason`。C 可以据此避免在这些帧上误判。

### 辅助方法

- `res.observed()` — 只取实测点
- `res.segments()` — 按段切开，便于逐段做抛物线拟合
- `res.summary()` — 一行统计，适合写日志
- `res.to_jsonl(path)` — 导出

## 5. C 需要特别注意的三件事

1. **`possible_bounce=True` 的缺口是第一优先级线索。**
   这意味着"触台很可能就发生在这几帧里，而且我们没有替你编数据"。
   建议 C 对这种缺口单独处理（例如用缺口两侧的实测点各自拟合抛物线求交点），
   而不要当成普通缺失直接跳过。

2. **`source == "interp"` 的点不是实测值，别给它和实测点一样的权重。**
   插值点只在"缺口两侧趋势一致"（即不跨触台）时才会产生，所以它们**不会**
   出现在触台峰上；反过来说，如果你在插值点附近判定出触台，很可能是误判。

3. **不要跨 `segment` 取相邻帧。**
   段边界意味着那里有一段长度超过上限的缺失，两侧在时间上不相邻。

## 6. 参数（`DEFAULT_CFG`）

| 参数 | 默认 | 作用 |
|---|---|---|
| `min_conf` | 0.35 | 低于此置信度的检测按缺失处理 |
| `spike_tol` | 90.0 | 偏离前后连线多少像素才可能是跳点 |
| `max_gap_fill` | 4 | 最多用线性插值补几帧 |
| `slope_win` | 3 | 判断缺口两侧趋势用的点数 |
| `bounce_eps` | 1.0 | 判定"在下落/在上升"的最小斜率（px/帧） |

构造时可以传入覆盖：`TrajectoryBuilder(cfg={"spike_tol": 120})`。

## 7. 两条硬性设计约束（改代码时不要破坏）

1. **绝不跨触台插值。** 触台峰本身就是"偏离前后连线"的，线性插值会把它抹平，
   而那正是 C 要判的信号。
2. **跳点判定必须排除 y 方向局部极大。** 否则真落点会被当成噪声删掉。
   自测用例 5 专门守住这一条。

## 8. 自测

```bash
python D:\pingpang_tools\selftest_tracking.py
```

五项断言覆盖：干净输入、普通缺口插值、跨触台缺口不插值、跳点剔除、
**真触台峰不被误杀**。
