# 成员 A｜云端（双 4090）执行脚本 —— 给队长的"开机即执行"包

> 为什么有这个目录：队长明确 **云机开机即扣卡时**，所以每一次开机都必须是
> "复制一条命令 → 跑完 → 关机"，**不在云上做任何能在本地做的事**（本地是全 CPU 的 `.venv`）。
> 本目录只放**给队长复制粘贴的命令**与判据，不放任何算法。
> 官方赛题文档：`D:\mCloudDownload\赛题详情.md`（方式一：咪咕平台开发提交）。

---

## 0. 先明确三件事（避免误解）

| 问题 | 结论 |
|---|---|
| 本地改代码要不要这个 24 GB 的镜像？ | **不要。** 本地是 Windows + sm_120，既无 Docker 也无 WSL，镜像内 CUDA 11.8 只到 sm_90 ⇒ **跑不了也不用跑**。镜像是用来"读契约 + 当提交载体的"。 |
| 拿到镜像是不是就不用配环境了？ | **不是。** 镜像里**没有** `av` / `cv2` / `scipy`，**也没有比赛工程**。官方文档方式一第 3 步的 `pip install ...` 仍然必须执行（见 §2）。镜像是"空壳底座"，不是"配好的工程"。 |
| 那镜像是干嘛的？ | 两件事：① **契约圣经**——告诉我们代码将在 py3.10 / torch 2.1.2+cu118 / TRT 8.6.1 / onnxruntime-gpu 1.18.1 / numpy 1.26.4 下运行；② **提交物的根文件系统**——`docker save` 打包的镜像 = `sport-base:v1` + 我们装的包 + `/participant` 里的全部代码。 |

**一句话**：镜像不是"给本地用的"，是"给云端和提交用的"。但**"要装哪些包、装什么版本、代码要兼容什么"这三件事，本地就能确定并写成命令**——这就是本目录的价值。

---

## 1. 云端机器长什么样（契约，来自镜像实测）

| 项 | 值 | 来源 |
|---|---|---|
| Python | **3.10**（conda env `conda_env`，路径 `/opt/conda/envs/conda_env/bin`） | 镜像 config |
| torch | `2.1.2+cu118`（构建时断言，不可漂移） | 镜像 build history |
| CUDA / cuDNN | CUDA 11.8 + cuDNN 11 | 同上 |
| TensorRT | `8.6.1`（`--no-build-isolation`） | 同上 |
| onnxruntime-gpu | `1.18.1` | 同上 |
| numpy | `1.26.4`（镜像内强制） | 同上 |
| ffmpeg | 已装且 `-hwaccels` 含 `cuda`（构建时断言） | 同上 |
| **缺失（必须自己装）** | `av`、`opencv`、`scipy`（以及可选 `onnx`） | 官方文档方式一第 3 步 |
| GPU | 2 × RTX 4090（**sm_89**，落在 cu118 支持范围内 ⇒ 官方栈能跑） | 赛题限制条件 |
| 工程位置 | 平台方式：解压 `participant.zip` 得 `/participant`；团队早期记录另有 `/mnt/storage/participant` | 团队文档 §7.2 |

---

## 2. 分阶段命令（每一阶段独立可执行，各自有判据）

> ⚠ 铁律：**不要 `pip install` 任何 torch / numpy / onnxruntime / tensorrt 的新版本**，
> 赛题明令"不得升级或替换基础镜像中的基础组件"。

### 阶段 1｜开机后 60 秒：装依赖 + 环境验收（**每次开机只需一次**）

```bash
cd /participant
bash A_tools/cloud/cloud_01_setup_and_check.sh
```

脚本做的事（**与官方文档方式一第 3–4 步逐字一致，没有任何自创步骤**）：

```bash
apt-get update && apt-get install -y ffmpeg          # 幂等，已装会秒过
pip install av==12.3.0 numpy==1.26.4 opencv-python-headless scipy \
    onnx==1.16.2 onnxruntime-gpu==1.18.1 \
    tensorrt-libs==8.6.1 tensorrt-bindings==8.6.1 \
    --extra-index-url https://pypi.nvidia.com
pip install tensorrt==8.6.1 --no-build-isolation
mkdir -p input
ln -sfn ../pingpang/public_data input/pingpang      # 幂等，重复跑不会叠加
ln -sfn ../basketball/public_data input/basketball
python3 pingpang/scripts/check_env.py               # 官方自检，必须全 PASS
```

**判据**：最后一行必须是 `ENV CHECK ALL PASSED ✅`。
若 `av/opencv` 或 `ORT CUDA EP` FAIL ⇒ 就是漏装了上面的包；若 `torch/numpy/TensorRT` FAIL
⇒ 说明动了基础组件，**回退，不要升级**。

> 注：`check_env.py` 会断言 `av`、`cv2`（`c_media`）与 CUDA EP（`c_ort`），
> 所以"装依赖"这一步**无法省略**——但这已经压缩成上面一条命令。

### 阶段 2｜验证检测层后端 / 提前发现 engine 问题（**便宜，先跑这个**）

```bash
cd /participant
python3 -c "
import onnxruntime as ort, numpy as np
print(ort.get_available_providers())
s = ort.InferenceSession('/participant/pingpang/participant/weights/ball.onnx',
                         providers=['CUDAExecutionProvider','CPUExecutionProvider'])
print('provider=', s.get_providers()[0], 'in=', s.get_inputs()[0].shape)
y = s.run(None, {s.get_inputs()[0].name: np.zeros((1,9,288,512), np.float32)})[0]
print('out=', y.shape, float(y.min()), float(y.max()))
"
```

**判据**：`provider= CUDAExecutionProvider`，`in= [1, 9, 288, 512]`，`out= (1, 3, 288, 512)`。
这一步只要**几秒**，能在花 5 分钟建 TensorRT 引擎之前就确认"权重 + CUDA + 输入输出"没问题。

### 阶段 3｜官方端到端（含 TensorRT engine 首次构建，约 5 分钟）

```bash
cd /participant
python3 pingpang/run.py \
    --input /participant/input/pingpang \
    --output /participant/output/pingpang_cpu_probe \
    --solution participant.solution:Solution --decoder gpu
```

**判据**：`run_status.json` 里 `status=ok`、`solution_info.backend=tensorrt_built`（首跑）或
`tensorrt_cached`（有缓存时）；`timing.engine_build_sec` 有值。
⚠ **`--timeout-sec` 默认 7200（=官方上限）**：任何超过 2 小时的跑法都会被截断。
⚠ 赛题原文：**"每任务运行总时长限制 7200 秒，从任务启动起全程计时"** ⇒ engine build **计入**总时长。
⚠ **不要把 `.engine` 塞进 `weights/` 提交**：`*.engine` 已被 `.gitignore` 排除（这是对的），
   且动辄数 GB，会吃掉"镜像新增空间 <50 GB"的额度。engine 缓存放 `<output>/trt_cache` 即可。

### 阶段 4｜双任务联合自测（与评测形态一致）

```bash
cd /participant
./run_all.sh input output        # 退出码含义见团队文档 §7.3
```

**判据**：退出码 `0`；`output/pingpang/predictions.jsonl` 与 `output/basketball/` 均有产物；
输出合计 < 1 GB。

### 阶段 5｜（仅当要做训练/微调时）**另开一个 venv**，别污染提交镜像

```bash
python3 -m venv /root/trainenv && source /root/trainenv/bin/activate
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
```

**为什么另开 venv**：赛题允许"不得升级或替换**基础镜像**中的组件"；在独立 venv 里装训练依赖
（ultralytics / albumentations / tensorboard 等）不会动到 `conda_env`，**提交镜像只保留 `conda_env`**。

---

## 3. 每次开机前必须先想清楚的三句话

1. **这次开机只干哪一件"非它不可"的事？**（训练 / TRT 验证 / 真实 FPS / 联合自测，四选一）
2. **跑完怎么判断成功？**（每个阶段都有上面的判据，不要把"没报错"当成功）
3. **结果怎么带回来？**（模型权重回仓库 `weights/`；日志与指标回 `A_tools/out/`；
   大文件不上传 GitHub）

---

## 4. 本目录文件

| 文件 | 用途 |
|---|---|
| `README.md`（本文件） | 给队长的命令清单与判据 |
| `cloud_01_setup_and_check.sh` | 阶段 1：装依赖 + 建软链 + 跑官方 `check_env.py` |
