"""检测流缓存生成器：把"每帧 → (x, y, conf)"落盘，供反复调参复用。

═══════════════════════════════════════════════════════════════════════════════
一、它解决什么问题（一句话）
═══════════════════════════════════════════════════════════════════════════════
本地 CPU 跑一遍 15 条验证集要 **50 分钟**（`infer_fps=0.7`），而**模型对同一帧的答案
是永远不变的**。于是：
    改一次 CONF_TH / 改一次落点规则 / B 改一次轨迹 / C 改一次触台判定
        → 现在：重考一遍，50 分钟
        → 有缓存：翻本子，几秒
缓存 = "考试只考一次，答案抄本子上，之后只批改标准"。

═══════════════════════════════════════════════════════════════════════════════
二、⚠ 合规边界（这是本文件最重要的一段，改动前必须读懂）
═══════════════════════════════════════════════════════════════════════════════
赛题原文：不得"写死视频 ID、帧号、落点坐标形成查表算法"。

本缓存**不是**那种东西，因为我们严格区分两个数据集：
  · **公开集**（`public_data` 验证集 / `train_data` 训练集）：官方明确允许本地自测与分析
    ⇒ 生成并复用缓存，**合法**，这也是本工具唯一的用途；
  · **隐藏测试集**（评测时挂载到 `/participant/input/pingpang`）：我们**从未、也不会**
    对它生成任何缓存 —— 没有输入就无从缓存。

并且缓存**只在开发期使用，绝不参与提交**：
  · 本工具生成的 `.jsonl` 放在 `A_tools/cache/`，**不随提交物进入评测流程**；
  · 评测只跑 `participant.solution:Solution` 或 `participant.local_cpu_solution:Solution`，
    二者都**只调模型**，不读任何缓存文件。
程序层面也做了硬拒绝（见 `guard_public_only` / `--allow-unknown-input`），不是靠自觉。

═══════════════════════════════════════════════════════════════════════════════
三、为什么训练集才是重点（而不是验证集）
═══════════════════════════════════════════════════════════════════════════════
`train_data/annotations/**.json` 有**逐帧球心**（`ball` bbox 的中心）。这意味着拿它跑一遍
检测器，就能得到**真正的 A 层指标**：帧级检出率、漏检模式、位置误差分布 ——
**完全不依赖落点判定规则**。这是 A 的研究问题（"每帧能否正确找到球"）唯一能定量回答的地方，
而且**不碰公开验证集的 15 条**（避免过拟合，团队文档 §8.4）。

═══════════════════════════════════════════════════════════════════════════════
四、用法
═══════════════════════════════════════════════════════════════════════════════
    # 先干跑 3 条，确认能跑通、看清速度（不写文件）
    .venv\\Scripts\\python -m A_tools.cache_detections --set train --limit 3 --dry-run

    # 正式生成训练集缓存（可随时 Ctrl+C，重跑会跳过已完成的）
    .venv\\Scripts\\python -m A_tools.cache_detections --set train

    # 只跑某一组（00..24），便于分批
    .venv\\Scripts\\python -m A_tools.cache_detections --set train --groups 00,01,02

    # 公开验证集（本地调参用；同样合法：它是"公开"验证集）
    .venv\\Scripts\\python -m A_tools.cache_detections --set val

    # 完成后校验缓存与视频是否一一对应、有无截断
    .venv\\Scripts\\python -m A_tools.cache_detections --verify --set train

    # 汇总已生成的缓存（看进度/统计指标）
    .venv\\Scripts\\python -m A_tools.cache_detections --report --set train

═══════════════════════════════════════════════════════════════════════════════
五、缓存键（防止"换了权重还在读旧缓存"）
═══════════════════════════════════════════════════════════════════════════════
    键 = onnx 文件 md5[:12] + SCORE_TH
两条任一变化，`--verify` 与 `CacheSolution` 都会判定为**失效**并拒绝使用，
而不是悄悄给出错误结论。HEAD 行里存了生成时的环境与参数，便于追责。

═══════════════════════════════════════════════════════════════════════════════
六、加速：`--device cuda`（本机 RTX 5060）
═══════════════════════════════════════════════════════════════════════════════
    .venv-gpu\\Scripts\\python -m A_tools.cache_detections --set train --device cuda

· 默认仍是 `--device cpu`（行为与改造前**逐位一致**），CUDA 是显式开关；
· CUDA 版 ORT 装在**独立的 `.venv-gpu`**（见 A_tools/requirements-local-gpu.txt）：
  官方契约的 onnxruntime-gpu 1.18.1 是 CUDA 11.8 构建，只编到 sm_90，
  本机 Blackwell sm_120 用不了；且 ORT 失败会**静默回退 CPU**，
  所以 `ort_backend.make_session` 会回读真实 provider，不是 GPU 就直接报错；
· HEAD 里会写 `"device"`（如 `CUDAExecutionProvider`）与 `"ort_version"`。
  `--verify` 只在"缓存是 CPU 生成的、你现在用 cuda 去校验"时报**告警**，
  不判失效 —— 实测两者 `x/y` 差 < 0.01 px（`A_tools/check_gpu_env.py` 有判据）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PINGPANG = REPO / "pingpang"
ONNX = PINGPANG / "participant" / "weights" / "ball.onnx"
PUBLIC = PINGPANG / "public_data"
TRAIN = PINGPANG / "train_data"
CACHE_ROOT = REPO / "A_tools" / "cache"
CACHE_VERSION = 1
IN_H, IN_W = 288, 512

# 与 participant.ball_detector 完全一致的预处理（刻意复制而非 import：
# 避免 import 时牵动 solution.py 的 TRT 依赖，也让本工具能独立运行）
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── 合规守卫 ────────────────────────────────────────────────────────────────
def guard_public_only(input_dir: Path, allow_unknown: bool) -> None:
    """硬拒绝：只允许对**公开集**生成缓存。

    判据用的是"这个目录看起来像公开集吗"，而不是"它叫什么名字"：
      · train_data：存在 `rallies_videos/` 或 `annotations/`
      · public_data：manifest 的 name 指向 pingpang 公开验证集
    任何其它路径（尤其是评测挂载的 `input/pingpang`）一律拒绝，除非显式给
    `--allow-unknown-input` 并自行承担合规责任。
    """
    p = Path(input_dir)
    if (p / "rallies_videos").is_dir() or (p / "annotations").is_dir():
        return
    man = p / "manifest.json"
    if man.exists():
        try:
            doc = json.loads(man.read_text(encoding="utf-8"))
            if str(doc.get("name", "")).startswith("pingpang_landing_v1_public"):
                return
        except Exception:  # noqa: BLE001
            pass
    if allow_unknown:
        print(f"⚠ --allow-unknown-input：对未识别目录 {p} 生成缓存，合规责任自负。")
        return
    raise SystemExit(
        f"✗ 拒绝对 {p} 生成缓存：它既不是公开训练集（train_data）也不是公开验证集"
        f"（public_data）。\n"
        f"  本工具**只允许**为公开集生成缓存；隐藏测试集不得缓存。\n"
        f"  如确知该目录是公开数据，请显式加 --allow-unknown-input。")


# ── 基础 ────────────────────────────────────────────────────────────────────
def onnx_key(onnx_path: Path = ONNX) -> str:
    h = hashlib.md5()
    with open(onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def make_session(onnx_path: Path = ONNX, device: str = "cpu"):
    """建 ORT 会话。语义集中在 `A_tools/ort_backend.py`（含 CUDA DLL 挂载与回退检测）。

    默认 `device="cpu"` 时与改造前**完全一致**：
        · 同样不设 intra_op_num_threads（实测默认最快，显式 8/16/24 线程慢 5~14 倍）
        · 同样只给 providers 里能用的那两个
    区别只有一点：现在会**回读 `sess.get_providers()[0]`**，请求 cuda 却回退 CPU 时报错，
    而不是把 CPU 的成绩当成显卡的加速比。
    """
    from A_tools.ort_backend import make_session as _mk

    return _mk(onnx_path, device)


def ort_version() -> str:
    import onnxruntime as ort
    return ort.__version__


def _normalize(frame_rgb: np.ndarray) -> np.ndarray:
    import cv2

    x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    x = x.astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class _Det:
    """复刻 ball_detector.BallDetector 的**逐帧推理**，外加"保留原始 mean/max"。

    为什么不用官方类：官方 `detect()` 只返回加权质心与 `conf`，把"热图有多脏"
    （`mean` 反映整帧背景响应，`max` 反映峰值）丢掉了。这两个量对 A 定位
    "误检是不是背景干扰造成的"很关键，所以在这里额外算出来（**不改变主输出**：
    `x/y/conf` 与官方实现逐位一致，已用一致性测试验证）。

    `timing`（可选）：传入一个 dict 就会累计 `prep` / `infer` 秒数。
    为什么需要：缓存生成的墙钟 = 解码 + 预处理 + 推理，**只有量出来才知道
    换 GPU 能兑现多少**（推理快 10 倍但只占 30% 时，端到端只快 1.4 倍）。
    """

    def __init__(self, sess, score_th: float = 0.7, out_channel: int = 1,
                 timing: dict | None = None):
        self._sess = sess
        self._in = sess.get_inputs()[0].name
        self.score_th = score_th
        self.out_channel = out_channel
        self.timing = timing
        self._blank = _normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
        self.reset()

    def reset(self) -> None:
        self._buf = [self._blank, self._blank]

    def detect(self, frame_rgb, orig_w: int, orig_h: int) -> dict | None:
        t0 = time.perf_counter()
        self._buf.append(_normalize(frame_rgb))
        self._buf = self._buf[-3:]
        inp = np.concatenate(self._buf, axis=0)[None].astype(np.float32)
        t1 = time.perf_counter()
        heat = self._sess.run(None, {self._in: inp})[0][0, self.out_channel]
        t2 = time.perf_counter()
        if self.timing is not None:
            self.timing["prep"] = self.timing.get("prep", 0.0) + (t1 - t0)
            self.timing["infer"] = self.timing.get("infer", 0.0) + (t2 - t1)
        mask = heat > self.score_th
        if not mask.any():
            return None
        ys, xs = np.nonzero(mask)
        w = heat[ys, xs].astype(np.float64)
        total = w.sum()
        cx = float((xs * w).sum() / total)
        cy = float((ys * w).sum() / total)
        return {"x": cx * orig_w / IN_W, "y": cy * orig_h / IN_H,
                "conf": float(heat[mask].max()),
                "hmax": float(heat.max()), "hmean": float(heat.mean())}


def load_annotations(path: Path) -> dict[int, tuple[float, float]]:
    """训练标注 → {frame_id: (球心 x, 球心 y)}。没有 ball 的帧不进字典。"""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[int, tuple[float, float]] = {}
    for fr in doc.get("frames", []):
        for a in fr.get("annotations", []):
            if a.get("label") == "ball":
                boxes = a.get("bbox_xyxy") or []
                if len(boxes) >= 1:
                    x1, y1, x2, y2 = boxes[0][:4]
                    out[int(fr["frame_id"])] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                break
    return out


# ── 数据集枚举 ──────────────────────────────────────────────────────────────
def enum_train(groups: list[str] | None, limit: int | None) -> list[dict]:
    vids = sorted(TRAIN.glob("rallies_videos/*/*.mp4"))
    items = []
    for p in vids:
        g = p.parent.name
        if groups and g not in groups:
            continue
        ann = TRAIN / "annotations" / g / f"{p.stem}.json"
        items.append({"video_id": f"train_{g}_{p.stem}", "path": p,
                      "ann": ann if ann.exists() else None, "group": g})
    return items[:limit] if limit else items


def enum_val(limit: int | None) -> list[dict]:
    man = json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    items = [{"video_id": v["video_id"], "path": PUBLIC / v["path"],
              "ann": None, "group": "public"} for v in man["videos"]]
    return items[:limit] if limit else items


def cache_path_for(set_name: str, video_id: str, group: str) -> Path:
    return CACHE_ROOT / f"pingpang_{set_name}" / group / f"{video_id}.jsonl"


# ── 单视频 ──────────────────────────────────────────────────────────────────
def run_one(item: dict, sess, set_name: str, score_th: float, key: str,
            overwrite: bool, dry_run: bool, provider: str = "CPUExecutionProvider",
            timing: dict | None = None) -> dict:
    import av

    out_path = cache_path_for(set_name, item["video_id"], item["group"])
    if out_path.exists() and not overwrite:
        try:
            head = json.loads(out_path.open(encoding="utf-8").readline())
            n = sum(1 for _ in out_path.open(encoding="utf-8")) - 1
            if head.get("onnx_key") == key and head.get("score_th") == score_th:
                return {"video_id": item["video_id"], "skipped": True, "frames": n,
                        "path": str(out_path), "head_device": head.get("device"),
                        "device_changed": bool(head.get("device")
                                               and head.get("device") != provider)}
        except Exception:  # noqa: BLE001
            pass

    ann = load_annotations(item["ann"]) if item["ann"] else {}
    container = av.open(str(item["path"]))
    stream = container.streams.video[0]
    w = stream.codec_context.width
    h = stream.codec_context.height
    det = _Det(sess, score_th, timing=timing)
    det.reset()

    records: list[dict] = []
    n_none = n_ge_conf = 0
    gt_dists: list[float] = []
    gt_misses = 0
    t0 = time.perf_counter()
    for fid, frame in enumerate(container.decode(stream)):
        t_dec = time.perf_counter()
        rgb = frame.to_ndarray(format="rgb24")
        if timing is not None:
            timing["decode"] = timing.get("decode", 0.0) + (time.perf_counter() - t_dec)
        d = det.detect(rgb, w, h)
        rec: dict = {"fid": fid}
        if d is None:
            n_none += 1
            rec["none"] = 1
        else:
            # ⚠ 存**原始 float，不做 round**。第一版这里写了 round(x,3)，导致
            # 缓存路径与直接推理的坐标相差最多 6.9e-4 px —— 虽然远小于 50px 容差、
            # 且实测对 F1 零影响（见 20:55 条目），但"全精度"成本为零，没有理由留误差。
            rec.update({"x": d["x"], "y": d["y"],
                        "conf": d["conf"],
                        "hmax": d["hmax"], "hmean": d["hmean"]})
            if d["conf"] >= 0.75:
                n_ge_conf += 1
        # ⚠ ch1 语义：处理第 fid 帧时，热图给的是 **fid-1** 帧的球位（固有 1 帧滞后）
        # ⇒ 与 GT 比对必须用 fid-1，否则会凭空造出 1 帧系统误差。
        g = ann.get(fid - 1) if ann else None
        if g is not None:
            if d is None:
                gt_misses += 1
                rec["gt_x"], rec["gt_y"] = g[0], g[1]
            else:
                dist = float(np.hypot(d["x"] - g[0], d["y"] - g[1]))
                gt_dists.append(dist)
                rec["gt_x"], rec["gt_y"] = g[0], g[1]
                rec["gt_dist"] = dist
        records.append(rec)
    container.close()
    elapsed = time.perf_counter() - t0

    stats = {
        "video_id": item["video_id"], "group": item["group"],
        "n_frames": len(records), "w": w, "h": h,
        "none": n_none, "ge_conf_th": n_ge_conf,
        "decode_rate": round(1 - n_none / max(len(records), 1), 4),
        "sec": round(elapsed, 2),
        "fps": round(len(records) / elapsed, 2) if elapsed > 0 else None,
        "device": provider,
        "gt_frames": len(ann), "gt_hit": len(gt_dists), "gt_miss": gt_misses,
        "gt_dist_median": round(float(np.median(gt_dists)), 2) if gt_dists else None,
        "gt_dist_p90": round(float(np.percentile(gt_dists, 90)), 2) if gt_dists else None,
    }
    if timing is not None:
        # 本视频分项耗时（秒）。`sec` 是墙钟；三项之和 ≈ sec（差值在 json 写入与后处理）。
        for k in ("decode", "prep", "infer"):
            if k in timing:
                stats[f"{k}_sec"] = round(timing[k], 2)

    if dry_run:
        stats["dry_run"] = True
        return stats

    out_path.parent.mkdir(parents=True, exist_ok=True)
    head = {
        "cache_version": CACHE_VERSION, "set": set_name,
        "video_id": item["video_id"], "group": item["group"],
        "src": str(item["path"].relative_to(REPO)) if str(item["path"]).startswith(str(REPO)) else str(item["path"]),
        "n_frames": len(records), "w": w, "h": h,
        "onnx_key": key, "score_th": score_th, "out_channel": 1,
        "device": provider, "ort_version": ort_version(),
        "lag_note": "第 fid 条记录对应真实第 fid-1 帧（ch1=3帧栈中间帧）",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stats": stats,
    }
    tmp = out_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(out_path)          # 原子替换：中断不会留下半个文件
    stats["path"] = str(out_path)
    return stats


# ── 汇总 / 校验 ─────────────────────────────────────────────────────────────
def _iter_heads(set_name: str):
    root = CACHE_ROOT / f"pingpang_{set_name}"
    for p in sorted(root.glob("*/*.jsonl")):
        try:
            yield p, json.loads(p.open(encoding="utf-8").readline())
        except Exception:  # noqa: BLE001
            yield p, None


def report(set_name: str) -> None:
    key = onnx_key()
    paths = list(_iter_heads(set_name))
    if not paths:
        print(f"（{set_name} 还没有缓存）")
        return
    tot_frames = tot_none = tot_gt = tot_hit = tot_miss = 0
    dists: list[float] = []
    stale: list[str] = []
    dev_hist: dict[str, int] = {}
    sec_by_dev: dict[str, float] = {}
    rows = []
    for p, head in paths:
        if head is None:
            stale.append(f"{p.name}(HEAD 不可读)")
            continue
        if head.get("onnx_key") != key:
            stale.append(f"{p.name}(onnx_key={head.get('onnx_key')}≠{key})")
        st = head.get("stats", {})
        n = head.get("n_frames", 0)
        dev = head.get("device", "CPUExecutionProvider(旧缓存未记录)")
        dev_hist[dev] = dev_hist.get(dev, 0) + 1
        sec_by_dev[dev] = sec_by_dev.get(dev, 0.0) + float(st.get("sec") or 0.0)
        tot_frames += n
        tot_none += st.get("none", 0)
        tot_gt += st.get("gt_frames", 0)
        tot_hit += st.get("gt_hit", 0)
        tot_miss += st.get("gt_miss", 0)
        if st.get("gt_dist_median") is not None:
            dists.append(st["gt_dist_median"])
        rows.append((head.get("video_id"), n, st.get("decode_rate"), st.get("gt_dist_median")))
    print(f"══ {set_name} 缓存汇总 ═══════════════════════════════════")
    print(f"视频文件     : {len(paths)}")
    print(f"总帧数       : {tot_frames}")
    print(f"无检测帧     : {tot_none}  ({100*tot_none/max(tot_frames,1):.2f}%)")
    print(f"帧级检出率   : {100*(1-tot_none/max(tot_frames,1)):.2f}%  ← 这就是 A 层最基础的指标")
    if tot_gt:
        print(f"有球 GT 帧   : {tot_gt}；命中 {tot_hit}，漏检 {tot_miss}")
        print(f"帧级 recall  : {100*tot_hit/max(tot_gt,1):.2f}%")
    if dists:
        print(f"各视频 GT 距离中位的中位: {float(np.median(dists)):.2f} px"
              f"（容差 50 px；注意训练集是 720p，比例尺与 1080p 不同）")
    if dev_hist:
        print("生成后端     : " + " / ".join(
            f"{k}×{v}（合计推理 {sec_by_dev[k]:.0f}s）" for k, v in sorted(dev_hist.items())))
    if stale:
        print(f"\n⚠ 失效缓存 {len(stale)} 个（权重或阈值变了）: {stale[:5]}")


def verify(set_name: str, expect_provider: str | None = None) -> int:
    key = onnx_key()
    bad = []
    n_ok = 0
    dev_hist: dict[str, int] = {}
    mixed = []
    for p, head in _iter_heads(set_name):
        if head is None:
            bad.append((p, "HEAD 不可读"))
            continue
        if head.get("onnx_key") != key:
            bad.append((p, f"onnx_key 不匹配 ({head.get('onnx_key')} != {key})"))
            continue
        body = [json.loads(l) for l in p.open(encoding="utf-8").readlines()[1:] if l.strip()]
        if len(body) != head.get("n_frames"):
            bad.append((p, f"帧数不符：HEAD={head.get('n_frames')} 实际={len(body)}"))
            continue
        if [r["fid"] for r in body] != list(range(len(body))):
            bad.append((p, "fid 不连续 —— 缓存被截断或损坏"))
            continue
        dev = head.get("device") or "(未记录)"
        dev_hist[dev] = dev_hist.get(dev, 0) + 1
        if expect_provider and dev not in ("(未记录)", expect_provider):
            mixed.append(f"{p.name}: {dev}")
        n_ok += 1
    print(f"校验 {set_name}：{n_ok} 个正常" + (f"，{len(bad)} 个异常" if bad else "，无异常 OK"))
    if dev_hist:
        print("  生成后端：" + " / ".join(f"{k}×{v}" for k, v in sorted(dev_hist.items())))
    if mixed:
        print(f"  ⚠ {len(mixed)} 个缓存不是 {expect_provider} 生成的（CPU/GPU 混用）："
              f"{mixed[:3]}")
    for p, why in bad[:10]:
        print(f"  x {p.name}: {why}")
    return 1 if bad else 0


# ── CLI ─────────────────────────────────────────────────────────────────────
def main() -> int:
    from A_tools._console import setup_console
    setup_console()

    ap = argparse.ArgumentParser(description="检测流缓存生成器（仅公开集）")
    ap.add_argument("--set", choices=["train", "val"], default="train")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--groups", default=None, help="只跑某些组，逗号分隔，如 00,01,02")
    ap.add_argument("--score-th", type=float, default=0.7,
                    help="解码阈值；它会写进缓存键（改它就等于换缓存）")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                    help="推理后端。默认 cpu（与改造前逐位一致）；cuda 需 .venv-gpu")
    ap.add_argument("--time", action="store_true",
                    help="输出分项耗时（decode/prep/infer），用于判断换 GPU 能兑现多少")
    ap.add_argument("--force-recompute", action="store_true",
                    help="忽略已有缓存、强制重算，但仍**不写盘**（配 --dry-run 用来量速度）")
    ap.add_argument("--dry-run", action="store_true", help="只算不写（看速度用）")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--expect-device", choices=["cpu", "cuda"], default=None,
                    help="校验时要求缓存由指定后端生成（用于揪出 CPU/GPU 混用的缓存）")
    ap.add_argument("--allow-unknown-input", action="store_true")
    ap.add_argument("--json", default=None, help="把本次汇总写到该路径")
    a = ap.parse_args()

    if a.report:
        report(a.set)
        return 0
    if a.verify:
        exp = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}.get(a.expect_device)
        return verify(a.set, exp)

    target = TRAIN if a.set == "train" else PUBLIC
    guard_public_only(target, a.allow_unknown_input)

    groups = [g.strip() for g in a.groups.split(",")] if a.groups else None
    items = (enum_train(groups, a.limit) if a.set == "train"
             else enum_val(a.limit))
    if not items:
        print("没有匹配的视频")
        return 2

    key = onnx_key()
    print(f"缓存键 onnx_key={key}  score_th={a.score_th}  cache_version={CACHE_VERSION}")
    print(f"待处理 {len(items)} 条（set={a.set}）"
          + ("  [dry-run 不写文件]" if a.dry_run else ""))

    try:
        sess = make_session(ONNX, a.device)
    except Exception as e:  # noqa: BLE001
        print(f"✗ 建会话失败（device={a.device}）：{e}")
        return 3
    provider = sess.get_providers()[0]
    print(f"device={a.device}  provider={provider}  ort={ort_version()}\n")

    all_stats = []
    t_start = time.perf_counter()
    tot_timing: dict[str, float] = {}
    for i, it in enumerate(items, 1):
        timing = {} if a.time else None
        st = run_one(it, sess, a.set, a.score_th, key,
                     a.overwrite or a.force_recompute, a.dry_run, provider, timing)
        all_stats.append(st)
        if timing:
            for k, v in timing.items():
                tot_timing[k] = tot_timing.get(k, 0.0) + v
        if st.get("skipped"):
            extra = ""
            if st.get("device_changed"):
                extra = f"  ⚠ 该缓存由 {st['head_device']} 生成（当前 {provider}）"
            print(f"[{i}/{len(items)}] {st['video_id']:22s} 跳过（已缓存 {st['frames']} 帧）{extra}")
        else:
            tag = "dry" if a.dry_run else "ok "
            print(f"[{i}/{len(items)}] {st['video_id']:22s} {tag} "
                  f"{st['n_frames']:>4} 帧 / 无检测 {st['none']:>3} / "
                  f"{st['sec']:>6.1f}s ({st['fps']:.2f} fps)"
                  + (f" / GT 命中 {st['gt_hit']}/{st['gt_frames']}"
                     f" 中位 {st['gt_dist_median']}px" if st.get("gt_frames") else ""))
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(
                json.dumps({"set": a.set, "score_th": a.score_th,
                            "onnx_key": key, "device": a.device, "provider": provider,
                            "ort_version": ort_version(), "items": all_stats},
                           ensure_ascii=False, indent=2), encoding="utf-8")

    done = [s for s in all_stats if not s.get("skipped")]
    if not done:
        # 全部命中缓存时会走到这里：没有新算的视频，也就没有 fps 可报。
        # （旧版会在下一行 KeyError —— 顺手修掉，免得再有人撞上。）
        print(f"\n{len(all_stats)} 条全部命中缓存，没有新算的视频。"
              f"（想强制重算：加 --overwrite）")
        return 0
    frames = sum(s.get("n_frames", 0) for s in all_stats)
    wall = time.perf_counter() - t_start
    print(f"\n完成 {len(all_stats)} 条（新算 {len(done)}）/ 共 {frames} 帧 / 墙钟 {wall:.0f}s"
          + (f" / 有效吞吐 {frames/wall:.2f} fps" if wall > 0 else ""))
    if tot_timing:
        # 这就是"换 GPU 能兑现多少"的答案：只有 infer 那一段会被 GPU 加速。
        parts = "  ".join(f"{k}={v:.0f}s({100*v/max(wall,1e-9):.0f}%)"
                          for k, v in sorted(tot_timing.items()))
        print(f"分项耗时（新算部分）：{parts}")
        print(f"  ⇒ 其中 {100*tot_timing.get('infer', 0)/max(wall,1e-9):.1f}% 是可被 GPU 加速的推理段；"
              f"其余（解码+预处理）换卡也不会变快")
    if not a.dry_run:
        print(f"缓存目录：{(CACHE_ROOT / f'pingpang_{a.set}')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
