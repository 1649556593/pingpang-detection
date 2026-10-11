"""运行时分段剖析：把"一帧要花多少毫秒"拆到每一段上。

为什么需要它（团队文档 4.5 的 P1）：
    官方速度分按**整体 FPS** 计（50 fps 满分），不是只算模型前向。
    所以"模型多快"回答不了"能不能拿满速度分"，必须知道解码、预处理、
    推理、后处理、触台判定各占多少。

⚠ 本地是纯 CPU，**不能**用本脚本的数字推算官方 FPS。本脚本在本地能给出的、
    且确实有价值的结论有两个：
      1. **各段占比**（比例比绝对值更稳，可跨机器外推方向）；
      2. **非推理部分的绝对开销**（这部分在 GPU 环境同样存在，是优化靶子）。

做法（两段，互相校验）：
    A. 官方路径：直接调用官方 `Runner` 跑真实 `participant.solution:Solution`（CPU），
       从 run_status 里取官方自己记的 `decode_sec / solution_sec / write_sec`。
    B. 微基准：把 `solution_sec` 再拆成 预处理(_normalize) / ONNX 前向 /
       热图解码(掩膜+质心) / 触台规则(_emit)。为了证明拆出来的不是另一套算法，
       脚本会把微基准的检测结果与真实 `BallDetector.detect()` 逐帧比对，
       不一致就报警。

用法（在仓库根目录执行）：
    .venv\\Scripts\\python -m D_tools.profile_runtime
    .venv\\Scripts\\python -m D_tools.profile_runtime --videos v000001 --max-frames 200
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

REPO = Path(__file__).resolve().parent.parent
PINGPANG = REPO / "pingpang"
PUBLIC = PINGPANG / "public_data"
ONNX = PINGPANG / "participant" / "weights" / "ball.onnx"
DEFAULT_OUT = REPO / "out" / "mine" / "profile_runtime.json"
OFFICIAL_OUT = REPO / "out" / "mine" / "profile_official"

for p in (str(REPO), str(PINGPANG)):
    if p not in sys.path:
        sys.path.insert(0, p)


# ── A. 官方路径分段 ────────────────────────────────────────────────────────
def pick_cpu_solution() -> str:
    """本地只能跑 CPU；官方 `solution.py` 是 TRT-only，A 另写了 CPU 版。

    这里自动认：存在 `participant/local_cpu_solution.py` 就用它，否则退回
    `participant/solution.py`（若那份支持 PINGPANG_BACKEND=cpu）。
    """
    if (PINGPANG / "participant" / "local_cpu_solution.py").exists():
        return "participant.local_cpu_solution:Solution"
    return "participant.solution:Solution"


def official_split(video_ids: list[str] | None, out_dir: Path,
                   spec: str | None = None) -> dict:
    os.environ["PINGPANG_BACKEND"] = "cpu"
    from core.dataset import load_manifest
    from core.logging_utils import RunLogger
    from core.runner import Runner

    spec = spec or pick_cpu_solution()
    videos = load_manifest(PUBLIC / "manifest.json")
    if video_ids:
        videos = [v for v in videos if v.video_id in set(video_ids)]
    if not videos:
        raise SystemExit("没有匹配到视频")

    mod_name, cls_name = spec.split(":", 1)
    sol_cls = getattr(importlib.import_module(mod_name), cls_name)
    logger = RunLogger(str(out_dir))
    logger.info(f"[profile] 官方路径分段，solution={spec}，videos={len(videos)}")
    runner = Runner(sol_cls(), input_dir=str(PUBLIC), output_dir=str(out_dir),
                    logger=logger, decoder="cpu")
    t0 = time.monotonic()
    status = runner.run(videos)
    wall = time.monotonic() - t0
    logger.dump_status(str(out_dir))
    logger.close()

    rows = []
    for rec in status.get("videos", []):
        if rec.get("status") != "ok":
            rows.append({"video_id": rec.get("video_id"), "status": rec.get("status")})
            continue
        frames = rec["frames"]
        rows.append({
            "video_id": rec["video_id"], "frames": frames, "sec": rec["sec"],
            "fps": rec.get("fps"),
            "decode_sec": rec.get("decode_sec"), "solution_sec": rec.get("solution_sec"),
            "write_sec": rec.get("write_sec"),
            "decode_ms_per_frame": round(1000 * rec["decode_sec"] / frames, 2),
            "solution_ms_per_frame": round(1000 * rec["solution_sec"] / frames, 2),
            "write_ms_per_frame": round(1000 * rec["write_sec"] / frames, 3),
        })
    return {"solution": spec, "wall_sec": round(wall, 1), "output_dir": str(out_dir),
            "performance": status.get("performance"), "videos": rows}


# ── B. solution 内部微基准 ────────────────────────────────────────────────
def micro_split(video_meta, max_frames: int) -> dict:
    import av
    import onnxruntime as ort
    from participant.ball_detector import IN_H, IN_W, OUT_CHANNEL, SCORE_TH, BallDetector

    session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name

    def infer_fn(x):
        return session.run(None, {in_name: x})[0]

    det_ref = BallDetector(infer_fn, ONNX)          # 真实实现，用于等价性校验
    blank = BallDetector._normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
    buf = [blank, blank]                             # 与 BallDetector.reset() 同构

    t_pre = t_inf = t_post = 0.0
    mismatch = 0
    compared = 0
    n_frames = 0
    dets = []
    rule = _RuleTiming()

    path = PUBLIC / video_meta.path
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if n_frames >= max_frames:
                break
            img = frame.to_ndarray(format="rgb24")

            # —— 参考实现（真实路径）
            ref = det_ref.detect(img, video_meta.width, video_meta.height)

            # —— 拆开的同款操作
            t0 = time.perf_counter()
            x = BallDetector._normalize(img)
            buf.append(x)
            buf = buf[-3:]
            inp = np.concatenate(buf, axis=0)[None]
            t1 = time.perf_counter()
            heat = infer_fn(inp)[0, OUT_CHANNEL]
            t2 = time.perf_counter()
            mask = heat > SCORE_TH
            if mask.any():
                ys, xs = np.nonzero(mask)
                w = heat[ys, xs].astype(np.float64)
                cx = float((xs * w).sum() / w.sum())
                cy = float((ys * w).sum() / w.sum())
                got = {"x": cx * video_meta.width / IN_W,
                       "y": cy * video_meta.height / IN_H,
                       "conf": float(heat[mask].max())}
            else:
                got = None
            t3 = time.perf_counter()

            t_pre += t1 - t0
            t_inf += t2 - t1
            t_post += t3 - t2

            compared += 1
            if (ref is None) != (got is None):
                mismatch += 1
            elif ref is not None:
                if abs(ref["x"] - got["x"]) > 1e-9 or abs(ref["y"] - got["y"]) > 1e-9 \
                        or abs(ref["conf"] - got["conf"]) > 1e-9:
                    mismatch += 1
            if got is not None:
                dets.append((n_frames, got["x"], got["y"], got["conf"]))

            rule.feed(n_frames, got)
            n_frames += 1

    return {
        "video_id": video_meta.video_id, "frames": n_frames,
        "preprocess_ms": round(1000 * t_pre / n_frames, 2),
        "inference_ms": round(1000 * t_inf / n_frames, 2),
        "postprocess_ms": round(1000 * t_post / n_frames, 2),
        "rule_ms": round(1000 * rule.total / n_frames, 3),
        "solution_inner_total_ms": round(
            1000 * (t_pre + t_inf + t_post + rule.total) / n_frames, 2),
        "equivalence": {"compared_frames": compared, "mismatch": mismatch,
                        "ok": mismatch == 0},
        "n_detections": len(dets),
    }


class _RuleTiming:
    """用真实的 Solution._emit 计时，但绕开模型（只为量规则本身的开销）。

    做法与 `Solution.process_frame` 一致：置信度过 `CONF_TH` 才进轨迹，
    每帧调用一次 `_emit(need_future=2)`。不修改官方代码。
    """

    def __init__(self):
        from participant.solution import CONF_TH, Solution

        self._conf_th = CONF_TH
        sol = Solution.__new__(Solution)     # 不跑 prepare，不加载模型
        sol.traj = []
        sol.last_emit = -10_000
        self._sol = sol
        self.total = 0.0

    def feed(self, fid: int, det: dict | None) -> None:
        if det and det["conf"] >= self._conf_th:
            self._sol.traj.append((fid, det["x"], det["y"], det["conf"]))
        t0 = time.perf_counter()
        self._sol._emit(need_future=2)
        self.total += time.perf_counter() - t0


# ── C. 速度预算 ────────────────────────────────────────────────────────────
def budget(micro_rows: list[dict]) -> dict:
    """50 fps = 每帧 20 ms 的预算。把本地实测的各段开销摆进同一个坐标系。"""
    total = np.mean([r["solution_inner_total_ms"] for r in micro_rows])
    parts = {k: float(np.mean([r[k] for r in micro_rows]))
             for k in ("preprocess_ms", "inference_ms", "postprocess_ms", "rule_ms")}
    return {
        "target_fps": 50, "budget_ms_per_frame": 20.0,
        "local_solution_ms_per_frame": round(float(total), 2),
        "parts_ms": {k: round(v, 3) for k, v in parts.items()},
        "note": ("本地纯 CPU，绝对值不可外推为官方 FPS；比例关系与非推理开销是有效信息。"
                 "在 GPU 环境下推理段会大幅缩小，届时占比最大的非推理段就是优化靶子。"),
    }


# ── 输出 ───────────────────────────────────────────────────────────────────
def print_markdown(doc: dict) -> None:
    print("\n## A. 官方 runner 分段（本地 CPU 真实路径）\n")
    print("| video | 帧数 | 总耗时(s) | fps | 解码 ms/帧 | solution ms/帧 | 写盘 ms/帧 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in doc["official"]["videos"]:
        if r.get("status") != "ok" and "frames" not in r:
            print(f"| {r['video_id']} | - | - | - | - | - | ({r.get('status')}) |")
            continue
        print(f"| {r['video_id']} | {r['frames']} | {r['sec']} | {r['fps']} | "
              f"{r['decode_ms_per_frame']} | {r['solution_ms_per_frame']} | "
              f"{r['write_ms_per_frame']} |")

    print("\n## B. solution 内部拆分（微基准，已与真实 BallDetector 逐帧比对）\n")
    print("| video | 帧数 | 预处理 ms/帧 | 推理 ms/帧 | 后处理 ms/帧 | 规则 ms/帧 | 合计 ms/帧 | 等价性 |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in doc["micro"]:
        eq = r["equivalence"]
        print(f"| {r['video_id']} | {r['frames']} | {r['preprocess_ms']} | {r['inference_ms']} | "
              f"{r['postprocess_ms']} | {r['rule_ms']} | {r['solution_inner_total_ms']} | "
              f"{'一致' if eq['ok'] else '不一致(' + str(eq['mismatch']) + '帧)'} |")

    b = doc["budget"]
    if b.get("skipped"):
        print("\n## C. 速度预算对照\n\n（本次跳过微基准）")
        return
    print("\n## C. 速度预算对照\n")
    print(f"- 官方目标：{b['target_fps']} fps = 每帧 **{b['budget_ms_per_frame']} ms**")
    print(f"- 本地 CPU 实测 solution 段合计：**{b['local_solution_ms_per_frame']} ms/帧**")
    print(f"- 其中： " + "，".join(f"{k}={v} ms" for k, v in b["parts_ms"].items()))
    print(f"- 注意：{b['note']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="运行时分段剖析")
    ap.add_argument("--videos", default=None, help="逗号分隔；默认取前 2 条")
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--solution", default=None,
                    help="官方路径用的 solution spec；默认自动挑 CPU 版")
    ap.add_argument("--skip-micro", action="store_true", help="跳过内部微基准")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--skip-official", action="store_true",
                    help="跳过官方 runner 那段（省时间）")
    a = ap.parse_args()

    from core.dataset import load_manifest

    all_videos = load_manifest(PUBLIC / "manifest.json")
    if a.videos:
        want = [v.strip() for v in a.videos.split(",") if v.strip()]
        picked = [v for v in all_videos if v.video_id in want]
    else:
        picked = all_videos[:2]
    if not picked:
        print("没有匹配到视频")
        return 1

    doc = {"note": "本地纯 CPU，非官方 FPS 依据", "videos": [v.video_id for v in picked]}
    if a.skip_official:
        doc["official"] = {"skipped": True, "videos": []}
    else:
        spec = a.solution or pick_cpu_solution()
        print(f"[A] 官方 runner 分段：{ [v.video_id for v in picked] }（CPU，{spec}）")
        doc["official"] = official_split([v.video_id for v in picked], OFFICIAL_OUT, spec)

    if a.skip_micro:
        doc["micro"] = []
        doc["budget"] = {"skipped": True}
    else:
        print(f"[B] 内部微基准：{ [v.video_id for v in picked] }，最多 {a.max_frames} 帧")
        doc["micro"] = []
        for v in picked:
            r = micro_split(v, a.max_frames)
            print(f"    {r['video_id']}: 推理 {r['inference_ms']} ms/帧，"
                  f"等价性={'OK' if r['equivalence']['ok'] else 'FAIL'}")
            doc["micro"].append(r)
        doc["budget"] = budget(doc["micro"])

    print_markdown(doc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
