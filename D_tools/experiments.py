"""实验对照表：一次实验 = 一行记录，字段够复现、够对照。

为什么需要它（团队文档 7.4 的"实验记录标准" + 4.5 的交付物）：
    "改了什么、为何这样改、用什么数据测、成绩是否改善、耗时是否增加" —— 这五问
    必须能落到一行可复算的记录上。手抄 Excel 迟早会漏 commit 或漏参数，
    所以这里让脚本直接从 predictions.jsonl 算指标、从 git 取 commit，人手只填结论。

两种用法：
    # ① 已经跑完、有预测文件 -> 直接算指标并追加一行
    .venv\\Scripts\\python -m D_tools.experiments --add ^
        --pred out\\mine\\baseline_cached\\predictions.jsonl ^
        --id baseline-v1 --module baseline --fps 7.0 --device "本地CPU ORT"

    # ② 没跑、想立刻试一组参数 -> 脚本用缓存跑一遍、评估、再追加
    .venv\\Scripts\\python -m D_tools.experiments --run ^
        --id exp-conf070 --module C --params "CONF_TH=0.70" ^
        --env PP_CONF_TH=0.70

    # ③ 打印成 Markdown 表格（贴进周报/PR）
    .venv\\Scripts\\python -m D_tools.experiments --list

产物：`D_tools/experiments.csv`（表头见 CSV_HEADER）。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CSV_PATH = Path(__file__).resolve().parent / "experiments.csv"
ARCHIVE = Path(__file__).resolve().parent / "experiments_history"
ONNX = REPO / "pingpang" / "participant" / "weights" / "ball.onnx"

CSV_HEADER = [
    "experiment_id", "date", "git_commit", "model", "changed_module", "params",
    "dataset", "f1_0", "f1_45", "f1_90", "f1_overall", "precision", "recall",
    "tp", "fp", "fn", "n_pred", "fps", "device", "notes",
]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO), capture_output=True, text=True, timeout=15)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def model_id() -> str:
    """权重名 + 前 8 位 md5，用于区分换过权重的实验。"""
    if not ONNX.exists():
        return "ball.onnx(missing)"
    import hashlib

    h = hashlib.md5()
    with open(ONNX, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"ball.onnx@{h.hexdigest()[:8]}"


def metrics(pred_path: Path) -> dict:
    """复用三视角分析的口径，保证表里的数字和报告里的同一个来源。"""
    from D_tools.angle_report import analyze

    doc = analyze(pred_path)
    t = doc["totals"]
    n_pred = sum(v["n_pred"] for v in doc["per_video"])
    tp, fp, fn = t["tp"], t["fp"], t["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "f1_0": round(doc["per_angle"]["0度"]["f1"], 4),
        "f1_45": round(doc["per_angle"]["45度"]["f1"], 4),
        "f1_90": round(doc["per_angle"]["90度"]["f1"], 4),
        "f1_overall": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "tp": tp, "fp": fp, "fn": fn, "n_pred": n_pred,
    }, doc


def append_row(row: dict) -> None:
    new = not CSV_PATH.exists()
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not new:
        # 每次写入前留一份带时间戳的备份，避免误覆盖
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        (ARCHIVE / f"experiments-{stamp}.csv").write_text(
            CSV_PATH.read_text(encoding="utf-8-sig"), encoding="utf-8")
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_HEADER})


def read_rows() -> list[dict]:
    if not CSV_PATH.exists():
        return []
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def print_markdown(rows: list[dict]) -> None:
    if not rows:
        print("（还没有记录）")
        return
    print("| 实验 | 日期 | commit | 模块 | 0° F1 | 45° F1 | 90° F1 | 总体 F1 | P | R | FPS | 设备 | 参数 | 结论 |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for r in rows:
        print(f"| {r['experiment_id']} | {r['date']} | `{r['git_commit']}` | {r['changed_module']} | "
              f"{r['f1_0']} | {r['f1_45']} | {r['f1_90']} | **{r['f1_overall']}** | "
              f"{r['precision']} | {r['recall']} | {r['fps']} | {r['device']} | "
              f"{r['params']} | {r['notes']} |")


def run_cached(exp_id: str, envs: list[str]) -> Path:
    """用缓存跑一遍（不跑模型），输出到 out/mine/<exp_id>/。"""
    out_dir = REPO / "out" / "mine" / exp_id
    cmd = [sys.executable, "run.py", "--input", "public_data",
           "--output", str(out_dir), "--solution", "participant.cache_solution:Solution",
           "--decoder", "cpu"]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    for kv in envs or []:
        k, _, v = kv.partition("=")
        env[k.strip()] = v.strip()
    print(f"[run] {' '.join(cmd[-6:])}  环境覆盖={envs or '无'}")
    proc = subprocess.run(cmd, cwd=str(REPO / "pingpang"), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (proc.stdout or "").strip().splitlines()[-3:]
    for line in tail:
        print("   ", line)
    if proc.returncode != 0:
        print(proc.stderr[-1500:])
        raise SystemExit(f"运行失败（退出码 {proc.returncode}）")
    pred = out_dir / "predictions.jsonl"
    if not pred.exists():
        raise SystemExit(f"没找到预测文件：{pred}")
    return pred


def main() -> int:
    ap = argparse.ArgumentParser(description="实验对照表")
    ap.add_argument("--add", action="store_true", help="用已有 --pred 追加一行")
    ap.add_argument("--run", action="store_true", help="用缓存跑一遍再追加一行")
    ap.add_argument("--list", action="store_true", help="打印 Markdown 表格")
    ap.add_argument("--pred", default=None, help="--add 用的 predictions.jsonl")
    ap.add_argument("--id", default=None, help="实验编号，如 baseline-v1")
    ap.add_argument("--module", default="-", help="变更模块：A/B/C/集成/D-tooling")
    ap.add_argument("--params", default="-", help="关键参数")
    ap.add_argument("--dataset", default="public_data (15 视频)",
                    help="数据集")
    ap.add_argument("--fps", default="-", help="FPS（本地数字须注明设备）")
    ap.add_argument("--device", default="本地 CPU", help="计时设备")
    ap.add_argument("--notes", default="-", help="结论/备注")
    ap.add_argument("--env", action="append", default=[],
                    help="--run 时的环境变量覆盖，可重复，如 --env PP_CONF_TH=0.70")
    a = ap.parse_args()

    if a.list:
        print_markdown(read_rows())
        return 0

    if not (a.add or a.run):
        ap.print_help()
        return 2

    if a.run:
        if not a.id:
            raise SystemExit("--run 需要 --id")
        pred = run_cached(a.id, a.env)
    else:
        if not a.pred:
            raise SystemExit("--add 需要 --pred")
        pred = Path(a.pred)
        if not pred.is_absolute():
            pred = REPO / pred
        if not pred.exists():
            raise SystemExit(f"预测文件不存在：{pred}")

    m, _doc = metrics(pred)
    row = {
        "experiment_id": a.id or pred.parent.name,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "git_commit": git_commit(),
        "model": model_id(),
        "changed_module": a.module,
        "params": a.params,
        "dataset": a.dataset,
        "fps": a.fps,
        "device": a.device,
        "notes": a.notes,
        **m,
    }
    append_row(row)
    print(f"\n已追加到 {CSV_PATH}\n")
    print_markdown([row])
    print("\n⚠ 表内为团队自测口径，非官方分数。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
