#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/pack_ablation_for_C.py —— 把 0° 消融的**逐组预测**打包给 C（他做 5 折留出用）。

C 在《触台落点检测_第二轮优化报告_2026-10-14》§5 第 1 条点名要：
  "发我 4 份逐组预测：A_audit/out/ablate/{base,env_off,dx_off,kink_5}/predictions.jsonl（有全 16 组更好）"

产物：
  A_audit/out/ablate/给C_0度消融预测/        （目录）
  A_audit/out/ablate/给C_0度消融预测.zip     （发给 C 的包）

用法：
  .venv\\Scripts\\python A_audit\\pack_ablation_for_C.py
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
AB = REPO / "A_audit" / "out" / "ablate"
PKG = AB / "给C_0度消融预测"
ZIP = AB / "给C_0度消融预测.zip"
DATASET = REPO / "A_audit" / "out" / "landing_all" / "dataset"

DESC = {
    "base": "0° 过滤全开（现状基线）",
    "env_off": "关掉 env（贴下包络判定）",
    "dx_off": "关掉 dx_max（球台投影带）",
    "kink_off": "0° 折变下限 7.5 → 0",
    "fold_off": "关掉 fold_gap_after",
    "vx_off": "关掉全局 reject_vx_reversal",
    "env_dx_off": "关 env + 关 dx",
    "all_off": "三条全关 ⇒ 整个后置过滤提前返回",
    "env_max2": "env 部分删：env_max 5.0 → 2.0",
    "env_mult6": "env 只对强拐折：env_kink_mult 3.0 → 6.0",
    "kink_5": "0° 折变下限 7.5 → 5.0",
    "kink_7": "0° 折变下限 7.5 → 7.0（本轮已采纳）",
    "kink_25": "0° 折变下限 7.5 → 2.5",
    "env_dx_kink5": "关 env + 关 dx + 折变下限 5.0（训练集最强）",
    "env_dx_kink25": "关 env + 关 dx + 折变下限 2.5",
    "env_dx_mult6": "env_max=2 且 env_kink_mult=6，另关 dx",
}


def main() -> int:
    arms = {}
    for d in sorted(AB.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        p = d / "predictions.jsonl"
        if not p.exists():
            continue
        s = d / "score.json"
        sc = json.loads(s.read_text(encoding="utf-8")) if s.exists() else {}
        a0 = (sc.get("by_angle") or {}).get("0度", {})
        arms[d.name] = {
            "n_rows": sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip()),
            "score75": sc.get("score_precision_75"),
            "a0": {k: a0.get(k) for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "desc": DESC.get(d.name, ""),
        }

    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)
    for name in arms:
        (PKG / name).mkdir()
        shutil.copy2(AB / name / "predictions.jsonl", PKG / name / "predictions.jsonl")
        if (AB / name / "score.json").exists():
            shutil.copy2(AB / name / "score.json", PKG / name / "score.json")
    shutil.copy2(DATASET / "landings_gt.jsonl", PKG / "landings_gt.jsonl")
    shutil.copy2(DATASET / "videos.csv", PKG / "videos.csv")
    (PKG / "_angle0_videos.txt").write_text(
        (REPO / "A_audit" / "out" / "_angle0_videos.txt").read_text(encoding="utf-8"),
        encoding="utf-8")
    for extra, src in (("C_0度消融报告.md", AB / "C_0度消融报告.md"),
                       ("ablation_summary.json", AB / "ablation_summary.json"),
                       ("重新计分_修正口径.md", AB / "重新计分_修正口径.md"),
                       ("rescore_summary.json", AB / "rescore_summary.json"),
                       ("val_report.json", AB / "val_report.json"),
                       ("val_grid.json", AB / "val_grid.json")):
        if src.exists():
            shutil.copy2(src, PKG / extra)
    # 缺口帧候选点（C §7-2 / §8-2）
    gap = REPO / "A_audit" / "out" / "gap_candidates"
    n_gap = 0
    for f in ("gap_points.jsonl", "gap_points.csv", "GAP_报告.md"):
        if (gap / f).exists():
            shutil.copy2(gap / f, PKG / f)
            n_gap += 1
    for p in sorted(gap.glob("gap_sheet_*.jpg")):
        shutil.copy2(p, PKG / p.name)
        n_gap += 1

    L = []
    A = L.append
    A("# 给 C：0° 消融的逐组预测（A 侧交付，2026-10-14）")
    A("")
    A("> 对应你报告 §5 第 1 条：「发我 4 份逐组预测 …… 有全 16 组更好」。")
    A("> 这里是**能跑出来的全部 16 组**（`kink_7_dx_off` 那组被中断了；你也说不用补跑）。")
    A("")
    A("## ⚠ 0. 口径更正 —— 你在 §4.1 / §7-5 指出的 bug，**已修**，本包的 score.json 是修正后的")
    A("")
    A("你完全抓对了：`A_tools.eval_detection.match_events()` 的配对**只比较 `frame_id` 与像素距离**")
    A("（`_pairs()` 里**没有 `video_id`**），而我的 `score_train_landings.py` 把**多条视频的点混在一起**")
    A("喂给它 ⇒ A 视频的预测会和 B 视频的 GT 配成对，**把 TP 抬高**。")
    A("")
    A("| | 旧（错） | 新（对） |")
    A("|---|---:|---:|")
    A("| 汇总 GT × `C_最新` 精度分 | 59.658 | **57.385** |")
    A("| 其中 0° | 172/35/151（F1 0.6491） | **151/56/172（F1 0.5698）** |")
    A("| 其中 45° F1 | 0.8295 | **0.8179** |")
    A("| 其中 90° F1 | 0.9077 | 0.9077（**没变**，所以你拿它交叉校验时会觉得两边一致）|")
    A("")
    A("修法：`block()` 改成**按视频分组求和**，`overall`/`by_angle`/`per_video` 三块口径一致。")
    A("修完的 16 组与你用原始数据独立复算的结果**逐行一致**（0° 全对上）。")
    A("**相对结论不变**（各组增益两边抵消），但绝对分数请以本包的 `score.json` 为准。")
    A("")
    A("## 1. 包里有什么")
    A("")
    A("| 路径 | 内容 |")
    A("|---|---|")
    A("| `<组名>/predictions.jsonl` | 该组在**全部 154 条训练视频**上的预测（官方 4 字段 `video_id/frame_id/x/y`） |")
    A("| `<组名>/score.json` | **修正口径后**的完整报告（含逐视频 TP/FP/FN）。⚠ 本包**不含**旧口径的 `score_旧口径.json`（旧口径数字是错的，只留在 A 本机 `out/ablate/`，未随包发放；修正前后对照见 §0） |")
    A("| `landings_gt.jsonl` | 人工 GT（805 点 / 151 条，官方 4 字段在最前 + 溯源字段） |")
    A("| `videos.csv` | 每条视频一行：点数、人工角度、是否核对、是否到末帧、官方球标注覆盖 |")
    A("| `_angle0_videos.txt` | 参与重跑的 **75 条 0° 视频**清单 |")
    A("| `重新计分_修正口径.md` | 全部重算结果（消融 16 组 + 各份 GT × 你三个版本） |")
    A("| `C_0度消融报告.md` / `ablation_summary.json` | 消融汇总 / 机器可读汇总 |")
    A("| `val_report.json` / `val_grid.json` | 可见验证集上的评测明细 / 四轴网格 |")
    A("| **`gap_points.jsonl` / `.csv`** | **缺口帧候选点**（你 §7-2 / §8-2 要的）：44 个「上游没候选」的 0° GT 点 + 三通道响应 |")
    A("| **`GAP_报告.md` / `gap_sheet_*.jpg`** | 缺口点汇总 + 5 张接触表（原帧 + GT + 三通道峰值位置） |")
    A("")
    A("## 2. ⚠ 用之前必须知道的三件事")
    A("")
    A("1. **每组只重跑了 0° 的 75 条视频**，45°/90° 的预测原样沿用基线 —— 因为")
    A("   `DEFAULT_CFG[\"filters\"][\"by_angle\"]` 里**只有 `\"0\"` 有规则**（`\"45\": {}`、`\"90\": {}`）。")
    A("   ⇒ 各组之间 **45°/90° 的行完全一样**，别当成「45/90 也做了消融」。")
    A("2. **这是「改配置重跑」，不是「改代码重跑」**：`pingpang/` 在我这边不可写，")
    A("   我用 `_wrapper/ablate_solution.py`（继承你的 Solution、导入时按环境变量改 `DEFAULT_CFG`）")
    A("   跑出来的；包装层跑 `base` 与不包装层**同分**（59.658 / 0° 172/35/151），")
    A("   全程 `bounce_detector.py` 的 sha1 未变。")
    A("3. **口径**：帧号 ±1 / 距离 ≤50px / 一对一 Hungarian（`A_tools.eval_detection.match_events`），")
    A("   与你 §3 的表一致；你自己交叉校验过 90° 完全一致（118/10/14 = 0.9077）。")
    A("")
    A("## 3. 各组在训练集 GT 上的成绩（0° 组 = 74 条 / 323 个 GT 点）")
    A("")
    A("| 组 | 改了什么 | 行数 | 0° TP | 0° FP | 0° FN | 0° P | 0° R | 0° F1 | 精度分 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, v in sorted(arms.items(), key=lambda kv: -(kv[1]["score75"] or 0)):
        a = v["a0"]
        fmt = lambda x, n=4: ("%.*f" % (n, x)) if isinstance(x, (int, float)) else "-"
        A(f"| `{name}` | {v['desc']} | {v['n_rows']} | {a.get('tp')} | {a.get('fp')} | "
          f"{a.get('fn')} | {fmt(a.get('precision'))} | {fmt(a.get('recall'))} | "
          f"{fmt(a.get('f1'))} | **{fmt(v.get('score75'), 3)}** |")
    A("")
    A("## 4. 关于 5 折留出的一点建议")
    A("")
    A("- **按 `group`（`train_<组>_<编号>` 的组号）分折，而不是按 video_id 随机分**：")
    A("  同一组的视频很可能出自同一场比赛/同一机位，随机分折会把「同源样本」同时放进训练折和")
    A("  留出折，留出分会被高估。按组分成 5 折更严格（25 个组，折间样本量会不太均匀，")
    A("  可以先按组大小贪心配平）。")
    A("- 15 条没到末帧的视频 GT 可能不全（`videos.csv` 的 `reached_end=False`），")
    A("  会让 FN 偏高、也让「删 env」看起来更划算 —— 建议做一次**只用在末帧的 137 条**上的对照。")
    A("- 训练集是模型见过的数据 ⇒ 折间数字仍然偏乐观；这条折的意义是**给 env 一个无偏的"
      " *相对* 判断**（留/删），不是绝对成绩。")
    A("")
    A("## 5. 我这边接下来能做的（对应你 §4 第 2 条 / §5 第 3 条）")
    A("")
    A("- **缺口帧的候选点**：0° **全量 75 条 / 323 点**里有 **44** 个「上游没候选」的真点")
    A("  （你当时引的 18 是**首批 50 条的 0° 子集 113 点**的 replay 口径；两个窗口不同，见 `A_audit/README.md` §5.6.2）。你指出 ch0/ch2 在漏检帧有 ")
    A("  0.80~0.95 响应 —— 我这边有热图缓存和候选生成工具，可以先出一份「缺口帧 + 三通道响应」")
    A("  的清单给你判断，**不直接当预测输出**。要做的话告诉我一声。")
    A("- 需要别的组、别的角度（45°/90°）的消融，也可以用同一套包装层跑，随时说。")
    A("")
    A("## 6. 复算命令（我这边）")
    A("")
    A("```powershell")
    A("$env:PYTHONPATH=\"A_audit\\out\\ablate\\_wrapper\"")
    A(".\\venv\\Scripts\\python A_audit\\ablate_c_angle0.py --arms <组名>   # 训练集重跑")
    A(".\\venv\\Scripts\\python A_audit\\report_c_angle0_ablation.py        # 重新汇总")
    A(".\\venv\\Scripts\\python A_audit\\pack_ablation_for_C.py            # 重新打包")
    A("```")
    (PKG / "README_给C.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    if ZIP.exists():
        ZIP.unlink()
    n_files = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(PKG.rglob("*")):
            if p.is_file():
                z.write(p, (Path("给C_0度消融预测") / p.relative_to(PKG)).as_posix())
                n_files += 1
    print(f"[pack] {len(arms)} 组：{', '.join(sorted(arms))}")
    print(f"[pack] 目录 -> {PKG}")
    print(f"[pack] zip  -> {ZIP}（{n_files} 个文件，{ZIP.stat().st_size / 1e6:.2f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
