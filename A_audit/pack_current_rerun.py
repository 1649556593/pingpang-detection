# -*- coding: utf-8 -*-
"""A_audit/pack_current_rerun.py —— 把 2026-10-15 当前代码重跑结果并进 A 的交付包，并重建 zip。"""
import shutil, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "A_audit" / "out"
PKG = OUT / "A侧交付_触台落点_2026-10-14"
SMALL = OUT / "A侧交付_触台落点_2026-10-14_小包"
DEST = PKG / "07_当前代码重跑_20261015"
VAL = OUT / "_cur_val"
T0 = OUT / "_cur_ablate"
T4590 = OUT / "_cur_4590"

ARMS0 = ["base","cand16","env_dx_kink5","env_off","all_off","env_mult6","kink_5","env_max2","conf086","vx_off","fold_off","kink_off"]
ARMS4590 = ["base","c45_conf0","c45_cand12"]


def build(dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    for sub in ("训练集0度", "训练集45_90", "公开集反证", "_wrapper"):
        (dest / sub).mkdir(parents=True)
    shutil.copy2(REPO / "A_audit" / "训练集0度与4590消融_当前代码eb2335e_20261015.md",
                 dest / "训练集0度与4590消融_当前代码eb2335e_20261015.md")
    shutil.copy2(T0 / "ablation_current_summary.json", dest / "ablation_current_summary.json")
    shutil.copy2(REPO / "A_audit" / "out" / "_c_eb2335e_tree" / "pingpang" / "participant" / "ablate_solution.py",
                 dest / "_wrapper" / "ablate_solution.py")
    for a in ARMS0:
        (dest / "训练集0度" / a).mkdir()
        for f in ("predictions.jsonl", "score.json"):
            p = T0 / a / f
            if p.exists():
                shutil.copy2(p, dest / "训练集0度" / a / f)
        if (VAL / a / "eval.json").exists():
            (dest / "公开集反证" / a).mkdir()
            shutil.copy2(VAL / a / "eval.json", dest / "公开集反证" / a / "eval.json")
            if (VAL / a / "predictions.jsonl").exists():
                shutil.copy2(VAL / a / "predictions.jsonl", dest / "公开集反证" / a / "predictions.jsonl")
    for a in ARMS4590:
        (dest / "训练集45_90" / a).mkdir()
        for f in ("predictions.jsonl", "score.json"):
            p = T4590 / a / f
            if p.exists():
                shutil.copy2(p, dest / "训练集45_90" / a / f)
    readme = "\n".join([
        "# 07 当前代码重跑（2026-10-15，origin/feat/bounce @ eb2335e）",
        "",
        "> 补团队唯一空着的一格：**当前代码在训练集上的 0° 分数**；并给 45°/90° 补一次同口径消融。",
        "",
        "- 训练集0度/  ：12 组 0° 消融，每组 predictions.jsonl + score.json（75 条 / 323 点）",
        "- 训练集45_90/：base + 两组 45/90 消融（77 条 / 482 点）",
        "- 公开集反证/ ：对应 arm 在 15 条公开集上的 eval.json（+predictions.jsonl）",
        "- _wrapper/ablate_solution.py：只按 PP_ABLATE_ARM 改 DEFAULT_CFG 的包装层（C 源码未改）",
        "- 主报告：训练集0度与4590消融_当前代码eb2335e_20261015.md",
        "- 机器可读汇总：ablation_current_summary.json",
        "",
        "## 关键数字（当前代码）",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 训练集 0° baseline | **16.350 / 25**（F1 0.6540，189/66/134）|",
        "| 旧基线（对照） | 14.24 / 25（F1 0.5698，151/56/172）|",
        "| 公开集 baseline | 70.513 / 75（0° 19/0/2；总体 83/2/9）|",
        "| 候选阈值 5→16 | Δ训练 +2.343 / Δ公开 −3.238（断点 42.0%）|",
        "| 关 env | Δ训练 +2.202 / Δ公开 −1.800（断点 55.0%）|",
        "| 45/90 conf→0 | Δ训练 +0.083 / Δ公开 −0.621（断点 11.8%）|",
        "",
    ])
    (dest / "README.md").write_text(readme, encoding="utf-8")


def main() -> int:
    print("[pack] 构建 07_当前代码重跑_20261015 ...")
    build(DEST)
    build_small = SMALL / DEST.name
    if build_small.exists():
        shutil.rmtree(build_small)
    shutil.copytree(DEST, build_small)
    print("[pack] 小包同步完成")
    for src in (PKG, SMALL):
        z = src.with_name(src.name + ".zip")
        if z.exists():
            z.unlink()
        n = 0
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for p in sorted(src.rglob("*")):
                if p.is_file():
                    zf.write(p, (src.name / p.relative_to(src)).as_posix())
                    n += 1
        print("[pack] {} -> {} 文件，{:.2f} MB".format(z.name, n, z.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
