"""build_review_fn.py —— 第二轮判读队列生成器（FN 靶子专项）

用途（只生成"看哪些视频/帧"的队列数据，**不改判读程序**）：
    把 D 报告中"与检测相关的漏检靶子"（A 自己复算 = `NO_DETECT` 5 例 +
    对照用的 `LOCAL_MAX_BUT_NOT_EMITTED` 4 例）与第一轮遗留 4 例，合成一个新队列，
    写到 `A_audit/out/review_fn/`，用现成的 GUI 打开：

        .\\.venv\\Scripts\\python A_audit\\review_gui.py --dir A_audit\\out\\review_fn

为什么另开一个目录而不是覆盖第一轮：
    ① `review_gui.py` 的标签按 `id` 落在**同目录**的 `labels.jsonl`；另开目录 ⇒
       第二轮标签与第一轮互不污染，第一轮的 56 例（`human_review_findings.md` 的来源）
       仍可原样复算；
    ② GUI 本来就支持 `--dir`（第 798 行），所以**不需要改程序**。

数据来源（全部只读、零推理）：
    · `A_tools/out/fn_diag.json`  —— 31 个 FN 的归因（含 gt_frame / gt_xy）
    · `A_tools/cache/pingpang_val/public/<vid>.jsonl` —— 落点帧处的检测（判断"有没有检出"）
    · `pingpang/public_data/{manifest.json,gt_public.jsonl}` —— 视角与 GT 落点
    · `A_audit/out/review/items.jsonl` —— 第一轮队列（取出 4 个遗留例，原样搬运）
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import build_review as br          # 同目录：复用 detect_at / load_cache / PUBLIC / VAL_CACHE

REPO = Path(__file__).resolve().parent.parent
AUDIT_OUT = REPO / "A_audit" / "out"
ROUND1 = AUDIT_OUT / "review"
OUT = AUDIT_OUT / "review_fn"
FN_DIAG = REPO / "A_tools" / "out" / "fn_diag.json"

CAT_FN_NODET = ("FN_NO_DETECT", "落点帧处完全无检测（D 靶子 · 检测侧）")
CAT_FN_MAX = ("FN_MAX_NOT_EMITTED", "有局部极大但规则没报（对照 · 规则侧）")

GUESS = {
    "FN_NO_DETECT":
        "这一帧（真实落点帧）模型整段没有任何检测输出。请判："
        "①球到底在不在画面里（白线/台线/地板白图案重合？被谁挡住？太小太远？）"
        "②还是根本不该算（球未发出/出画/视频最前几帧预热）",
    "FN_MAX_NOT_EMITTED":
        "轨迹在 GT 附近存在局部极大但没被报出（对照例，属规则侧）。请判："
        "落点帧的球是否可见、位置对不对 ——用来验证「检测没问题、是规则没报」",
}


def angle_of(manifest: dict, vid: str) -> str | None:
    """从 manifest 的 path 里取视角目录名（如 videos/0度/xxx.mp4 -> 0度）。"""
    p = (manifest.get(vid) or {}).get("path") or ""
    parts = [q for q in p.replace("\\", "/").split("/") if q]
    for q in parts:
        if q.endswith("度"):
            return q
    return None


def main() -> int:
    for s in ("stdout", "stderr"):
        try:
            getattr(sys, s).reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    diag = json.loads(FN_DIAG.read_text(encoding="utf-8"))
    man = json.loads((br.PUBLIC / "manifest.json").read_text(encoding="utf-8"))
    manifest = {v["video_id"]: v for v in man["videos"]}
    old_items = [json.loads(l) for l in
                 (ROUND1 / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    old_lab = {json.loads(l)["id"] for l in
               (ROUND1 / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    OUT.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    next_id = 101                      # 新靶子用 0101+；遗留例保留原 id（标签不冲突）

    # ── 1. 新靶子：NO_DETECT 优先，再放 MAX_NOT_EMITTED 作对照 ─────────────
    order = [("NO_DETECT", CAT_FN_NODET), ("LOCAL_MAX_BUT_NOT_EMITTED", CAT_FN_MAX)]
    for cause, (cat, cat_zh) in order:
        for r in diag["rows"]:
            if r["cause"] != cause:
                continue
            vid, f = r["video_id"], int(r["gt_frame"])
            gx, gy = [float(v) for v in r["gt_xy"]]
            head, rows = br.load_cache(br.VAL_CACHE / f"{vid}.jsonl")
            det = br.detect_at(rows, f)           # 真实帧 f = 缓存第 f+1 行
            assert (det is None) == (cause == "NO_DETECT"), (vid, f, det)
            sid = f"{next_id:04d}"
            next_id += 1
            items.append({
                "cat": cat, "cat_zh": cat_zh,
                "id": sid, "video_id": vid, "frame": f,
                "angle": angle_of(manifest, vid),
                "auto_guess": GUESS[cat],
                "center": [gx, gy],                # ROI 对准 GT 落点
                "det": None if det is None else [round(det[0], 1), round(det[1], 1),
                                                 round(det[2], 4)],
                "row": {"video_id": vid, "frame": f, "cause": cause,
                        "gt_xy": [gx, gy],
                        "n_traj_pass_conf": r.get("n_traj_pass_conf"),
                        "local_max_at": r.get("local_max_at"),
                        "gate_fail": r.get("gate_fail")},
                "img_strip": None, "img_full": None, "img_full_boxes": None,
                "img_full_clean": None, "img_zoom": None, "img_zoom_boxes": None,
                "img_zoom_clean": None, "img_ball": None, "img_heat": None,
            })

    # ── 2. 第一轮遗留 4 例：原样搬运（图片路径指回第一轮目录作回退） ────────
    carry = [it for it in old_items if it["id"] not in old_lab]
    for it in carry:
        n = dict(it)
        for k in ("img_strip", "img_full", "img_full_boxes", "img_full_clean",
                  "img_zoom", "img_zoom_boxes", "img_zoom_clean", "img_ball", "img_heat"):
            if n.get(k):
                n[k] = "../review/" + n[k]
        items.append(n)

    # ── 3. 落盘 ───────────────────────────────────────────────────────────
    with (OUT / "items.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    shutil.copyfile(ROUND1 / "causes.json", OUT / "causes.json")

    with (OUT / "queue.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        import csv
        w = csv.writer(fh)
        w.writerow(["id", "类别", "视频", "帧", "视角", "自动初判", "原因代码(1-9/0)", "备注"])
        for it in items:
            w.writerow([it["id"], it["cat_zh"], it["video_id"], it["frame"],
                        it.get("angle") or "", it["auto_guess"], "", ""])

    print(f"写出 {OUT / 'items.jsonl'}：{len(items)} 例"
          f"（新靶子 {len(items) - len(carry)} + 遗留 {len(carry)}）")

    # ── 4. 自检：视频在位 + 帧号在界内 + 热图可读（判读前必须全绿） ─────────
    n_bad = 0
    print(f"  {'id':<5} {'类别':<20} {'视频':<10} {'帧':>5} {'视角':<5} "
          f"{'视频':<4} {'帧数':>5} {'界内':<4} {'本帧检测'}")
    for it in items:
        vid = it["video_id"]
        if vid.startswith("train_"):
            g, i = vid.split("_")[1], vid.split("_")[2]
            vpath = br.TRAIN_ROOT / "rallies_videos" / g / f"{i}.mp4"
            cpath = br.TRAIN_CACHE / g / f"{vid}.jsonl"
        else:
            vpath = br.PUBLIC / manifest[vid]["path"]
            cpath = br.VAL_CACHE / f"{vid}.jsonl"
        head, rows = br.load_cache(cpath)
        n = int(head.get("n_frames") or 0)
        ok_v, ok_f = vpath.exists(), 0 <= int(it["frame"]) < max(n, 1)
        if not (ok_v and ok_f):
            n_bad += 1
        d = it["det"]
        print(f"  {it['id']:<5} {it['cat']:<20} {vid:<10} {it['frame']:>5} "
              f"{str(it.get('angle') or '-'):<5} {'OK' if ok_v else '缺':<4} {n:>5} "
              f"{'是' if ok_f else '否':<4} "
              + ("无检出" if d is None else f"({d[0]:.0f},{d[1]:.0f}) conf={d[2]:.3f}"))
    print(f"自检：{len(items)} 例，问题 {n_bad} 个"
          + ("（全部可判读）" if n_bad == 0 else "（见上表）"))
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
