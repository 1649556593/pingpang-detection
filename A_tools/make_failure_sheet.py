"""把"该报未报/误报"的落点做成可视化取证页：每帧局部放大图 + GT/预测标注。

═══════════════════════════════════════════════════════════════════════════════
它解决什么问题
═══════════════════════════════════════════════════════════════════════════════
`out/local_cpu/predictions.jsonl` 与 GT 一比，我们知道**哪个视频的第几帧该报未报**
（31 个 FN）和**多报在哪**（47 个 FP）。但"为什么没报"必须看图才能判断：
  · 球在那一帧检出来了吗？
  · 检出来的位置离真实落点多远？
  · 是"球根本没检出"还是"检出了但轨迹形状不形成局部极大"？

本工具把每个未命中落点所在的关键帧，**以落点为中心裁一块放大图**，并在图上标注：
    ── 绿框  = GT 落点（答案）
    ── 红点  = 模型检测到的球心（读坐标缓存，含 1 帧滞后补偿）
    ── 黄框  = 我们自己预测的落点（FP 才有）
再拼成一张"胶片条"（每帧一张，横排），一眼就能看出失败形态。

═══════════════════════════════════════════════════════════════════════════════
两种输出（都用，互补）
═══════════════════════════════════════════════════════════════════════════════
1. `sheet.html`：**一个自包含 HTML**，所有图以 base64 内嵌 ⇒ 双击就能看，
   不依赖服务器、不依赖外链。推荐用这个浏览。
2. `frames/*.jpg`：**每帧一张真实 JPEG**（文件名含视频/帧号/类型），
   可以直接丢给 PotPlayer / 格式工厂 / 微信发给队友。

═══════════════════════════════════════════════════════════════════════════════
用法
═══════════════════════════════════════════════════════════════════════════════
    # 生成全部 31 FN + 47 FP（推荐先只做 FN）
    .venv\\Scripts\\python -m A_tools.make_failure_sheet --kind fn

    # 只做某几个视频、每例画 ±2 帧
    .venv\\Scripts\\python -m A_tools.make_failure_sheet --kind fn --videos v000001,v000106 --span 2
"""

from __future__ import annotations

import argparse
import base64
import collections
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
PINGPANG = REPO / "pingpang"
PUBLIC = PINGPANG / "public_data"
CACHE_VAL = REPO / "A_tools" / "cache" / "pingpang_val"
UNMATCHED = REPO / "A_tools" / "out" / "unmatched.json"
OUT_ROOT = REPO / "A_tools" / "out" / "failure_sheet"

# 裁剪半径（原图像素）：以落点为中心画 (2R+1) 见方。300 够看清球与球台边线关系。
CROP_R = 300
SCALE = 1.6          # 放大倍数，便于肉眼看球


def decode_frame_at(container, stream, want: int, cache_rgb: bool = False):
    """解码到第 want 帧并返回 RGB。视频是 CFR，顺序解码即可（不做随机 seek，避免关键帧误差）。"""
    for fid, frame in enumerate(container.decode(stream)):
        if fid == want:
            return frame.to_ndarray(format="rgb24")
    return None


def load_cache(video_id: str, cache_dir: Path) -> dict[int, dict]:
    """读坐标缓存：{处理序号 fid: 记录}。注意缓存第 fid 条 = 真实第 fid-1 帧。"""
    for p in cache_dir.rglob(f"{video_id}.jsonl"):
        with p.open(encoding="utf-8") as f:
            f.readline()
            return {r["fid"]: r for r in (json.loads(l) for l in f if l.strip())}
    return {}


def draw_crop(rgb: np.ndarray, cx: float, cy: float, gt=None, pred=None,
             det=None, label: str = "", is_center: bool = False) -> np.ndarray:
    """裁 (2R+1) 见方并放大；在放大图上画 GT/预测/检测标注。"""
    h, w = rgb.shape[:2]
    x0 = int(max(0, min(w - 1, round(cx) - CROP_R)))
    y0 = int(max(0, min(h - 1, round(cy) - CROP_R)))
    x1 = int(max(0, min(w, round(cx) + CROP_R)))
    y1 = int(max(0, min(h, round(cy) + CROP_R)))
    crop = rgb[y0:y1, x0:x1].copy()
    crop = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)

    def to_crop(px, py):
        return (int((px - x0) * SCALE), int((py - y0) * SCALE))

    if gt is not None:
        gx, gy = to_crop(*gt)
        cv2.rectangle(crop, (gx - 26, gy - 26), (gx + 26, gy + 26), (0, 255, 0), 2)
        cv2.putText(crop, "GT", (gx - 24, gy - 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
    if pred is not None:
        px, py = to_crop(*pred)
        cv2.rectangle(crop, (px - 26, py - 26), (px + 26, py + 26), (0, 220, 255), 2)
        cv2.putText(crop, "PRED", (px - 26, py + 46), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 220, 255), 2)
    if det is not None:
        dx, dy = to_crop(*det)
        cv2.circle(crop, (dx, dy), 7, (0, 0, 255), -1)
        cv2.circle(crop, (dx, dy), 16, (0, 0, 255), 2)
    # 标签打好底再写，保证任何背景都看得清
    if label:
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(crop, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (255, 255, 255), 2)
    if is_center:
        cv2.rectangle(crop, (0, 0), (crop.shape[1] - 1, crop.shape[0] - 1),
                      (0, 255, 255), 3)
    return crop


def b64_jpeg(img_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def run(kind: str, only_videos: list[str] | None, span: int, out_root: Path) -> int:
    import av

    doc = json.loads(UNMATCHED.read_text(encoding="utf-8"))
    items = doc["fn"] if kind == "fn" else doc["fp"]
    if only_videos:
        items = [x for x in items if x["video_id"] in only_videos]
    if not items:
        print("没有匹配的记录")
        return 2

    man = {v["video_id"]: v for v in
           json.loads((PUBLIC / "manifest.json").read_text(encoding="utf-8"))["videos"]}
    out_root.mkdir(parents=True, exist_ok=True)
    frames_dir = out_root / "frames"
    frames_dir.mkdir(exist_ok=True)

    by_video = collections.defaultdict(list)
    for x in items:
        by_video[x["video_id"]].append(x)

    sections: list[str] = []
    summary: list[dict] = []          # 每例一行：用于 HTML 顶部速查表
    n_saved = 0
    for vid in sorted(by_video):
        meta = man[vid]
        path = PUBLIC / meta["path"]
        cache = load_cache(vid, CACHE_VAL)
        container = av.open(str(path))
        stream = container.streams.video[0]
        # 一次性解码整条视频到内存（1080p 短片 ≤ 221 帧，约 1.4 GB 峰值；逐条处理即释放）
        all_frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        container.close()

        print(f"{vid} [{meta['angle']}] {len(all_frames)} 帧，{len(by_video[vid])} 个待查")
        for it in sorted(by_video[vid], key=lambda z: z["frame"]):
            f = it["frame"]
            rows = []
            det_at, dist_at = None, None
            for d in range(-span, span + 1):
                fid = f + d
                if not (0 <= fid < len(all_frames)):
                    continue
                det = None
                rec = cache.get(fid + 1)      # 缓存第 fid+1 条 = 真实第 fid 帧
                if rec is not None and not rec.get("none"):
                    det = (rec["x"], rec["y"])
                # ⚠ 标签必须用 ASCII：cv2.putText 的 Hershey 字体画不了中文，
                # 直接写中文会全变成 "?"（第一版就踩了这个坑）。
                # 中文说明放在 HTML 侧（浏览器没问题）。
                lab = f"real frame {fid}" + ("  <== LANDING" if d == 0 else "")
                if det is not None:
                    lab += f"   det conf={rec['conf']:.3f}  ({det[0]:.0f},{det[1]:.0f})"
                else:
                    lab += "   det: NONE"
                if d == 0:
                    det_at = det
                    if det is not None:
                        dist_at = float(np.hypot(det[0] - it["x"], det[1] - it["y"]))
                crop = draw_crop(all_frames[fid], it["x"], it["y"],
                                 gt=(it["x"], it["y"]) if kind == "fn" else None,
                                 pred=(it["x"], it["y"]) if kind == "fp" else None,
                                 det=det, label=lab, is_center=(d == 0))
                rows.append(crop)
                fn_jpg = frames_dir / f"{vid}_f{fid:04d}_{kind}{'_CENTER' if d == 0 else ''}.jpg"
                cv2.imwrite(str(fn_jpg), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
                n_saved += 1
            # 横排拼接（高度对齐后 hstack）
            if not rows:
                continue
            hh = min(r.shape[0] for r in rows)
            strip = cv2.hconcat([r[:hh] for r in rows])
            title = (f"{vid} [{meta['angle']}] "
                     f"{'该报未报 (FN)' if kind == 'fn' else '误报 (FP)'} @ frame {f}   "
                     f"{'GT' if kind == 'fn' else 'PRED'}=({it['x']:.0f},{it['y']:.0f})   "
                     f"n_frames={it.get('n_frames','?')}")
            sections.append(
                f"<h2>{html.escape(title)}</h2>"
                f"<div class=strip><img src='data:image/jpeg;base64,{b64_jpeg(strip)}'></div>")
            if kind == "fn":
                if det_at is None:
                    diag = "NO_DETECT"
                elif dist_at is not None and dist_at > 50:
                    diag = "DET_FAR"
                else:
                    diag = "DET_OK"
                summary.append({"video_id": vid, "angle": meta["angle"], "frame": f,
                                "diag": diag,
                                "dist": None if dist_at is None else round(dist_at, 1),
                                "gt_x": it["x"], "gt_y": it["y"]})

# 顶部速查表：一眼看出每个 FN 的失败形态
    if kind == "fn" and summary:
        cnt = collections.Counter(s["diag"] for s in summary)
        rows_html = "".join(
            f"<tr><td>{s['video_id']}</td><td>{s['angle']}</td><td>{s['frame']}</td>"
            f"<td class={s['diag']}>{s['diag']}</td>"
            f"<td>{'' if s['dist'] is None else s['dist']}</td>"
            f"<td>({s['gt_x']:.0f},{s['gt_y']:.0f})</td></tr>"
            for s in sorted(summary, key=lambda z: (z["diag"], z["video_id"], z["frame"])))
        table = (
            "<h2>速查表（按失败形态排序）</h2>"
            f"<p><b>NO_DETECT</b> = 落点帧模型完全没输出球（{cnt.get('NO_DETECT',0)} 例）｜ "
            f"<b>DET_FAR</b> = 检出了但离 GT 落点 &gt;50px（{cnt.get('DET_FAR',0)} 例）｜ "
            f"<b>DET_OK</b> = 检出且位置正确 ⇒ 失败在触台规则（{cnt.get('DET_OK',0)} 例）</p>"
            "<table border=1 cellspacing=0 cellpadding=4>"
            "<tr><th>video</th><th>视角</th><th>帧</th><th>形态</th>"
            "<th>检出距GT(px)</th><th>GT坐标</th></tr>"
            f"{rows_html}</table>"
            "<style>td.NO_DETECT{{color:#ff6b6b;font-weight:bold}}"
            "td.DET_FAR{{color:#ffd93d;font-weight:bold}}"
            "td.DET_OK{{color:#6bff6b;font-weight:bold}}</style>")
    else:
        table = ""

    page = f"""<!doctype html><meta charset="utf-8">
<title>失败取证 · {kind}</title>
<style>
 body{{background:#141414;color:#eee;font:14px/1.5 Consolas,monospace;margin:16px}}
 h1{{color:#0ff}} h2{{color:#ff0;font-size:15px;margin:22px 0 6px}}
 .strip{{overflow-x:auto;border:1px solid #444;margin-bottom:10px}}
 .strip img{{display:block;max-width:none}}
 .legend span{{padding:2px 8px;margin-right:10px;border-radius:3px;color:#000}}
 table{{border-collapse:collapse;background:#1e1e1e}} th{{background:#333;color:#0ff}}
</style>
<h1>失败取证 · {'该报未报 (FN)' if kind=='fn' else '误报 (FP)'} · 共 {len(items)} 例</h1>
<p class=legend>
  <span style="background:#00ff00">绿框 = GT 落点（答案）</span>
  <span style="background:#00dcff">黄框 = 我们预测的落点</span>
  <span style="background:#ff0000">红点 = 模型检出的球心</span>
  <span style="background:#ffff00">黄边 = 落点所在帧</span>
</p>
{table}
<p>每张图横排 {(2*span+1)} 帧（落点帧 ±{span}）。左右滚动看图。
   原始单帧 JPEG 在 <code>frames/</code>（文件名含视频、帧号、类型），可直接在 PotPlayer 里逐帧看。</p>
{''.join(sections)}
"""
    (out_root / f"{kind}_sheet.html").write_text(page, encoding="utf-8")
    if summary:
        (out_root / f"{kind}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n失败形态统计：" + "  ".join(f"{k}={v}" for k, v in
                                        collections.Counter(s["diag"] for s in summary).items()))

    size_mb = sum(p.stat().st_size for p in frames_dir.glob("*.jpg")) / 1e6
    print(f"\n完成：{len(items)} 例 / {n_saved} 张单帧 JPEG（{size_mb:.1f} MB）")
    print(f"  HTML : {out_root / f'{kind}_sheet.html'}")
    print(f"  单帧 : {frames_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="失败落点可视化取证")
    ap.add_argument("--kind", choices=["fn", "fp"], default="fn")
    ap.add_argument("--videos", default=None, help="逗号分隔，只做这些视频")
    ap.add_argument("--span", type=int, default=3, help="落点帧前后各画几帧")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    only = [v.strip() for v in a.videos.split(",")] if a.videos else None
    out = Path(a.out) if a.out else OUT_ROOT / a.kind
    return run(a.kind, only, a.span, out)


if __name__ == "__main__":
    raise SystemExit(main())
