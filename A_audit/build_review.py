"""build_review.py —— 生成"人工判定素材包"（给成员 A / 队长用眼睛看的那一份）。

═══════════════════════════════════════════════════════════════════════════════
为什么要有它
═══════════════════════════════════════════════════════════════════════════════
`det_audit.py`（A1–A6）能自动算出**结构**：误检 416 个、漏检 873 帧、遮挡处漏检率
高 2.6 倍、误检只有 24% 落在台面……但有一件事机器判不了：
**那一帧画面上到底是什么东西让模型错了**（反光？桌线？球员手？第二个球？）。
所以本脚本把最值得看的那几十帧**渲染成带标注的图**，人只需要看图打一个数字。

═══════════════════════════════════════════════════════════════════════════════
每个样本输出 4 张图（同一 ROI，so 不会对错帧）
═══════════════════════════════════════════════════════════════════════════════
<id>_full.jpg   整帧（含全部标注：球GT绿框 / 人蓝框 / 台面青框 / 检测红点 / 预测黄框）
<id>_zoom.jpg   ROI 放大 3×（重点看红点落在什么上）
<id>_strip.jpg  该帧 ±3 帧连拍条（**每帧以那一帧自己的球点为中心**，见 strip_centers()）
<id>_heat.jpg   热图 ch1 叠加（**仅验证集有热图缓存**），看模型"看到"的峰在哪

用法：
    .venv\\Scripts\\python A_audit\\build_review.py --n-per-cat 6
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
TRAIN_ROOT = REPO / "pingpang" / "train_data"
TRAIN_CACHE = REPO / "A_tools" / "cache" / "pingpang_train"
VAL_CACHE = REPO / "A_tools" / "cache" / "pingpang_val" / "public"
HEAT_ROOT = REPO / "A_tools" / "cache" / "pingpang_heat" / "val"   # 兼容旧引用
PUBLIC = REPO / "pingpang" / "public_data"
AUDIT_JSON = REPO / "A_audit" / "out" / "det_audit.json"

sys.path.insert(0, str(REPO))
from A_tools.cache_heatmaps import find_heat   # noqa: E402  （统一解析 val/train 的缓存路径）

HEAT_SHAPE = (3, 288, 512)
HEAT_Q = 20000.0
HEAT_BYTES = int(np.prod(HEAT_SHAPE)) * 2

CROP_R = 170          # ROI 半径（原图像素）
ZOOM = 4.0            # zoom.jpg 放大倍数
FULL_W = 1280         # full.jpg 最大宽度
SPAN = 3              # strip.jpg 左右各几帧

# ═══════════════════════════════════════════════════════════════════════════
# 图层（2026-10-12 新增）：把"视图"从 3 档字符串改成**图层集合**
# ═══════════════════════════════════════════════════════════════════════════
# 用户反馈（原话）："视角你为什么会莫名其妙地把它改掉？我们之前按 V 改变视角，它是非常
# 灵活的 —— 你可以只看 GT，也可以看 GT 加上我们的检测，你还可以去掉裁判、运动员等的方框。"
# ⇒ 判读要看的是"到底是标注没标、还是模型画歪了"，所以每一类叠加都必须能**单独开关**。
#
# 兼容性：旧的三档 `all` / `boxes` / `clean` 的**逐像素语义保持不变**
# （`MODE_LAYERS` 就是它们原本的展开），所以 `build_review.py` 的预渲染图、
# `build_review_fill.py`、`fill_lab.py`、`fill_preview.py` 等调用方一字不改也不会变样。
LAYER_KEYS = ("gt", "model", "pred", "people", "table")
LAYER_ZH = {
    "gt":     "人工标注：GT 球(绿圈) + GT 落点(绿圈)",
    "model":  "我们的模型：检出球心(红圈)",
    "pred":   "我们的模型+规则：预测落点(黄框)",
    "people": "人工标注：球员 / 裁判框(蓝框)",
    "table":  "人工标注：球台框(青框)",
}
MODE_LAYERS = {
    "all":      ["gt", "model", "pred", "people", "table"],
    "gt_model": ["gt", "model"],
    "gt":       ["gt"],
    # ⚠ 唯一一处与旧实现的**有意差异**：旧 `boxes` 只把 `det` 清掉，`pred`（预测落点黄框）
    #   仍会被画出来，与它自己的文档"只标注"矛盾。现在按图层语义真的只画标注。
    #   已落盘的旧 `*_boxes.jpg` 不受影响（那是旧代码生成的），下次重建才生效。
    "boxes":    ["gt", "people", "table"],
    "clean":    [],
}
MODE_ORDER = ["all", "gt_model", "gt", "boxes", "clean"]
MODE_ZH = {
    "all":      "全部（标注 + 模型 + 预测 + 人框 + 台框）",
    "gt_model": "只看「人工标注 + 模型检出」",
    "gt":       "只看「人工标注」",
    "boxes":    "只看「人工标注（含人/台框）」",
    "clean":    "干净画面（无任何叠加）",
    "custom":   "自定义图层（勾选决定）",
}


def layers_for(mode: str = "all", layers=None) -> set:
    """把 `mode` 预设名或显式 `layers` 集合统一成图层集合。

    `layers` 给了就用它（GUI 的勾选状态），否则按 `mode` 查表；
    未知 mode 退回 `all`（与旧版"mode 不认识就按 all 画"一致）。
    """
    if layers is not None:
        return set(layers)
    return set(MODE_LAYERS.get(mode or "all", MODE_LAYERS["all"]))


def strip_centers(frames, get_pt, fallback):
    """连拍条**每帧自己的中心点**（用户 2026-10-12 反馈的缺陷修复）。

    ═══════════════════════════════════════════════════════════════════════════
    用户原话："你为什么会改左边下方的连续帧的情况？之前的连续帧一直在追着 GT，
    或者追着我们自己标定的点。现在你最下面能看到的连续帧，永远是窗口的同一个位置，
    但是球不在里面。"
    ═══════════════════════════════════════════════════════════════════════════
    真因：旧实现把 `it["center"]`（**锚点帧**的 ROI 中心）当成 ±3 帧**所有** tile 的中心，
    球在 6 帧里早就飞出去了 ⇒ 看到的就是"同一个窗口位置、里面没有球"。

    本函数是**纯函数**（不碰 tk/cv2 的显示逻辑），GUI 与离线自检 `check_strip_follows_ball.py`
    共用它，保证"屏幕上看到的"与"自检断言的"逐字一致。

    规则（按优先级）：
      ① 本帧有 GT 球心（训练集逐帧标注）→ 用它，tag=`GT`
      ② 否则本帧有模型检出 → 用它，tag=`DET`
      ③ 否则由**左右最近已知点线性插值** → tag=`插值`（只有单侧可用时 tag=`邻近`）
      ④ 一个已知点都没有 → `fallback`（锚点中心），tag=`锚点`
    返回 `{frame: (x, y, tag)}`，frames 内的每一帧都有值（不会缺项）。
    """
    frames = list(frames)
    known: dict[int, tuple[float, float, str]] = {}
    for f in frames:
        p = get_pt(f)
        if p is not None:
            known[f] = (float(p[0]), float(p[1]), str(p[2]) if len(p) > 2 else "?")
    out: dict[int, tuple[float, float, str]] = {}
    ks = sorted(known)
    for f in frames:
        if f in known:
            out[f] = known[f]
            continue
        left = [k for k in ks if k < f]
        right = [k for k in ks if k > f]
        if left and right:
            a, b = left[-1], right[0]
            t = (f - a) / float(b - a)
            out[f] = (known[a][0] + (known[b][0] - known[a][0]) * t,
                      known[a][1] + (known[b][1] - known[a][1]) * t, "插值")
        elif left or right:
            a = (left or right)[-1] if left else right[0]
            out[f] = (known[a][0], known[a][1], "邻近")
        else:
            out[f] = (float(fallback[0]), float(fallback[1]), "锚点")
    return out


def strip_concat(tiles, pts, pad_color=(20, 20, 20)):
    """把连拍条的 tile 拼成一条：**先按"球点所在的行"对齐，再横向拼**。

    ⚠ 为什么不能直接 `cv2.hconcat([s[:hh] for s in tiles])`（旧写法）：
    旧版 ±3 帧**共用一个中心** ⇒ 每格裁出来的高度**完全相同**，取最小高度等于取全高，
    切不到球。现在每格追**各自那一帧**的球点，靠近画面上下边缘的格子会被 `crop_rect`
    夹短 ⇒ 直接取最小高度就会**把球切掉**（尤其球在画面顶部/底部的发球段）。
    所以这里以"球点在格内的行"为基准，上下补黑边对齐：
      · 每一格的球点落在**同一条水平线**上 ⇒ 一眼看出球的运动方向（判读更省力）；
      · 任何一格的内容都不会被切掉。

    `pts[i]` = 第 i 格中球点的**格内坐标**（tile 坐标，含 `crop_zoom` 的 34px 标题条）。
    """
    py = [max(0, int(round(p[1]))) for p in pts]
    up = max(py) if py else 0
    down = max(t.shape[0] - p for t, p in zip(tiles, py)) if tiles else 0
    out = []
    for t, p in zip(tiles, py):
        top, bot = max(0, up - p), max(0, down - (t.shape[0] - p))
        if top or bot:
            t = cv2.copyMakeBorder(t, top, bot, 0, 0, cv2.BORDER_CONSTANT,
                                   value=pad_color)
        out.append(t)
    hh = min(t.shape[0] for t in out)
    return cv2.hconcat([t[:hh] for t in out])

# ── 原因代码表（GUI 直接读 causes.json，保证两边同源）───────────────────────
CAUSES = [
    ("1", "球可见但没检出（漏检）"),
    ("2", "检出了但位置明显偏（不是球心）"),
    ("3", "红点落在台面反光/亮斑上"),
    ("4", "红点落在桌线/球网/台面标记上"),
    ("5", "红点落在球员/球拍/身体上"),
    ("6", "红点落在背景（墙/地板/观众/其他物体）"),
    ("7", "球被球员/球拍/身体遮挡（漏检）"),
    ("8", "球出画面/不在镜头内（不算错）"),
    ("9", "球太小/太远/太模糊看不清（漏检）"),
    ("0", "其他或不确定（请在备注写一句）"),
]

# 类别 → (中文名, 自动初判提示, 选样优先级)
CATS = {
    "TR_FP_RUN":      ("训练集 · 连续多帧误检", "红点连续多帧锁在同一处；请判断锁在什么东西上", 1),
    "TR_FP_TABLE":    ("训练集 · 误检落在台面内", "疑似台面反光/亮斑/桌线；请确认到底是不是反光", 2),
    "TR_FP_PERSON":   ("训练集 · 误检紧贴球员", "红点离人框 ≤10px；很可能是球拍/手/衣服", 3),
    "TR_FP_ISOLATED": ("训练集 · 孤立单帧误检", "只错一帧，常是第二个球或瞬间相似物", 4),
    "TR_MISS_OCC":    ("训练集 · 遮挡处漏检", "球心落在人框内/紧贴人框而没检出", 5),
    "TR_MISS_SMALL":  ("训练集 · 小球漏检", "球 bbox <4px，远场小目标", 6),
    "TR_FAR_HIT":     ("训练集 · 检出但偏 >20px", "检出了但红点没落在球心上", 7),
    "VAL_FP_0":       ("验证集 0° · 误报落点", "0° 视角多报的落点（该视角最弱）", 8),
    "VAL_FN_0":       ("验证集 0° · 漏报落点", "0° 视角该报未报的落点", 9),
    "VAL_HIGH_HMEAN": ("验证集 · 背景响应偏高帧", "整帧热图响应高，看是不是反光/亮场", 10),
}


# ═══════════════════════════════════════════════════════════════════════════
# IO
# ═══════════════════════════════════════════════════════════════════════════
def load_cache(path: Path) -> tuple[dict, dict[int, dict]]:
    with path.open(encoding="utf-8") as fh:
        head = json.loads(fh.readline())
        rows = {}
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r["fid"]] = r
    return head, rows


def train_ann_for(vid: str) -> dict[int, dict]:
    p = TRAIN_ROOT / "annotations"
    parts = vid.split("_")          # train_00_001
    f = p / parts[1] / f"{parts[2]}.json"
    if not f.exists():
        return {}
    doc = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for fr in doc.get("frames", []):
        rec = {"ball": None, "people": [], "table": None}
        for a in fr.get("annotations", []):
            lab, boxes = a.get("label"), (a.get("bbox_xyxy") or [])
            if lab == "ball" and boxes:
                b = boxes[0]
                rec["ball"] = tuple(float(v) for v in b[:4])
            elif lab in ("player", "referee"):
                rec["people"] += [tuple(float(v) for v in b[:4]) for b in boxes]
            elif lab == "table" and boxes:
                rec["table"] = tuple(float(v) for v in boxes[0][:4])
        out[int(fr["frame_id"])] = rec
    return out


def detect_at(rows: dict[int, dict], frame: int):
    """真实帧 frame 的检测（缓存第 frame+1 行）。"""
    r = rows.get(frame + 1)
    if r is None or r.get("none"):
        return None
    return (r["x"], r["y"], r["conf"])


def heat_at(vid: str, frame: int, set_name: str = "val") -> np.ndarray | None:
    """读热图缓存 ch1（=真实帧 frame）。返回 288x512 float32 或 None。

    路径由 `cache_heatmaps.find_heat` 统一解析：val 平铺在 `pingpang_heat/val/`，
    train 按 group 分在 `pingpang_heat/train/<group>/`（2026-10-11 训练集加入）。
    训练集的 video_id 形如 `train_00_001`，与检测缓存命名一致。
    """
    hit = find_heat(vid, set_name)
    if hit is None:
        return None
    _jl, binp = hit
    off = (frame + 1) * HEAT_BYTES          # 第 fid 行 = 真实帧 fid-1
    try:
        with binp.open("rb") as fh:
            fh.seek(off)
            raw = fh.read(HEAT_BYTES)
    except OSError:
        return None
    if len(raw) < HEAT_BYTES:
        return None
    vol = np.frombuffer(raw, dtype=np.int16).reshape(HEAT_SHAPE)
    return vol[1].astype(np.float32) / HEAT_Q


# ═══════════════════════════════════════════════════════════════════════════
# 画图（cv2 的 Hershey 字体画不了中文，标签一律 ASCII）
# ═══════════════════════════════════════════════════════════════════════════
def draw_full(rgb: np.ndarray, *, ball=None, people=(), table=None,
              det=None, pred=None, gt_landing=None, label: str = "",
              mode: str = "all", layers=None) -> np.ndarray:
    """整帧绘制。`mode` 是预设名（all/gt_model/gt/boxes/clean），`layers` 给了就以它为准。

    图层（2026-10-12 起可单独开关，见 `LAYER_KEYS`）：
        gt=人工标注(GT球+落点)  model=模型检出(红圈)  pred=预测落点(黄框)
        people=球员/裁判蓝框    table=球台青框
    旧三档的逐像素行为完全不变（`MODE_LAYERS` 就是它们的展开）。
    """
    img = rgb.copy()
    L = layers_for(mode, layers)
    if "table" in L and table:
        cv2.rectangle(img, (int(table[0]), int(table[1])),
                      (int(table[2]), int(table[3])), (255, 255, 0), 2)
    if "people" in L:
        for b in people:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])),
                          (255, 120, 0), 2)
    if "gt" in L and ball:                     # 人工标注：绿圈
        bc = ((ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0)
        rp = max(ball[2] - ball[0], ball[3] - ball[1]) / 2.0 + 4.0
        draw_gt_marker(img, bc, 1.0, rp, "GT BALL (annotator)")
    if "gt" in L and gt_landing:               # 人工标注的落点：绿圈
        draw_gt_marker(img, gt_landing, 1.0, 14.0, "GT LANDING (annotator)")
    if "pred" in L and pred:                   # 我们的预测落点：黄框
        cv2.rectangle(img, (int(pred[0]) - 26, int(pred[1]) - 26),
                      (int(pred[0]) + 26, int(pred[1]) + 26), (0, 220, 255), 2)
        cv2.putText(img, "PRED LANDING (ours)", (int(pred[0]) - 26, int(pred[1]) + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
    if "model" in L and det:                   # 我们的模型输出：红圈
        draw_det_marker(img, det, 1.0, f"MODEL conf={det[2]:.3f}")
    if label:
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img, label, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (255, 255, 255), 2)
    return img


def crop_rect(cx: float, cy: float, w: int, h: int, r: int = CROP_R):
    x0 = int(max(0, min(w - 2, round(cx) - r)))
    y0 = int(max(0, min(h - 2, round(cy) - r)))
    x1 = int(max(x0 + 8, min(w, round(cx) + r)))
    y1 = int(max(y0 + 8, min(h, round(cy) + r)))
    return x0, y0, x1, y1


def draw_gt_marker(img: np.ndarray, xy, scale: float = 1.0, r_px: float = 6.0,
                   label: str = "", cross: bool = False) -> None:
    """**人工标注（GT）** 标记：绿色空心圈（可选细十字）。

    颜色约定（用来回答"这个圈到底是谁画的"）：
        绿圈 = **标注员画的**：训练集逐帧 ball bbox 中心 / 公开集的 GT 落点
        红圈 = **我们的模型输出**：`ball.onnx` 在本帧检出的球心
        黄框 = **我们的模型 + 落点规则**给出的预测落点
        蓝框/青框 = 标注员画的球员·裁判 / 球台
    """
    x, y = int(round(xy[0])), int(round(xy[1]))
    r = max(6, int(round(r_px * scale)))
    th = max(1, int(round(1.5 * scale)))
    for color, w in (((255, 255, 255), th + 2), ((0, 255, 0), th)):
        cv2.circle(img, (x, y), r, color, w, cv2.LINE_AA)
        if cross:
            g = max(3, int(round(4 * scale)))
            arm = r + max(6, int(round(9 * scale)))
            cv2.line(img, (x - arm, y), (x - g, y), color, w, cv2.LINE_AA)
            cv2.line(img, (x + g, y), (x + arm, y), color, w, cv2.LINE_AA)
            cv2.line(img, (x, y - arm), (x, y - g), color, w, cv2.LINE_AA)
            cv2.line(img, (x, y + g), (x, y + arm), color, w, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (x + r + 5, y - r - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, 0.62 * scale), (0, 255, 0), th + 1, cv2.LINE_AA)


def draw_det_marker(img: np.ndarray, xy, scale: float = 1.0, label: str = "") -> None:
    """**我们的模型输出**：红色空心环 + 四段短十字。

    关键：不留填充点、十字臂不在中心交汇 —— 否则会把小球整块盖住，人眼就
    "看不到球在哪"了（第一版是实心红点，被指出后改成本实现）。
    """
    x, y = int(round(xy[0])), int(round(xy[1]))
    r = max(6, int(round(9 * scale)))        # 空心环半径（比 GT 绿圈略大，便于同屏区分）
    gap = max(3, int(round(5 * scale)))      # 中心留空半径（球就露在这里）
    arm = max(9, int(round(17 * scale)))     # 十字臂外端
    th = max(1, int(round(1.4 * scale)))
    for color, w in (((255, 255, 255), th + 2), ((0, 0, 255), th)):
        cv2.circle(img, (x, y), r, color, w, cv2.LINE_AA)
        cv2.line(img, (x - arm, y), (x - gap, y), color, w, cv2.LINE_AA)
        cv2.line(img, (x + gap, y), (x + arm, y), color, w, cv2.LINE_AA)
        cv2.line(img, (x, y - arm), (x, y - gap), color, w, cv2.LINE_AA)
        cv2.line(img, (x, y + gap), (x, y + arm), color, w, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (x + r + 5, y + r + int(18 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 0.62 * scale), (0, 0, 255),
                    th + 1, cv2.LINE_AA)


def crop_zoom(rgb: np.ndarray, cx: float, cy: float, *, ball=None, people=(),
              table=None, det=None, pred=None, gt_landing=None, label: str = "",
              mode: str = "all", r: int = CROP_R, scale: float = ZOOM,
              layers=None) -> np.ndarray:
    """ROI 裁剪 + 放大。`mode`/`layers` 语义与 `draw_full` 完全一致（图层单独开关）。"""
    L = layers_for(mode, layers)             # 不在图层里的东西先清空，后面绘制逻辑一字不动
    if "gt" not in L:
        ball, gt_landing = None, None
    if "model" not in L:
        det = None
    if "pred" not in L:
        pred = None
    if "people" not in L:
        people = ()
    if "table" not in L:
        table = None
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = crop_rect(cx, cy, w, h, r)
    sub = rgb[y0:y1, x0:x1].copy()
    sub = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def T(p):
        return (int((p[0] - x0) * scale), int((p[1] - y0) * scale))

    if table:
        cv2.rectangle(sub, T((table[0], table[1])), T((table[2], table[3])),
                      (255, 255, 0), 2)
    for b in people:
        cv2.rectangle(sub, T((b[0], b[1])), T((b[2], b[3])), (255, 120, 0), 2)
    if ball:                                  # 人工标注：绿圈
        bc = ((ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0)
        rp = max(ball[2] - ball[0], ball[3] - ball[1]) / 2.0 + 3.0
        draw_gt_marker(sub, T(bc), scale, rp, "GT (annotator)")
    if gt_landing:
        draw_gt_marker(sub, T(gt_landing), scale, 12.0, "GT LANDING (annotator)")
    if pred:
        cv2.rectangle(sub, T((pred[0] - 20, pred[1] - 20)), T((pred[0] + 20, pred[1] + 20)),
                      (0, 220, 255), 2)
    if det:
        draw_det_marker(sub, T(det), scale)
        cv2.putText(sub, f"conf={det[2]:.3f}", (T(det)[0] + 28, T(det)[1] - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
        cv2.putText(sub, f"conf={det[2]:.3f}", (T(det)[0] + 28, T(det)[1] - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
    if label:
        cv2.rectangle(sub, (0, 0), (sub.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(sub, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (255, 255, 255), 2)
    return sub


def heat_norm(heat: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """把 ch1 原始热图变成"看得见峰、且不把背景噪声放大"的显示图。

    ═══════════════════════════════════════════════════════════════════════════
    为什么必须重做（2026-10-11 实测定位到的三个真因）
    ═══════════════════════════════════════════════════════════════════════════
    旧画法 = `clip(big / max(0.35, big.max()), 0, 1)` + `norm > 0.25` 上色：

      1. **阈值低到把背景噪声画成一片暖色**。该模型 ch1 的背景响应只有 4e-4 量级
         （`hmean` 实测 4.5e-4~1.1e-3），旧法把 0.25 的显示门槛对应到原始值 ≈0.22×hmax，
         而热点只占 ~19 个像素 ⇒ 整幅"看着都在发亮、真正的高斯峰反而糊在里面"。
      2. **峰本身就很小**：>0.7 的像素数中位只有 **19 个**（288×512 上）≈ 原图 5×4 px。
         用固定的 120px 半径去裁，峰只占一小撮 ⇒ 看起来就是"一条线/一个小点"。
      3. **裁剪半径不一致**：GUI 用 r=120 却把 scale 当 120 换算，预渲染图用 r=170。

    新做法：
      · 峰值即 1 归一化（`hmax` 就是官方置信度，见 A_detector_source_notes §4）；
      · 显示门槛按 hmax 自适应抬高（`>0.5·hmax` 才上色），背景 4e-4 永远落在门槛外；
      · `gamma=0.7` 让高斯峰的裙边可见，但不会把 1e-3 放大成暖色；
      · 峰小于 3×3 时给个最小半径，避免"只剩一个点"。
    返回 `(norm, 显示用 hmax, 高亮 mask)`。
    """
    hm = float(heat.max())
    lo = max(0.05, 0.5 * hm)          # 显示下限：一半峰高
    hi = max(hm, lo + 1e-6)
    norm = np.clip((heat - lo) / (hi - lo), 0, 1) ** 0.7
    return norm.astype(np.float32), hm, (heat > lo)


def _peak_xy(heat: np.ndarray, win: tuple[int, int, int, int] | None = None
             ) -> tuple[float, float, float]:
    """热图峰值位置与高度（热图坐标）。给了 `win=(x0,y0,x1,y1)`（热图坐标）就只在窗内找。

    为什么需要"窗内峰"：全局峰可能落在 ROI 之外（别处有更强响应），
    此时标全局峰会让人误以为"模型对 ROI 里的东西没响应"。判读关心的是"检出的那个点附近有没有峰"，
    所以两个都要能算（2026-10-11 实测到 `train_00_001 f83` 就是这种情况）。
    """
    sub = heat
    ox, oy = 0, 0
    if win is not None:
        x0, y0, x1, y1 = win
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(heat.shape[1], int(x1)), min(heat.shape[0], int(y1))
        if x1 > x0 and y1 > y0:
            sub = heat[y0:y1, x0:x1]
            ox, oy = x0, y0
    iy, ix = np.unravel_index(int(sub.argmax()), sub.shape)
    return float(ix + ox), float(iy + oy), float(sub[iy, ix])


def heat_norm_in(heat: np.ndarray, win: tuple[int, int, int, int]) -> tuple[np.ndarray, float, np.ndarray]:
    """按**窗内**峰做归一化：全局峰在 ROI 外时，若按全局归一化，ROI 内会全黑（看不出任何结构）。

    返回 `(norm, 窗内 hmax, mask)`；窗为空时退回全局归一化（避免全黑）。
    """
    _, _, hm_local = _peak_xy(heat, win)
    x0, y0, x1, y1 = win
    sub = heat[max(0, y0):y1, max(0, x0):x1]
    if sub.size == 0 or hm_local <= 1e-6:
        return heat_norm(heat)
    lo = max(0.05, 0.5 * hm_local)
    norm = np.zeros_like(heat, dtype=np.float32)
    norm[max(0, y0):y1, max(0, x0):x1] = np.clip((sub - lo) / max(hm_local - lo, 1e-6), 0, 1) ** 0.7
    return norm, hm_local, (norm > 0)


def _heat_zoom_panel(rgb: np.ndarray, full: np.ndarray, heat: np.ndarray,
                     cx: float, cy: float, r: int, scale: float,
                     label: str, *, n_hot: int, det=None,
                     peak: tuple[float, float] | None = None,
                     hot_lo: float = 0.05) -> np.ndarray:
    """左：ROI 热图放大（带峰圈 + 检测点）｜右：峰特写 x4（看得清峰的形状）。

    `n_hot` 由调用方按**同一口径**算好传进来（避免两处用不同阈值、图上数字对不上）。
    `peak` 是画圈用的峰（可以是 ROI 内局部峰）；`hot_lo` 是 hot 的定义阈值（写进图例）。
    """
    h, w = rgb.shape[:2]
    H, W = heat.shape
    px, py = (peak if peak is not None else _peak_xy(heat)[:2])
    sx, sy = px * w / W, py * h / H

    x0, y0, x1, y1 = crop_rect(cx, cy, w, h, r)
    sub = cv2.resize(full[y0:y1, x0:x1], None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST)
    rr = max(6, int(scale * 2.2))
    ccx, ccy = int((sx - x0) * scale), int((sy - y0) * scale)
    peak_in = 0 <= ccx < sub.shape[1] and 0 <= ccy < sub.shape[0]
    if peak_in:                       # 峰不在 ROI 时别画到画外去
        cv2.circle(sub, (ccx, ccy), rr, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(sub, (ccx, ccy), (255, 255, 255), cv2.MARKER_CROSS, rr * 2, 1,
                       cv2.LINE_AA)
    if det is not None:
        dx = int((det[0] - x0) * scale)
        dy = int((det[1] - y0) * scale)
        if 0 <= dx < sub.shape[1] and 0 <= dy < sub.shape[0]:
            cv2.drawMarker(sub, (dx, dy), (0, 0, 255), cv2.MARKER_TILTED_CROSS,
                           max(8, rr), 2, cv2.LINE_AA)

    # 峰特写：只包住峰周围一小块（原图上约 3.75×40 ≈ 150px），最近邻放大 4 倍
    hr = 40
    px0, py0, px1, py1 = crop_rect(sx, sy, w, h, hr)
    close = cv2.resize(full[py0:py1, px0:px1], None, fx=4, fy=4,
                       interpolation=cv2.INTER_NEAREST)
    cv2.circle(close, (int((sx - px0) * 4), int((sy - py0) * 4)), 8, (255, 255, 255), 2,
               cv2.LINE_AA)

    def bar(width: int, text: str) -> np.ndarray:
        b = np.zeros((26, width, 3), np.uint8)
        cv2.putText(b, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return b

    # 两个子图**等高**：先在各自 bar 下方补白到相同高度，再拼 bar ⇒ 白条落在底部，
    # 不会出现"左图下半截全黑"的错觉（第一版就是先 concat bar 再比较高度，结果错位）。
    bar_h = 26
    target = max(sub.shape[0], close.shape[0]) + bar_h
    if sub.shape[0] + bar_h < target:
        sub = cv2.vconcat([sub, np.zeros((target - bar_h - sub.shape[0], sub.shape[1], 3),
                                         np.uint8)])
    if close.shape[0] + bar_h < target:
        close = cv2.vconcat([close, np.zeros((target - bar_h - close.shape[0],
                                              close.shape[1], 3), np.uint8)])
    sub = cv2.vconcat([bar(sub.shape[1], f"ROI x{scale:g}  {label}"), sub])
    close = cv2.vconcat([bar(close.shape[1], "PEAK x4 (annotated)"), close])
    panel = cv2.hconcat([sub, close])
    return _heat_legend(panel, float(heat.max()), n_hot, sx, sy, peak_in,
                        f">{hot_lo:.3f}", global_hm=float(heat.max()),
                        mismatch=bool(heat.max() >= 0.5 and n_hot == 0
                                      and peak_in))


def _heat_legend(panel: np.ndarray, hm: float, n_hot: int, sx: float, sy: float,
                 peak_in: bool, hot_def: str, *, global_hm: float | None = None,
                 mismatch: bool = False,
                 extra: list[str] | None = None) -> np.ndarray:
    """在 panel **底部**加一条资讯带（不遮画面）。

    为什么必须有：单看画面分不清"这是峰还是背景"。实测该模型 ch1 的**背景只有
    4e-4~1e-3**，而 >0.7 的峰中位只有 **19 个热图像素**（288×512）≈ 原图 5×4 px；
    不把数字（含"hot 是按什么阈值算的"）写出来，看图的人只会觉得"一片蓝/一条线"。
    """
    line = (f"hmax={hm:.3f}   hot_px({hot_def})={n_hot}   peak=({sx:.0f},{sy:.0f})"
            + ("" if peak_in else "   [peak OUTSIDE roi box]"))
    if global_hm is not None and abs(global_hm - hm) > 1e-4:
        line += f"   global_max={global_hm:.3f}"
    lines = list(extra) if extra else [line]
    if mismatch:
        lines.append("WEAK ROI RESPONSE: the strongest peak is OUTSIDE this ROI"
                     " -- check the FULL frame panel where the model actually fired")
    bw = panel.shape[1]
    bh = 30 * len(lines) + 8
    bar = np.zeros((bh, bw, 3), np.uint8)
    for i, s in enumerate(lines):
        col = (120, 255, 120) if (n_hot and i == 0) else (
            (0, 200, 255) if mismatch else (170, 170, 170))
        cv2.putText(bar, s, (8, 24 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    col, 1, cv2.LINE_AA)
    return cv2.vconcat([panel, bar])


def heat_panel(rgb: np.ndarray, heat: np.ndarray, cx: float, cy: float, *,
               box: tuple[int, int] | None = None, r: int = CROP_R,
               scale: float = ZOOM, label: str = "", det=None):
    """热图 panel。`box=(w,h)` 给了就自动选"并排整帧+ROI"还是"ROI+峰特写"以适配显示区。

    返回 `(panel, full_overlay)`；`full_overlay` 是整帧叠加图（带资讯条与 ROI 白框）。
    为什么要自适应：GUI 的热图区在高窗口下是**矮宽**的，硬塞并排双图会被缩得太小、看不清峰。
    `det` 给检测点就画红叉（判断"红点是不是落在峰上"）。
    """
    h, w = rgb.shape[:2]
    H, W = heat.shape

    x0, y0, x1, y1 = crop_rect(cx, cy, w, h, r)
    # ROI 对应的**热图**窗口（+余量），用来找"窗内局部峰"与做窗内归一化
    hx0, hy0 = int(x0 * W / w) - 2, int(y0 * H / h) - 2
    hx1, hy1 = int(x1 * W / w) + 2, int(y1 * H / h) + 2
    win = (max(0, hx0), max(0, hy0), min(W, hx1), min(H, hy1))

    global_px, global_py, global_hm = _peak_xy(heat)
    local_px, local_py, local_hm = _peak_xy(heat, win)
    # 判读关心的是"检出点附近有没有峰"：全局峰可能在 ROI 之外（别处响应更强），
    # 那种情况下按全局归一化会让 ROI 内**几乎全黑**、看不出任何结构。
    global_outside = not (win[0] <= global_px < win[2] and win[1] <= global_py < win[3])
    if global_outside and local_hm > 1e-6:
        big_n, hm, hot = heat_norm_in(heat, win)
        px, py = local_px, local_py
        peak_note = f"  [global peak {global_hm:.3f} outside roi -> showing roi-local peak]"
    else:
        big_n, hm, hot = heat_norm(heat)
        px, py = global_px, global_py
        peak_note = ""

    big = cv2.resize(big_n, (w, h), interpolation=cv2.INTER_LINEAR)
    col = cv2.applyColorMap((np.clip(big, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    full = cv2.addWeighted(rgb, 0.62, col, 0.38, 0)
    hot_big = cv2.resize(hot.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    full[hot_big] = cv2.addWeighted(rgb, 0.30, col, 0.70, 0)[hot_big]
    cv2.rectangle(full, (x0, y0), (x1, y1), (255, 255, 255), 2)

    n_hot = int(hot.sum())            # 与图上 mask **同一口径**
    lo = max(0.05, 0.5 * hm)          # = 本次归一化用的显示下限
    sx, sy = px * w / W, py * h / H
    gsx, gsy = global_px * w / W, global_py * h / H
    # 护栏（2026-10-11 实测标定，不是猜）：
    #   · 对齐**确认正确** —— 取每条视频 conf 最高帧、以检测点为 ROI 中心，6/6 视频的
    #     `roi_hmax == glob_hmax` 且全局峰都落在 ROI 内；
    #   · 所以"ROI 内没峰、全局却有强峰"是**真信号**：模型对 ROI 里这个点响应很弱，
    #     别处（如地板/挡板图案）反而更强 ⇒ 这类帧值得判读时单独记一笔。
    weak = bool(global_hm >= 0.5 and hm < 0.5 * global_hm)
    info = f"hmax={hm:.3f}  hot_px={n_hot}  peak=({sx:.0f},{sy:.0f})"
    if det is not None:
        # 检测点与峰的距离：这是回答"红点为什么在这"的关键数字
        info += f"  det=({det[0]:.0f},{det[1]:.0f}) d={np.hypot(det[0]-sx, det[1]-sy):.0f}px"
    if weak:
        info += f"  global=({gsx:.0f},{gsy:.0f}) {global_hm:.3f}"
    info += peak_note

    use_zoom = False
    if box is not None:
        bw, bh = box
        # 并排整帧图的高宽比 ≈ 9/16 + 资讯条；高度不够就退化成"ROI + 峰特写"
        full_ratio = 0.62
        use_zoom = bh < full_ratio * bw * 0.8
        # 反推放大倍数，让 panel 宽度 ≈ 请求宽度（否则 GUI 里会被缩成看不清的小图）
        if use_zoom:
            scale = max(2.0, (bw * 0.62 - 2 * 40 * 4) / (2.0 * r))
        else:
            scale = max(2.0, (bw - 60) / (2.0 * r))

    if use_zoom:
        panel = _heat_zoom_panel(rgb, full, heat, cx, cy, r, scale, label or "HEAT ch1",
                                 n_hot=n_hot, det=det, peak=(px, py), hot_lo=lo)
    else:
        sub = cv2.resize(full[y0:y1, x0:x1], None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_NEAREST)
        rr = max(6, int(scale * 2.2))
        ccx, ccy = int((sx - x0) * scale), int((sy - y0) * scale)
        peak_in = 0 <= ccx < sub.shape[1] and 0 <= ccy < sub.shape[0]
        if peak_in:
            cv2.circle(sub, (ccx, ccy), rr, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(sub, (ccx, ccy), (255, 255, 255), cv2.MARKER_CROSS, rr * 2, 1,
                           cv2.LINE_AA)
        bar_h = 48
        bar = np.zeros((bar_h, sub.shape[1], 3), np.uint8)          # 深底浅字，避免看不清
        cv2.putText(bar, label or "HEATMAP ch1", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, info, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (120, 255, 120) if n_hot else (170, 170, 170), 1, cv2.LINE_AA)
        sub = cv2.vconcat([bar, sub])
        fb = np.zeros((64, full.shape[1], 3), np.uint8)
        cv2.putText(fb, "FULL FRAME", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(fb, info, (10, 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (120, 255, 120) if n_hot else (170, 170, 170), 1, cv2.LINE_AA)
        full_info = cv2.vconcat([fb, full])
        # 让整帧按**高度**吃满面板（旧版按宽度缩放 ⇒ 2160 高的 ROI 面板旁边留下大片空黑）
        avail_h = sub.shape[0] - fb.shape[0]
        sc = avail_h / full.shape[0]
        fw, fh2 = max(1, int(full.shape[1] * sc)), max(1, int(full.shape[0] * sc))
        if fw > sub.shape[1] * 1.6:                   # 太宽就把宽度压到约 3/4
            fw = int(sub.shape[1] * 0.75)
            fh2 = max(1, int(full.shape[0] * fw / full.shape[1]))
        fs = cv2.resize(full, (fw, fh2), interpolation=cv2.INTER_AREA)
        # 资讯条宽度必须跟缩放后的整帧一致，否则 vconcat 断言失败
        fb2 = np.zeros((fb.shape[0], fw, 3), np.uint8)
        cv2.putText(fb2, "FULL FRAME", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(fb2, info, (10, 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (120, 255, 120) if n_hot else (170, 170, 170), 1, cv2.LINE_AA)
        fs = cv2.vconcat([fb2, fs])
        hh = max(fs.shape[0], sub.shape[0])
        if hh > fs.shape[0]:                          # 深色补白，与资讯条同色系
            fs = cv2.vconcat([fs, np.zeros((hh - fs.shape[0], fs.shape[1], 3), np.uint8)])
        if hh > sub.shape[0]:
            sub = cv2.vconcat([sub, np.zeros((hh - sub.shape[0], sub.shape[1], 3), np.uint8)])
        tw = sub.shape[1]
        if fs.shape[1] < tw:                          # 左图比右图窄就补深色
            fs = cv2.hconcat([fs, np.zeros((fs.shape[0], tw - fs.shape[1], 3), np.uint8)])
        panel = cv2.hconcat([fs, sub])
        cv2.line(panel, (fs.shape[1], 0), (fs.shape[1], hh), (90, 90, 90), 2)
        panel = _heat_legend(panel, hm, n_hot, sx, sy, peak_in, f">{lo:.3f}",
                             global_hm=global_hm, mismatch=weak)
    return panel, full


# ═══════════════════════════════════════════════════════════════════════════
# 2026-10-12 新增：**以"关注点"为中心**的热图面板（heat_panel_poi）
#
# 为什么必须另写一个（用户实测反馈，三个真因）：
#   ① 旧 heat_panel 以**全局最强峰**为展示中心。补点/漏检帧的球只有 0.5~0.7 的响应，
#      而全局峰常落在桌线/边缘上（条状）⇒ 面板上"就是一条线"，看起来像缓存坏了。
#   ② 旧面板拼出来是 ~1000×706（宽高比 1.42），GUI 显示框是 373×156（2.39）
#      ⇒ `Image.thumbnail` 按高度缩到 **22%**，整块热图被压成一条细带。
#      新面板**按显示框的宽高比出图**，保证 1:1 显示、不再被压扁。
#   ③ 图上没有"我们补的那个点"。新面板同时画：
#      绿圈=GT（关注点）｜橙圈=合成补点｜红叉=模型检出｜白圈=关注点邻域的热图峰。
# ═══════════════════════════════════════════════════════════════════════════
POI_R = 40.0      # "关注点邻域"半径（原图像素）：归一化与找局部峰都用它
PK_R = 34.0       # 峰特写裁剪半径（原图像素）


def _heat_overlay(rgb: np.ndarray, norm: np.ndarray, hot: np.ndarray, *,
                  spot=None, spot_r: float = 22.0,
                  blob_mask: np.ndarray | None = None) -> np.ndarray:
    """把归一化热图叠到原帧上；`spot` 给了就**只在关注点周围加浓**。

    ⚠ 2026-10-12 第二次修（用户第二次反馈"热图仍然是一条线"）：
    旧实现把"超过显示下限"的像素**整幅加浓**。而模型对**桌线/球网**这类条状目标也有
    0.3~0.5 的响应，常常超过显示下限 ⇒ 整幅图里最先跳出来的是那条桌线，球反而被淹没。
    现在两层：
      · **背景层**：全图淡显（0.28 alpha）——只回答"模型在画面哪儿有响应"；
      · **聚光层**：只在关注点 ±spot_r 内加浓（0.70 alpha）——判读真正要看的那一小块；
      · **轮廓**：`blob_mask`（= 关注点响应 >50% 的那块）用白线勾出来
        ⇒ "圆点状(球) / 条状(桌线)"一眼可辨，配合资讯条里的长宽比数字。
    """
    h, w = rgb.shape[:2]
    big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)
    col = cv2.applyColorMap((np.clip(big, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(rgb, 0.72, col, 0.28, 0)
    hb = cv2.resize(hot.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    ring = None
    if spot is not None:
        ring = np.zeros((h, w), np.uint8)
        cv2.circle(ring, (int(round(spot[0])), int(round(spot[1]))), int(spot_r), 1, -1)
        hb = hb & (ring > 0)
    strong = cv2.addWeighted(rgb, 0.30, col, 0.70, 0)
    out[hb] = strong[hb]
    if spot is not None and blob_mask is not None:
        bm = cv2.resize(blob_mask.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST) > 0
        if ring is not None:
            bm = bm & (ring > 0)
        cnts, _ = cv2.findContours(bm.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (int(round(spot[0])), int(round(spot[1]))), int(spot_r),
                   (190, 190, 190), 1, cv2.LINE_AA)
    return out


def _mark_on_tile(img: np.ndarray, scale: float, x0: float, y0: float, *,
                  poi=None, fill=None, det=None, peak=None) -> int:
    """在（已放大的）tile 上画四个标记；点跑到框外就画**箭头 + 距离**，绝不静默消失。

    颜色（与主画面完全一致）：
      白圈 = 关注点邻域的热图峰 ｜ 绿圈 = GT 球心（人工标注）｜
      **橙圈 = 我们合成补出来的点** ｜ 红叉 = 模型检出
    返回实际画上去的标记数（供自检断言）。
    """
    H, W = img.shape[:2]
    n = 0

    def px(p):
        return int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale))

    def inb(x, y, m=10):
        return -m <= x < W + m and -m <= y < H + m

    def arrow_to(p, text, color):
        x, y = px(p)
        ccx, ccy = W / 2.0, H / 2.0
        dx, dy = x - ccx, y - ccy
        if dx == 0 and dy == 0:
            return 0
        k = min((W / 2.0 - 16) / abs(dx) if dx else 1e9,
                (H / 2.0 - 16) / abs(dy) if dy else 1e9)
        ex, ey = int(ccx + dx * k), int(ccy + dy * k)
        cv2.arrowedLine(img, (int(ccx), int(ccy)), (ex, ey), color,
                        max(2, int(scale * 1.1)), cv2.LINE_AA, tipLength=0.16)
        tx = min(max(2, ex - 86), max(2, W - 104))
        ty = min(max(16, ey - 8), H - 8)
        cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.42, 0.52 * min(scale, 2.2)), color,
                    max(1, int(scale * 0.7)), cv2.LINE_AA)
        return 1

    if peak is not None:
        x, y = px(peak)
        if inb(x, y):
            rr = max(6, int(scale * 2.2))
            cv2.circle(img, (x, y), rr, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, rr * 2, 1,
                           cv2.LINE_AA)
            n += 1
    if det is not None:
        x, y = px(det)
        if inb(x, y):
            rr = max(8, int(scale * 3.0))
            cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, rr,
                           max(2, int(scale * 0.9)), cv2.LINE_AA)
            n += 1
        elif peak is not None:
            n += arrow_to(det, "DET ->", (0, 0, 255))
    if poi is not None and fill is not None:
        # 先连线，再画圈：一眼看出"补点离真实球心有多远"
        xa, ya = px(poi)
        xb, yb = px(fill)
        if inb(xa, ya) or inb(xb, yb):
            cv2.line(img, (xa, ya), (xb, yb), (0, 140, 255),
                     max(1, int(scale * 0.9)), cv2.LINE_AA)
    if poi is not None:
        x, y = px(poi)
        if inb(x, y):
            rr = max(9, int(scale * 3.4))
            th = max(2, int(round(1.5 * scale)))
            cv2.circle(img, (x, y), rr + 2, (255, 255, 255), th, cv2.LINE_AA)
            cv2.circle(img, (x, y), rr, (0, 255, 0), th, cv2.LINE_AA)
            cv2.putText(img, "GT", (x + rr + 4, max(14, y - rr - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.45, 0.55 * scale),
                        (0, 255, 0), th, cv2.LINE_AA)
            n += 1
    if fill is not None:
        x, y = px(fill)
        th = max(2, int(round(1.6 * scale)))
        if inb(x, y):
            rr = max(10, int(scale * 3.8))
            cv2.circle(img, (x, y), rr + 2, (255, 255, 255), th, cv2.LINE_AA)
            cv2.circle(img, (x, y), rr, (0, 140, 255), th, cv2.LINE_AA)
            cv2.drawMarker(img, (x, y), (0, 140, 255), cv2.MARKER_TILTED_CROSS,
                           rr * 2, th, cv2.LINE_AA)
            cv2.putText(img, "FILL", (x + rr + 4, min(H - 6, y + rr + int(14 * scale))),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.45, 0.55 * scale),
                        (0, 140, 255), th, cv2.LINE_AA)
            n += 1
        elif poi is not None:
            d = float(np.hypot(fill[0] - poi[0], fill[1] - poi[1]))
            n += arrow_to(fill, f"FILL {d:.0f}px ->", (0, 140, 255))
    return n


def heat_vol_at(vid: str, frame: int, set_name: str = "val"):
    """读热图缓存**整帧三通道**（3,288,512）float32；缺缓存返回 None。

    为什么要三通道：官方解码只用 ch1（3 帧栈的中间帧 = 真实帧 f），但实测
    `A_audit/heat_probe.py` 显示 **漏检帧上球在 ch0/ch2 里是 0.84~0.86 的圆点、
    在 ch1 里只有 0.38~0.53**（12/12 都是"ch1 最弱"）⇒ 判读时把三个通道的数字都列出来，
    才能区分"球看不见"和"球在别的通道上"。
    """
    hit = find_heat(vid, set_name)
    if hit is None:
        return None
    _jl, binp = hit
    off = (frame + 1) * HEAT_BYTES
    try:
        with binp.open("rb") as fh:
            fh.seek(off)
            raw = fh.read(HEAT_BYTES)
    except OSError:
        return None
    if len(raw) < HEAT_BYTES:
        return None
    vol = np.frombuffer(raw, dtype=np.int16).reshape(HEAT_SHAPE)
    return vol.astype(np.float32) / HEAT_Q


def _blob_stats(heat2d: np.ndarray, cx: float, cy: float, w: int, h: int,
                ref: float, r_img: float = 25.0) -> dict:
    """量"关注点处那块响应"的**形状**：像素数 / 外接框 / 长宽比。

    `elong > 3` 基本就是**条状**（桌线/球网/球拍/球影），`≈1` 是**圆点状**（球）。
    这是判读"一条线到底是球还是桌线"的硬指标，不再靠眼睛猜。
    """
    hx = cx * heat2d.shape[1] / w
    hy = cy * heat2d.shape[0] / h
    rx = max(1, int(round(r_img * heat2d.shape[1] / w)))
    ry = max(1, int(round(r_img * heat2d.shape[0] / h)))
    x0 = max(0, int(round(hx)) - rx); x1 = min(heat2d.shape[1], int(round(hx)) + rx + 1)
    y0 = max(0, int(round(hy)) - ry); y1 = min(heat2d.shape[0], int(round(hy)) + ry + 1)
    sub = heat2d[y0:y1, x0:x1]
    if sub.size == 0 or ref <= 1e-6:
        return {"npx": 0, "bw": 0, "bh": 0, "elong": 0.0, "kind": "无"}
    m = sub > 0.5 * ref
    n = int(m.sum())
    if n == 0:
        return {"npx": 0, "bw": 0, "bh": 0, "elong": 0.0, "kind": "无"}
    ys, xs = np.nonzero(m)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    el = max(bw, bh) / max(1, min(bw, bh))
    kind = "圆点状" if el <= 1.8 else ("偏长" if el <= 3.0 else "条状")
    return {"npx": n, "bw": bw, "bh": bh, "elong": round(float(el), 2), "kind": kind}


def heat_panel_poi(rgb: np.ndarray, heat: np.ndarray, cx: float, cy: float, *,
                   box: tuple[int, int] | None = None,
                   det=None, poi=None, fill=None, poi_tag: str = "GT",
                   label: str = "", heat3=None, diag: dict | None = None,
                   out_full: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """以**关注点（GT 球心 / 检出点）**为中心的热图面板；返回 `(panel, full_overlay)`。

    ⚠ 2026-10-12 第二次重做，因为用户第二次反馈"热图仍然是一条线"。实测真因是
    **归一化锚错了对象**：旧版用 `lo = 0.5 × 窗内最大值`，而漏检帧窗口内的最大值常常来自
    **桌线**（~0.69）而不是球（~0.38~0.53）⇒ 显示下限被抬到 0.345，**球被压到接近全黑、
    只剩那条桌线**，看起来就是"一条线"。

    现在：
      · 显示下限锚定在**关注点自身的响应** `ref`（±12px）：`lo = max(0.05, 0.4·ref)`
        ⇒ 关注点那块**永远高于显示下限**，任何更强的结构只会自己饱和，不会把球压黑；
      · 上限取 `max(global_hmax, ref)`，所以画面里最强的响应仍然看得到；
      · 两块 tile **都以关注点为中心**（不再以"窗内 argmax"为中心 —— 那个 argmax 可能是桌线）；
      · 资讯条给出 `ref` / 窗内 / 全局 / **形状指标（npx 与长宽比：圆点 vs 条状）**，
        以及 `heat3` 给了就列出 **ch0/ch1/ch2 在关注点处的响应**（实测漏检帧 ch1 最弱）。
    """
    import math

    h, w = rgb.shape[:2]
    Hh, Ww = heat.shape
    poi = (float(poi[0]), float(poi[1])) if poi is not None else (float(cx), float(cy))
    fill = None if fill is None else (float(fill[0]), float(fill[1]))

    def win_max(h2, p, rad):
        sx, sy = h2.shape[1] / float(w), h2.shape[0] / float(h)
        rx = max(1, int(round(rad * sx)))
        ry = max(1, int(round(rad * sy)))
        x0 = max(0, int(round(p[0] * sx)) - rx); x1 = min(h2.shape[1], int(round(p[0] * sx)) + rx + 1)
        y0 = max(0, int(round(p[1] * sy)) - ry); y1 = min(h2.shape[0], int(round(p[1] * sy)) + ry + 1)
        sub = h2[y0:y1, x0:x1]
        if sub.size == 0:
            return 0.0, (0.0, 0.0)
        iy, ix = np.unravel_index(int(sub.argmax()), sub.shape)
        return float(sub[iy, ix]), ((x0 + ix) / sx, (y0 + iy) / sy)

    ref, pk = win_max(heat, poi, 12.0)          # 关注点自身的响应（显示锚点）
    roi_hm, _ = win_max(heat, poi, POI_R)       # 关注点邻域（±40px）
    gpx, gpy, g_hm = _peak_xy(heat)
    gl = (gpx * w / Ww, gpy * h / Hh)

    if ref >= 0.15:
        lo = max(0.05, 0.4 * ref)
        hi = max(g_hm, ref, lo + 1e-6)
        norm = np.clip((heat - lo) / (hi - lo), 0, 1) ** 0.7
        hot = heat > lo
        mode_note = f"  [norm anchored on resp@{poi_tag}]"
    else:
        norm, _, hot = heat_norm(heat)
        lo = max(0.05, 0.5 * g_hm)
        hi = max(g_hm, lo + 1e-6)
        mode_note = f"  [resp@{poi_tag}~0 -> GLOBAL norm]"
    blob_mask = (heat > 0.5 * ref) if ref > 1e-6 else np.zeros_like(heat, dtype=bool)
    full_p = _heat_overlay(rgb, norm, hot, spot=poi, spot_r=22.0, blob_mask=blob_mask)
    if out_full is not None:
        # 2026-10-12 新增：把两块"整帧"图交出去，给 GUI 的热图查看器用。
        #   pure    = **纯热图**（无原图底图，只有 JET 上色）⇒ 回答"完整的热力图长什么样"
        #   overlay = 叠加图（含 ±22px 聚光加浓与轮廓），与 `full_g` 的区别是**没有白框**
        # 为什么要单独给：GUI 现在把整帧热图**按原尺寸**放进带横竖滑动条的画布里
        # （不再 `thumbnail` 压扁），所以需要拿到这两张原尺寸图。
        _big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)
        out_full["pure"] = cv2.applyColorMap(
            (np.clip(_big, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        out_full["overlay"] = full_p

    x0, y0, x1, y1 = crop_rect(cx, cy, w, h, CROP_R)
    n_hot = int((heat > lo).sum())
    blob = _blob_stats(heat, poi[0], poi[1], w, h, ref)
    if diag is not None:
        # 把关键数字交出去，便于**离线自检**断言"关注点那块到底亮不亮"。
        # ⚠ 必须取**窗口内的最大值**，不能取"关注点那一个像素"：球的响应团未必正好压在
        #   标注球心的那个像素上（实测有的帧偏 5~10px），单像素会把正常帧误判成全黑。
        sx, sy = heat.shape[1] / float(w), heat.shape[0] / float(h)
        rx, ry = max(1, int(round(12 * sx))), max(1, int(round(12 * sy)))
        cxh, cyh = int(round(poi[0] * sx)), int(round(poi[1] * sy))
        hx0 = max(0, cxh - rx); hx1 = min(heat.shape[1], cxh + rx + 1)
        hy0 = max(0, cyh - ry); hy1 = min(heat.shape[0], cyh + ry + 1)
        norm_poi = float(norm[hy0:hy1, hx0:hx1].max()) if hx1 > hx0 and hy1 > hy0 else 0.0
        old_lo = max(0.05, 0.5 * roi_hm)
        old_norm = (min(1.0, max(0.0, (ref - old_lo) / max(roi_hm - old_lo, 1e-6)))) ** 0.7
        # 聚光检查（**定义明确**）：加浓只允许发生在关注点 ±22px 内 —— 环外必须一个都没有。
        # 旧实现整幅加浓 ⇒ 桌线也被加浓、抢走注意力（用户看到的"一条线"）。
        _big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)
        _col = cv2.applyColorMap((np.clip(_big, 0, 1) * 255).astype(np.uint8),
                                 cv2.COLORMAP_JET)
        _faint = cv2.addWeighted(rgb, 0.72, _col, 0.28, 0)
        _diff = (np.abs(full_p.astype(np.int16) - _faint.astype(np.int16)).sum(axis=2) > 12)
        yy, xx = np.ogrid[:h, :w]
        _d2 = (xx - poi[0]) ** 2 + (yy - poi[1]) ** 2
        _outside = _d2 > (22.0 + 4.0) ** 2
        strong_outside = int((_diff & _outside).sum())
        diag.update({
            "ref": float(ref), "roi_hm": float(roi_hm), "global_hm": float(g_hm),
            "lo": float(lo), "hi": float(hi),
            "norm_at_poi": norm_poi,
            "old_lo": float(old_lo), "old_norm_at_poi": float(old_norm),
            "blob": blob, "strong_outside_spot": strong_outside,
            "n_strong_total": int(_diff.sum()),
        })
    # 白框最后画（且画在副本上）：否则它会被上面的"加浓只允许在关注点附近"检查算进去
    full_g = full_p.copy()
    cv2.rectangle(full_g, (x0, y0), (x1, y1), (255, 255, 255), 2)
    ch_txt = ""
    if heat3 is not None:
        vals = []
        for c in range(min(3, heat3.shape[0])):
            vals.append(win_max(heat3[c], poi, 12.0)[0])
        ch_txt = (f"ch0={vals[0]:.3f} ch1={vals[1]:.3f} ch2={vals[2]:.3f} @{poi_tag}"
                  f"  (官方解码只用 ch1)")

    info1 = (f"resp@{poi_tag}({poi[0]:.0f},{poi[1]:.0f})={ref:.3f} @+-12px   "
             f"@{POI_R:.0f}px={roi_hm:.3f}   global hmax={g_hm:.3f}   "
             f"hot_px(>{lo:.3f})={n_hot}")
    info2 = (f"blob@{poi_tag}: {blob['npx']}px  {blob['bw']}x{blob['bh']}  "
             f"{blob['elong']}:1  [{blob['kind']}]   "
             f"local peak=({pk[0]:.0f},{pk[1]:.0f})  global peak=({gl[0]:.0f},{gl[1]:.0f})")
    if fill is not None:
        info2 += f"   FILL=({fill[0]:.0f},{fill[1]:.0f}) heat={win_max(heat, fill, 15.0)[0]:.3f}"
    if det is not None:
        info2 += f"   det=({det[0]:.0f},{det[1]:.0f})"
    extra = [info1, info2] + ([ch_txt] if ch_txt else [])
    extra[-1] += mode_note

    bw, bh = (int(box[0]), int(box[1])) if box else (w, int(w * 9 / 16))
    pts = [poi] + ([fill] if fill else []) + ([det] if det else [])
    rcx = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2.0
    rcy = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2.0
    need = max(math.hypot(p[0] - rcx, p[1] - rcy) for p in pts) + 26.0
    r_roi = int(max(60.0, min(need, 330.0)))
    s_roi = min(3.0, (bw * 0.50) / (2.0 * r_roi))
    PK2 = 26.0                                   # 关注点特写半径（原图像素）
    s_pk = min(6.0, (bw * 0.50) / (2.0 * PK2))

    def tile(src, ccx, ccy, rr, ss, tlabel):
        a0, b0, a1, b1 = crop_rect(ccx, ccy, w, h, int(rr))
        t = cv2.resize(src[b0:b1, a0:a1], None, fx=ss, fy=ss,
                       interpolation=cv2.INTER_NEAREST)
        _mark_on_tile(t, ss, a0, b0, poi=poi, fill=fill, det=det, peak=pk)
        bar = np.zeros((26, t.shape[1], 3), np.uint8)
        cv2.putText(bar, tlabel, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (235, 235, 235), 1, cv2.LINE_AA)
        return cv2.vconcat([bar, t])

    roi_tile = tile(full_p, rcx, rcy, r_roi, s_roi,
                    f"ROI x{s_roi:.2f} +-{r_roi}px   resp@{poi_tag}={ref:.3f}"
                    f"   (only +-22px is highlighted)")
    pk_tile = tile(full_p, poi[0], poi[1], PK2, s_pk,
                   f"{poi_tag} x{s_pk:.2f} +-{PK2:.0f}px   resp={ref:.3f}"
                   f"   blob={blob['kind']} {blob['elong']}:1   white=outline")
    hh = max(roi_tile.shape[0], pk_tile.shape[0])

    def padh(a):
        if a.shape[0] < hh:
            a = cv2.vconcat([a, np.zeros((hh - a.shape[0], a.shape[1], 3), np.uint8)])
        return a

    panel = cv2.hconcat([padh(roi_tile), padh(pk_tile)])
    panel = _heat_legend(panel, ref, blob["npx"], poi[0], poi[1], True, f">{lo:.3f}",
                         global_hm=g_hm, extra=extra)
    want_h = int(round(panel.shape[1] * bh / max(1.0, float(bw))))
    if panel.shape[0] < want_h:
        panel = cv2.vconcat([panel, np.zeros((want_h - panel.shape[0],
                                              panel.shape[1], 3), np.uint8)])
    return panel, full_g


def ball_closeup(rgb: np.ndarray, cx: float, cy: float, *, r: int = 56,
                 scale: float = 6.0, label: str = "") -> np.ndarray:
    """球特写：ROI 中心附近的原像素放大（INTER_NEAREST），**不带任何标注**。

    这是回答"球到底在不在、长什么样"的最后一块拼图：把 56px 半径的原始像素
    放大 6 倍，球（720p 下约 3~10px）会变成 20~60px 的可见目标。
    """
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = crop_rect(cx, cy, w, h, r)
    sub = rgb[y0:y1, x0:x1]
    sub = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    # 只在四角画极短的定位角标，中心完全留白
    k = int(10 * scale * 0.25)
    m = int(3 * scale)
    col = (0, 0, 255)
    for (ax, ay, dx, dy) in ((m, m, 1, 1), (sub.shape[1] - m, m, -1, 1),
                             (m, sub.shape[0] - m, 1, -1),
                             (sub.shape[1] - m, sub.shape[0] - m, -1, -1)):
        cv2.line(sub, (ax, ay), (ax + dx * k, ay), col, 2, cv2.LINE_AA)
        cv2.line(sub, (ax, ay), (ax, ay + dy * k), col, 2, cv2.LINE_AA)
    if label:
        cv2.rectangle(sub, (0, 0), (sub.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(sub, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (255, 255, 255), 2)
    return sub


def write_jpg(path: Path, img_bgr: np.ndarray) -> None:
    cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])


# ═══════════════════════════════════════════════════════════════════════════
# 选样
# ═══════════════════════════════════════════════════════════════════════════
def pick(audit: dict, n_per_cat: int) -> list[dict]:
    rc = audit["review_candidates"]
    items: list[dict] = []

    # 误检的 run 归属
    by_vid: dict[str, list[int]] = collections.defaultdict(list)
    for r in rc["fp"]:
        by_vid[r["video_id"]].append(r["frame"])
    in_run: dict[tuple[str, int], int] = {}
    for vid, fs in by_vid.items():
        fs.sort()
        cur = [fs[0]]
        for a, b in zip(fs, fs[1:]):
            if b - a <= 2:
                cur.append(b)
            else:
                if len(cur) >= 3:
                    for f in cur:
                        in_run[(vid, f)] = len(cur)
                cur = [b]
        if len(cur) >= 3:
            for f in cur:
                in_run[(vid, f)] = len(cur)

    def add(cat: str, row: dict, center, extra: dict):
        items.append({"cat": cat, "center": [float(center[0]), float(center[1])],
                      "auto_guess": CATS[cat][1], "row": row, **extra})

    def first(seq, n):
        return list(seq)[:n]

    for r in first([x for x in rc["fp"] if in_run.get((x["video_id"], x["frame"]), 0) >= 3],
                   n_per_cat):
        add("TR_FP_RUN", r, (r["dx"], r["dy"]), {"run_len": in_run[(r["video_id"], r["frame"])]})
    for r in first([x for x in rc["fp"] if x["inside_table"]], n_per_cat):
        add("TR_FP_TABLE", r, (r["dx"], r["dy"]), {})
    for r in first([x for x in rc["fp"] if x["near_people"] is not None
                    and x["near_people"] <= 10], n_per_cat):
        add("TR_FP_PERSON", r, (r["dx"], r["dy"]), {"near_people": round(r["near_people"], 1)})
    for r in first([x for x in rc["fp"] if in_run.get((x["video_id"], x["frame"]), 0) == 0
                    and not x["inside_table"]], n_per_cat):
        add("TR_FP_ISOLATED", r, (r["dx"], r["dy"]), {})
    for r in first([x for x in rc["miss"] if (x["occ_dist"] or 99) <= 5], n_per_cat):
        add("TR_MISS_OCC", r, (r["bx"], r["by"]), {"occ_dist": x_occ(r)})
    for r in first([x for x in rc["miss"] if x["bsize"] < 4], n_per_cat):
        add("TR_MISS_SMALL", r, (r["bx"], r["by"]), {"bsize": r["bsize"]})
    for r in first(rc["far"], n_per_cat):
        add("TR_FAR_HIT", r, (r["bx"], r["by"]), {"dist": r["dist"]})
    for r in first([x for x in rc["val_fp"] if str(x["angle"]).startswith("0")], n_per_cat):
        add("VAL_FP_0", r, (r["x"], r["y"]),
            {"conf": r["conf"], "after_last_tp": r["after_last_tp"],
             "near_gap": r["near_gap"]})
    for r in first([x for x in rc["val_fn"] if str(x["angle"]).startswith("0")], n_per_cat):
        add("VAL_FN_0", r, (r["x"], r["y"]),
            {"cause": r["cause"], "conf_at_gt": r["conf_at_gt_frame"]})
    for r in first([x for x in rc["high_hmean"] if x["real_frame"] >= 0], n_per_cat):
        d = r.get("det")
        rr = dict(r)
        rr["frame"] = r["real_frame"]          # 该类别用 real_frame 命名，统一成 frame
        add("VAL_HIGH_HMEAN", rr, (d[0], d[1]) if d else (960.0, 540.0),
            {"hmean": r["hmean"], "hmax": r["hmax"]})
    return items


def x_occ(r):
    return r.get("occ_dist")


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="生成人工判定素材包")
    ap.add_argument("--n-per-cat", type=int, default=6)
    ap.add_argument("--out", default=str(REPO / "A_audit" / "out" / "review"))
    ap.add_argument("--audit", default=str(AUDIT_JSON))
    a = ap.parse_args()

    audit = json.loads(Path(a.audit).read_text(encoding="utf-8"))
    items = pick(audit, a.n_per_cat)
    out = Path(a.out)
    imgdir = out / "img"
    imgdir.mkdir(parents=True, exist_ok=True)

    gt: dict[str, list[dict]] = collections.defaultdict(list)
    for line in (PUBLIC / "gt_public.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gt[g["video_id"]].append(g)
    manifest = {v["video_id"]: v for v in json.loads(
        (PUBLIC / "manifest.json").read_text(encoding="utf-8"))["videos"]}

    by_vid: dict[str, list[dict]] = collections.defaultdict(list)
    for i, it in enumerate(items):
        it["id"] = f"{i+1:04d}"
        by_vid[it["row"]["video_id"]].append(it)

    import av
    written = 0
    for vid, its in sorted(by_vid.items()):
        is_train = vid.startswith("train_")
        if is_train:
            parts = vid.split("_")
            vpath = TRAIN_ROOT / "rallies_videos" / parts[1] / f"{parts[2]}.mp4"
            cpath = TRAIN_CACHE / parts[1] / f"{vid}.jsonl"
            ann = train_ann_for(vid)
            angle = None
        else:
            vpath = PUBLIC / manifest[vid]["path"]
            cpath = VAL_CACHE / f"{vid}.jsonl"
            ann = {}
            angle = manifest[vid]["angle"]
        if not vpath.exists() or not cpath.exists():
            print(f"跳过 {vid}（缺视频或缓存）")
            continue
        _, rows = load_cache(cpath)
        want = set()
        for it in its:
            f = int(it["row"]["frame"])
            want |= {x for x in range(f - SPAN, f + SPAN + 1)}
        frames: dict[int, np.ndarray] = {}
        container = av.open(str(vpath))
        stream = container.streams.video[0]
        for fid, fr in enumerate(container.decode(stream)):
            if fid in want:
                # ⚠ 统一转成 BGR 后再画：cv2 的绘制函数按 BGR 元组直接写通道，
                #    在 RGB 数组上画会把"红点"画成蓝色（本节第一版就踩了这个坑）。
                frames[fid] = cv2.cvtColor(fr.to_ndarray(format="rgb24"),
                                           cv2.COLOR_RGB2BGR)
            if fid > max(want):
                break
        container.close()
        print(f"{vid}: {len(its)} 例，解码 {len(frames)} 帧")

        for it in its:
            r = it["row"]
            f = int(r["frame"])
            base = frames.get(f)
            if base is None:
                continue
            det = detect_at(rows, f)
            ball = ann.get(f, {}).get("ball") if is_train else None
            people = ann.get(f, {}).get("people", []) if is_train else []
            table = ann.get(f, {}).get("table") if is_train else None
            pred = None
            gtl = None
            if not is_train:
                for g in gt.get(vid, []):
                    if abs(g["frame_id"] - f) <= 1:
                        gtl = (g["x"], g["y"])
                        if g.get("valid") and it["cat"].startswith("VAL_FP"):
                            pred = (r["x"], r["y"])   # 我们的预测落点（黄框）
            cx, cy = it["center"]
            tag = f"{it['id']} {it['cat']} {vid} f{f}"
            if angle:
                tag += f" [{angle}]"

            # ── 三种视图变体：all（标注+模型标记）/ boxes（只标注）/ clean（干净）
            variants = {"all": det, "boxes": None, "clean": None}
            for vname, vdet in variants.items():
                sfx = "" if vname == "all" else f"_{vname}"
                full = draw_full(base, ball=ball, people=people, table=table,
                                 det=vdet, pred=pred, gt_landing=gtl,
                                 label=tag, mode=vname)
                if full.shape[1] > FULL_W:
                    sc = FULL_W / full.shape[1]
                    full = cv2.resize(full, None, fx=sc, fy=sc,
                                      interpolation=cv2.INTER_AREA)
                write_jpg(imgdir / f"{it['id']}_full{sfx}.jpg", full)
                zoom = crop_zoom(base, cx, cy, ball=ball, people=people, table=table,
                                 det=vdet, pred=pred, gt_landing=gtl,
                                 label=f"f{f}  zoom x{ZOOM:g}", mode=vname)
                write_jpg(imgdir / f"{it['id']}_zoom{sfx}.jpg", zoom)

            # ── 球特写（无标注，纯原像素放大）
            is_det_center = it["cat"].startswith("TR_FP") or it["cat"] == "VAL_FP_0"
            bc = ball_closeup(base, cx, cy,
                              label=f"f{f} close-up x6  anchor="
                                    f"{'DET' if is_det_center else 'GT BALL'}")
            write_jpg(imgdir / f"{it['id']}_ball.jpg", bc)

            strips = []
            # 连拍条：**每帧以那一帧自己的球点为中心**（GT 球心 → 模型检出 → 插值 → 锚点），
            # 与 GUI 共用 `strip_centers()` —— 旧版对 ±3 帧都用锚点中心，球会飞出窗口
            # （用户 2026-10-12 反馈："永远是窗口的同一个位置，但是球不在里面"）。
            win = list(range(f - SPAN, f + SPAN + 1))

            def _pt(ff, _ann=ann, _rows=rows, _is_train=is_train):
                b2 = (_ann.get(ff, {}) or {}).get("ball") if _is_train else None
                if b2 is not None:
                    return ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0, "GT")
                d2 = detect_at(_rows, ff)
                return None if d2 is None else (d2[0], d2[1], "DET")

            cents = strip_centers(win, _pt, (cx, cy))
            strip_pts = []
            for d in range(-SPAN, SPAN + 1):
                ff = f + d
                im = frames.get(ff)
                if im is None:
                    continue
                d_det = detect_at(rows, ff)
                d_ball = ann.get(ff, {}).get("ball") if is_train else None
                fcx, fcy, ftag = cents[ff]
                tile = crop_zoom(
                    im, fcx, fcy, ball=d_ball, det=d_det,
                    label=f"f{ff} @{ftag}" + ("  <== THIS" if d == 0 else ""),
                    r=120, scale=1.0)
                # 十字画在该帧球点的**实际像素位置**（裁剪被边界夹住时，几何中心会偏）
                _sx0, _sy0, _sx1, _sy1 = crop_rect(fcx, fcy, im.shape[1], im.shape[0], 120)
                cv2.drawMarker(tile, (int(fcx - _sx0), int(fcy - _sy0)), (255, 255, 255),
                               cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
                strips.append(tile)
                strip_pts.append((fcx - _sx0, fcy - _sy0))
            if strips:
                strip = strip_concat(strips, strip_pts)   # 按球点所在行对齐（各格高度可能不同）
                write_jpg(imgdir / f"{it['id']}_strip.jpg", strip)
                it["img_strip"] = f"img/{it['id']}_strip.jpg"

            heat_path = None
            # 热图缓存：val 与 train 都有（train 于 2026-10-11 补上，按 group 分目录）。
            # 万一缺了，要如实写出"是哪条视频哪一帧"，别让看图的人以为"模型没响应"。
            heat_set = "train" if is_train else "val"
            hm = heat_at(vid, f, heat_set)
            if hm is None:
                it["heat_note"] = (f"热图缓存未命中：{vid} 第 {f} 帧"
                                   f"（set={heat_set}；跑 A_tools.check_heat_cache）")
            else:
                it["heat_note"] = ""
                ho, full_heat = heat_panel(base, hm, cx, cy, label=f"HEAT ch1 f{f}",
                                           det=det)
                write_jpg(imgdir / f"{it['id']}_heat.jpg", ho)
                write_jpg(imgdir / f"{it['id']}_heat_full.jpg", full_heat)
                heat_path = f"img/{it['id']}_heat.jpg"
                it["img_heat_full"] = f"img/{it['id']}_heat_full.jpg"

            it["video_id"] = vid
            it["frame"] = f
            it["angle"] = angle
            it["img_full"] = f"img/{it['id']}_full.jpg"
            it["img_full_boxes"] = f"img/{it['id']}_full_boxes.jpg"
            it["img_full_clean"] = f"img/{it['id']}_full_clean.jpg"
            it["img_zoom"] = f"img/{it['id']}_zoom.jpg"
            it["img_zoom_boxes"] = f"img/{it['id']}_zoom_boxes.jpg"
            it["img_zoom_clean"] = f"img/{it['id']}_zoom_clean.jpg"
            it["img_ball"] = f"img/{it['id']}_ball.jpg"
            it["img_heat"] = heat_path
            it["det"] = None if det is None else [round(det[0], 1), round(det[1], 1),
                                                  round(det[2], 4)]
            # 检测标记在 zoom 图上的像素位置（供自检脚本按坐标核对，不靠颜色猜）
            if det is not None:
                _x0, _y0, _, _ = crop_rect(cx, cy, base.shape[1], base.shape[0], CROP_R)
                it["det_zoom_px"] = [int((det[0] - _x0) * ZOOM),
                                     int((det[1] - _y0) * ZOOM)]
            it["cat_zh"] = CATS[it["cat"]][0]
            written += 1

    keep = [it for it in items if "img_full" in it]
    (out / "items.jsonl").write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in keep), encoding="utf-8")
    (out / "causes.json").write_text(
        json.dumps([{"key": k, "zh": v} for k, v in CAUSES], ensure_ascii=False, indent=1),
        encoding="utf-8")
    with (out / "queue.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        fh.write("id,类别,视频,帧,视角,自动初判,原因代码(1-9/0),备注\n")
        for it in keep:
            fh.write(f"{it['id']},{it['cat_zh']},{it['video_id']},{it['frame']},"
                     f"{it['angle'] or ''},\"{it['auto_guess']}\",,\n")
    cnt = collections.Counter(it["cat"] for it in keep)
    print(f"\n完成 {written} 例 → {out}")
    for k, v in cnt.items():
        print(f"  {k:16s} {v:3d}  {CATS[k][0]}")
    print(f"\n图片目录: {imgdir}\n队列: {out / 'items.jsonl'}\n"
          f"给人看的表格: {out / 'queue.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
