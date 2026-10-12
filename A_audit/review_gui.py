"""review_gui.py —— 逐帧人工判定小工具（成员 A / 队长用眼睛判"这一帧为什么错"）。

═══════════════════════════════════════════════════════════════════════════════
颜色约定（回答"这个圈到底是谁画的"）
═══════════════════════════════════════════════════════════════════════════════
  🟢 绿圈 = **人工标注（标注员画的）**：训练集逐帧 ball bbox 中心 / 公开集 GT 落点
  🔴 红圈 = **我们的模型输出**：ball.onnx 在本帧检出的球心（来自检测缓存，非人工）
  🟡 黄框 = **我们的模型 + 落点规则**给出的预测落点
  🔵 蓝框 = 标注员画的球员·裁判框      🩵 青框 = 标注员画的球台框
界面上有一块"颜色含义"常驻说明，不用记。

═══════════════════════════════════════════════════════════════════════════════
本版新增/修正
═══════════════════════════════════════════════════════════════════════════════
① **面板随窗口动态缩放**：主画面按 16:9 占满左栏剩余高度，其它面板按窗口尺寸
   重算；拖动窗口即实时重排（不再有固定的 1000×420 上限把主画面压小）。
② **帧浏览**：`←` `→` 看当前帧前后各帧（直接读原视频解码，任意帧都能看），
   `Home` 回到本样本的锚点帧；右侧也有 ◀ ▶ 按钮可直接点。
③ **"本帧模型有没有检出"一眼可见**：顶部彩色状态条显示
   已检出（conf/坐标）或 未检出（该帧没有红圈）。
④ **新增判定选项** `d` = 已正确检出（不是错误）；按钮可点击。

═══════════════════════════════════════════════════════════════════════════════
2026-10-12 重做（用户三条反馈，逐条对应）
═══════════════════════════════════════════════════════════════════════════════
[反馈 1] "连拍条永远是窗口的同一个位置，但是球不在里面"
  → 真因：±3 帧的 tile 全部用**锚点帧**的 ROI 中心裁剪，球早就飞出窗口。
  → 现在每帧用**那一帧自己的球点**为中心（GT 球心 → 模型检出 → 左右插值 → 锚点），
    并在 tile 上画出该点的十字 + `f123 @GT/DET/插值` 标签。
    实现是 `build_review.strip_centers()`（纯函数），离线自检 `check_strip_follows_ball.py`
    用的是**同一个函数**，所以"屏幕上看到的"与"自检断言的"不可能不一致。

[反馈 2] "最右侧热图给我画竖着的和横着的滑动条；我要看①完整的热力图 ②相关地方放大的热图"
  → 旧的 `lb_heat` 是单个 Label，图比框大就被 `thumbnail()` **缩小**（峰被压成一条线）。
  → 现在是 `HeatViewer`：**原尺寸**放进带横/竖两个滑动条的画布，三个勾选项
    （①整帧热图 ②关注点放大 ②b纯热图无原图），滚轮横竖都能滚，按住左键可拖动平移。

[反馈 3] "按 V 改变视角以前很灵活（只看 GT / GT+检测 / 去掉裁判和运动员的框）"
  → 真因：视图被写死成 3 档字符串（all/boxes/clean），没有单层开关。
  → 现在是**图层集合**（gt / model / pred / people / table），右侧有勾选框，
    `v` 循环 5 个预设、`a/m/p/t/r` 单层开关、`x` = 开关模型红圈。
    旧三档 all/boxes/clean 的语义在 `build_review.MODE_LAYERS` 里原样保留。
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np

CST = timezone(timedelta(hours=8))
REPO = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO / "A_audit" / "out" / "review"

for _s in ("stdout", "stderr"):          # GBK 终端遇到非 GBK 字符会抛异常中断脚本
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_review as br  # noqa: E402  —— 复用画图函数，保证与素材图完全一致

MODE_KEY = {"all": ("img_full", "img_zoom"),
            "boxes": ("img_full_boxes", "img_zoom_boxes"),
            "clean": ("img_full_clean", "img_zoom_clean")}


def layers_text(layers) -> str:
    """把当前图层集合写成一行中文（状态条/帮助用）。"""
    on = [br.LAYER_ZH[k].split("：")[0] for k in br.LAYER_KEYS if k in layers]
    return "＋".join(on) if on else "无任何叠加（干净画面）"


def layers_preset(layers) -> str:
    """当前图层集合最接近哪个预设（只用于显示；全部命中才算）。"""
    s = set(layers)
    for name in br.MODE_ORDER:
        if set(br.MODE_LAYERS[name]) == s:
            return name
    return "custom"


def _fallback_mode(layers) -> str:
    """视频缺失时用哪一套**预渲染图**（只有 all/boxes/clean 三套）。"""
    s = set(layers)
    if not s:
        return "clean"
    return "all" if "model" in s else "boxes"


FULL_HEAT_W = 1920          # 整帧热图/纯热图在 GUI 里的宽度上限（=1080p 原生，不做超清放大）
HEAT_MAX_W = 1920           # 热图放大面板渲染框的宽度上限（与上面一致，跟原帧宽度走）
CTL_W_MAX = 680             # 右栏"控制面板"（按钮/勾选/备注）的自然宽度上限


def strip_known_pt(ff: int, *, vid: str, is_train: bool, ann: dict, rows: dict,
                   gts: dict):
    """连拍条"这一帧的已知点"（GUI 与离线自检 `check_strip_follows_ball.py` **共用**）。

    优先级：① 该帧人工标注球心（训练集逐帧 ball bbox 中心，tag=`GT`）
            ② 该帧模型检出（tag=`DET`）
            ③ 验证集上 ±1 帧内的 GT 落点（tag=`GT落点`）
            ④ 都没有 → None（交给 `br.strip_centers` 插值 / 回退锚点）
    """
    b2 = (ann.get(ff) or {}).get("ball") if is_train else None
    if b2 is not None:
        return ((b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0, "GT")
    d2 = br.detect_at(rows, ff)
    if d2 is not None:
        return (d2[0], d2[1], "DET")
    if not is_train:
        for g in (gts or {}).get(vid, []):
            if abs(g["frame_id"] - ff) <= 1:
                return (g["x"], g["y"], "GT落点")
    return None


def _fit_scale(img, max_w: int = FULL_HEAT_W) -> float:
    return min(1.0, max_w / float(img.shape[1]))


def _fit_w(img, max_w: int = FULL_HEAT_W):
    """把整帧图等比缩到 `max_w` 以内（纯热图与叠加图用同一个上限，尺寸才可比）。"""
    if img is None:
        return None
    s = _fit_scale(img, max_w)
    return img if s >= 1.0 else cv2.resize(img, None, fx=s, fy=s,
                                           interpolation=cv2.INTER_AREA)


def _annotate_full_heat(img, *, scale: float, poi=None, fill=None, det=None):
    """整帧热图上标出 GT/补点/检出三个点（顺手缩到 `FULL_HEAT_W` 以内）。

    ⚠ 坐标换算：`br._mark_on_tile(img, scale, 0, 0, ...)` 内部做 `(p - 原点) * scale`，
    所以**先缩放图、再把同一个 scale 传进去**，标记才会落在正确的像素上。
    """
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    br._mark_on_tile(img, scale, 0.0, 0.0, poi=poi, fill=fill, det=det)
    cv2.putText(img, "FULL FRAME heat overlay  (white box = ROI used on the right)",
                (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img
CAUSE_SHORT = {
    "1": "球可见但漏检", "2": "检出但位置偏", "3": "台面反光/亮斑",
    "4": "桌线/球网/标记", "5": "球员/球拍/身体", "6": "背景",
    "7": "被遮挡（漏检）", "8": "出球画面/不算错", "9": "球太小/太远",
    "0": "其他/不确定", "d": "已正确检出（不是错）",
}
LEGEND = [
    ("1-9 / 0", "判定原因（或点右侧按钮）"),
    ("d", "已正确检出（不是错误）"),
    ("← / →", "看当前帧的前一帧 / 后一帧"),
    ("Home", "回到本样本的锚点帧"),
    ("v", "循环视图预设 all→GT+模型→只看GT→标注→干净"),
    ("a / m / r", "开关图层：GT标注 / 模型红圈 / 预测落点黄框"),
    ("p / t", "开关图层：球员裁判蓝框 / 球台青框"),
    ("x", "开关模型红圈（快捷）"),
    ("f", "标记这一帧有反光"),
    ("e", "写备注（**每条样本独立**，回车存好跳下一例）"),
    ("b / s", "上一个 / 下一个样本"),
    ("g", "跳到下一个未判定的"),
    ("↑ ↓ / PgUp·PgDn", "滚动右侧面板"),
    ("Shift+滚轮 / Shift+← →", "**横向滚动整个界面**（看右栏完整热图；左侧主画面会被滑出，正常）"),
    ("鼠标点按钮", "直接判定 / 切视图 / 勾选图层 / 翻帧"),
    ("q / Esc", "保存并退出"),
    ("h", "弹出帮助"),
]
COLOR_LEGEND = [
    ("#00ff00", "绿圈／绿框 = 人工标注（标注员画的）：球 bbox、GT 落点"),
    ("#ff4040", "红圈 = 我们的模型输出：ball.onnx 本帧检出的球心"),
    ("#ffdc00", "黄框 = 我们的模型＋规则：预测落点"),
    ("#ff7800", "蓝框 = 人工标注：球员 / 裁判"),
    ("#00ffff", "青框 = 人工标注：球台"),
]
# 图层按钮上的快捷键提示（与 on_key 里的按键一一对应）
LAYER_KEY_HINT = {"gt": "[a]", "model": "[m] / [x]", "pred": "[r]",
                  "people": "[p]", "table": "[t]"}
# 本轮（补点判读）新增：合成补点用**橙色空心圈**，与"模型红圈"分开，避免误读
FILL_LEGEND = ("#ff8c00", "橙圈 = **本次生成的合成补点**（折线交点，不是模型输出）")


def roi_geometry(center, gt_pt=None, det=None, fill=None, zoom_w=430.0):
    """算出放大 ROI 的中心 / 半径 / 放大倍数。

    **必须同时容下 GT 球心与补点** —— 这是"橙圈在放大图里消失"的真因：
    旧版固定 3× ⇒ 半径 = 面板宽/6 ≈ 62px，而补点最远 263px，直接落在裁剪框外。
    半径太大时自动降低放大倍数（宁可小一点，也不能把要看的点裁掉）。

    ⚠ `show()` 与离线自检 `A_audit/check_fill_marks.py` **都调这一个函数**，
    保证"屏幕上的几何"和"自检的几何"逐字一致（不会再出现"自检过了但你没看到"）。
    """
    pts = [(float(center[0]), float(center[1]))]
    for p in (gt_pt, det, fill):
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    cx = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2.0
    cy = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2.0
    far = max(math.hypot(p[0] - cx, p[1] - cy) for p in pts)
    r = int(max(zoom_w / 6.0, min(far + 16.0, 340.0)))
    return cx, cy, r, zoom_w / (2.0 * r)


def fill_on_tile(img, fill_pt, scale, *, label="", gt_pt=None, origin=(0.0, 0.0)) -> bool:
    """把补点标记画到**已经裁剪/放大过**的 tile 上（主画面传 origin=(0,0), scale=1）。

    ⚠ 坐标必须**先减去 tile 原点、再乘放大倍数** —— 这是 2026-10-12 的第三个真因：
    旧代码把原图坐标直接当 tile 坐标（`fill_x * scale`），于是点被画到画布外面，
    `cv2.circle` 会**静默裁掉**（不报错）；坐标凑巧落在画布内时，橙圈又出现在**错误的位置**。
    主画面 scale=1 所以看不出来 —— 用户看到的正是"放大图里有时在角落、有时干脆没有"。

    补点若确实落在框外，就画一支**箭头 + 距离**指过去，绝不静默消失。
    """
    x0, y0 = origin
    H, W = img.shape[:2]
    p = ((float(fill_pt[0]) - x0) * scale, (float(fill_pt[1]) - y0) * scale)
    g = None if gt_pt is None else ((float(gt_pt[0]) - x0) * scale,
                                    (float(gt_pt[1]) - y0) * scale)
    if -20 <= p[0] < W + 20 and -20 <= p[1] < H + 20:
        draw_fill_marker(img, p, scale, label, gt_pt=g)
        return True
    cx, cy = W / 2.0, H / 2.0
    dx, dy = p[0] - cx, p[1] - cy
    if dx == 0 and dy == 0:
        return False
    k = min((W / 2.0 - 16) / abs(dx) if dx else 1e9,
            (H / 2.0 - 16) / abs(dy) if dy else 1e9)
    ex, ey = int(cx + dx * k), int(cy + dy * k)
    cv2.arrowedLine(img, (int(cx), int(cy)), (ex, ey), (0, 140, 255),
                    max(2, int(scale * 1.2)), cv2.LINE_AA, tipLength=0.16)
    d = float(math.hypot(float(fill_pt[0]) - (gt_pt or fill_pt)[0],
                         float(fill_pt[1]) - (gt_pt or fill_pt)[1]))
    txt = label or f"FILL {d:.0f}px ->"
    tx = int(min(max(2, ex - 92), max(2, W - 116)))
    ty = int(min(max(16, ey - 8), H - 8))
    cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, 0.62 * min(scale, 2.2)), (0, 140, 255),
                max(2, int(scale * 0.8)), cv2.LINE_AA)
    return False


def draw_fill_marker(img, xy, scale: float = 1.0, label: str = "", gt_pt=None) -> None:
    """**合成补点**标记：橙色实心圆点 + 空心圈 + 斜十字 +（有 GT 时）到球心的连线。

    颜色三方区分（都在同一张图上）：绿圈=标注员画的球、红圈=模型检出、**橙圈=我们补的点**。
    中心那个**实心小橙点**是刻意加的 —— 用户两次反馈"找不到橙圈"，空心圈在杂乱画面里不够显眼；
    实心点半径只有 ~1/4 个球，遮不住球，球特写/ROI/峰特写三个面板都能看到球本身。

    ⚠ 2026-10-12 用户反馈的两个真因已修：
      ① 主画面里 `_put()` 先执行、本函数后执行 ⇒ 画在了已定格的图后面
         （现在由调用方**先画后 put**）；
      ② 放大 ROI 半径固定 62px 而补点最远 263px ⇒ 落在框外
         （现在 ROI 由 `roi_geometry()` 自动容下两个点）。
    """
    x, y = int(round(xy[0])), int(round(xy[1]))
    r = max(13, int(round(18 * scale)))
    dot = max(3, int(round(4.5 * scale)))
    th = max(2, int(round(2.0 * scale)))
    if gt_pt is not None:                      # 到 GT 球心的连线：一眼看出偏了多少
        cv2.line(img, (int(round(gt_pt[0])), int(round(gt_pt[1]))), (x, y),
                 (0, 140, 255), max(2, int(round(1.6 * scale))), cv2.LINE_AA)
    for color, w in (((255, 255, 255), th + 2), ((0, 140, 255), th)):
        cv2.circle(img, (x, y), r, color, w, cv2.LINE_AA)
        cv2.drawMarker(img, (x, y), color, cv2.MARKER_TILTED_CROSS, r * 2, w, cv2.LINE_AA)
    cv2.circle(img, (x, y), dot + 1, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), dot, (0, 140, 255), -1, cv2.LINE_AA)
    if label:
        fs = max(0.5, 0.72 * scale)
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        tx = int(max(2, min(x - r, img.shape[1] - tw - 6)))
        ty = int(min(img.shape[0] - 4, max(tht + 6, y + r + tht + 6)))
        cv2.rectangle(img, (tx - 3, ty - tht - 4), (tx + tw + 3, ty + 4), (0, 0, 0), -1)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (0, 140, 255), th, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════
# 原视频按需取帧（帧浏览用；带 LRU，避免反复解码）
# ═══════════════════════════════════════════════════════════════════════════
class FrameSource:
    """整段视频一次解码成内存 JPEG 序列（按 vid 缓存，LRU 3 段）。

    ⚠ 为什么不用 `container.seek()` 回退：实测 `ts=(f/fps)/time_base` 的换算**不可靠** ——
      对 train_00_001 求 f=180 的 ts=92160，seek 实际落到约第 124 帧，于是"上一帧"
      拿到错帧、再往后就直接 StopIteration（表现为翻帧失效、画面不变）。
      PyAV 的 seek 只保证"落在目标前的某个关键帧"，不保证帧号。
      改为**整段缓存 + 按帧号取图**：索引正确性由构造保证，翻帧瞬时完成。
      代价：首次访问一段视频约 1~2 秒（解码整段），内存约 20~30 MB/段。
    """

    def __init__(self, max_videos: int = 3, quality: int = 92):
        self.max_videos = max_videos
        self.quality = quality
        self._vids: collections.OrderedDict = collections.OrderedDict()
        self.load_sec: dict[str, float] = {}

    def load(self, vid: str, path: Path) -> list:
        if vid in self._vids:
            self._vids.move_to_end(vid)
            return self._vids[vid]
        import av
        import time
        t0 = time.time()
        frames: list = []
        cont = av.open(str(path))
        try:
            st = cont.streams.video[0]
            for fr in cont.decode(st):
                arr = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
                ok, b = cv2.imencode(".jpg", arr,
                                     [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                frames.append(b.tobytes() if ok else None)
        finally:
            cont.close()
        self._vids[vid] = frames
        self.load_sec[vid] = round(time.time() - t0, 2)
        while len(self._vids) > self.max_videos:
            self._vids.popitem(last=False)
        return frames

    def count(self, vid: str, path: Path) -> int:
        return len(self.load(vid, path))

    def bgr(self, vid: str, path: Path, f: int):
        frames = self.load(vid, path)
        if not (0 <= f < len(frames)):
            return None
        buf = frames[f]
        return None if buf is None else cv2.imdecode(np.frombuffer(buf, np.uint8),
                                                     cv2.IMREAD_COLOR)


class HeatViewer:
    """热图查看器：**整帧热图** + **关注点放大**，**原尺寸**展示，自己**不带**滑动条。

    ═══════════════════════════════════════════════════════════════════════════
    用户 2026-10-12 第二次修正（原话，逐字）
    ═══════════════════════════════════════════════════════════════════════════
    "水平滑动条是对于整个界面而言的，完整展示原热力图，滑动条移动会将左侧主图片滑出
     展示区域是允许的，右侧可能出现大量黑色背景也是允许的。"

    所以：
      · 热图**不做任何缩放**（`create_image` 原样放），画布就按内容大小撑开；
      · **本组件不再有横/竖滑动条** —— 横向那条是**整个窗口**的（见 `App._sync_stage()`），
        往右拖时左侧主画面被滑出视口是**预期行为**；
      · 右边/下边多出来的黑色背景是允许的（内容比右栏窄时就是这样）；
      · 纵向仍由右栏自己的滚动条统一滚（本组件高度=内容高度，不再嵌套第二层纵向滚动）。

    三个面板（勾选控制，默认前两个开）：
      ① 整帧热图      = 全画幅叠加 + 白框标出 ROI ⇒ "完整的热力图长什么样"
      ② 关注点放大    = ROI x N + 关注点 x M 两块 + 资讯条 ⇒ "相关地方放大是什么样"
      ②b 纯热图(无原图) = 只有 JET 上色，没有底图 ⇒ 看峰本身的结构（不被画面干扰）
    """

    def __init__(self, tk, parent, *, font, font_small, Image, ImageTk):
        self.tk, self.Image, self.ImageTk, self.kfont = tk, Image, ImageTk, font_small
        self.box = tk.LabelFrame(parent, text=" 热力图（原尺寸，不缩放；横向请看窗口底部的"
                                              "整界面滑动条） ", font=font, bg="#101010",
                                 fg="#8ff", bd=1, relief="solid")
        self.show_full = tk.BooleanVar(value=True)
        self.show_zoom = tk.BooleanVar(value=True)
        self.show_pure = tk.BooleanVar(value=False)
        bar = tk.Frame(self.box, bg="#101010")
        bar.pack(fill="x", padx=4, pady=(3, 0))
        for txt, var in (("① 整帧热图", self.show_full),
                         ("② 关注点放大", self.show_zoom),
                         ("②b 纯热图(无原图)", self.show_pure)):
            tk.Checkbutton(bar, text=txt, variable=var, font=font_small, bg="#101010",
                           fg="#ddd", selectcolor="#333", activebackground="#101010",
                           activeforeground="#fff", takefocus=False,
                           command=self.render).pack(side="left", padx=(0, 8))
        # 画布：尺寸由内容决定（`render()` 里 configure），所以外面套一层 Frame 让
        # "多余的黑色"落在画布自己身上，而不是把画布拉宽（拉宽会有大片纯黑本身也无害，
        # 但按内容撑开才能让右栏宽度**恰好**等于最宽的那张图）。
        self.canvas = tk.Canvas(self.box, bg="#000", highlightthickness=0,
                                width=320, height=200)
        self.canvas.pack(anchor="nw", padx=4, pady=3)
        self._src: dict[str, object] = {"full": None, "zoom": None, "pure": None}
        self._note = ""
        self.pil: dict[str, object] = {}          # 实际显示的 PIL 图（自检复核用）
        self._photos: list = []                   # 必须留引用，否则 Tk 会回收成空白
        self._cw = self._ch = 0

    # ── 数据 ─────────────────────────────────────────────────────────────
    def set_images(self, *, full=None, zoom=None, pure=None, note: str = "") -> None:
        """放入三张 BGR 图（None = 没有），按勾选状态重排。"""
        self._src = {"full": full, "zoom": zoom, "pure": pure}
        self._note = note
        self.render()

    def content_w(self) -> int:
        """当前**实际显示**的最大宽度（原图素）；右栏宽度按它撑开，保证横向不被裁。"""
        return int(self._cw)

    def shown(self, key: str):
        """该面板**实际显示**的 PIL 图（没显示则 None）——给自检断言尺寸用。"""
        return self.pil.get(key)

    # ── 渲染 ─────────────────────────────────────────────────────────────
    def render(self) -> None:
        Image, ImageTk = self.Image, self.ImageTk
        c = self.canvas
        c.delete("all")
        self.pil = {}
        self._photos = []
        want = []
        if self.show_full.get() and self._src["full"] is not None:
            want.append(("full", self._src["full"]))
        if self.show_pure.get() and self._src["pure"] is not None:
            want.append(("pure", self._src["pure"]))
        if self.show_zoom.get() and self._src["zoom"] is not None:
            want.append(("zoom", self._src["zoom"]))
        y = 4
        wmax = 1
        if not want:
            c.create_text(8, 8, anchor="nw", fill="#888", width=300,
                          text=self._note or "（本帧没有可显示的热图）", font=self.kfont)
        for key, bgr in want:
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ph = ImageTk.PhotoImage(im)           # **不缩不放**：1:1 原尺寸
            self._photos.append(ph)
            self.pil[key] = im
            c.create_image(4, y, anchor="nw", image=ph)
            c.create_rectangle(4, y, 4 + im.size[0], y + im.size[1],
                               outline="#555", width=1)
            y += im.size[1] + 8
            wmax = max(wmax, im.size[0] + 8)
        if self._note and want:
            c.create_text(8, y + 2, anchor="nw", fill="#ffb060",
                          text=self._note, font=self.kfont)
            y += 24
        # 画布**按内容撑开**（不再有滑动条）：横向由窗口底部的整界面滑动条负责，
        # 纵向由右栏自己的滚动条负责 ⇒ 图永远 1:1，不会被缩也不会被裁。
        self._cw, self._ch = int(wmax + 4), int(max(y + 4, 40))
        c.configure(width=self._cw, height=self._ch,
                    scrollregion=(0, 0, self._cw, self._ch))


def compute_boxes(win_w: int, win_h: int) -> dict:
    """按窗口尺寸算各面板大小。

    主画面是**重中之重**（用户反馈"主视频太小"），所以按 16:9 吃满左栏：
        左栏高度 = 主画面 + 连拍条 + 按键说明面板（后者固定约 178px）

    2026-10-12 晚改：热图**原尺寸**展示后，右栏不再受"窗口宽度"限制（会远超窗口），
    所以 `right_w` 分成两个概念：
        `ctl_w`   = 控制面板（按钮/勾选/备注）的自然宽度，仍然按窗口算（≈旧 right_w）；
        `right_w` = 右栏**画布**的实际宽度，初值 = max(ctl_w, 热图最宽的那张图)，
                    运行中由 `App._fit_right_col()` 按实际内容调整；
        `stage_w` = 整个舞台（左栏 + 右栏）的总宽 ⇒ 窗口底部那条**整界面水平滑动条**的行程。
    """
    body_h = max(360, win_h - 92)                     # 扣掉顶部信息条与底部状态条
    ctl_w = int(min(CTL_W_MAX, max(360, win_w * 0.32)))
    left_w = int(max(300, win_w - ctl_w - 48))        # 主画面大小**不受热图变宽影响**
    legend_h = 178
    strip_h = int(max(88, min(left_w * 9 / 16 * 0.26, (body_h - legend_h) * 0.22)))
    main_h = int(max(150, min(left_w * 9 / 16, body_h - legend_h - strip_h - 10)))
    z_w = ctl_w - 24
    side = int((ctl_w - 40) / 2)
    right_w = max(ctl_w, HEAT_MAX_W + 44)
    return {
        "ctl_w": ctl_w, "right_w": right_w, "stage_w": left_w + right_w + 40,
        "main_w": left_w, "main_h": main_h,
        "strip": (left_w, strip_h),
        "zoom": (z_w, int(z_w * 0.62)),
        "ball": (side, int(side * 0.95)),
        # 交给 heat_panel_poi 的**渲染框**（默认值）；真正按每帧原帧宽度取的是
        # `heat_render_box()`，GUI 与离线自检共用它。
        "heat": heat_render_box(HEAT_MAX_W),
    }


def heat_render_box(frame_w: int) -> tuple[int, int]:
    """热图面板的渲染框：**跟原帧宽度走**（720p→1280、1080p→1920），上限 `HEAT_MAX_W`。

    ⚠ GUI 与离线自检 `check_fill_marks.py` **共用这一个函数**，否则"自检的几何"与
    "屏幕上的几何"会分叉（这个坑踩过一次：改了三版显示、用户三次说看不到）。
    """
    w = int(min(max(640, int(frame_w)), HEAT_MAX_W))
    return (w, int(w * 0.80))


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


class App:
    def __init__(self, root, items: list[dict], causes: list[tuple[str, str]],
                 review_dir: Path, labels_path: Path, relabel: bool):
        import tkinter as tk
        import tkinter.font as tkfont
        from PIL import Image, ImageTk
        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.root = root
        self.items = items
        self.causes = list(causes) + [("d", "已正确检出（不是错误）")]
        self.dir = review_dir
        self.labels_path = labels_path
        self.csv_path = labels_path.with_name("labels.csv")
        self.labels = {r["id"]: r for r in load_jsonl(labels_path)}
        # 只写了备注、还没选原因的记录（用户"大部分用注释表示"⇒ 绝不能丢）
        self.notes_only_path = review_dir / "notes_only.jsonl"
        self.notes_only = {r["id"]: r["note"] for r in load_jsonl(self.notes_only_path)}
        self.relabel = relabel
        self.reflection = False
        # 视图 = **图层集合**（2026-10-12 重做；见文件头[反馈 3]）。
        # `self.mode` 只用于显示"当前最接近哪个预设"，真正决定画什么的是 `self.layers`。
        self.layers: set = set(br.MODE_LAYERS["all"])
        self.mode = "all"
        self._layer_btns: dict[str, object] = {}
        self.offset = 0                       # 相对锚点帧的偏移（帧浏览）
        self._imgs = []
        # ── 本轮新增：可选"补充标记"（补帧判读用）────────────────────────
        # 队列里若有 extra_marks 就多渲染若干组按钮（补对了吗 / 在50px内 / 球是否可见 /
        # 失败原因…），答案存进 labels.jsonl 的 "marks" 字段。
        # **没有 extra_marks 的旧队列完全走老路径**（按钮文字、落盘字段一字不变）。
        self.has_marks = any(it.get("extra_marks") for it in items)
        self.mark_defs: list[dict] = []
        _seen = set()
        for _it in items:
            for _m in (_it.get("extra_marks") or []):
                if _m["key"] not in _seen:
                    _seen.add(_m["key"])
                    self.mark_defs.append(_m)
        self.mark_state: dict[str, str] = {}
        self._mark_btns: dict[tuple[str, str], object] = {}
        self._shown_pil: dict = {}     # 每个面板"实际显示"的 PIL 图（selftest 复核用）
        self._last_pil = None
        self.src = FrameSource()
        self.rows: dict[str, dict] = {}
        self.heads: dict[str, dict] = {}
        self.ann: dict[str, dict] = {}
        self.gts: dict[str, list] = collections.defaultdict(list)

        man = json.loads((br.PUBLIC / "manifest.json").read_text(encoding="utf-8"))
        self.manifest = {v["video_id"]: v for v in man["videos"]}
        for line in (br.PUBLIC / "gt_public.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                self.gts[g["video_id"]].append(g)

        fams = set(tkfont.families(root))
        base = next((f for f in ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei",
                                 "SimSun", "Segoe UI") if f in fams), "TkDefaultFont")
        self.F, self.FB, self.FS = (base, 10), (base, 10, "bold"), (base, 9)

        root.title("A 检测层人工判定 · 逐帧原因标注")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        win_w = max(1100, min(1900, int(sw * 0.97)))
        win_h = max(640, min(1080, int(sh * 0.95)))
        root.geometry(f"{win_w}x{win_h}+{max(0,(sw-win_w)//2)}+{max(0,(sh-win_h)//4)}")
        root.minsize(1000, 620)
        root.configure(bg="#101010")
        self.boxes = compute_boxes(win_w, win_h)

        top = tk.Frame(root, bg="#111")
        top.pack(fill="x")
        self.info = tk.Label(top, anchor="w", justify="left", font=self.FB, bg="#111",
                             fg="#0ff", padx=10, pady=5)
        self.info.pack(side="left", fill="x", expand=True)
        self.badge = tk.Label(top, font=self.FB, width=34, padx=8, pady=5,
                              bg="#444", fg="#fff", justify="left")
        self.badge.pack(side="right", fill="y")
        self.status = tk.Label(root, anchor="w", font=self.FS, bg="#222", fg="#eee",
                               padx=10, pady=3)
        self.status.pack(fill="x", side="bottom")

        # ═══════════════════════════════════════════════════════════════════
        # 舞台（2026-10-12 晚，用户第二次修正）：**水平滑动条是整个界面的**
        # ═══════════════════════════════════════════════════════════════════
        # 用户原话："水平滑动条是对于整个界面而言的，完整展示原热力图，滑动条移动会将左侧
        # 主图片滑出展示区域是允许的，右侧可能出现大量黑色背景也是允许的。"
        # 布局：root = [顶部信息条] + [舞台画布：左栏主画面 ｜ 右栏面板(含原尺寸热图)] + [水平条] + [状态条]
        # 热图不再被任何框缩/裁 ⇒ 整条内容必然比窗口宽 ⇒ 靠这条水平条左右看。
        self.hbar = tk.Scrollbar(root, orient="horizontal", command=self._on_hbar)
        self.hbar.pack(fill="x", side="bottom")
        stage = tk.Canvas(root, bg="#101010", highlightthickness=0,
                          xscrollincrement=40, yscrollincrement=40)
        self.stage = stage
        stage.configure(xscrollcommand=self._hbar_set)
        stage.pack(fill="both", expand=True)
        body = tk.Frame(stage, bg="#101010")
        self._body = body
        self._stage_win = stage.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda e: self._sync_stage())
        stage.bind("<Configure>", lambda e: self._sync_stage())

        # ── 左栏：主画面 / 连拍条 / 常驻按键说明 ──────────────────────────
        left = tk.Frame(body, bg="#101010")
        left.pack(side="left", fill="both", expand=True)
        self.lb_main = tk.Label(left, bg="#000", cursor="hand2")
        self.lb_main.pack()
        self.lb_strip = tk.Label(left, bg="#000")
        self.lb_strip.pack()
        legend = tk.LabelFrame(left, text=" 按键说明（全部操作） ", font=self.FB,
                               bg="#101010", fg="#ffd93d", bd=1, relief="solid")
        legend.pack(fill="x", padx=6, pady=4)
        grid = tk.Frame(legend, bg="#101010")
        grid.pack(fill="x", padx=6, pady=3)
        for i, (k, zh) in enumerate(LEGEND):
            r, c = divmod(i, 3)
            tk.Label(grid, text=k, font=self.FB, bg="#101010", fg="#6bff6b",
                     anchor="e", width=13).grid(row=r, column=c * 2, sticky="e")
            tk.Label(grid, text=zh, font=self.FS, bg="#101010", fg="#ddd",
                     anchor="w").grid(row=r, column=c * 2 + 1, sticky="w", padx=(2, 12))

        # ── 右栏：可滚动（宽度按热图内容撑开，见 _fit_right_col）──────────
        outer = tk.Frame(body, bg="#101010")
        outer.pack(side="right", fill="y")
        self.canvas = tk.Canvas(outer, bg="#101010", highlightthickness=0,
                                width=self.boxes["right_w"])
        vsb = tk.Scrollbar(outer, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(self.canvas, bg="#101010")
        self._inner = inner
        self._win = self.canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: self._sync_scrollregion())
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(
            self._win, width=e.width) if e.width > 80 else None)
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind_all(seq, self.on_wheel, add="+")
        root.bind_all("<Shift-MouseWheel>", self.on_shift_wheel, add="+")

        # 右栏内部分两列（2026-10-12 晚）：第 0 列 =**控制面板**（宽度 ctl_w，保持原来
        # 的样子），第 1 列 = 空白（吸收多出来的宽度 ⇒ 就是用户说的"右侧大量黑色背景"）；
        # 热图在第 1 行跨两列，**按原尺寸**撑开，右栏宽度由 `_fit_right_col()` 跟着它调。
        grid_host = tk.Frame(inner, bg="#101010")
        grid_host.pack(fill="both", expand=True)
        grid_host.columnconfigure(0, minsize=self.boxes["ctl_w"])
        grid_host.columnconfigure(1, weight=1)
        ctl = tk.Frame(grid_host, bg="#101010")
        ctl.grid(row=0, column=0, sticky="nwe")
        heat_host = tk.Frame(grid_host, bg="#101010")
        heat_host.grid(row=1, column=0, columnspan=2, sticky="nw")

        col = tk.LabelFrame(ctl, text=" 颜色含义 ", font=self.FB, bg="#101010",
                            fg="#8ff", bd=1, relief="solid")
        col.pack(fill="x", padx=6, pady=(4, 2))
        for hexc, txt in (COLOR_LEGEND + ([FILL_LEGEND] if self.has_marks else [])):
            row = tk.Frame(col, bg="#101010")
            row.pack(fill="x", padx=4, pady=1)
            tk.Label(row, text="  ", bg=hexc, width=2).pack(side="left")
            tk.Label(row, text=txt, font=self.FS, bg="#101010", fg="#ddd",
                     anchor="w", justify="left").pack(side="left", padx=4)

        self.lb_zoom = tk.Label(ctl, bg="#000", cursor="hand2")
        self.lb_zoom.pack(pady=2)
        duo = tk.Frame(ctl, bg="#101010")
        duo.pack()
        self.lb_ball = tk.Label(duo, bg="#000", cursor="hand2")
        self.lb_ball.pack(side="left", padx=1)
        for w in (self.lb_main, self.lb_zoom, self.lb_ball):
            w.bind("<Button-1>", lambda e: self.toggle_marker())

        # ── 视图图层（2026-10-12 新增；回答"为什么按 V 不像以前那么灵活"）────────
        lay = tk.LabelFrame(ctl, text=" 视图图层（勾选 = 画什么；v 循环预设） ", font=self.FB,
                            bg="#101010", fg="#ffd93d", bd=1, relief="solid")
        lay.pack(fill="x", padx=6, pady=(4, 2))
        self._layer_frame = lay
        for k in br.LAYER_KEYS:
            r = tk.Frame(lay, bg="#101010")
            r.pack(fill="x", padx=4)
            b = tk.Button(r, text=f"{LAYER_KEY_HINT[k]}  {br.LAYER_ZH[k]}", font=self.FS,
                          anchor="w", bg="#2b2b2b", fg="#fff", relief="raised", bd=2,
                          cursor="hand2", takefocus=False,
                          command=lambda kk=k: self.toggle_layer(kk))
            b.pack(fill="x", pady=1)
            self._layer_btns[k] = b
        self.layer_lbl = tk.Label(lay, font=self.FS, bg="#101010", fg="#9f9",
                                  anchor="w", justify="left", wraplength=380)
        self.layer_lbl.pack(fill="x", padx=6, pady=(2, 3))

        nav = tk.Frame(ctl, bg="#101010")
        nav.pack(fill="x", pady=3, padx=6)
        for txt, cmd in (("◀ 上一帧(←)", lambda: self.step_frame(-1)),
                         ("下一帧(→) ▶", lambda: self.step_frame(1)),
                         ("回到锚点(Home)", self.goto_anchor)):
            tk.Button(nav, text=txt, font=self.FS, bg="#2b2b2b", fg="#fff",
                      cursor="hand2", takefocus=False, command=cmd).pack(side="left", padx=2)
        self.frame_lbl = tk.Label(ctl, font=self.FS, bg="#101010", fg="#ffd93d",
                                  anchor="w", justify="left", wraplength=380)
        self.frame_lbl.pack(fill="x", padx=8)

        self.note_var = tk.StringVar()
        nf = tk.Frame(ctl, bg="#101010")
        nf.pack(fill="x", pady=3, padx=8)
        tk.Label(nf, text="备注(e)", font=self.FS, bg="#101010",
                 fg="#ffd93d").pack(side="left")
        self.note_entry = tk.Entry(nf, textvariable=self.note_var, font=self.F,
                                   bg="#222", fg="#fff", insertbackground="#fff")
        self.note_entry.pack(side="left", fill="x", expand=True, padx=4)
        # ⚠ 备注框一旦拿到焦点，数字键会打进备注而不是判定原因（用户踩过）。
        #    所以：① 焦点状态要**显眼提示**；② 离开样本时**必定清空/落盘**。
        self.note_entry.bind("<FocusIn>", lambda e: self._note_focus(True))
        self.note_entry.bind("<FocusOut>", lambda e: self._note_focus(False))
        tk.Button(nf, text="清空", font=self.FS, bg="#2b2b2b", fg="#fff",
                  cursor="hand2", takefocus=False,
                  command=self.clear_note).pack(side="left")
        self.note_state = tk.Label(ctl, font=self.FS, bg="#101010", fg="#ff8c00",
                                   anchor="w", justify="left", wraplength=460)
        self.note_state.pack(fill="x", padx=8)

        tk.Label(ctl, text=("本例总体判定（点按钮 或 按数字键 / d）" if self.has_marks
                            else "判定原因（点按钮 或 按数字键 / d）"), font=self.FB,
                 bg="#101010", fg="#8ff", anchor="w").pack(fill="x", padx=8, pady=(6, 2))
        btns = tk.Frame(ctl, bg="#101010")
        btns.pack(fill="x", padx=6)
        _short_ok = not self.has_marks      # 旧队列保持原来的短标签，一字不改
        for i, (k, zh) in enumerate(self.causes):
            c = i % 2
            btns.columnconfigure(c, weight=1, uniform="c")
            tk.Button(btns, text=f"{k}  {CAUSE_SHORT.get(k, zh) if _short_ok else zh}",
                      font=self.F,
                      anchor="w", bg="#2b2b2b", fg="#fff", activebackground="#3d6ea5",
                      activeforeground="#fff", relief="raised", bd=2, cursor="hand2",
                      takefocus=False,
                      command=lambda kk=k: self.click_assign(kk)).grid(
                row=i // 2, column=c, sticky="we", padx=3, pady=2)
        if self.has_marks:
            self._build_marks_panel(ctl)
        btm = tk.Frame(ctl, bg="#101010")
        btm.pack(fill="x", pady=6, padx=6)
        self.refl_btn = tk.Button(btm, text="f  反光：关", font=self.F, bg="#2b2b2b",
                                  fg="#fff", cursor="hand2", takefocus=False,
                                  command=self.toggle_reflection)
        self.refl_btn.pack(side="left", padx=3)
        self.mode_btn = tk.Button(btm, text="v  切换视图", font=self.F, bg="#2b2b2b",
                                  fg="#fff", cursor="hand2", takefocus=False,
                                  command=self.cycle_mode)
        self.mode_btn.pack(side="left", padx=3)
        tk.Button(btm, text="恢复全部图层", font=self.F, bg="#2b2b2b",
                  fg="#fff", cursor="hand2", takefocus=False,
                  command=lambda: self.set_layers(set(br.LAYER_KEYS), "all")
                  ).pack(side="left", padx=3)

        # ── 热图查看器（原尺寸、**自己不带滑动条**；横向由窗口底部整界面滑动条负责）──
        self.heat_view = HeatViewer(tk, heat_host, font=self.FB, font_small=self.FS,
                                    Image=Image, ImageTk=ImageTk)
        self.heat_view.box.pack(anchor="nw", padx=6, pady=(4, 2))

        self.idx = 0 if relabel else self.first_unlabeled()
        self._last_geom = (0, 0)
        if self.has_marks:
            self._load_marks(self.items[self.idx])
        self._sync_layer_ui()
        root.bind("<Key>", self.on_key)
        root.bind("<Configure>", self._on_root_config)
        root.focus_set()
        self.show()
        root.update_idletasks()
        self._relayout()                      # 用真实布局尺寸定面板大小
        self._sync_scrollregion()
        root.after(150, self._relayout)
        root.after(300, self._sync_scrollregion)

    # ── 补充标记（本轮新增；队列里没有 extra_marks 时完全不出现）──────────
    def _build_marks_panel(self, parent) -> None:
        tk = self.tk
        box = tk.LabelFrame(parent, text=" 补充标记（每条样本独立，随总体判定一起落盘） ",
                            font=self.FB, bg="#101010", fg="#ffd93d", bd=1, relief="solid")
        box.pack(fill="x", padx=6, pady=(6, 2))
        for m in self.mark_defs:
            tk.Label(box, text=m["q"], font=self.FS, bg="#101010", fg="#ddd",
                     anchor="w", justify="left").pack(fill="x", padx=4, pady=(3, 0))
            row = tk.Frame(box, bg="#101010")
            row.pack(fill="x", padx=8, pady=(0, 2))
            for o in m["opts"]:
                b = tk.Button(row, text=o["zh"], font=self.FS, bg="#2b2b2b", fg="#fff",
                              activebackground="#3d6ea5", activeforeground="#fff",
                              relief="raised", bd=2, cursor="hand2", takefocus=False,
                              command=lambda q=m["key"], k=o["key"]: self.set_mark(q, k))
                b.pack(side="left", padx=3)
                self._mark_btns[(m["key"], o["key"])] = b

    def set_mark(self, qkey: str, okey: str) -> None:
        self.mark_state[qkey] = okey
        it = self.items[self.idx]
        lab = self.labels.get(it["id"])
        if lab is not None:                 # 已经有判定的样本：立即落盘，防止手滑丢标记
            lab["marks"] = dict(self.mark_state)
            self.save()
        self._refresh_marks()
        self.root.focus_set()

    def _refresh_marks(self) -> None:
        for (q, o), b in self._mark_btns.items():
            on = self.mark_state.get(q) == o
            b.configure(bg="#1f6f3f" if on else "#2b2b2b",
                        relief="sunken" if on else "raised")

    def _load_marks(self, it) -> None:
        self.mark_state = dict((self.labels.get(it["id"]) or {}).get("marks") or {})
        self._refresh_marks()

    # ── 数据 ──────────────────────────────────────────────────────────────
    def item_paths(self, it: dict):
        vid = it["video_id"]
        if vid.startswith("train_"):
            g, i = vid.split("_")[1], vid.split("_")[2]
            return (br.TRAIN_ROOT / "rallies_videos" / g / f"{i}.mp4",
                    br.TRAIN_CACHE / g / f"{vid}.jsonl", True)
        return (br.PUBLIC / self.manifest[vid]["path"],
                br.VAL_CACHE / f"{vid}.jsonl", False)

    def rows_of(self, vid: str, cpath: Path) -> dict:
        if vid not in self.rows:
            head, rows = br.load_cache(cpath)
            self.rows[vid] = rows
            self.heads[vid] = head
        return self.rows[vid]

    def n_frames(self, vid: str) -> int:
        h = self.heads.get(vid) or {}
        return int(h.get("n_frames") or 10 ** 9)

    def ann_of(self, vid: str) -> dict:
        if vid not in self.ann:
            self.ann[vid] = br.train_ann_for(vid)
        return self.ann[vid]

    def gt_near(self, vid: str, f: int):
        for g in self.gts.get(vid, []):
            if abs(g["frame_id"] - f) <= 1:
                return (g["x"], g["y"])
        return None

    # ── 尺寸 ──────────────────────────────────────────────────────────────
    def _on_root_config(self, ev) -> None:
        # ⚠ 两个坑都要挡：
        #  ① 早期 <Configure> 会带很小的尺寸（窗口还没映射）；
        #  ② <Configure> 报的宽高可能是"布局中途/DPI 换算"的值（实测 1062 vs 实际 1419）。
        # 所以一律在 after_idle 之后用 winfo_* 的**真实已布局尺寸**来重排。
        self.root.after_idle(self._relayout)

    def _relayout(self) -> None:
        w, h = self.root.winfo_width(), self.root.winfo_height()
        if w < 700 or h < 480:
            return
        if abs(w - self._last_geom[0]) < 8 and abs(h - self._last_geom[1]) < 8:
            return
        self._last_geom = (w, h)
        self.boxes = compute_boxes(w, h)
        self.canvas.configure(width=self.boxes["right_w"])
        self._sync_stage()
        self.show()

    # ── 舞台（整个界面的水平滑动条）────────────────────────────────────────
    def _hbar_set(self, first, last) -> None:
        """舞台横向滚动位置变化 ⇒ 同步底部水平条（并刷新状态条上的行程提示）。"""
        self.hbar.set(first, last)
        if getattr(self, "status", None) is not None:
            self.status.configure(text=self._status_text())

    def _on_hbar(self, *a) -> None:
        self.stage.xview(*a)

    def _sync_stage(self) -> None:
        """把舞台的滚动范围设成"**内容总宽** × 视口高度"。

        内容总宽 = 左栏（主画面）+ 右栏（含原尺寸热图），**只横向滚**：
        纵向不留空，右栏内部那一堆面板仍由右栏自己的滚动条滚。
        """
        try:
            vw = max(1, self.stage.winfo_width())
            vh = max(1, self.stage.winfo_height())
        except Exception:  # noqa: BLE001
            return
        cw = max(int(self._body.winfo_reqwidth()), vw, int(self.boxes.get("stage_w", 0)))
        # ⚠ 只在**真的变了**时才 configure：否则 `itemconfigure` 会再触发一次
        #   `<Configure>`，形成"设了又设"的忙循环（会看起来像卡死）。
        if getattr(self, "_stage_h", None) != vh:
            self._stage_h = vh
            self.stage.itemconfigure(self._stage_win, height=vh)
        if getattr(self, "_stage_cw", None) != cw or getattr(self, "_stage_sr", None) != vh:
            self._stage_cw = cw
            self._stage_sr = vh
            self.stage.configure(scrollregion=(0, 0, cw, vh))
        if getattr(self, "status", None) is not None:
            self.status.configure(text=self._status_text())

    def _fit_right_col(self, content_w: int) -> None:
        """右栏宽度**跟着热图内容宽度走**（热图既不被裁也不被缩）。

        只在真的变了（>6px）时才改，避免和 `<Configure>` 互相触发成死循环。
        """
        want = int(max(self.boxes["ctl_w"] + 8, content_w + 40))
        if abs(want - self.boxes.get("right_w", 0)) < 6:
            return
        self.boxes["right_w"] = want
        self.boxes["stage_w"] = self.boxes["main_w"] + want + 40
        self.canvas.configure(width=want)
        self._sync_stage()
        self._sync_scrollregion()

    def _sync_scrollregion(self) -> None:
        w = max(self.canvas.winfo_width(), self.boxes["right_w"])
        h = max(self._inner.winfo_reqheight(), self.canvas.winfo_height())
        self.canvas.configure(scrollregion=(0, 0, w, h))
        self.status.configure(text=self._status_text())

    def on_shift_wheel(self, ev):
        """`Shift`+滚轮 = **横向滚动整个界面**（用户要求：水平滑动条针对整个界面）。"""
        step = self._wheel_step(ev)
        if step == 0:
            return "break"
        self.stage.xview_scroll(step, "units")
        return "break"

    @staticmethod
    def _wheel_step(ev) -> int:
        """滚轮事件 → 步数（负=上/左，正=下/右）。

        ⚠ Windows 的 `<MouseWheel>` 里 `num` **不是 4/5**，所以一律优先用 `delta`；
        `num` 只在 X11 的 Button-4/5 上兜底（2026-10-12 用户反馈"只能往下滚"的真因）。
        """
        delta = getattr(ev, "delta", 0) or 0
        num = getattr(ev, "num", None)
        if delta:
            mag = max(1, min(6, int(abs(delta)) // 120))
            return -mag if delta > 0 else mag
        if num in (4, 5):
            return -1 if num == 4 else 1
        return 0

    def on_wheel(self, ev) -> None:
        """滚轮滚动右栏（纵向）。

        ⚠ 2026-10-12 修（用户反馈"不管往上还是往下都只往下走"）：
        旧实现用 `ev.num == 4` 判"向上"。但 **Windows 的 `<MouseWheel>` 事件里 `num`
        既不是 4 也不是 5**（`%N` 对滚轮没有意义）⇒ 该条件恒假、
        `(num is None and delta > 0)` 也恒假 ⇒ 永远走 `+1`。
        现在**优先用 `delta`**（Windows：±120 的倍数），`num` 只在 X11 的 Button-4/5 上兜底。

        2026-10-12 晚：`Shift`+滚轮改由 `on_shift_wheel` 处理（横向滚**整个界面**）；
        热图查看器自己不再绑滚轮，所以滚到它上面时仍然滚右栏（一个纵向滚动条就够）。
        """
        step = self._wheel_step(ev)
        if step == 0:
            self._wheel_debug(ev)
            return "break"
        self.canvas.yview_scroll(step, "units")
        return "break"

    def _wheel_debug(self, ev) -> None:
        """把第一个"看不懂"的滚轮事件落盘（只写一次），便于远程定位平台差异。"""
        p = self.dir / "_wheel_debug.txt"
        if p.exists():
            return
        try:
            p.write_text("no usable delta/num; attrs=" + ", ".join(
                f"{k}={getattr(ev, k, None)!r}" for k in
                ("num", "delta", "state", "type", "keysym", "x", "y")), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    # ── 渲染 ──────────────────────────────────────────────────────────────
    def _to_photo(self, bgr, box):
        if bgr is None:
            return None
        im = self.Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        im.thumbnail(box, self.Image.LANCZOS)
        self._last_pil = im            # 供 selftest 复核"屏幕上到底显示了什么"
        ph = self.ImageTk.PhotoImage(im)
        self._imgs.append(ph)
        return ph

    def _put(self, label, bgr, box, placeholder=""):
        ph = self._to_photo(bgr, box)
        self._shown_pil[label] = self._last_pil
        if ph is None:
            label.configure(image="", text=placeholder, fg="#666", height=1)
        else:
            label.configure(image=ph, text="")

    def _zoom_render(self, base, cx, cy, box, eff, **kw):
        """按"目标有效放大倍数"裁 ROI：显示尺寸固定，所以裁得越小越放得大。"""
        r = max(18, int(box[0] / (2.0 * eff)))
        scale = box[0] / (2.0 * r)
        return br.crop_zoom(base, cx, cy, r=r, scale=scale,
                            label=f"{kw.pop('label', '')} {eff:g}x", **kw)

    def show(self) -> None:
        it = self.items[self.idx]
        self._imgs.clear()
        vid = it["video_id"]
        anchor = int(it["frame"])
        vpath, cpath, is_train = self.item_paths(it)
        rows = self.rows_of(vid, cpath)
        ann = self.ann_of(vid) if is_train else {}
        if vid not in self.src._vids:          # 首次访问这段视频要解码整段（约 1~2 秒）
            self.status.configure(text=f"正在载入视频 {vid}（首次解码整段，请稍候）…")
            self.root.update_idletasks()
        n = self.src.count(vid, vpath)
        f = max(0, min(anchor + self.offset, max(0, n - 1)))
        self.offset = f - anchor

        base = self.src.bgr(vid, vpath, f)
        if base is None:                        # 视频不可用 → 回退到预渲染图
            k_full, k_zoom = MODE_KEY[_fallback_mode(self.layers)]
            fb = self._read_img(it.get(k_full))
            self.last_main = fb                 # 保持一致，便于自检/排障
            self._put(self.lb_main, fb,
                      (self.boxes["main_w"], self.boxes["main_h"]), "(缺视频与图)")
            self._put(self.lb_zoom, self._read_img(it.get(k_zoom)), self.boxes["zoom"], "")
            self._put(self.lb_strip, self._read_img(it.get("img_strip")), self.boxes["strip"], "")
            self._put(self.lb_ball, self._read_img(it.get("img_ball")), self.boxes["ball"], "")
            self.heat_view.set_images(full=self._read_img(it.get("img_heat_full")),
                                      zoom=self._read_img(it.get("img_heat")),
                                      pure=None, note="（视频缺失：这是 build_review 预渲染的热图）")
            self._strip_img = self._read_img(it.get("img_strip"))
            self._update_texts(it, None, None)
            return

        det = br.detect_at(rows, f)
        rec = ann.get(f)
        ball = rec["ball"] if rec else None
        people = rec["people"] if rec else []
        table = rec["table"] if rec else None
        gtl = None if is_train else self.gt_near(vid, f)
        pred = None
        if (not is_train) and f == anchor and it["cat"].startswith("VAL_FP"):
            pred = (it["row"]["x"], it["row"]["y"])
        # ⚠ 2026-10-12：`vdet`（喂给绘制函数的检测）现在由**图层**决定，不再由 mode 字符串决定；
        #    `det` 本身始终保留（状态条要告诉人"本帧模型有没有检出"）。
        mode = self.mode
        L = self.layers
        vdet = det if "model" in L else None
        cx, cy = it["center"]

        # ── 合成补点：**必须先画在图上、再 _put** ─────────────────────────
        # 旧版先 `_put()`（把图转成 PhotoImage 定格）再画标记 ⇒ 主画面上**从来没画上过**。
        # 现在补点在"还有任何图层打开"时、且只在锚点帧上画（翻到邻帧本就没有这个点）。
        _fl = it.get("fill")
        _draw_fill = bool(_fl) and f == anchor and bool(L)
        _gt_pt = None
        if ball is not None:
            _gt_pt = ((ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0)
        _fill_lbl = ("FILL d=%.0fpx %s" % (_fl.get("dist", float("nan")),
                                           "IN" if _fl.get("in_50px") else "OUT")
                     if _fl else "")

        main = br.draw_full(base, ball=ball, people=people, table=table, det=vdet,
                            pred=pred, gt_landing=gtl,
                            label=f"{it['id']} {vid}  frame {f}"
                                  + (f"  (anchor {anchor}, {self.offset:+d})" if self.offset else
                                     f"  (anchor {anchor})"),
                            mode=mode, layers=L)
        if _draw_fill:
            fill_on_tile(main, (_fl["x"], _fl["y"]), 1.0, label=_fill_lbl,
                         gt_pt=_gt_pt, origin=(0.0, 0.0))
        self._put(self.lb_main, main, (self.boxes["main_w"], self.boxes["main_h"]))
        self.last_main = main                 # 供自检/排障读取（证明翻帧真的换了画面）

        # ── 放大 ROI：**必须同时容下 GT 与补点**（几何与离线自检共用 roi_geometry）──
        zcx, zcy, zr, zscale = roi_geometry(
            it["center"], _gt_pt,
            (vdet[0], vdet[1]) if vdet else None,
            (_fl["x"], _fl["y"]) if _draw_fill else None,
            float(self.boxes["zoom"][0]))
        zoom = br.crop_zoom(base, zcx, zcy, ball=ball, people=people, table=table,
                            det=vdet, pred=pred, gt_landing=gtl, mode=mode, layers=L,
                            r=zr, scale=zscale, label=f"f{f}  ROI x{zscale:.2f}")
        # ⚠ tile 原点必须参与换算：crop_zoom 把 (zcx,zcy) 附近的窗口裁出来再放大，
        #   所以补点在 tile 里的位置 = (fill - 原点) * zscale（旧代码漏了这一步）
        x0z, y0z, _x1z, _y1z = br.crop_rect(zcx, zcy, base.shape[1], base.shape[0], zr)
        if _draw_fill:
            fill_on_tile(zoom, (_fl["x"], _fl["y"]), zscale, label="",
                         gt_pt=_gt_pt, origin=(x0z, y0z))
        self._put(self.lb_zoom, zoom, self.boxes["zoom"], "(缺图)")

        bc = cyc = None
        if ball is not None:
            bc = ((ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0)
        cyc = (det[0], det[1]) if det else None
        anchor_pt = bc or cyc or (cx, cy)
        anchor_name = "GT(标注)" if bc else ("MODEL(模型)" if cyc else "ROI")
        ball_img = self._ball_render(base, anchor_pt, self.boxes["ball"][0],
                                     label=f"f{f} ball x6 @{anchor_name}")
        self._put(self.lb_ball, ball_img, self.boxes["ball"], "(缺球特写)")

        hm = None
        heat_ph_text = ""
        # 热图缓存 val / train 都有（train 于 2026-10-11 补上）；缺了就写出具体视频+帧号
        # 2026-10-12：改读**三通道**（一次 IO），因为实测漏检帧上球在 ch0/ch2 是 0.84~0.86
        # 的圆点、在官方用的 ch1 里只有 0.38~0.53 ⇒ 判读时需要看到三个通道的数字。
        h3 = br.heat_vol_at(vid, f, "train" if is_train else "val")
        h_full = h_pure = None
        if h3 is None:
            heat_ph_text = (f"热图缓存未命中：{vid} 第 {f} 帧"
                            f"（set={'train' if is_train else 'val'}；"
                            f"跑 A_tools.check_heat_cache 核）")
        else:
            extra: dict = {}
            # 热图**渲染框跟着原帧宽度走**（720p→1280、1080p→1920）：原帧越宽，放大面板
            # 的 tile 放大倍数上限越高，判读时看得越清；GUI 与离线自检共用这个函数。
            hbox = heat_render_box(base.shape[1])
            hm, full_g = br.heat_panel_poi(
                base, h3[1], cx, cy, box=hbox, det=det,
                poi=it["center"],
                fill=((_fl["x"], _fl["y"]) if _draw_fill else None),
                poi_tag=("GT" if ball is not None else "DET"),
                label=f"HEAT f{f}", heat3=h3, out_full=extra)
            # 整帧热图：把关注的三个点也画上去（坐标随缩放一起走 ⇒ 先定 scale 再画）
            # ⚠ 只有"本帧确实有 GT 球标注"时才把关注点画成绿圈(GT)：`_mark_on_tile` 的标签
            #   是写死的 "GT"，而 TR_FP / VAL_FP 这类帧的关注点其实是**检出点** ——
            #   标错名字比不标更糟 ⇒ 那些帧只画红叉(检出)，关注点由聚光与白框指示。
            full_g = _annotate_full_heat(full_g, scale=_fit_scale(full_g),
                                         poi=(it["center"] if ball is not None else None),
                                         fill=((_fl["x"], _fl["y"]) if _draw_fill else None),
                                         det=det)
            h_full = full_g
            h_pure = _fit_w(extra.get("pure"))     # 与整帧叠加图同一个宽度上限
        # ⚠ 热图**不再 `thumbnail` 压扁** —— 原尺寸交给 HeatViewer，右栏宽度随后按它的
        #   内容宽度撑开；横向看不全时用**窗口底部那条整界面滑动条**（往右拖，左侧主画面
        #   滑出视口是预期行为）。
        self.heat_view.set_images(full=h_full, zoom=hm, pure=h_pure, note=heat_ph_text)
        self._fit_right_col(self.heat_view.content_w())

        # ── 连拍条：**每一帧都以那一帧自己的球点为中心**（用户 2026-10-12 反馈 1）────
        win = list(range(f - 3, f + 4))

        def _pt(ff):
            return strip_known_pt(ff, vid=vid, is_train=is_train, ann=ann,
                                  rows=rows, gts=self.gts)

        cents = br.strip_centers(win, _pt, (cx, cy))
        strips = []
        strip_tags = []
        strip_pts = []                         # 每格里"球点"的格内坐标（供按行对齐拼接）
        for d in range(-3, 4):
            ff = f + d
            im = self.src.bgr(vid, vpath, ff)
            if im is None:
                continue
            r2 = ann.get(ff) if is_train else None
            fcx, fcy, ftag = cents.get(ff, (cx, cy, "锚点"))
            tile = br.crop_zoom(
                im, fcx, fcy, ball=(r2 or {}).get("ball"),
                det=(br.detect_at(rows, ff) if "model" in L else None),
                r=110, scale=1.0, mode=mode, layers=L,
                label=f"f{ff} @{ftag}" + ("  <== THIS" if d == 0 else ""))
            # 把"这一帧的中心点"用十字标出来（同时证明每帧都在追球，不是固定窗口）。
            # ⚠ 格内坐标 = 原图坐标 − 裁剪原点；`crop_zoom` 的 34px 标题条是**覆盖**在原图
            #   顶部而不是新增行，所以这里**不能**再加 34。
            sxo, syo, _sx1, _sy1 = br.crop_rect(fcx, fcy, im.shape[1], im.shape[0], 110)
            px_in = (fcx - sxo, fcy - syo)
            cv2.drawMarker(tile, (int(round(px_in[0])), int(round(px_in[1]))),
                           (255, 255, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
            if _draw_fill and d == 0:            # 连拍条里也把补点画出来（同一套坐标换算）
                fill_on_tile(tile, (_fl["x"], _fl["y"]), 1.0, gt_pt=_gt_pt,
                             origin=(sxo, syo))
            strips.append(tile)
            strip_pts.append(px_in)
            strip_tags.append(f"f{ff}@{ftag}")
        if strips:
            # ⚠ 用 br.strip_concat 按"球点所在行"对齐后再拼：各格高度可能不同
            #   （裁剪被画面上下边缘夹住），直接取最小高度会把球切掉。
            self._strip_img = br.strip_concat(strips, strip_pts)
            self._put(self.lb_strip, self._strip_img, self.boxes["strip"], "")
            self._strip_last = strips          # 供离线自检复核"球在不在 tile 里"
            self._strip_tags = strip_tags
        else:
            self._strip_img = None
            self._put(self.lb_strip, None, self.boxes["strip"], "")
            self._strip_last = []
            self._strip_tags = []

        self._update_texts(it, det, ball)

    @staticmethod
    def _ball_render(base, pt, width, label=""):
        """球特写：按目标显示宽度反推裁多大，保证有效放大 = 6×。"""
        r = max(14, int(width / (2 * 6.0)))
        return br.ball_closeup(base, pt[0], pt[1], r=r, scale=width / (2.0 * r),
                               label=label)

    def _read_img(self, rel):
        if not rel:
            return None
        p = self.dir / rel
        return cv2.imread(str(p)) if p.exists() else None

    # ── 备注：严格"一条样本一份"，绝不沿用上一条 ──────────────────────────
    def _note_focus(self, on: bool) -> None:
        self.note_entry.configure(bg="#6b4a00" if on else "#222")
        self._sync_note_state()

    def _sync_note_state(self) -> None:
        focused = self.root.focus_get() is self.note_entry
        txt = self.note_var.get().strip()
        if focused:
            self.note_state.configure(
                text="⚠ 备注输入中：此时数字键会打进备注框（不会判定）。"
                     "按【回车】存好并跳下一例，按【Esc】退出备注；退出后数字键才是判定原因。",
                fg="#ff8c00")
        elif txt:
            self.note_state.configure(text=f"本条备注（只属于这一例）：{txt}", fg="#7f7")
        else:
            self.note_state.configure(text="", fg="#888")

    def clear_note(self) -> None:
        self.note_var.set("")
        self.root.focus_set()
        self._sync_note_state()

    def _stash_note(self) -> None:
        """离开当前样本前把备注落盘：有判定 → 写进该样本；只写备注 → 写 notes_only.jsonl。"""
        txt = self.note_var.get().strip()
        it = self.items[self.idx]
        lab = self.labels.get(it["id"])
        if lab is not None:
            if (lab.get("note") or "") != txt:
                lab["note"] = txt
                self.save()
        elif txt and self.notes_only.get(it["id"]) != txt:
            self.notes_only[it["id"]] = txt
            self._save_notes_only()
        self._sync_note_state()

    def _save_notes_only(self) -> None:
        rows = [{"id": k, "note": v,
                 "ts": datetime.now(CST).isoformat(timespec="seconds")}
                for k, v in sorted(self.notes_only.items())]
        self.notes_only_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    def _set_item(self, new_idx: int) -> None:
        """切换样本的唯一入口：先把备注落到旧样本，再切、再显示。"""
        self._stash_note()
        self.idx = max(0, min(len(self.items) - 1, new_idx))
        self.offset = 0
        if self.has_marks:
            self._load_marks(self.items[self.idx])
        self.show()

    def _update_texts(self, it, det, ball) -> None:
        self.reflection = bool(self.labels.get(it["id"], {}).get("reflection", False))
        # ⚠ 备注必须**每条样本单独载入**：上一版漏了这句，备注会沿用上一条（用户已反馈）
        self.note_var.set(self.labels.get(it["id"], {}).get("note")
                          or self.notes_only.get(it["id"]) or "")
        self.refl_btn.configure(text=f"f  反光：{'开' if self.reflection else '关'}",
                                bg="#7a5c00" if self.reflection else "#2b2b2b")
        self._sync_layer_ui()
        self.frame_lbl.configure(
            text=f"当前帧 {int(it['frame']) + self.offset}（锚点 {it['frame']}，"
                 f"偏移 {self.offset:+d}）｜视图 {self.mode}：{layers_text(self.layers)}"
                 f"｜连拍条每帧追球（tile 标签写 @GT/@DET/@插值）")

        if det:
            self.badge.configure(text=f"本帧模型：已检出 ✓\nconf={det[2]:.3f}  "
                                      f"({det[0]:.0f},{det[1]:.0f})",
                                 bg="#0b6b0b", fg="#ffffff")
        else:
            self.badge.configure(text="本帧模型：未检出 ✗\n（这一帧没有红圈）",
                                 bg="#8b1a1a", fg="#ffffff")
        # ★ 补帧例：右上角状态块直接变橙，写明"本帧是补的、补在哪、差多少"（用户要求一眼可见）
        _flb = it.get("fill")
        if _flb and self.offset == 0:
            self.badge.configure(
                text=(f"★ 本帧 = 合成补帧\n橙圈 ({_flb['x']:.0f},{_flb['y']:.0f})\n"
                      f"离球心 {_flb.get('dist', float('nan')):.0f}px  "
                      f"{'在50px内 ✓' if _flb.get('in_50px') else '超出50px ✗'}"),
                bg="#8a4b00", fg="#ffffff")
        lab = self.labels.get(it["id"])
        gt_txt = ("标注绿圈：有" if ball is not None else "标注绿圈：无")
        _fl = it.get("fill")
        if _fl:
            fill_txt = (f"\n本帧 = **合成补帧**（折线交点）：补点 "
                        f"({_fl['x']:.0f},{_fl['y']:.0f})  离真实球心 "
                        f"{_fl.get('dist', float('nan')):.1f}px"
                        f"（{'在' if _fl.get('in_50px') else '不在'} 50px 内）"
                        f"  补点处热图响应 {_fl.get('resp_pred', float('nan')):.3f}"
                        f"  真实球心处响应 {_fl.get('resp_gt', float('nan')):.3f}"
                        f"  自动分类：{_fl.get('cls', '')}"
                        f"  左右邻帧 conf {_fl.get('nconf', '')}")
        else:
            fill_txt = "\n本帧 = 检测帧（模型原始输出，不是补的）"
        self.info.configure(text=(
            f"[{self.idx+1}/{len(self.items)}]  id={it['id']}  {it['cat_zh']}"
            f"   视频 {it['video_id']}  锚点帧 {it['frame']}  "
            f"视角 {it.get('angle') or '训练集'}   {gt_txt}\n"
            f"自动初判：{it['auto_guess']}" + fill_txt
            + (f"\n已判定：{lab['cause_key']} {lab['cause_zh']}"
               + ("  [反光]" if lab.get("reflection") else "")
               + ("  补充标记：" + "；".join(f"{k}={v}" for k, v in
                                             (lab.get("marks") or {}).items())
                  if lab.get("marks") else "")
               + (f"  备注：{lab['note']}" if lab.get("note") else "") if lab else "")))
        if self.has_marks:
            self._refresh_marks()
        self._sync_note_state()
        self._sync_scrollregion()

    def _status_text(self) -> str:
        need = self._inner.winfo_reqheight() > self.canvas.winfo_height()
        extra = "（右栏可滚：滚轮 / ↑↓）" if need else ""
        cw = int(getattr(self, "_stage_cw", 0))
        vw = self.stage.winfo_width() if getattr(self, "stage", None) else 0
        htxt = (f"｜整界面宽 {cw}px > 窗口 {vw}px：拖底部水平条 / Shift+滚轮 / Shift+←→ "
                f"左右看「完整热图」（左侧主画面会被滑出，正常）" if cw > vw + 4 else "")
        return (f"视图 {self.mode}［{layers_text(self.layers)}］  帧偏移 {self.offset:+d}  "
                f"已判 {len(self.labels)}/{len(self.items)}   "
                f"1-9/0/d=判定  ←→=翻帧  Home=锚点  v=视图  a/m/r/p/t=图层  x=红圈  "
                f"f=反光  e=备注  b/s=样本  g=下一未判  q=退出 {extra}{htxt}")

    # ── 操作 ──────────────────────────────────────────────────────────────
    def step_frame(self, d: int) -> None:
        it = self.items[self.idx]
        anchor = int(it["frame"])
        vpath, _, _ = self.item_paths(it)
        n = self.src.count(it["video_id"], vpath)      # 用**实际解出的帧数**做边界
        lo, hi = -anchor, n - 1 - anchor
        new = max(lo, min(self.offset + d, hi))
        if new == self.offset:
            self.frame_lbl.configure(
                text=f"已到视频边界（帧 {anchor + self.offset} / 共 {n} 帧），"
                     f"不能再{'后' if d > 0 else '前'}翻")
        else:
            self.offset = new
            self.show()
        self.root.focus_set()

    def goto_anchor(self) -> None:
        self.offset = 0
        self.show()
        self.root.focus_set()

    def cycle_mode(self) -> None:
        """`v`：按预设顺序循环（all → GT+模型 → 只看GT → 标注(含人/台框) → 干净）。"""
        cur = layers_preset(self.layers)
        i = br.MODE_ORDER.index(cur) if cur in br.MODE_ORDER else -1
        name = br.MODE_ORDER[(i + 1) % len(br.MODE_ORDER)] if i >= 0 else br.MODE_ORDER[0]
        self.set_layers(set(br.MODE_LAYERS[name]), name)

    def toggle_layer(self, key: str) -> None:
        """单层开关（`a/m/r/p/t` 与勾选按钮共用）。"""
        s = set(self.layers)
        s.symmetric_difference_update({key})
        self.set_layers(s, layers_preset(s))

    def set_layers(self, layers, mode: str | None = None) -> None:
        self.layers = set(layers)
        self.mode = mode or layers_preset(self.layers)
        self._sync_layer_ui()
        self.show()
        self.root.focus_set()

    def _sync_layer_ui(self) -> None:
        """按钮底色 + 文字提示与 `self.layers` 保持一致（键盘改的也要反映到界面）。"""
        for k, b in self._layer_btns.items():
            on = k in self.layers
            b.configure(bg="#1f6f3f" if on else "#2b2b2b",
                        relief="sunken" if on else "raised")
        self.layer_lbl.configure(
            text=f"当前：{br.MODE_ZH.get(self.mode, self.mode)}"
                 f"（{layers_text(self.layers)}）\n"
                 f"绿=标注员 红=模型 黄=模型预测 蓝=球员/裁判 青=球台"
                 + ("" if not self.has_marks else " 橙=合成补点"))
        if getattr(self, "mode_btn", None) is not None:
            self.mode_btn.configure(text=f"v  视图：{self.mode}")

    def toggle_marker(self) -> None:
        """`x` / 点图片：开关**模型红圈**那一层（等价于 toggle_layer('model')）。"""
        self.toggle_layer("model")

    def first_unlabeled(self) -> int:
        for i, it in enumerate(self.items):
            if it["id"] not in self.labels:
                return i
        return 0

    def next_unlabeled(self) -> int:
        for j in range(self.idx + 1, len(self.items)):
            if self.items[j]["id"] not in self.labels:
                return j
        for j in range(0, self.idx):
            if self.items[j]["id"] not in self.labels:
                return j
        return self.idx

    def click_assign(self, key: str) -> None:
        self.assign(key)
        self.root.focus_set()

    def assign(self, key: str) -> None:
        it = self.items[self.idx]
        zh = dict(self.causes).get(key, "?")
        self.labels[it["id"]] = {
            "id": it["id"], "cat": it["cat"], "cat_zh": it["cat_zh"],
            "video_id": it["video_id"], "frame": it["frame"],
            "angle": it.get("angle"), "det": it.get("det"),
            "cause_key": key, "cause_zh": zh,
            "reflection": self.reflection, "note": self.note_var.get().strip(),
            # 本轮新增（旧队列这几项为空/False，不影响任何旧产物）
            "frame_kind": it.get("frame_kind") or ("合成补帧" if it.get("fill")
                                                   else "检测帧"),
            "is_fill": bool(it.get("fill")),
            "fill": it.get("fill"),
            "marks": dict(self.mark_state),
            "ts": datetime.now(CST).isoformat(timespec="seconds")}
        self.save()
        self._set_item(min(self.idx + 1, len(self.items) - 1))

    def toggle_reflection(self) -> None:
        self.reflection = not self.reflection
        self.refl_btn.configure(text=f"f  反光：{'开' if self.reflection else '关'}",
                                bg="#7a5c00" if self.reflection else "#2b2b2b")
        self.root.focus_set()

    def save(self) -> None:
        rows = [self.labels[k] for k in sorted(self.labels)]
        self.labels_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            extra = ["帧类型", "补对了吗", "在50px内", "球可见", "失败原因", "补点x",
                     "补点y", "补点离球心px"] if self.has_marks else []
            w.writerow(["id", "类别", "视频", "帧", "视角", "原因代码", "原因",
                        "反光", "备注", "检测x", "检测y", "conf", "判定时间"] + extra)
            for r in rows:
                d = r.get("det") or [None, None, None]
                mk = r.get("marks") or {}
                fl = r.get("fill") or {}
                ex = ([r.get("frame_kind") or "", mk.get("fill_ok", ""),
                       mk.get("in50", ""), mk.get("visible", ""),
                       mk.get("reason", ""), fl.get("x"), fl.get("y"),
                       fl.get("dist")] if self.has_marks else [])
                w.writerow([r["id"], r["cat_zh"], r["video_id"], r["frame"],
                            r.get("angle") or "", r["cause_key"], r["cause_zh"],
                            "Y" if r.get("reflection") else "", r.get("note", ""),
                            d[0], d[1], d[2], r["ts"]] + ex)

    def on_key(self, ev) -> None:
        k = ev.keysym
        if self.root.focus_get() is self.note_entry:
            if k in ("Return", "KP_Enter", "Escape"):
                self.root.focus_set()
                if k != "Escape":
                    self._set_item(self.idx + 1)
                else:
                    self._stash_note()
                    self.show()
            return
        if k in dict(self.causes):
            self.assign(k)
        elif k == "Left" and (ev.state & 0x0001):        # Shift+← = 整个界面左移
            self.stage.xview_scroll(-1, "units")
        elif k == "Right" and (ev.state & 0x0001):       # Shift+→ = 整个界面右移
            self.stage.xview_scroll(1, "units")
        elif k == "Left":
            self.step_frame(-1)
        elif k == "Right":
            self.step_frame(1)
        elif k == "Home":
            self.goto_anchor()
        elif k.lower() == "v":
            self.cycle_mode()
        elif k.lower() == "x":
            self.toggle_marker()
        elif k.lower() in ("a", "m", "r", "p", "t"):
            # 单层开关（2026-10-12）：a=GT标注 m=模型红圈 r=预测落点黄框
            #                      p=球员/裁判蓝框 t=球台青框
            self.toggle_layer({"a": "gt", "m": "model", "r": "pred",
                               "p": "people", "t": "table"}[k.lower()])
        elif k.lower() == "f":
            self.toggle_reflection()
        elif k.lower() == "e":
            self.note_entry.focus_set()
            self.note_entry.icursor("end")
            self._sync_note_state()
        elif k.lower() == "b":
            self._set_item(self.idx - 1)
        elif k.lower() == "s":
            self._set_item(self.idx + 1)
        elif k.lower() == "g":
            self._set_item(self.next_unlabeled())
        elif k in ("Up", "Down"):
            self.canvas.yview_scroll(-3 if k == "Up" else 3, "units")
        elif k in ("Prior", "Next"):
            self.canvas.yview_scroll(-1 if k == "Prior" else 1, "pages")
        elif k.lower() == "q" or k == "Escape":
            self._stash_note()
            self.save()
            self.root.destroy()
        elif k.lower() == "h":
            from tkinter import messagebox
            messagebox.showinfo("帮助 · 全部按键", "\n".join(
                f"{a}   {b}" for a, b in LEGEND) + "\n\n颜色：\n" +
                "\n".join(t for _, t in COLOR_LEGEND) + "\n\n视图图层（可任意组合）：\n" +
                "\n".join(f"{LAYER_KEY_HINT[kk]}   {br.LAYER_ZH[kk]}" for kk in br.LAYER_KEYS)
                + "\n\n热力图区：① 整帧热图 ② 关注点放大 ②b 纯热图（勾选框控制）；"
                  "\n图按原尺寸显示，装不下就用横/竖滑动条或按住鼠标拖动平移。"
                + "\n\n判定原因代码：\n" +
                "\n".join(f"{k2}   {v2}" for k2, v2 in self.causes))

    def summary(self) -> str:
        c = collections.Counter(r["cause_key"] for r in self.labels.values())
        refl = sum(1 for r in self.labels.values() if r.get("reflection"))
        parts = [f"{k}×{c[k]}" for k in sorted(c)]
        return f"共判定 {len(self.labels)} 例；原因分布 {parts}；标记反光 {refl} 例"


def main() -> int:
    ap = argparse.ArgumentParser(description="逐帧人工判定 GUI")
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--relabel", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    d = Path(a.dir)
    items = load_jsonl(d / "items.jsonl")
    if not items:
        print(f"没有队列：{d / 'items.jsonl'} 不存在或为空。先跑 build_review.py")
        return 2
    causes = [(c["key"], c["zh"]) for c in
              json.loads((d / "causes.json").read_text(encoding="utf-8"))]
    try:
        import tkinter as tk
    except Exception as e:  # noqa: BLE001
        print(f"无法导入 tkinter：{e}")
        return 3
    try:
        root = tk.Tk()
    except Exception as e:  # noqa: BLE001
        print(f"无法创建窗口（没有可用桌面会话）：{e}")
        return 4
    app = App(root, items, causes, d, d / "labels.jsonl", a.relabel)
    if a.selftest:
        # 自检**不弹窗**：2026-10-12 用户在自检里看到一个"卡死"的窗口（我在 report() 里循环
        # 跑了 35 例，Tk 主循环被阻塞）⇒ 自检一律隐藏窗口，绝不再打扰人。
        try:
            root.withdraw()
        except Exception:  # noqa: BLE001
            pass
        print(f"selftest: 队列 {len(items)} 例；字体={app.F[0]}；"
              f"判定按钮 {len(app.causes)} 个（含 d）［窗口已隐藏］")

        def report():
            root.update_idletasks()
            app._relayout()
            app._sync_scrollregion()
            app._set_item(0)                 # 固定用队列第 1 例（帧余量充足）做帧浏览自检
            it = app.items[0]
            vpath, _, _ = app.item_paths(it)
            n = app.n_frames(it["video_id"])
            if not Path(vpath).exists():
                print(f"          ⚠ 视频不存在：{vpath}")
            a0 = app.src.bgr(it["video_id"], vpath, int(it["frame"]))
            print(f"          帧源自检：video={it['video_id']} n_frames={n} "
                  f"anchor={it['frame']} 取帧={'OK' if a0 is not None else 'None'} "
                  f"({Path(vpath).name})")
            ok1 = a0 is not None
            app.step_frame(1)
            root.update_idletasks()
            f2 = int(it["frame"]) + app.offset
            ok2 = app.src.bgr(it["video_id"], vpath, f2) is not None
            app.step_frame(-1)
            root.update_idletasks()
            ok3 = app.src.bgr(it["video_id"], vpath, f2 - 1) is not None
            rw = root.winfo_width()
            cw = app.canvas.winfo_width()
            cx = app.canvas.winfo_rootx() - app.stage.winfo_rootx()
            ih, vh = app._inner.winfo_reqheight(), app.canvas.winfo_height()
            # ⚠ 2026-10-12 晚起：右栏**故意**比窗口宽（热图原尺寸），所以"右栏被截断"
            #   不再算错误 —— 横向由窗口底部那条整界面滑动条负责（下面单独打印行程）。
            print(f"          窗口 {rw}x{root.winfo_height()}；右栏在舞台内的 x={cx} "
                  f"宽={cw}（舞台可视宽 {app.stage.winfo_width()}；超出的部分靠底部水平条看）")
            print(f"          主画面格子 {app.boxes['main_w']}x{app.boxes['main_h']}"
                  f"（16:9 实际显示 {min(app.boxes['main_w'], int(app.boxes['main_h']*16/9))}"
                  f"x{min(app.boxes['main_h'], int(app.boxes['main_w']*9/16))}）；"
                  f"连拍条 {app.boxes['strip']}")
            print(f"          帧浏览 锚点={ok1} 下一帧={ok2} 回退一帧={ok3}；"
                  f"右栏内容 {ih}/{vh}px -> {'需滚动' if ih > vh else '一屏放得下'}")
            # ── 2026-10-12 新增两项自检：连拍条"追球" + 热图查看器 ──────────────
            print(f"          视图图层 {sorted(app.layers)}（预设 {app.mode}）；"
                  f"图层按钮 {len(app._layer_btns)} 个")
            tiles = getattr(app, "_strip_last", [])
            if tiles:
                hh, ww = tiles[0].shape[:2]
                print(f"          连拍条 {len(tiles)} 格 {ww}x{hh}；每格的中心来源："
                      f"{getattr(app, '_strip_tags', [])}")
                print(f"            各格宽度 {sorted(set(int(t.shape[1]) for t in tiles))}"
                      f"（每帧按**自己那一帧**的球点裁剪；宽度不同=裁剪被视频边界夹住）")
            else:
                print("          连拍条：本帧没有可用 tile")
            hv = app.heat_view
            shown = {k: (v.size if v is not None else None) for k, v in hv.pil.items()}
            print(f"          热图查看器（**自己不带滑动条**，原尺寸）：显示的面板 {shown}；"
                  f"内容宽 {hv.content_w()}px；本帧面板渲染框 "
                  f"{heat_render_box(int(app.last_main.shape[1]))}（上限 {app.boxes['heat']}）")
            # ── 整界面水平滑动条（用户 2026-10-12 晚的要求）─────────────────────
            cw = int(getattr(app, "_stage_cw", 0))
            vw = app.stage.winfo_width()
            print(f"          舞台：内容总宽 {cw}px / 可视 {vw}px ⇒ "
                  f"{'需要横向滚动（左侧主画面会被滑出，正常）' if cw > vw + 4 else '一屏放得下'}；"
                  f"右栏宽 {app.boxes['right_w']}（控制面板 {app.boxes['ctl_w']}）")
            print(f"            左栏主画面 {app.boxes['main_w']}px + 右栏热图 {hv.content_w()}px "
                  f"⇒ 水平条行程 {max(0, cw - vw)}px；热图横向{'未被裁' if app.boxes['right_w'] >= hv.content_w() else '被裁!'}"
                  f"、未被缩放（{shown.get('full')} == 原帧等比尺寸）")
            # 证明"翻帧真的换了画面"（不是只换标签）
            import numpy as _np
            shots = {}
            for off in (-2, 0, 2):
                app.offset = off
                app.show()
                root.update_idletasks()
                shots[off] = app.last_main.copy()
            app.offset = 0
            app.show()
            base0 = shots[0].astype(int)
            d_m2 = _np.abs(shots[-2].astype(int) - base0).mean()
            d_p2 = _np.abs(shots[2].astype(int) - base0).mean()
            print(f"          翻帧画面差异：-2帧 {d_m2:.2f} / +2帧 {d_p2:.2f} "
                  f"（>0.5 表示画面确实换了）")

            # ── 补点例专项：橙圈到底有没有画到屏幕上 ──────────────────────
            def n_orange(pil):
                if pil is None:
                    return -1
                a = _np.asarray(pil.convert("RGB"), dtype=_np.int16)
                r, g, b = a[..., 0], a[..., 1], a[..., 2]
                return int(((r > 200) & (g > 90) & (g < 190) & (b < 90)).sum())

            fi = next((i for i, x in enumerate(app.items) if x.get("fill")), None)
            if fi is not None:
                app._set_item(fi)
                root.update_idletasks()
                itf = app.items[fi]
                fl = itf["fill"]
                hs = app.heat_view.shown("zoom")
                print(f"          补点例自检：id={itf['id']} {itf['video_id']} "
                      f"f{itf['frame']}  view={app.mode}  "
                      f"fill=({fl['x']:.0f},{fl['y']:.0f}) dist={fl['dist']}px")
                print(f"            橙色像素数：主图={n_orange(app._shown_pil.get(app.lb_main))}"
                      f"  放大ROI={n_orange(app._shown_pil.get(app.lb_zoom))}"
                      f"  连拍条={n_orange(app._shown_pil.get(app.lb_strip))}"
                      f"  热图放大面板={n_orange(hs)}")
                print(f"            热图查看器显示（原尺寸）：{ {k: (v.size if v else None) for k, v in app.heat_view.pil.items()} }"
                      f"  请求 整帧≤{FULL_HEAT_W} / 放大 {heat_render_box(int(app.last_main.shape[1]))}"
                      f" -> {'OK（未缩放）' if not hs or hs.size[0] >= 300 else '过小!'}")
            if os.environ.get("PP_SELFTEST_ALL_FILLS"):
                # ⚠ 千万不要在这里循环跑很多例：Tk 主循环会被阻塞 ⇒ 窗口"卡死"（已踩过一次）。
                #    全量补点标记校验请用**完全不弹窗**的离线脚本：
                #    `.venv\Scripts\python A_audit\check_fill_marks.py`
                print("          （全量补点标记校验请用 A_audit/check_fill_marks.py，不弹窗）")
            # 自检收尾：把帧偏移复位到锚点（否则最后停在 +2 帧，那一帧本来就没有补点标记
            # —— 用户上次看到 "Frame187" 就是这个原因）
            app.offset = 0
            app.show()
            root.after(600, root.destroy)

        root.after(500, report)
        root.mainloop()
        print("selftest OK（窗口已自动关闭，未写入任何标签）")
        return 0
    root.mainloop()
    print(app.summary())
    print(f"标签：{d / 'labels.jsonl'}\n表格：{d / 'labels.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
