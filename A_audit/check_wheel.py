#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A_audit/check_wheel.py —— **不依赖窗口**的滚轮方向单元测试。

背景（2026-10-12 用户反馈）："右侧的鼠标滑轮，无论向上还是向下滑，都只会向下走。"
根因：旧实现用 `ev.num == 4` 判"向上"，但 **Windows 的 `<MouseWheel>` 事件里 `num`
既不是 4 也不是 5**（`%N` 对滚轮没有意义）⇒ 条件恒假 ⇒ 永远走 `+1`。

本脚本不需要 Tk：把 `App.on_wheel` / `App.on_shift_wheel` 绑到一个假对象上，喂进各种
平台的假事件，断言**滚的是哪根轴、往哪个方向**（`yview_scroll` = 右栏纵向、
`stage.xview_scroll` = 整个界面横向，见 2026-10-12 晚用户第二次修正）。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

for _s in ("stdout", "stderr"):
    try:
        getattr(sys, _s).reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from review_gui import App  # noqa: E402


class FakeCanvas:
    def __init__(self):
        self.calls = []

    def yview_scroll(self, step, unit):
        self.calls.append((step, unit))


class FakeCanvasXY(FakeCanvas):
    """热图查看器的画布：**横竖都要能滚**（2026-10-12 新增）。"""

    def __init__(self):
        super().__init__()
        self.xcalls = []

    def xview_scroll(self, step, unit):
        self.xcalls.append((step, unit))


class FakeEv:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeApp:
    on_wheel = App.on_wheel
    _wheel_debug = App._wheel_debug
    _wheel_step = staticmethod(App._wheel_step)

    def __init__(self, d):
        self.canvas = FakeCanvas()
        self.dir = Path(d)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="wheel_"))
    cases = [
        ("Windows 上滚  delta=+120 num=0", dict(delta=120, num=0), -1),
        ("Windows 下滚  delta=-120 num=0", dict(delta=-120, num=0), +1),
        ("Windows 上滚  delta=+120 num=4", dict(delta=120, num=4), -1),
        ("Windows 下滚  delta=-120 num=5", dict(delta=-120, num=5), +1),
        ("X11 Button-4（无 delta）", dict(delta=0, num=4), -1),
        ("X11 Button-5（无 delta）", dict(delta=0, num=5), +1),
        ("Windows 快速上滚 delta=+360", dict(delta=360, num=0), -3),
        ("Windows 快速下滚 delta=-240", dict(delta=-240, num=0), +2),
    ]
    bad = []
    print("用例                                  期望符号  实得")
    for name, kw, want_sign in cases:
        a = FakeApp(tmp)
        a.on_wheel(FakeEv(**kw))
        got = a.canvas.calls[-1][0] if a.canvas.calls else 0
        ok = (got < 0) == (want_sign < 0) and got != 0
        print(f"{name:<36} {want_sign:>+5}     {got:>+4}  {'OK' if ok else '❌ FAIL'}")
        if not ok:
            bad.append((name, want_sign, got))

    # 旧实现（复刻）作为对照：证明它确实恒为 +1
    def old_handler(ev):
        d = -1 if (getattr(ev, "num", None) == 4 or
                   (getattr(ev, "num", None) is None and ev.delta > 0)) else 1
        return d

    print("\n对照·旧实现在同一批事件上的结果：")
    old = [old_handler(FakeEv(**kw)) for _, kw, _ in cases]
    print(f"  旧实现输出 = {old}")
    old_win = [old_handler(FakeEv(**kw)) for _, kw, _ in cases if kw.get("num") == 0]
    print(f"  只取 num=0（= Windows 上滚/下滚的真实形态）：旧实现 = {old_win}"
          f" ⇒ 恒 +1，正是用户看到的「不管上下都只往下」")

    # 未知事件不应崩，且要写一次调试文件
    a = FakeApp(tmp)
    a.on_wheel(FakeEv(num=0, delta=0))
    dbg = list(tmp.glob("_wheel_debug.txt"))
    print(f"\n未知事件（delta=0,num=0）：调用次数={len(a.canvas.calls)}（应为 0，不滚）"
          f"；调试文件={'已写' if dbg else '未写'}")

    # ── 2026-10-12 晚：**水平滑动条是整个界面的**（用户第二次修正）──────────────
    # 用户原话："水平滑动条是对于整个界面而言的，完整展示原热力图，滑动条移动会将左侧
    # 主图片滑出展示区域是允许的，右侧可能出现大量黑色背景也是允许的。"
    # ⇒ 热图查看器**自己不再有滑动条**；Shift+滚轮 / Shift+←→ 滚的是 `App.stage`。
    print("\n整界面横向滚动（Shift+滚轮 ⇒ 舞台 xview；无 Shift ⇒ 仍滚右栏纵向）：")
    heat_bad = []

    class FakeStage:
        def __init__(self):
            self.xcalls = []

        def xview_scroll(self, step, unit):
            self.xcalls.append((step, unit))

    class FakeHeat:
        """只需要 `stage` / `canvas` 两个属性 + 两个真方法（与 App 上的实现同源）。"""
        on_shift_wheel = App.on_shift_wheel
        _wheel_step = staticmethod(App._wheel_step)
        on_wheel = App.on_wheel
        _wheel_debug = App._wheel_debug

        def __init__(self, d):
            self.stage = FakeStage()
            self.canvas = FakeCanvasXY()
            self.dir = Path(d)

    for name, kw, axis, want_break in (
            ("无 Shift 下滚 ⇒ 右栏纵向", dict(delta=-120, num=0, state=0), "y", True),
            ("无 Shift 上滚 ⇒ 右栏纵向", dict(delta=+120, num=0, state=0), "y", True),
            ("Shift 下滚 ⇒ 界面右移", dict(delta=-120, num=0, state=1), "x", True),
            ("Shift 上滚 ⇒ 界面左移", dict(delta=+120, num=0, state=1), "x", True),
            ("Shift 快速右移 delta=-360", dict(delta=-360, num=0, state=1), "x", True),
            ("X11 Button-4（无 Shift）⇒ 纵向", dict(delta=0, num=4, state=0), "y", True)):
        h = FakeHeat(tmp)
        if axis == "x":
            ret = h.on_shift_wheel(FakeEv(**kw))
            got = h.stage.xcalls[-1][0] if h.stage.xcalls else 0
            hit = bool(h.stage.xcalls)
        else:
            ret = h.on_wheel(FakeEv(**kw))
            got = h.canvas.calls[-1][0] if h.canvas.calls else 0
            hit = bool(h.canvas.calls)
        ok = hit and got != 0 and (ret == "break") == want_break
        print(f"  {name:<28} -> {axis}轴 {got:>+3}  {'OK' if ok else '❌ FAIL'}"
              f"（返回 {ret!r}）")
        if not ok:
            heat_bad.append((name, axis, got, ret))
    if bad:
        print(f"\n❌ {len(bad)} 个用例失败：{bad}")
        return 1
    if heat_bad:
        print(f"\n❌ 整界面横向滚动 {len(heat_bad)} 个用例失败：{heat_bad}")
        return 1
    print("\n✅ 滚轮方向全部正确（Windows 用 delta，X11 用 num=4/5；"
          "Shift=整个界面横向、无 Shift=右栏纵向）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
