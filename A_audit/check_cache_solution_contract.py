#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""审查/回归：cache_solution 是否与 solution.py 的「扣住事件」生命周期一致。

背景（2026-10-14 起 C 把落点判定改成两段式）：
  core/runner.py 是**逐帧写出**的，事件一旦在 process_frame 里返回就进文件、之后删不掉。
  所以 solution.py 的生命周期是：
    prepare()       : self.bounce=BounceDetector(); self._held=[]; self.table_detector=TableDetector()
    reset(v)        : self._held=[]; self._table_frames={}
    process_frame() : 存 self._table_frames[fid]=(缩小帧,sx,sy);
                      self._held += self._emit(need_future=2); return []   # 关键：不直接返回
    finish_video()  : _held += _emit(need_future=1); +extra_events();
                      filter_events(); _filter_table_and_discontinuity()
  cache_solution.py「唯一该覆写的只有 prepare()（模型推理 -> 读缓存）」，
  这套形态必须逐条对上 —— 否则就是 D 说的「脱节」：缺 _held/bounce/table_detector/_table_frames，
  且 process_frame 还是旧语义（未过滤事件直接写进文件）。

本脚本只跑**一条视频的第一帧**做形态检查（不推理、不解整段视频），因此秒级；
它不评测分数，只回答「这个 Solution 接得上现在的 runner 吗」。

用法：
  .venv/Scripts/python A_audit/check_cache_solution_contract.py
  .venv/Scripts/python A_audit/check_cache_solution_contract.py --tree D:/code/pingpang-detection/pingpang --cache-dir A_tools/cache/pingpang_val
  # 拿一个已知正确的实现对照（exp_solution 走热图缓存，形态与 solution.py 同源）：
  $env:PP_BALL_CACHE="1"; $env:PP_HEAT_SET="val"
  .venv/Scripts/python A_audit/check_cache_solution_contract.py --solution participant.exp_solution:Solution
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(REPO / "pingpang"),
                    help="要检查的代码树里的 pingpang 目录（默认本仓库）")
    ap.add_argument("--solution", default="participant.cache_solution:Solution")
    ap.add_argument("--cache-dir", default=str(REPO / "A_tools" / "cache" / "pingpang_val"))
    ap.add_argument("--video", default="v000001")
    ap.add_argument("--cache-set", default="pingpang_val")
    a = ap.parse_args()

    tree = Path(a.tree).resolve()
    if not (tree / "run.py").exists():
        print("[FATAL] 不是 pingpang 目录：" + str(tree))
        return 2
    sys.path.insert(0, str(tree))
    os.environ.setdefault("PP_CACHE_SET", a.cache_set)
    os.environ.setdefault("PP_CACHE_DIR", str(Path(a.cache_dir)))

    import numpy as np
    from core.types import RunContext, VideoMeta

    mod_name, cls_name = a.solution.split(":", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    s = cls()

    ctx = RunContext(input_dir=str(tree / "public_data"),
                     output_dir=str(REPO / "out" / "_review_cache_contract"),
                     decoder="cpu")

    results = []

    def chk(cond, msg):
        results.append((bool(cond), msg))

    # prepare：新的状态必须建出来
    try:
        s.prepare(ctx)
        chk(True, "prepare() 不抛异常")
    except Exception as e:
        chk(False, "prepare() 抛异常：" + type(e).__name__ + ": " + str(e))
        s = None
    if s is not None:
        chk(hasattr(s, "bounce"), "prepare() 建了 self.bounce（C 的补丁器）")
        chk(hasattr(s, "table_detector"), "prepare() 建了 self.table_detector（台面核验）")
        chk(hasattr(s, "_held") and isinstance(getattr(s, "_held", None), list),
            "prepare() 建了 self._held: list")
        chk(hasattr(s, "traj") and hasattr(s, "last_emit"),
            "prepare() 建了 self.traj / self.last_emit")

    # reset：逐视频状态必须清空
    vm = None
    if s is not None:
        vm = VideoMeta(video_id=a.video, path="", angle="0度", fps=25,
                       width=1920, height=1080, n_frames=99999)
        try:
            s.reset(vm)
            chk(True, "reset() 不抛异常（缓存命中）")
        except Exception as e:
            chk(False, "reset() 抛异常：" + type(e).__name__ + ": " + str(e))
        chk(hasattr(s, "_table_frames") and isinstance(getattr(s, "_table_frames", None), dict),
            "reset() 建了 self._table_frames: dict")
        chk(isinstance(getattr(s, "_held", None), list) and len(s._held) == 0,
            "reset() 清空了 self._held")

    # process_frame：存台面帧 + 扣住事件 + 返回空
    if s is not None:
        frame = np.zeros((1080, 1920, 3), np.uint8)
        meta = {"video_id": a.video, "frame_id": 0, "pts": 0.0,
                "width": 1920, "height": 1080}
        try:
            out = s.process_frame(frame, meta)
            chk(True, "process_frame() 不抛异常")
        except Exception as e:
            chk(False, "process_frame() 抛异常：" + type(e).__name__ + ": " + str(e))
            out = None
        if out is not None:
            chk(isinstance(out, list) and len(out) == 0,
                "process_frame() 返回 []（未过滤事件不直接写文件）")
            chk(0 in getattr(s, "_table_frames", {}),
                "process_frame() 把本帧存进 self._table_frames[fid]")
            chk(hasattr(s, "_held"), "process_frame() 把 _emit 结果扣进 self._held")

    # finish_video：统一过滤，不因缺字段崩
    if s is not None:
        try:
            ev = s.finish_video(vm)
            chk(isinstance(ev, list), "finish_video() 返回 list（补丁+统一过滤走通）")
        except Exception as e:
            chk(False, "finish_video() 抛异常：" + type(e).__name__ + ": " + str(e))

    print("")
    print("=== cache_solution 生命周期契约检查：" + a.solution + " @ " + str(tree) + " ===")
    for ok, msg in results:
        print(("  PASS  " if ok else "  FAIL  ") + msg)
    bad = [m for ok, m in results if not ok]
    print("")
    print("结果：" + str(len(results) - len(bad)) + "/" + str(len(results)) + " 通过"
          + ("  OK" if not bad else "  FAILED"))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
