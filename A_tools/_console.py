"""让 A_tools 的脚本在 Windows 中文终端（GBK）下也能直接跑。

两个坑，一次解决：

1. **UnicodeEncodeError**：`print("✅")` 在本机默认 `cp936`(GBK) stdout 下直接抛
   `UnicodeEncodeError` 并**中断脚本**（实测 `--verify` 就是这么炸的）。
   emoji 在 GBK 里没有编码，这不是"显示乱码"那么轻，是会杀掉进程。
2. **乱码**：PowerShell 管道默认按本地代码页解码，脚本输出再美也变成 `锟斤拷`。

做法：进程启动时把 stdout/stderr 重配为 UTF-8，并 `errors="replace"` 兜底
（宁可掉一个字符，也不要让校验脚本因为一个 emoji 挂掉）。
`Colorama`/`chcp` 都不需要，Python 3.7+ 自带 `reconfigure`。
"""

from __future__ import annotations

import sys


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001  （被重定向成非文本流时无 reconfigure）
            pass
