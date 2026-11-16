"""`python -m quantfactory` 的入口：与 `python main.py` 走同一条 CLI。

`main.py` 是「零安装」入口（把 `src/` 塞进 `sys.path`）；包被安装后，
用户自然会试 `python -m quantfactory`。没有这个文件时它会报
"No module named quantfactory.__main__" —— 一个纯粹的可用性缺口。
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
