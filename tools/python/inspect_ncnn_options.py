#!/usr/bin/env python3
"""文件用途：打印 ncnn Python binding 暴露的运行选项，辅助排查 fp16/bf16/packing 导致的误差。"""

from __future__ import annotations

import ncnn


def main() -> None:
    net = ncnn.Net()
    for name in dir(net.opt):
        if name.startswith("use_") or "thread" in name.lower():
            try:
                print(name, getattr(net.opt, name))
            except Exception:
                pass


if __name__ == "__main__":
    main()
