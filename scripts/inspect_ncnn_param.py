#!/usr/bin/env python3
"""文件用途：统计 ncnn param 文件中的层类型，并检查是否残留 pnnx/torch 自定义节点。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect ncnn param ops.")
    parser.add_argument("param", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lines = args.param.read_text(encoding="utf-8").splitlines()
    layers = [line.split() for line in lines[2:] if line.strip()]
    ops = [layer[0] for layer in layers]
    print(f"layers: {len(layers)}")
    print("top ops:")
    for op, count in Counter(ops).most_common(50):
        print(f"{count:4d} {op}")

    suspicious_prefixes = ("torch", "pnnx", "Tensor")
    suspicious = [layer for layer in layers if layer[0].startswith(suspicious_prefixes)]
    print(f"suspicious layers: {len(suspicious)}")
    for layer in suspicious[:80]:
        print(" ".join(layer[:8]))


if __name__ == "__main__":
    main()
