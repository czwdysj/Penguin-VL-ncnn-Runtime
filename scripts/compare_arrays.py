#!/usr/bin/env python3
"""文件用途：比较两个 .npy 数组的 shape、最大误差、平均误差和 allclose 结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two .npy arrays.")
    parser.add_argument("actual", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("--atol", type=float, default=5e-2)
    parser.add_argument("--rtol", type=float, default=5e-2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    actual = np.load(args.actual).astype(np.float32, copy=False)
    expected = np.load(args.expected).astype(np.float32, copy=False)
    if actual.shape != expected.shape and actual.T.shape == expected.shape:
        actual = actual.T
    diff = np.abs(actual - expected)
    print(
        json.dumps(
            {
                "actual": str(args.actual),
                "expected": str(args.expected),
                "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape),
                "max_abs": float(diff.max()),
                "mean_abs": float(diff.mean()),
                "allclose": bool(np.allclose(actual, expected, atol=args.atol, rtol=args.rtol)),
                "atol": args.atol,
                "rtol": args.rtol,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
