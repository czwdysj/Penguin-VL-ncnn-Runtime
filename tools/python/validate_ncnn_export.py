#!/usr/bin/env python3
"""文件用途：运行一个 ncnn param/bin 模块，并和保存的 NumPy 参考输出做数值对比。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ncnn
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one ncnn param/bin pair and compare its output.")
    parser.add_argument("--param", type=Path, required=True, help="ncnn .param path.")
    parser.add_argument("--bin", type=Path, required=True, help="ncnn .bin path.")
    parser.add_argument("--input", type=Path, required=True, help="Input .npy path.")
    parser.add_argument(
        "--extra-input",
        action="append",
        default=[],
        help="Additional input in name:path form. Can be repeated.",
    )
    parser.add_argument("--reference", type=Path, required=True, help="Reference output .npy path.")
    parser.add_argument("--input-name", default="in0", help="ncnn input blob name.")
    parser.add_argument("--output-name", default="out0", help="ncnn output blob name.")
    parser.add_argument("--output", type=Path, help="Optional path to save the ncnn output .npy.")
    parser.add_argument("--threads", type=int, default=1, help="ncnn CPU thread count.")
    return parser.parse_args()


def parse_extra_inputs(values: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for value in values:
        if ":" not in value:
            raise ValueError(f"extra input must use name:path format: {value}")
        name, path = value.split(":", 1)
        parsed.append((name, Path(path)))
    return parsed


def run_ncnn(
    param_path: Path,
    bin_path: Path,
    inputs: list[tuple[str, np.ndarray]],
    output_name: str,
    threads: int,
) -> np.ndarray:
    with ncnn.Net() as net:
        net.opt.num_threads = threads
        net.opt.use_vulkan_compute = False
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_fp16_arithmetic = False
        net.opt.use_bf16_packed = False
        net.opt.use_bf16_storage = False
        net.opt.use_int8_arithmetic = False
        net.opt.use_int8_inference = False
        net.opt.use_int8_packed = False
        net.opt.use_int8_storage = False
        net.opt.use_packing_layout = False
        net.load_param(str(param_path))
        net.load_model(str(bin_path))
        with net.create_extractor() as ex:
            for input_name, value in inputs:
                if value.ndim > 1 and value.shape[0] == 1:
                    value = np.squeeze(value, axis=0)
                ex.input(input_name, ncnn.Mat(value.astype(np.float32, copy=False)).clone())
            ret, out = ex.extract(output_name)
            if ret != 0:
                raise RuntimeError(f"ncnn extract failed with code {ret}")
            return np.array(out)


def align_shape(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if actual.shape == reference.shape:
        return actual
    if actual.ndim + 1 == reference.ndim and reference.shape[0] == 1 and actual.shape == reference.shape[1:]:
        return actual[None, ...]
    if actual.ndim == 2 and actual.T.shape == reference.shape:
        return actual.T
    raise ValueError(f"Shape mismatch: ncnn={actual.shape}, reference={reference.shape}")


def main() -> None:
    args = parse_args()
    inputs = [(args.input_name, np.load(args.input))]
    inputs.extend((name, np.load(path)) for name, path in parse_extra_inputs(args.extra_input))
    actual = run_ncnn(args.param, args.bin, inputs, args.output_name, args.threads)
    reference = np.load(args.reference).astype(np.float32, copy=False)
    actual = align_shape(actual.astype(np.float32, copy=False), reference)

    diff = np.abs(actual - reference)
    result = {
        "param": str(args.param),
        "bin": str(args.bin),
        "input": str(args.input),
        "extra_inputs": args.extra_input,
        "reference": str(args.reference),
        "actual_shape": list(actual.shape),
        "reference_shape": list(reference.shape),
        "threads": args.threads,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "allclose_atol_1e_2_rtol_1e_2": bool(np.allclose(actual, reference, atol=1e-2, rtol=1e-2)),
        "allclose_atol_5e_2_rtol_5e_2": bool(np.allclose(actual, reference, atol=5e-2, rtol=5e-2)),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, actual)
        result["output"] = str(args.output)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
