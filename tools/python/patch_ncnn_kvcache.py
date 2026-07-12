#!/usr/bin/env python3
"""文件用途：把 pnnx 导出的 SDPA/MHA decoder param 改造成 ncnn KV cache decode 图。"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch ncnn decoder param for ncnn SDPA/MHA KV cache.")
    parser.add_argument("param", type=Path)
    return parser.parse_args()


def patch_param(param_path: Path) -> None:
    lines = param_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"invalid ncnn param: {param_path}")

    header = lines[1].split()
    if len(header) < 2:
        raise RuntimeError(f"invalid ncnn param header: {param_path}")
    layer_count = int(header[0])
    blob_count = int(header[1])

    attention_count = 0
    patched: list[str] = []
    cache_inputs: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Gemm"):
            line = re.sub(r"(\b7=)1\b", r"\g<1>0", line)

        parts = line.split()
        if len(parts) >= 4 and parts[0] in {"MultiHeadAttention", "SDPA"}:
            input_count = int(parts[2])
            output_count = int(parts[3])
            blobs = parts[4:]
            inputs = blobs[:input_count]
            outputs = blobs[input_count : input_count + output_count]
            params = blobs[input_count + output_count :]
            k_in = f"cache_k_in_{attention_count}"
            v_in = f"cache_v_in_{attention_count}"
            k_out = f"cache_k_out_{attention_count}"
            v_out = f"cache_v_out_{attention_count}"
            inputs.extend([k_in, v_in])
            outputs.extend([k_out, v_out])
            cache_inputs.extend([k_in, v_in])
            params = [p for p in params if not p.startswith("7=")]
            params.append("7=1")
            parts = [parts[0], parts[1], str(input_count + 2), str(output_count + 2), *inputs, *outputs, *params]
            line = " ".join(parts)
            attention_count += 1

        patched.append(line)

    if attention_count == 0:
        raise RuntimeError(f"no MultiHeadAttention or SDPA layer found in {param_path}")

    insert_at = 2
    while insert_at < len(patched) and patched[insert_at].strip().startswith("Input"):
        insert_at += 1
    patched.insert(insert_at, "Input kv_cache_in 0 " + str(len(cache_inputs)) + " " + " ".join(cache_inputs))
    patched[1] = f"{layer_count + 1} {blob_count + attention_count * 4}"
    param_path.write_text("\n".join(patched) + "\n", encoding="utf-8")
    print(f"patched {param_path}: {attention_count} attention layer(s) cache-enabled")


def main() -> None:
    patch_param(parse_args().param)


if __name__ == "__main__":
    main()
