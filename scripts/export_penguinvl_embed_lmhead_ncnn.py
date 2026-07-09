#!/usr/bin/env python3
"""文件用途：直接从 safetensors 导出 Penguin-VL Qwen3 embed/lm_head 的 ncnn param/bin。"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "pnnx" / "penguinvl_2b" / "llm" / "manual"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Penguin-VL tied embedding/lm_head as ncnn files.")
    parser.add_argument("--model-id", default="tencent/Penguin-VL-2B")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_path = hf_hub_download(args.model_id, "model.safetensors")
    with safe_open(model_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        candidates = [k for k in keys if k.endswith("embed_tokens.weight")]
        if not candidates:
            raise RuntimeError("embed_tokens.weight not found")
        embed_key = candidates[0]
        weight = f.get_tensor(embed_key).float().contiguous()

    vocab_size, hidden_size = weight.shape
    weight_count = vocab_size * hidden_size
    print(f"embed_key={embed_key}")
    print(f"vocab_size={vocab_size}")
    print(f"hidden_size={hidden_size}")

    bin_path = args.output_dir / "penguinvl_embed_lmhead.ncnn.bin"
    bin_path.write_bytes((0).to_bytes(4, "little") + weight.numpy().tobytes(order="C"))

    embed_param = args.output_dir / "penguinvl_embed.ncnn.param"
    embed_param.write_text(
        "\n".join(
            [
                "7767517",
                "2 2",
                "Input                    in0                      0 1 in0",
                f"Embed                    embed_0                  1 1 in0 out0 0={hidden_size} 1={vocab_size} 2=0 3={weight_count}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    lm_head_param = args.output_dir / "penguinvl_lm_head.ncnn.param"
    lm_head_param.write_text(
        "\n".join(
            [
                "7767517",
                "2 2",
                "Input                    in0                      0 1 in0",
                f"Gemm                     gemm_0                   1 1 in0 out0 10=-1 2=0 3=1 4=0 5=1 6=0 7=1 8={vocab_size} 9={hidden_size}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"wrote {embed_param}")
    print(f"wrote {lm_head_param}")
    print(f"wrote {bin_path}")


if __name__ == "__main__":
    main()
