#!/usr/bin/env python3
"""文件用途：直接从 safetensors 导出 Penguin-VL Qwen3 embed/lm_head 的 ncnn param/bin。"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "ncnn" / "penguinvl_2b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Penguin-VL tied embedding/lm_head as ncnn files.")
    parser.add_argument("--model-id", default="tencent/Penguin-VL-2B")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.model_dir / "llm"
    tokenizer_dir = args.model_dir / "tokenizer"
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    model_path = hf_hub_download(args.model_id, "model.safetensors")
    with safe_open(model_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        candidates = [k for k in keys if k.endswith("embed_tokens.weight")]
        if not candidates:
            raise RuntimeError("embed_tokens.weight not found")
        embed_key = candidates[0]
        weight = f.get_tensor(embed_key).float().contiguous()
        norm_weight = f.get_tensor("model.norm.weight").float().contiguous()

    vocab_size, hidden_size = weight.shape
    weight_count = vocab_size * hidden_size
    print(f"embed_key={embed_key}")
    print(f"vocab_size={vocab_size}")
    print(f"hidden_size={hidden_size}")

    tagged_weight = (0).to_bytes(4, "little") + weight.numpy().tobytes(order="C")
    embed_bin = output_dir / "embed.ncnn.bin"
    lm_head_bin = output_dir / "lm_head.ncnn.bin"
    embed_bin.write_bytes(tagged_weight)
    lm_head_bin.write_bytes(tagged_weight)

    embed_param = output_dir / "embed.ncnn.param"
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

    lm_head_param = output_dir / "lm_head.ncnn.param"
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

    norm_param = output_dir / "norm.ncnn.param"
    norm_param.write_text(
        "\n".join(
            [
                "7767517",
                "2 2",
                "Input                    in0                      0 1 in0",
                f"RMSNorm                  rmsn_0                   1 1 in0 out0 0={hidden_size} 1=1.000000e-6 2=1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    norm_bin = output_dir / "norm.ncnn.bin"
    norm_bin.write_bytes(norm_weight.numpy().tobytes(order="C"))

    for filename in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        source = Path(hf_hub_download(args.model_id, filename))
        shutil.copyfile(source, tokenizer_dir / filename)

    for path in (embed_param, embed_bin, norm_param, norm_bin, lm_head_param, lm_head_bin):
        print(f"wrote {path}")
    print(f"wrote tokenizer assets to {tokenizer_dir}")


if __name__ == "__main__":
    main()
