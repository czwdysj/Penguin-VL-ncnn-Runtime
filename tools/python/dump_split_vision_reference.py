#!/usr/bin/env python3
"""文件用途：生成与 pnnx 拆分导出一致的 PyTorch 视觉侧串联参考输出。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

from dump_torch_intermediates import save_npy  # noqa: E402
from export_pnnx_modules import make_patch_linear_embedding, patch_vision_attention_to_sdpa  # noqa: E402
from run_torch_reference import DEFAULT_MODEL_ID, resolve_torch_dtype  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump patched split vision PyTorch reference.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--runtime-input-dir", type=Path, default=REPO_ROOT / "runtime_inputs" / "penguinvl_ncnn_icon")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runtime_inputs" / "penguinvl_ncnn_icon_split_ref")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="bfloat16")
    return parser.parse_args()


def load_tensor(path: Path, device: str) -> torch.Tensor:
    return torch.from_numpy(np.load(path)).to(device)


def main() -> None:
    args = parse_args()
    input_dir = args.runtime_input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=resolve_torch_dtype(args.dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()

    vision_encoder = model.get_model().get_vision_encoder()
    patch_vision_attention_to_sdpa(vision_encoder)

    pixel_values = load_tensor(input_dir / "pixel_values.npy", args.device).float()
    rope_cos = load_tensor(input_dir / "rope_cos.npy", args.device).float()
    rope_sin = load_tensor(input_dir / "rope_sin.npy", args.device).float()

    with torch.inference_mode():
        embedding = make_patch_linear_embedding(vision_encoder).to(device=args.device, dtype=torch.float32)
        hidden = embedding(pixel_values).unsqueeze(0)
        save_npy(output_dir, "split_embedding", hidden)

        position_embeddings = (rope_cos, rope_sin)
        for i, layer in enumerate(vision_encoder.encoder.layers):
            layer.to(dtype=torch.float32)
            hidden = layer(
                hidden_states=hidden.float(),
                attention_mask=None,
                position_ids=None,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=None,
                position_embeddings=position_embeddings,
                cu_seqlens=None,
            )[0]
            save_npy(output_dir, f"split_layer{i}", hidden)

        vision_encoder.encoder.norm.to(dtype=torch.float32)
        vision_features = vision_encoder.encoder.norm(hidden.float()).squeeze(0)
        save_npy(output_dir, "split_vision_features", vision_features)

        projector = model.get_model().get_vision_projector().to(dtype=torch.float32)
        projected = projector(vision_features)
        save_npy(output_dir, "split_projected_image_features", projected)

    print(f"saved_dir: {output_dir}")
    print(f"projected_shape: {tuple(projected.shape)}")
    print(f"projected_first: {float(projected.flatten()[0])}")


if __name__ == "__main__":
    main()
