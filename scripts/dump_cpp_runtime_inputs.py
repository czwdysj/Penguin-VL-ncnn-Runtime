#!/usr/bin/env python3
"""文件用途：生成 C++ ncnn runtime 端到端视觉链路所需的输入和参考输出。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

from dump_torch_intermediates import clone_tensor_inputs, save_npy, topk_summary  # noqa: E402
from export_pnnx_modules import build_fixed_position_data, prearrange_visual_rope  # noqa: E402
from run_torch_reference import (  # noqa: E402
    DEFAULT_IMAGE,
    DEFAULT_MODEL_ID,
    DEFAULT_PROMPT,
    install_flash_attn_varlen_fallback,
    move_inputs,
    resolve_torch_dtype,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "runtime_inputs" / "penguinvl_ncnn_icon"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump tensors consumed by the C++ Penguin-VL ncnn runtime.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model id or local model path.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Input image path.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Question to ask about the image.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum generated tokens for reference.")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16" if torch.cuda.is_available() else "float32",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Model dtype.",
    )
    return parser.parse_args()


def save_array(output_dir: Path, name: str, value: torch.Tensor | np.ndarray) -> dict[str, Any]:
    return save_npy(output_dir, name, value)


def main() -> None:
    args = parse_args()
    image_path = args.image.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]
    inputs = processor(
        conversation=conversation,
        images=image,
        add_system_prompt=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    image_token_positions = torch.nonzero(inputs["input_ids"][0] == image_token_id, as_tuple=False).reshape(-1)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=resolve_torch_dtype(args.dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()
    install_flash_attn_varlen_fallback()

    model_dtype = next(model.parameters()).dtype
    generation_inputs = move_inputs(inputs, args.device, model_dtype)
    vision_encoder = model.get_model().get_vision_encoder()

    with torch.inference_mode():
        position_cos, position_sin, _ = build_fixed_position_data(
            vision_encoder,
            generation_inputs["grid_sizes"],
            generation_inputs["merge_sizes"],
            model_dtype,
        )
        rope_cos, rope_sin = prearrange_visual_rope(position_cos, position_sin)

        vision_features = vision_encoder(
            pixel_values=generation_inputs["pixel_values"],
            grid_sizes=generation_inputs["grid_sizes"],
            merge_sizes=generation_inputs["merge_sizes"],
        )
        projected_image_features = model.get_model().get_vision_projector()(vision_features)

        forward_inputs = clone_tensor_inputs(generation_inputs)
        generate_inputs = clone_tensor_inputs(generation_inputs)
        outputs = model(**forward_inputs, use_cache=True, return_dict=True)
        first_logits = outputs.logits[0, -1]
        first_token_id = int(torch.argmax(first_logits.float()).item())
        generated_ids = model.generate(
            **generate_inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    prompt_len = inputs["input_ids"].shape[-1]
    new_token_ids = generated_ids[:, prompt_len:] if generated_ids.shape[1] > prompt_len else generated_ids
    decoded_text = processor.batch_decode(new_token_ids, skip_special_tokens=True)[0].strip()

    files = {
        "input_ids": save_array(output_dir, "input_ids", inputs["input_ids"]),
        "attention_mask": save_array(output_dir, "attention_mask", inputs["attention_mask"]),
        "pixel_values": save_array(output_dir, "pixel_values", inputs["pixel_values"]),
        "grid_sizes": save_array(output_dir, "grid_sizes", inputs["grid_sizes"]),
        "merge_sizes": save_array(output_dir, "merge_sizes", inputs["merge_sizes"]),
        "image_token_positions": save_array(output_dir, "image_token_positions", image_token_positions),
        "rope_cos": save_array(output_dir, "rope_cos", rope_cos),
        "rope_sin": save_array(output_dir, "rope_sin", rope_sin),
        "vision_features": save_array(output_dir, "vision_features", vision_features),
        "projected_image_features": save_array(output_dir, "projected_image_features", projected_image_features),
        "first_logits": save_array(output_dir, "first_logits", first_logits),
        "generated_ids": save_array(output_dir, "generated_ids", generated_ids),
        "new_token_ids": save_array(output_dir, "new_token_ids", new_token_ids),
    }

    summary = {
        "model_id": args.model_id,
        "image_path": str(image_path),
        "prompt": args.prompt,
        "device": args.device,
        "dtype": args.dtype,
        "model_dtype": str(model_dtype),
        "image_token_id": int(image_token_id),
        "image_token_count": int(image_token_positions.numel()),
        "first_token_id": first_token_id,
        "first_logits_top10": topk_summary(first_logits, 10),
        "decoded_text": decoded_text,
        "files": files,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved_dir: {output_dir}")
    print(f"image_token_id: {image_token_id}")
    print(f"image_token_count: {image_token_positions.numel()}")
    print(f"first_token_id: {first_token_id}")
    print(f"decoded_text: {decoded_text}")


if __name__ == "__main__":
    main()
