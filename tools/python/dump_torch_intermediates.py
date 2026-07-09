#!/usr/bin/env python3
"""文件用途：导出 Penguin-VL PyTorch 参考推理的中间张量，作为 ncnn 对齐基准。"""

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

from run_torch_reference import (  # noqa: E402
    DEFAULT_IMAGE,
    DEFAULT_MODEL_ID,
    DEFAULT_PROMPT,
    install_flash_attn_varlen_fallback,
    move_inputs,
    resolve_torch_dtype,
)


DEFAULT_OUTPUT_DIR = REPO_ROOT / "reference_outputs" / "intermediates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dump Penguin-VL PyTorch tensors used as ncnn alignment references."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model id or local model path.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Input image path.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Question to ask about the image.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for .npy outputs.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum generated tokens.")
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


def save_npy(output_dir: Path, name: str, value: torch.Tensor | np.ndarray) -> dict[str, Any]:
    if isinstance(value, torch.Tensor):
        array = value.detach().float().cpu().numpy() if value.is_floating_point() else value.detach().cpu().numpy()
    else:
        array = value
    path = output_dir / f"{name}.npy"
    np.save(path, array)
    return {
        "file": path.name,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def topk_summary(logits: torch.Tensor, k: int = 10) -> list[dict[str, float | int]]:
    values, indices = torch.topk(logits.float(), k)
    return [
        {"token_id": int(idx), "logit": float(val)}
        for idx, val in zip(indices.detach().cpu(), values.detach().cpu())
    ]


def clone_tensor_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    cloned = {}
    for key, value in inputs.items():
        cloned[key] = value.clone() if isinstance(value, torch.Tensor) else value
    return cloned


def main() -> None:
    args = parse_args()
    image_path = args.image.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not image_path.exists():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")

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

    input_ids = inputs["input_ids"]
    image_token_positions = torch.nonzero(input_ids[0] == image_token_id, as_tuple=False).reshape(-1)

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

    with torch.inference_mode():
        vision_features = model.get_model().get_vision_encoder()(
            pixel_values=generation_inputs["pixel_values"],
            grid_sizes=generation_inputs["grid_sizes"],
            merge_sizes=generation_inputs["merge_sizes"],
        )
        projected_image_features = model.get_model().get_vision_projector()(vision_features)

        # Penguin-VL mutates input_ids in prepare_inputs_labels_for_multimodal()
        # by replacing image token ids with 0.  Use separate copies for forward
        # and generate so first-logits dumping does not corrupt generation.
        forward_inputs = clone_tensor_inputs(generation_inputs)
        generate_inputs = clone_tensor_inputs(generation_inputs)

        outputs = model(
            **forward_inputs,
            use_cache=True,
            return_dict=True,
        )
        first_logits = outputs.logits[0, -1]
        first_token_id = int(torch.argmax(first_logits.float()).item())

        generated_ids = model.generate(
            **generate_inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    prompt_len = input_ids.shape[-1]
    if generated_ids.shape[1] > prompt_len:
        new_token_ids = generated_ids[:, prompt_len:]
    else:
        new_token_ids = generated_ids
    decoded_text = processor.batch_decode(new_token_ids, skip_special_tokens=True)[0].strip()

    files = {}
    files["input_ids"] = save_npy(output_dir, "input_ids", inputs["input_ids"])
    files["attention_mask"] = save_npy(output_dir, "attention_mask", inputs["attention_mask"])
    files["pixel_values"] = save_npy(output_dir, "pixel_values", inputs["pixel_values"])
    files["grid_sizes"] = save_npy(output_dir, "grid_sizes", inputs["grid_sizes"])
    files["merge_sizes"] = save_npy(output_dir, "merge_sizes", inputs["merge_sizes"])
    files["image_token_positions"] = save_npy(output_dir, "image_token_positions", image_token_positions)
    files["vision_features"] = save_npy(output_dir, "vision_features", vision_features)
    files["projected_image_features"] = save_npy(output_dir, "projected_image_features", projected_image_features)
    files["first_logits"] = save_npy(output_dir, "first_logits", first_logits)
    files["generated_ids"] = save_npy(output_dir, "generated_ids", generated_ids)
    files["new_token_ids"] = save_npy(output_dir, "new_token_ids", new_token_ids)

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
