#!/usr/bin/env python3
"""File purpose: run the exported split Qwen3 LLM path in PyTorch and compare its first token with the original reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from export_penguinvl_llm_modules import (
    DEFAULT_MODEL_ID,
    DEFAULT_RUNTIME_DIR,
    PenguinTextLayerWrapper,
    make_causal_mask,
    make_rope,
)
from run_torch_reference import resolve_torch_dtype


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run split PyTorch LLM reference for Penguin-VL.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime_dir = args.runtime_dir.expanduser().resolve()

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=resolve_torch_dtype(args.dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()

    input_ids = torch.from_numpy(np.load(runtime_dir / "input_ids.npy")).long().to(args.device)
    projected = torch.from_numpy(np.load(runtime_dir / "projected_image_features.npy")).float().to(args.device)
    image_positions = torch.from_numpy(np.load(runtime_dir / "image_token_positions.npy")).long().to(args.device)
    ref_new_ids = np.load(runtime_dir / "new_token_ids.npy").reshape(-1)
    first_logits_ref = np.load(runtime_dir / "first_logits.npy")

    seq_len = int(input_ids.shape[1] + args.max_new_tokens)
    padded_ids = torch.zeros((1, seq_len), dtype=torch.long, device=args.device)
    padded_ids[:, : input_ids.shape[1]] = input_ids
    embed_ids = padded_ids.clone()
    embed_ids[embed_ids == int(model.config.image_token_index)] = 0

    with torch.inference_mode():
        hidden = model.get_model().embed_tokens(embed_ids).float()
        hidden[0, image_positions] = projected
        rope_cos, rope_sin = make_rope(seq_len, int(model.config.head_dim), float(model.config.rope_theta), args.device)
        causal_mask = make_causal_mask(seq_len, args.device)

        for i, layer in enumerate(model.get_model().layers):
            wrapper = PenguinTextLayerWrapper(layer).to(device=args.device, dtype=torch.float32).eval()
            hidden = wrapper(hidden.float(), rope_cos, rope_sin, causal_mask).float()
            print(f"layer{i}: first={float(hidden.reshape(-1)[0]):.8f} last_prompt={float(hidden[0, input_ids.shape[1]-1, 0]):.8f}")

        hidden = model.get_model().norm.to(dtype=torch.float32)(hidden.float())
        logits = torch.matmul(hidden[0, input_ids.shape[1] - 1].float(), model.get_model().embed_tokens.weight.float().t())
        pred = int(torch.argmax(logits).item())

    top = torch.topk(logits.float(), 10)
    top10 = [{"token_id": int(i), "logit": float(v)} for v, i in zip(top.values.detach().cpu(), top.indices.detach().cpu())]
    ref_top = np.argsort(first_logits_ref)[-10:][::-1]
    print(json.dumps({
        "split_first_token_id": pred,
        "torch_first_token_id": int(ref_new_ids[0]),
        "match": pred == int(ref_new_ids[0]),
        "split_top10": top10,
        "torch_top10_ids": [int(x) for x in ref_top],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
