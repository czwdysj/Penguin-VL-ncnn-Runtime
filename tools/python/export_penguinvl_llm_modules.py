#!/usr/bin/env python3
"""文件用途：导出 Penguin-VL Qwen3 语言侧拆分模块，供 pnnx 转成 ncnn 推理。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from export_pnnx_modules import sanitize_torchscript_type_names
from run_torch_reference import DEFAULT_MODEL_ID, resolve_torch_dtype


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_DIR = REPO_ROOT / "runtime_inputs" / "penguinvl_ncnn_icon"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "pnnx" / "penguinvl_2b" / "llm"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Penguin-VL Qwen3 LLM split modules for pnnx.")
    parser.add_argument(
        "--module",
        choices=["embed", "layer", "norm", "lm_head", "all"],
        required=True,
    )
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--seq-len", type=int, default=0, help="Override exported LLM sequence length. Use 1 for KV-cache decode graphs.")
    parser.add_argument("--attention-impl", choices=["explicit", "sdpa"], default="explicit")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    return parser.parse_args()


def save_array(path: Path, value: torch.Tensor | np.ndarray) -> dict[str, Any]:
    if isinstance(value, torch.Tensor):
        arr = value.detach().float().cpu().numpy() if value.is_floating_point() else value.detach().cpu().numpy()
    else:
        arr = value
    np.save(path, arr)
    return {"file": path.name, "shape": list(arr.shape), "dtype": str(arr.dtype)}


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(bsz, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(bsz, num_key_value_heads * n_rep, slen, head_dim)


class PenguinTextEmbedWrapper(torch.nn.Module):
    def __init__(self, embed_tokens: torch.nn.Module):
        super().__init__()
        self.embed_tokens = embed_tokens

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)


class PenguinTextLayerWrapper(torch.nn.Module):
    def __init__(self, layer: torch.nn.Module, attention_impl: str = "explicit"):
        super().__init__()
        self.layer = layer
        self.attention_impl = attention_impl
        self.num_key_value_groups = layer.self_attn.num_key_value_groups
        self.head_dim = layer.self_attn.head_dim
        self.scaling = layer.self_attn.scaling

    def forward(self, hidden_states: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer.input_layernorm(hidden_states)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.layer.self_attn.q_norm(self.layer.self_attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.layer.self_attn.k_norm(self.layer.self_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos = rope_cos.unsqueeze(0).unsqueeze(1)
        sin = rope_sin.unsqueeze(0).unsqueeze(1)
        query_states = (query_states * cos) + (rotate_half(query_states) * sin)
        key_states = (key_states * cos) + (rotate_half(key_states) * sin)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if self.attention_impl == "sdpa":
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=causal_mask.unsqueeze(0).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) * self.scaling
            attn_weights = attn_weights + causal_mask.unsqueeze(0).unsqueeze(0)
            attn_weights = F.softmax(attn_weights.float(), dim=-1).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        hidden_states = residual + self.layer.self_attn.o_proj(attn_output)

        residual = hidden_states
        hidden_states = self.layer.post_attention_layernorm(hidden_states)
        hidden_states = self.layer.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class PenguinTextNormWrapper(torch.nn.Module):
    def __init__(self, norm: torch.nn.Module):
        super().__init__()
        self.norm = norm

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states)


class PenguinLmHeadWrapper(torch.nn.Module):
    def __init__(self, lm_head: torch.nn.Module):
        super().__init__()
        self.lm_head = lm_head

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


def make_causal_mask(seq_len: int, device: str) -> torch.Tensor:
    mask = torch.zeros(seq_len, seq_len, dtype=torch.float32, device=device)
    mask = mask.masked_fill(torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1), -1e38)
    return mask


def make_rope(seq_len: int, head_dim: int, theta: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def load_model(args: argparse.Namespace) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=resolve_torch_dtype(args.dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()
    return model


def build_examples(model: torch.nn.Module, args: argparse.Namespace) -> dict[str, torch.Tensor]:
    if args.seq_len > 0:
        seq_len = int(args.seq_len)
        hidden_size = int(model.config.hidden_size)
        # KV prefill/decode graphs only need stable shapes. Using synthetic
        # hidden states makes conversion independent of local .npy fixtures.
        embeds = torch.zeros((1, seq_len, hidden_size), dtype=torch.float32, device=args.device)
        rope_cos, rope_sin = make_rope(seq_len, model.config.head_dim, float(model.config.rope_theta), args.device)
        causal_mask = make_causal_mask(seq_len, args.device)
        return {
            "input_ids": torch.zeros((1, seq_len), dtype=torch.long, device=args.device),
            "embeds": embeds,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "causal_mask": causal_mask,
        }

    input_ids = torch.from_numpy(np.load(args.runtime_dir / "input_ids.npy")).long().to(args.device)
    projected = torch.from_numpy(np.load(args.runtime_dir / "projected_image_features.npy")).float().to(args.device)
    image_positions = torch.from_numpy(np.load(args.runtime_dir / "image_token_positions.npy")).long().to(args.device)
    seq_len = int(args.seq_len) if args.seq_len > 0 else int(input_ids.shape[1] + args.max_new_tokens)
    if seq_len < int(input_ids.shape[1]):
        input_ids = input_ids[:, :seq_len]
        image_positions = image_positions[image_positions < seq_len]

    padded_ids = torch.zeros((1, seq_len), dtype=torch.long, device=args.device)
    padded_ids[:, : input_ids.shape[1]] = input_ids
    image_token_id = int(model.config.image_token_index)
    embed_ids = padded_ids.clone()
    embed_ids[embed_ids == image_token_id] = 0

    with torch.inference_mode():
        embeds = model.get_model().embed_tokens(embed_ids).float()
        if image_positions.numel() > 0:
            embeds[0, image_positions] = projected[: image_positions.numel()]
        rope_cos, rope_sin = make_rope(seq_len, model.config.head_dim, float(model.config.rope_theta), args.device)
        causal_mask = make_causal_mask(seq_len, args.device)

    return {
        "input_ids": padded_ids,
        "embeds": embeds,
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
        "causal_mask": causal_mask,
    }


def trace_and_save(module: torch.nn.Module, examples: torch.Tensor | tuple[torch.Tensor, ...], out_dir: Path, name: str) -> dict[str, Any]:
    module.float().eval()
    sanitize_torchscript_type_names(module)
    with torch.inference_mode():
        traced = torch.jit.trace(module, examples, strict=False)
        if isinstance(examples, tuple):
            output = traced(*examples)
        else:
            output = traced(examples)
    pt_path = out_dir / f"penguinvl_{name}.pt"
    traced.save(str(pt_path))
    return {
        "torchscript": pt_path.name,
        "output": save_array(out_dir / f"{name}_output.npy", output),
    }


def export_one(model: torch.nn.Module, args: argparse.Namespace, module_name: str, out_root: Path, examples: dict[str, torch.Tensor]) -> dict[str, Any]:
    text_model = model.get_model()
    if module_name == "embed":
        out_dir = out_root / "embed"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_array(out_dir / "embed_input_ids.npy", examples["input_ids"])
        return trace_and_save(PenguinTextEmbedWrapper(text_model.embed_tokens), examples["input_ids"], out_dir, "llm_embed")
    if module_name == "layer":
        idx = int(args.layer_index)
        out_dir = out_root / "layers" / f"layer{idx}"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_array(out_dir / f"layer{idx}_input_hidden_states.npy", examples["embeds"])
        save_array(out_dir / f"layer{idx}_input_rope_cos.npy", examples["rope_cos"])
        save_array(out_dir / f"layer{idx}_input_rope_sin.npy", examples["rope_sin"])
        save_array(out_dir / f"layer{idx}_input_causal_mask.npy", examples["causal_mask"])
        wrapper = PenguinTextLayerWrapper(text_model.layers[idx], args.attention_impl)
        return trace_and_save(
            wrapper,
            (examples["embeds"], examples["rope_cos"], examples["rope_sin"], examples["causal_mask"]),
            out_dir,
            f"llm_layer{idx}",
        )
    if module_name == "norm":
        out_dir = out_root / "norm"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_array(out_dir / "norm_input_hidden_states.npy", examples["embeds"])
        return trace_and_save(PenguinTextNormWrapper(text_model.norm), examples["embeds"], out_dir, "llm_norm")
    if module_name == "lm_head":
        out_dir = out_root / "lm_head"
        out_dir.mkdir(parents=True, exist_ok=True)
        vector = examples["embeds"][:, 0, :]
        save_array(out_dir / "lm_head_input_hidden_states.npy", vector)
        return trace_and_save(PenguinLmHeadWrapper(model.lm_head), vector, out_dir, "llm_head")
    raise ValueError(module_name)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args)
    examples = build_examples(model, args)

    modules = ["embed", "norm", "lm_head"] if args.module == "all" else [args.module]
    result: dict[str, Any] = {
        "model_id": args.model_id,
        "dtype": args.dtype,
        "device": args.device,
        "attention_impl": args.attention_impl,
        "seq_len": int(examples["embeds"].shape[1]),
        "modules": {},
    }
    for name in modules:
        result["modules"][name] = export_one(model, args, name, args.output_dir, examples)
    if args.module == "all":
        for i in range(int(model.config.num_hidden_layers)):
            args.layer_index = i
            result["modules"][f"layer{i}"] = export_one(model, args, "layer", args.output_dir, examples)

    (args.output_dir / "export_llm_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
