#!/usr/bin/env python3
"""文件用途：导出 Penguin-VL-2B 的视觉侧拆分模块和 projector，供 pnnx 转成 ncnn param/bin。

这个脚本负责把不适合直接转换的结构改写成 ncnn 更稳定的形式：
patch embedding 改成等价 Linear，attention 改成 MatMul/Softmax/MatMul，
RoPE 改成运行时输入的 rope_cos/rope_sin。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

from run_torch_reference import (  # noqa: E402
    DEFAULT_MODEL_ID,
    install_flash_attn_varlen_fallback,
    resolve_torch_dtype,
)


DEFAULT_INTERMEDIATES = REPO_ROOT / "reference_outputs" / "intermediates"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "pnnx" / "penguinvl_2b"


def legal_python_component(name: str) -> str:
    component = re.sub(r"\W", "_", name)
    if not component or component[0].isdigit():
        component = f"m_{component}"
    return component


def sanitize_torchscript_type_names(module: torch.nn.Module) -> dict[str, str]:
    """Give HF dynamic modules legal aliases before TorchScript serialization.

    pnnx parses the serialized TorchScript Python stubs.  Hugging Face remote
    code caches Penguin-VL under a path containing ``Penguin-VL-2B`` and a
    commit hash component, which is valid as an import cache key but not as a
    Python identifier in those stubs.  Registering importable aliases keeps the
    computation unchanged while making the serialized names parseable.
    """

    aliases: dict[str, str] = {}
    for submodule in module.modules():
        cls = submodule.__class__
        original = cls.__module__
        if not original.startswith("transformers_modules."):
            continue

        parts = [legal_python_component(part) for part in original.split(".")]
        alias = ".".join(["penguinvl_ts_export", *parts])
        source_module = sys.modules.get(original)
        if source_module is not None:
            sys.modules.setdefault(alias, source_module)
        cls.__module__ = alias
        aliases[original] = alias

    return aliases


class VisionEncoderWrapper(torch.nn.Module):
    def __init__(self, vision_encoder: torch.nn.Module):
        super().__init__()
        self.vision_encoder = vision_encoder

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_sizes: torch.Tensor,
        merge_sizes: torch.Tensor,
    ) -> torch.Tensor:
        return self.vision_encoder(
            pixel_values=pixel_values,
            grid_sizes=grid_sizes,
            merge_sizes=merge_sizes,
        )


class FixedVisionEncoderWrapper(torch.nn.Module):
    def __init__(
        self,
        vision_encoder: torch.nn.Module,
        position_cos: torch.Tensor,
        position_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ):
        super().__init__()
        self.embeddings = vision_encoder.embeddings
        self.layers = vision_encoder.encoder.layers
        self.norm = vision_encoder.encoder.norm
        self.register_buffer("position_cos", position_cos)
        self.register_buffer("position_sin", position_sin)
        self.register_buffer("cu_seqlens", cu_seqlens)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values).unsqueeze(0)
        position_embeddings = (
            self.position_cos,
            self.position_sin,
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                attention_mask=None,
                position_ids=None,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=None,
                position_embeddings=position_embeddings,
                cu_seqlens=self.cu_seqlens,
            )[0]

        return self.norm(hidden_states).squeeze(0)


class RuntimeVisionEncoderWrapper(torch.nn.Module):
    def __init__(self, vision_encoder: torch.nn.Module):
        super().__init__()
        self.embeddings = make_patch_linear_embedding(vision_encoder)
        self.layers = vision_encoder.encoder.layers
        self.norm = vision_encoder.encoder.norm

    def forward(
        self,
        pixel_values: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values).unsqueeze(0)
        position_embeddings = (
            rope_cos.to(dtype=hidden_states.dtype),
            rope_sin.to(dtype=hidden_states.dtype),
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                attention_mask=None,
                position_ids=None,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=None,
                position_embeddings=position_embeddings,
                cu_seqlens=None,
            )[0]

        return self.norm(hidden_states).squeeze(0)


class VisionEmbeddingWrapper(torch.nn.Module):
    def __init__(self, vision_encoder: torch.nn.Module):
        super().__init__()
        self.embeddings = make_patch_linear_embedding(vision_encoder)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.embeddings(pixel_values).unsqueeze(0)


class VisionLayerWrapper(torch.nn.Module):
    def __init__(self, vision_encoder: torch.nn.Module, layer_index: int):
        super().__init__()
        self.layer = vision_encoder.encoder.layers[layer_index]

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        return self.layer(
            hidden_states=hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=(rope_cos.to(dtype=hidden_states.dtype), rope_sin.to(dtype=hidden_states.dtype)),
            cu_seqlens=None,
        )[0]


class VisionNormWrapper(torch.nn.Module):
    def __init__(self, vision_encoder: torch.nn.Module):
        super().__init__()
        self.norm = vision_encoder.encoder.norm

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states).squeeze(0)


def rotate_half_for_rope(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def make_patch_linear_embedding(vision_encoder: torch.nn.Module) -> torch.nn.Linear:
    conv = vision_encoder.embeddings.patch_embedding
    linear = torch.nn.Linear(conv.weight.numel() // conv.out_channels, conv.out_channels, bias=conv.bias is not None)
    linear.weight.data.copy_(conv.weight.detach().reshape(conv.out_channels, -1).float())
    if conv.bias is not None:
        linear.bias.data.copy_(conv.bias.detach().float())
    return linear


def apply_visual_rope(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rope_section = [cos.shape[-1] // 2, cos.shape[-1] // 2]
    cos = torch.cat([part[i % 2] for i, part in enumerate(cos.split(rope_section, dim=-1))], dim=-1).unsqueeze(1)
    sin = torch.cat([part[i % 2] for i, part in enumerate(sin.split(rope_section, dim=-1))], dim=-1).unsqueeze(1)
    query_states = (query_states * cos) + (rotate_half_for_rope(query_states) * sin)
    key_states = (key_states * cos) + (rotate_half_for_rope(key_states) * sin)
    return query_states, key_states


def prearrange_visual_rope(position_cos: torch.Tensor, position_sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rope_section = [position_cos.shape[-1] // 2, position_cos.shape[-1] // 2]
    rope_cos = torch.cat(
        [part[i % 2] for i, part in enumerate(position_cos.split(rope_section, dim=-1))],
        dim=-1,
    )
    rope_sin = torch.cat(
        [part[i % 2] for i, part in enumerate(position_sin.split(rope_section, dim=-1))],
        dim=-1,
    )
    return rope_cos, rope_sin


def apply_prearranged_rope(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = rope_cos.unsqueeze(1)
    sin = rope_sin.unsqueeze(1)

    half = query_states.shape[-1] // 2
    q0, q1 = query_states[..., :half], query_states[..., half:]
    k0, k1 = key_states[..., :half], key_states[..., half:]
    c0, c1 = cos[..., :half], cos[..., half:]
    s0, s1 = sin[..., :half], sin[..., half:]

    query_states = torch.cat((q0 * c0 - q1 * s0, q1 * c1 + q0 * s1), dim=-1)
    key_states = torch.cat((k0 * c0 - k1 * s0, k1 * c1 + k0 * s1), dim=-1)
    return query_states, key_states


def patch_vision_attention_to_sdpa(module: torch.nn.Module) -> None:
    """Use plain PyTorch SDPA in traced vision attention.

    The upstream Penguin-VL vision attention always routes through
    flash_attn_varlen_func and cu_seqlens.  That path is correct for PyTorch,
    but it makes pnnx emit fragile squeeze/dynamic sequence graph pieces.  For
    one image, visual tokens form a single full-attention sequence, so standard
    SDPA is equivalent and easier for pnnx/ncnn to represent.
    """

    import types

    def sdpa_forward(
        self: torch.nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_value: Any | None = None,
        cache_position: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        **_: Any,
    ) -> tuple[torch.Tensor, None]:
        del attention_mask, past_key_value, cache_position, cu_seqlens
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states, key_states = apply_prearranged_rope(query_states, key_states, *position_embeddings)

        if query_states.shape[1] != key_states.shape[1]:
            repeat = int(query_states.size(1) // key_states.size(1))
            key_states = torch.cat([key_states] * repeat, dim=1)
            value_states = torch.cat([value_states] * repeat, dim=1)

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1))
        attn_weights = attn_weights / math.sqrt(float(self.head_dim))
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), None

    for submodule in module.modules():
        if submodule.__class__.__name__ == "PenguinVLAttention":
            submodule.forward = types.MethodType(sdpa_forward, submodule)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Penguin-VL submodules for pnnx.")
    parser.add_argument(
        "--module",
        choices=[
            "projector",
            "vision_encoder",
            "vision_encoder_fixed",
            "vision_encoder_runtime",
            "vision_embedding",
            "vision_layer",
            "vision_norm",
        ],
        required=True,
        help="Submodule to export.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model id or local path.")
    parser.add_argument("--intermediates-dir", type=Path, default=DEFAULT_INTERMEDIATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--layer-index", type=int, default=0, help="Layer index for --module vision_layer.")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device used while loading/tracing.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="bfloat16" if torch.cuda.is_available() else "float32",
        help="Model loading dtype.",
    )
    return parser.parse_args()


def load_tensor(path: Path, device: str, dtype: torch.dtype | None = None) -> torch.Tensor:
    arr = np.load(path)
    tensor = torch.from_numpy(arr)
    if dtype is not None and tensor.is_floating_point():
        tensor = tensor.to(dtype=dtype)
    return tensor.to(device)


def load_or_create_vision_inputs(
    intermediates_dir: Path,
    device: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pixel_path = intermediates_dir / "pixel_values.npy"
    grid_path = intermediates_dir / "grid_sizes.npy"
    merge_path = intermediates_dir / "merge_sizes.npy"
    if pixel_path.exists() and grid_path.exists() and merge_path.exists():
        return (
            load_tensor(pixel_path, device, dtype),
            load_tensor(grid_path, device),
            load_tensor(merge_path, device),
        )

    # The current runtime contract is one 252x252 RGB image split into
    # 18x18 patches of 14x14 pixels. Values do not affect traced weights.
    pixel_values = torch.zeros((324, 588), dtype=dtype, device=device)
    grid_sizes = torch.tensor([[1, 18, 18]], dtype=torch.long, device=device)
    merge_sizes = torch.tensor([1], dtype=torch.long, device=device)
    return pixel_values, grid_sizes, merge_sizes


def save_array(path: Path, value: torch.Tensor) -> dict[str, Any]:
    arr = value.detach().float().cpu().numpy() if value.is_floating_point() else value.detach().cpu().numpy()
    np.save(path, arr)
    return {"file": path.name, "shape": list(arr.shape), "dtype": str(arr.dtype)}


def load_projector_from_safetensors(model_id: str) -> torch.nn.Module:
    model_path = hf_hub_download(model_id, "model.safetensors")
    module = torch.nn.Sequential(
        torch.nn.Linear(1024, 2048),
        torch.nn.GELU(approximate="none"),
        torch.nn.Linear(2048, 2048),
    )
    with safe_open(model_path, framework="pt", device="cpu") as f:
        module[0].weight.data.copy_(f.get_tensor("model.vision_projector.readout.0.weight").float())
        module[0].bias.data.copy_(f.get_tensor("model.vision_projector.readout.0.bias").float())
        module[2].weight.data.copy_(f.get_tensor("model.vision_projector.readout.2.weight").float())
        module[2].bias.data.copy_(f.get_tensor("model.vision_projector.readout.2.bias").float())
    return module


def export_projector(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    module = load_projector_from_safetensors(args.model_id)
    module.eval()

    # Trace the projector in float32 on CPU.  It is a small Linear/GELU/Linear
    # module, and float32 keeps pnnx/ncnn conversion straightforward.
    reference = args.intermediates_dir / "vision_features.npy"
    example = (
        load_tensor(reference, "cpu", torch.float32)
        if reference.exists()
        else torch.zeros((324, 1024), dtype=torch.float32)
    )

    with torch.inference_mode():
        traced = torch.jit.trace(module, example, strict=False)
        output = traced(example)

    pt_path = out_dir / "penguinvl_projector.pt"
    traced.save(str(pt_path))
    return {
        "torchscript": pt_path.name,
        "inputs": {
            "vision_features": save_array(out_dir / "projector_input_vision_features.npy", example),
        },
        "outputs": {
            "projected_image_features": save_array(out_dir / "projector_output.npy", output),
        },
    }


def export_vision_encoder(model: torch.nn.Module, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    install_flash_attn_varlen_fallback()
    module = VisionEncoderWrapper(model.get_model().get_vision_encoder())
    module.eval()
    type_aliases = sanitize_torchscript_type_names(module)

    model_dtype = next(module.parameters()).dtype
    pixel_values, grid_sizes, merge_sizes = load_or_create_vision_inputs(
        args.intermediates_dir, args.device, model_dtype
    )

    with torch.inference_mode():
        traced = torch.jit.trace(module, (pixel_values, grid_sizes, merge_sizes), strict=False)
        output = traced(pixel_values, grid_sizes, merge_sizes)

    pt_path = out_dir / "penguinvl_vision_encoder.pt"
    traced.save(str(pt_path))
    return {
        "torchscript": pt_path.name,
        "inputs": {
            "pixel_values": save_array(out_dir / "vision_encoder_input_pixel_values.npy", pixel_values),
            "grid_sizes": save_array(out_dir / "vision_encoder_input_grid_sizes.npy", grid_sizes),
            "merge_sizes": save_array(out_dir / "vision_encoder_input_merge_sizes.npy", merge_sizes),
        },
        "outputs": {
            "vision_features": save_array(out_dir / "vision_encoder_output.npy", output),
        },
        "torchscript_type_aliases": type_aliases,
    }


def build_fixed_position_data(
    vision_encoder: torch.nn.Module,
    grid_sizes: torch.Tensor,
    merge_sizes: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = int((grid_sizes[:, 0] * grid_sizes[:, 1] * grid_sizes[:, 2]).sum().item())
    position_ids = torch.arange(seq_len, device=grid_sizes.device).view(1, 1, -1).expand(2, 1, -1).clone()
    position_ids = vision_encoder.encoder.get_rope_index(grid_sizes, merge_sizes, position_ids)
    dummy_hidden = torch.empty(
        (1, seq_len, vision_encoder.config.hidden_size),
        device=grid_sizes.device,
        dtype=dtype,
    )
    position_cos, position_sin = vision_encoder.encoder.rotary_emb(dummy_hidden, position_ids)
    cu_seqlens = torch.repeat_interleave(
        grid_sizes[:, 1] * grid_sizes[:, 2],
        grid_sizes[:, 0],
    ).cumsum(dim=0, dtype=torch.int32)
    cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)
    return position_cos, position_sin, cu_seqlens


def export_fixed_vision_encoder(model: torch.nn.Module, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    install_flash_attn_varlen_fallback()
    vision_encoder = model.get_model().get_vision_encoder()
    model_dtype = next(vision_encoder.parameters()).dtype

    pixel_values, grid_sizes, merge_sizes = load_or_create_vision_inputs(
        args.intermediates_dir, args.device, model_dtype
    )
    position_cos, position_sin, cu_seqlens = build_fixed_position_data(
        vision_encoder,
        grid_sizes,
        merge_sizes,
        model_dtype,
    )

    module = FixedVisionEncoderWrapper(vision_encoder, position_cos, position_sin, cu_seqlens)
    module.eval()
    type_aliases = sanitize_torchscript_type_names(module)

    with torch.inference_mode():
        traced = torch.jit.trace(module, pixel_values, strict=False)
        output = traced(pixel_values)

    pt_path = out_dir / "penguinvl_vision_encoder_fixed.pt"
    traced.save(str(pt_path))
    return {
        "torchscript": pt_path.name,
        "inputs": {
            "pixel_values": save_array(out_dir / "vision_encoder_fixed_input_pixel_values.npy", pixel_values),
        },
        "constants": {
            "grid_sizes": save_array(out_dir / "vision_encoder_fixed_grid_sizes.npy", grid_sizes),
            "merge_sizes": save_array(out_dir / "vision_encoder_fixed_merge_sizes.npy", merge_sizes),
            "position_cos": save_array(out_dir / "vision_encoder_fixed_position_cos.npy", position_cos),
            "position_sin": save_array(out_dir / "vision_encoder_fixed_position_sin.npy", position_sin),
            "cu_seqlens": save_array(out_dir / "vision_encoder_fixed_cu_seqlens.npy", cu_seqlens),
        },
        "outputs": {
            "vision_features": save_array(out_dir / "vision_encoder_fixed_output.npy", output),
        },
        "torchscript_type_aliases": type_aliases,
    }


def export_runtime_vision_encoder(model: torch.nn.Module, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    vision_encoder = model.get_model().get_vision_encoder()
    model_dtype = next(vision_encoder.parameters()).dtype

    pixel_values, grid_sizes, merge_sizes = load_or_create_vision_inputs(
        args.intermediates_dir, args.device, model_dtype
    )
    position_cos, position_sin, _ = build_fixed_position_data(
        vision_encoder,
        grid_sizes,
        merge_sizes,
        model_dtype,
    )
    rope_cos, rope_sin = prearrange_visual_rope(position_cos, position_sin)

    patch_vision_attention_to_sdpa(vision_encoder)
    module = RuntimeVisionEncoderWrapper(vision_encoder)
    module.eval()
    type_aliases = sanitize_torchscript_type_names(module)

    with torch.inference_mode():
        traced = torch.jit.trace(module, (pixel_values, rope_cos, rope_sin), strict=False)
        output = traced(pixel_values, rope_cos, rope_sin)

    pt_path = out_dir / "penguinvl_vision_encoder_runtime.pt"
    traced.save(str(pt_path))
    return {
        "torchscript": pt_path.name,
        "inputs": {
            "pixel_values": save_array(out_dir / "vision_encoder_runtime_input_pixel_values.npy", pixel_values),
            "rope_cos": save_array(out_dir / "vision_encoder_runtime_input_rope_cos.npy", rope_cos),
            "rope_sin": save_array(out_dir / "vision_encoder_runtime_input_rope_sin.npy", rope_sin),
        },
        "metadata": {
            "grid_sizes": save_array(out_dir / "vision_encoder_runtime_grid_sizes.npy", grid_sizes),
            "merge_sizes": save_array(out_dir / "vision_encoder_runtime_merge_sizes.npy", merge_sizes),
        },
        "outputs": {
            "vision_features": save_array(out_dir / "vision_encoder_runtime_output.npy", output),
        },
        "torchscript_type_aliases": type_aliases,
    }


def export_split_vision_module(model: torch.nn.Module, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    vision_encoder = model.get_model().get_vision_encoder()
    model_dtype = next(vision_encoder.parameters()).dtype
    pixel_values, grid_sizes, merge_sizes = load_or_create_vision_inputs(
        args.intermediates_dir, args.device, model_dtype
    )
    position_cos, position_sin, _ = build_fixed_position_data(
        vision_encoder,
        grid_sizes,
        merge_sizes,
        model_dtype,
    )
    rope_cos, rope_sin = prearrange_visual_rope(position_cos, position_sin)

    patch_vision_attention_to_sdpa(vision_encoder)

    with torch.inference_mode():
        embedding = make_patch_linear_embedding(vision_encoder).to(device=args.device, dtype=torch.float32)(pixel_values.float()).unsqueeze(0)

    if args.module == "vision_embedding":
        module = VisionEmbeddingWrapper(vision_encoder)
        examples: torch.Tensor | tuple[torch.Tensor, ...] = pixel_values
        output_name = "vision_embedding_output"
        inputs = {
            "pixel_values": save_array(out_dir / "vision_embedding_input_pixel_values.npy", pixel_values),
        }
    elif args.module == "vision_layer":
        module = VisionLayerWrapper(vision_encoder, args.layer_index)
        examples = (embedding, rope_cos, rope_sin)
        output_name = f"vision_layer{args.layer_index}_output"
        inputs = {
            "hidden_states": save_array(out_dir / f"vision_layer{args.layer_index}_input_hidden_states.npy", embedding),
            "rope_cos": save_array(out_dir / f"vision_layer{args.layer_index}_input_rope_cos.npy", rope_cos),
            "rope_sin": save_array(out_dir / f"vision_layer{args.layer_index}_input_rope_sin.npy", rope_sin),
        }
    else:
        module = VisionNormWrapper(vision_encoder)
        examples = embedding
        output_name = "vision_norm_output"
        inputs = {
            "hidden_states": save_array(out_dir / "vision_norm_input_hidden_states.npy", embedding),
        }

    module.to(device=args.device, dtype=torch.float32)
    if isinstance(examples, tuple):
        examples = tuple(x.float() if x.is_floating_point() else x for x in examples)
    elif examples.is_floating_point():
        examples = examples.float()

    module.eval()
    type_aliases = sanitize_torchscript_type_names(module)
    with torch.inference_mode():
        traced = torch.jit.trace(module, examples, strict=False)
        if isinstance(examples, tuple):
            output = traced(*examples)
        else:
            output = traced(examples)

    name = args.module if args.module != "vision_layer" else f"vision_layer{args.layer_index}"
    pt_path = out_dir / f"penguinvl_{name}.pt"
    traced.save(str(pt_path))
    return {
        "torchscript": pt_path.name,
        "inputs": inputs,
        "outputs": {
            output_name: save_array(out_dir / f"{output_name}.npy", output),
        },
        "layer_index": args.layer_index if args.module == "vision_layer" else None,
        "torchscript_type_aliases": type_aliases,
    }


def main() -> None:
    args = parse_args()
    out_dir = (args.output_dir / args.module).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.module == "projector":
        result = export_projector(args, out_dir)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=resolve_torch_dtype(args.dtype),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model.to(args.device)
        model.eval()
        try:
            if args.module == "vision_encoder":
                result = export_vision_encoder(model, args, out_dir)
            elif args.module == "vision_encoder_fixed":
                result = export_fixed_vision_encoder(model, args, out_dir)
            elif args.module == "vision_encoder_runtime":
                result = export_runtime_vision_encoder(model, args, out_dir)
            else:
                result = export_split_vision_module(model, args, out_dir)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    result.update(
        {
            "module": args.module,
            "model_id": args.model_id,
            "device": args.device,
            "dtype": args.dtype,
            "output_dir": str(out_dir),
        }
    )
    (out_dir / "export_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
