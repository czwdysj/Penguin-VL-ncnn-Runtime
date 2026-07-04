#!/usr/bin/env python3
"""Run the original Penguin-VL model and save a reproducible reference case.

This script is the first alignment target for the ncnn port.  It keeps the
input image, question, token ids, multimodal shapes, generated ids, and final
text together so later ncnn results can be compared against the PyTorch model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "tencent/Penguin-VL-2B"
DEFAULT_IMAGE = REPO_ROOT / "assets" / "ncnn_icon.png"
DEFAULT_PROMPT = "这个是什么？"
DEFAULT_OUTPUT = REPO_ROOT / "reference_outputs" / "torch_penguinvl_ncnn_icon.json"


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    输入: 终端传入的参数，例如模型路径、图片路径、设备和 dtype。
    输出: argparse.Namespace，后续 main() 会使用这些配置。
    意义: 统一管理参考推理脚本的运行配置。
    """
    parser = argparse.ArgumentParser(
        description="Run Penguin-VL PyTorch reference inference on a fixed image prompt."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face model id or local model path.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Input image path.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Question to ask about the image.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="JSON output path.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum generated tokens.")
    parser.add_argument(
        "--processor-only",
        action="store_true",
        help="Only run the processor and save multimodal token/image metadata; skip model weights and generation.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Model dtype. Use auto unless you need a strict CPU/GPU dtype.",
    )
    return parser.parse_args()


def tensor_summary(value: Any) -> Any:
    """把张量或嵌套结构转换成适合写入 JSON 的摘要。

    输入: torch.Tensor、dict、list、tuple 或普通 Python 值。
    输出: 可 JSON 序列化的对象；张量会保留 shape、dtype 和前 16 个值。
    意义: 保存对齐 ncnn 时需要检查的输入 shape 和少量样例数据。
    """
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().reshape(-1)
        preview = flat[:16].tolist()
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "preview": preview,
        }
    if isinstance(value, Mapping):
        return {k: tensor_summary(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_summary(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def resolve_torch_dtype(name: str) -> Any:
    """把命令行里的 dtype 名字转换成 PyTorch dtype。

    输入: "auto"、"float32"、"float16" 或 "bfloat16"。
    输出: "auto" 或对应的 torch.dtype。
    意义: 控制模型加载时使用的精度，CUDA 推理通常使用 bfloat16 降低显存占用。
    """
    if name == "auto":
        return "auto"
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def move_inputs(inputs: dict[str, Any], device: str, float_dtype: torch.dtype | None = None) -> dict[str, Any]:
    """把 processor 产生的输入移动到目标设备。

    输入: processor 输出的 inputs、目标设备名，以及可选的浮点 dtype。
    输出: 一个新的 inputs 字典，张量已移动到 CPU/CUDA，浮点张量可同步为模型 dtype。
    意义: 避免模型权重和 pixel_values dtype 不一致导致推理报错。
    """
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if float_dtype is not None and value.is_floating_point():
                moved[key] = value.to(device=device, dtype=float_dtype)
            else:
                moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def install_flash_attn_varlen_fallback() -> None:
    """在没有 flash-attn 时给 Penguin-VL 视觉编码器安装 PyTorch fallback。

    输入: 无显式参数；函数会从 sys.modules 中找到已加载的 Penguin-VL 视觉编码器模块。
    输出: 无返回值；必要时给模块补上 flash_attn_varlen_func。
    意义: Penguin-VL 远程代码会无条件调用 flash_attn_varlen_func，这个 fallback 让单图参考推理在未安装 flash-attn 的环境也能跑通。

    Penguin-VL's remote vision encoder imports flash_attn_varlen_func only when
    flash-attn is installed, but its forward path calls the symbol unconditionally.
    For this reference script, torch SDPA is enough because the ncnn icon case is
    a short single-image sequence.
    """

    target_module = None
    for name, module in sys.modules.items():
        if name.endswith("modeling_penguinvl_encoder"):
            target_module = module
            break

    if target_module is None or hasattr(target_module, "flash_attn_varlen_func"):
        return

    def flash_attn_varlen_func(
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float = 0.0,
        causal: bool = False,
        **_: Any,
    ) -> torch.Tensor:
        """用 PyTorch SDPA 模拟 flash_attn_varlen_func。

        输入: Q/K/V 张量、变长序列边界 cu_seqlens、最大序列长度、dropout 和 causal 标志。
        输出: 与 flash-attn 形状兼容的 attention 输出张量。
        意义: 只服务当前参考推理；同时处理 Q heads 和 KV heads 不一致的 GQA 情况。
        """
        del cu_seqlens_k, max_seqlen_q, max_seqlen_k
        outputs = []
        cu = cu_seqlens_q.detach().cpu().tolist()
        for start, end in zip(cu[:-1], cu[1:]):
            q = query_states[start:end].permute(1, 0, 2).unsqueeze(0)
            k = key_states[start:end].permute(1, 0, 2).unsqueeze(0)
            v = value_states[start:end].permute(1, 0, 2).unsqueeze(0)
            if q.shape[1] != k.shape[1]:
                if q.shape[1] % k.shape[1] != 0:
                    raise ValueError(f"Cannot expand KV heads from {k.shape[1]} to {q.shape[1]}")
                repeat = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=causal,
            )
            outputs.append(out.squeeze(0).permute(1, 0, 2))
        return torch.cat(outputs, dim=0)

    target_module.flash_attn_varlen_func = flash_attn_varlen_func


def main() -> None:
    """执行一次 Penguin-VL PyTorch 参考推理并保存结果。

    输入: 命令行参数指定的模型、图片、问题、输出 JSON 路径和运行设备。
    输出: 无函数返回值；会写入 reference_outputs 下的 JSON，并在终端打印关键结果。
    意义: 生成 ncnn 移植时的标准答案，包括 input_ids、视觉 token 数量、pixel_values shape 和最终文本。
    """
    # 1. 读取命令行参数，并把图片路径、输出 JSON 路径转换成绝对路径。
    #    这样保存到结果文件里的路径是稳定的，后面复现和排查更方便。
    args = parse_args()
    image_path = args.image.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    # 2. 确认输入图片存在。默认图片是 assets/ncnn_icon.png。
    if not image_path.exists():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")

    # 3. 用 Pillow 读取图片并转成 RGB。Penguin-VL 的图片预处理按 RGB 输入处理。
    image = Image.open(image_path).convert("RGB")

    # 4. 加载 Hugging Face processor。
    #    args.model_id 默认是 tencent/Penguin-VL-2B；如果本地没有缓存，Transformers 会自动下载。
    #    trust_remote_code=True 允许加载模型仓库里的 processing_penguinvl.py 等自定义代码。
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)

    # 5. 构造 Penguin-VL 的多模态对话。content 同时包含一张图片和一个文本问题。
    #    processor 会把这段对话转换成文本 token、<image> 占位 token 和图片 patch。
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]

    # 6. 运行 processor，得到模型真正吃的输入。
    #    重要字段包括:
    #    - input_ids: 文本 token，其中包含很多 <image> 特殊 token
    #    - pixel_values: 图片按 14x14 patch 展开后的向量
    #    - grid_sizes: 图片 patch 网格大小，例如 [1, 18, 18]
    #    - merge_sizes: 视觉 token 合并参数
    #    add_system_prompt/add_generation_prompt 必须打开，否则模型可能直接输出 EOS。
    inputs = processor(
        conversation=conversation,
        images=image,
        add_system_prompt=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    # 7. 获取 <image> 对应的 token id。Penguin-VL-2B 通常是 151669。
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")

    # 8. 统计 input_ids 中有多少个 <image> token。
    #    这个数量必须和视觉 encoder/projector 最终输出的视觉 token 数一致。
    input_ids = inputs["input_ids"]
    image_token_count = int((input_ids == image_token_id).sum().item())

    # 9. 先把生成结果设为空。
    #    如果使用 --processor-only，脚本只保存 processor 结果，不加载大模型权重。
    generated_ids = None
    new_token_ids = None
    decoded_text = None
    if not args.processor_only:
        # 10. 加载 Penguin-VL 原始 PyTorch 模型。
        #     这里会读取 config、model.safetensors 和模型仓库里的自定义 modeling 代码。
        #     CUDA 推理建议使用 --dtype bfloat16 来降低显存占用。
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=resolve_torch_dtype(args.dtype),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

        # 11. 把模型移动到 CPU/CUDA，并切换到 eval 模式，关闭训练行为。
        model.to(args.device)
        model.eval()

        # 12. Penguin-VL 的视觉编码器默认调用 flash_attn_varlen_func。
        #     如果当前环境没有安装 flash-attn，这里补一个 PyTorch SDPA fallback。
        install_flash_attn_varlen_fallback()

        # 13. 把 processor 输出的张量移动到和模型相同的设备。
        #     pixel_values 这类浮点输入要转成模型 dtype，避免 bfloat16 权重和 float32 输入冲突。
        model_dtype = next(model.parameters()).dtype
        generation_inputs = move_inputs(inputs, args.device, model_dtype)

        # 14. 执行 greedy decoding。
        #     do_sample=False 表示不随机采样，方便后续和 ncnn 输出做确定性对齐。
        with torch.inference_mode():
            generated_ids = model.generate(
                **generation_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        # 15. 取出新生成的 token。
        #     不同 generate 实现可能返回“完整序列”或“仅新 token”，这里做兼容处理。
        prompt_len = input_ids.shape[-1]
        if generated_ids.shape[1] > prompt_len:
            new_token_ids = generated_ids[:, prompt_len:]
        else:
            new_token_ids = generated_ids

        # 16. 把新 token 解码成最终文本，并去掉特殊 token。
        decoded_text = processor.batch_decode(new_token_ids, skip_special_tokens=True)[0].strip()

    # 17. 汇总本次参考推理的所有关键信息。
    #     后续 ncnn 移植时，要用这些字段逐项对齐 token、shape 和最终输出。
    result = {
        "model_id": args.model_id,
        "image_path": str(image_path),
        "prompt": args.prompt,
        "device": args.device,
        "dtype": args.dtype,
        "image_token_id": int(image_token_id),
        "image_token_count": image_token_count,
        "input_ids": input_ids[0].detach().cpu().tolist(),
        "generated_ids": generated_ids[0].detach().cpu().tolist() if generated_ids is not None else None,
        "new_token_ids": new_token_ids[0].detach().cpu().tolist() if new_token_ids is not None else None,
        "decoded_text": decoded_text,
        "inputs_summary": tensor_summary(inputs),
    }

    # 18. 保存 JSON。ensure_ascii=False 用来保留中文，方便直接阅读模型回答。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 19. 在终端打印最重要的结果，方便快速确认脚本是否跑通。
    print(f"model_id: {args.model_id}")
    print(f"image: {image_path}")
    print(f"prompt: {args.prompt}")
    print(f"image_token_id: {image_token_id}")
    print(f"image_token_count: {image_token_count}")
    if args.processor_only:
        print("decoded_text: <skipped: processor-only>")
    else:
        print(f"decoded_text: {decoded_text}")
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
