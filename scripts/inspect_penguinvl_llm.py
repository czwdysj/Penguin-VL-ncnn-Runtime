#!/usr/bin/env python3
"""文件用途：检查 Penguin-VL 语言侧配置、PyTorch reference 输入和本地导出可行性。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "tencent/Penguin-VL-2B"
RUNTIME_DIR = REPO_ROOT / "runtime_inputs" / "penguinvl_ncnn_icon"


def main() -> None:
    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("cuda_device:", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print("cuda_mem_free_total:", free, total)

    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    print("model_type:", cfg.model_type)
    print("hidden_size:", cfg.hidden_size)
    print("intermediate_size:", cfg.intermediate_size)
    print("num_hidden_layers:", cfg.num_hidden_layers)
    print("num_attention_heads:", cfg.num_attention_heads)
    print("num_key_value_heads:", cfg.num_key_value_heads)
    print("head_dim:", cfg.head_dim)
    print("rope_theta:", cfg.rope_theta)
    print("vocab_size:", cfg.vocab_size)
    print("tie_word_embeddings:", cfg.tie_word_embeddings)
    print("image_token_index:", cfg.image_token_index)

    for name in [
        "input_ids.npy",
        "image_token_positions.npy",
        "projected_image_features.npy",
        "first_logits.npy",
        "new_token_ids.npy",
    ]:
        path = RUNTIME_DIR / name
        arr = np.load(path)
        print(f"{name}: shape={arr.shape} dtype={arr.dtype} head={arr.reshape(-1)[:12].tolist()}")

    summary = json.loads((RUNTIME_DIR / "summary.json").read_text(encoding="utf-8"))
    print("reference_decoded_text:", summary.get("decoded_text"))
    print("reference_first_token_id:", summary.get("first_token_id"))

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    print("loaded_model_class:", model.__class__.__name__)
    print("embed:", model.get_model().embed_tokens)
    print("first_decoder_layer:", model.get_model().layers[0])
    print("norm:", model.get_model().norm)
    print("lm_head:", model.lm_head)


if __name__ == "__main__":
    main()
