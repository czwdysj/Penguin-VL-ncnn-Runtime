#!/usr/bin/env bash
# 文件用途：逐个导出并转换 Penguin-VL Qwen3 语言侧 embedding、28 个 decoder layer、norm 和 lm_head。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NCNNOPT="$ROOT/third_party/ncnn-20260526-ubuntu-2404/bin/ncnnoptimize"
OUT="$ROOT/models/pnnx/penguinvl_2b/llm"

cd "$ROOT"
source .venv/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

convert_embed() {
  python tools/python/export_penguinvl_embed_lmhead_ncnn.py
}

convert_layer() {
  local i="$1"
  cd "$ROOT"
  if [[ -f "$OUT/layers/layer${i}/penguinvl_llm_layer${i}.opt.ncnn.param" && -f "$OUT/layers/layer${i}/penguinvl_llm_layer${i}.opt.ncnn.bin" ]]; then
    echo "llm layer $i already converted"
    return
  fi
  python tools/python/export_penguinvl_llm_modules.py --module layer --layer-index "$i" --device cuda --dtype bfloat16 --max-new-tokens 6
  cd "$OUT/layers/layer${i}"
  pnnx "penguinvl_llm_layer${i}.pt" \
    "input=layer${i}_input_hidden_states.npy,layer${i}_input_rope_cos.npy,layer${i}_input_rope_sin.npy,layer${i}_input_causal_mask.npy" \
    fp16=0 device=cpu > "pnnx_llm_layer${i}.log" 2>&1
  "$NCNNOPT" "penguinvl_llm_layer${i}.ncnn.param" "penguinvl_llm_layer${i}.ncnn.bin" \
    "penguinvl_llm_layer${i}.opt.ncnn.param" "penguinvl_llm_layer${i}.opt.ncnn.bin" 0
}

convert_norm() {
  cd "$ROOT"
  python tools/python/export_penguinvl_llm_modules.py --module norm --device cuda --dtype bfloat16 --max-new-tokens 6
  cd "$OUT/norm"
  pnnx penguinvl_llm_norm.pt input=norm_input_hidden_states.npy fp16=0 device=cpu > pnnx_llm_norm.log 2>&1
  "$NCNNOPT" penguinvl_llm_norm.ncnn.param penguinvl_llm_norm.ncnn.bin \
    penguinvl_llm_norm.opt.ncnn.param penguinvl_llm_norm.opt.ncnn.bin 0
}

convert_lm_head() {
  cd "$ROOT"
  python tools/python/export_penguinvl_embed_lmhead_ncnn.py
}

convert_embed
for i in $(seq 0 27); do
  echo "converting llm layer $i"
  convert_layer "$i"
done
convert_norm
convert_lm_head
