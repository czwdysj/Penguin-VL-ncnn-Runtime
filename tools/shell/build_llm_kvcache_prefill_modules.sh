#!/usr/bin/env bash
# 文件用途：导出 full-prompt SDPA decoder layer，并 patch 成会输出 KV cache 的 ncnn prefill 图。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NCNN_ROOT="${NCNN_ROOT:-$ROOT/third_party/ncnn-20260526-ubuntu-2404}"
NCNNOPT="${NCNNOPT:-$NCNN_ROOT/bin/ncnnoptimize}"
OUT="$ROOT/models/pnnx/penguinvl_2b/llm_kv_prefill"
PREFILL_SEQ_LEN="${PREFILL_SEQ_LEN:-512}"
PYTHON_DEVICE="${PYTHON_DEVICE:-cuda}"
PYTHON_DTYPE="${PYTHON_DTYPE:-bfloat16}"

cd "$ROOT"
source .venv/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for i in $(seq 0 27); do
  echo "converting kv-cache prefill llm layer $i"
  python tools/python/export_penguinvl_llm_modules.py \
    --module layer \
    --layer-index "$i" \
    --device "$PYTHON_DEVICE" \
    --dtype "$PYTHON_DTYPE" \
    --seq-len "$PREFILL_SEQ_LEN" \
    --attention-impl sdpa \
    --output-dir "$OUT"

  cd "$OUT/layers/layer${i}"
  pnnx "penguinvl_llm_layer${i}.pt" \
    "input=layer${i}_input_hidden_states.npy,layer${i}_input_rope_cos.npy,layer${i}_input_rope_sin.npy,layer${i}_input_causal_mask.npy" \
    fp16=1 device=cpu > "pnnx_llm_layer${i}.log" 2>&1
  python "$ROOT/tools/python/patch_ncnn_kvcache.py" "penguinvl_llm_layer${i}.ncnn.param"
  "$NCNNOPT" "penguinvl_llm_layer${i}.ncnn.param" "penguinvl_llm_layer${i}.ncnn.bin" \
    "penguinvl_llm_layer${i}.prefill.ncnn.param" "penguinvl_llm_layer${i}.prefill.ncnn.bin" 1
  cd "$ROOT"
done
