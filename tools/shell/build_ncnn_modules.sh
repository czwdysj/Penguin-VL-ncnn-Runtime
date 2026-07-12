#!/usr/bin/env bash
# 文件用途：一键重新导出并转换 projector、vision embedding、28 个 vision layer 和 vision norm 的 ncnn 模块。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NCNN_ROOT="${NCNN_ROOT:-$ROOT/third_party/ncnn-20260526-ubuntu-2404}"
NCNNOPT="${NCNNOPT:-$NCNN_ROOT/bin/ncnnoptimize}"
INTERMEDIATES="$ROOT/runtime_inputs/penguinvl_ncnn_icon"

cd "$ROOT"
source .venv/bin/activate

convert_projector() {
  python tools/python/export_pnnx_modules.py --module projector --intermediates-dir "$INTERMEDIATES"
  cd "$ROOT/models/pnnx/penguinvl_2b/projector"
  pnnx penguinvl_projector.pt inputshape=[324,1024] fp16=0 device=cpu > pnnx_projector.log 2>&1
  "$NCNNOPT" penguinvl_projector.ncnn.param penguinvl_projector.ncnn.bin \
    penguinvl_projector.opt.ncnn.param penguinvl_projector.opt.ncnn.bin 0
}

convert_embedding() {
  cd "$ROOT"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python tools/python/export_pnnx_modules.py --module vision_embedding --device cuda --dtype bfloat16 --intermediates-dir "$INTERMEDIATES"
  cd "$ROOT/models/pnnx/penguinvl_2b/vision_embedding"
  pnnx penguinvl_vision_embedding.pt input=vision_embedding_input_pixel_values.npy fp16=0 device=cpu > pnnx_vision_embedding.log 2>&1
  "$NCNNOPT" penguinvl_vision_embedding.ncnn.param penguinvl_vision_embedding.ncnn.bin \
    penguinvl_vision_embedding.opt.ncnn.param penguinvl_vision_embedding.opt.ncnn.bin 0
}

convert_layer() {
  local i="$1"
  cd "$ROOT"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python tools/python/export_pnnx_modules.py --module vision_layer --layer-index "$i" --device cuda --dtype bfloat16 --intermediates-dir "$INTERMEDIATES"
  cd "$ROOT/models/pnnx/penguinvl_2b/vision_layer"
  pnnx "penguinvl_vision_layer${i}.pt" \
    "input=vision_layer${i}_input_hidden_states.npy,vision_layer${i}_input_rope_cos.npy,vision_layer${i}_input_rope_sin.npy" \
    fp16=0 device=cpu > "pnnx_vision_layer${i}.log" 2>&1
  "$NCNNOPT" "penguinvl_vision_layer${i}.ncnn.param" "penguinvl_vision_layer${i}.ncnn.bin" \
    "penguinvl_vision_layer${i}.opt.ncnn.param" "penguinvl_vision_layer${i}.opt.ncnn.bin" 0
}

convert_norm() {
  cd "$ROOT"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python tools/python/export_pnnx_modules.py --module vision_norm --device cuda --dtype bfloat16 --intermediates-dir "$INTERMEDIATES"
  cd "$ROOT/models/pnnx/penguinvl_2b/vision_norm"
  pnnx penguinvl_vision_norm.pt input=vision_norm_input_hidden_states.npy fp16=0 device=cpu > pnnx_vision_norm.log 2>&1
  "$NCNNOPT" penguinvl_vision_norm.ncnn.param penguinvl_vision_norm.ncnn.bin \
    penguinvl_vision_norm.opt.ncnn.param penguinvl_vision_norm.opt.ncnn.bin 0
}

convert_projector
convert_embedding
for i in $(seq 0 27); do
  echo "converting vision layer $i"
  convert_layer "$i"
done
convert_norm
