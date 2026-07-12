#!/usr/bin/env bash
# 文件用途：把 KV-cache decoder layer 的最终 ncnn param/bin 打包到正式模型目录。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/models/pnnx/penguinvl_2b/llm_kv/layers"
DST="$ROOT/models/ncnn/penguinvl_2b/llm_kv/layers"

rm -rf "$DST"
mkdir -p "$DST"

for i in $(seq 0 27); do
  mkdir -p "$DST/layer${i}"
  cp "$SRC/layer${i}/penguinvl_llm_layer${i}.kv.ncnn.param" "$DST/layer${i}/penguinvl_llm_layer${i}.kv.ncnn.param"
  cp "$SRC/layer${i}/penguinvl_llm_layer${i}.kv.ncnn.bin" "$DST/layer${i}/penguinvl_llm_layer${i}.kv.ncnn.bin"
done

echo "packaged KV-cache decoder layers into $DST"
