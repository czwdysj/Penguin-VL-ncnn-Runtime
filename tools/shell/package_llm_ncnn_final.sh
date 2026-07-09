#!/usr/bin/env bash
# 文件用途：把语言侧 pnnx 转换后的最终 ncnn param/bin 复制到 models/ncnn/penguinvl_2b/llm。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/models/pnnx/penguinvl_2b/llm"
DST="$ROOT/models/ncnn/penguinvl_2b/llm"

rm -rf "$DST"
mkdir -p "$DST/layers"

cp "$SRC/manual/penguinvl_embed.ncnn.param" "$DST/embed.ncnn.param"
cp "$SRC/manual/penguinvl_embed_lmhead.ncnn.bin" "$DST/embed.ncnn.bin"

for i in $(seq 0 27); do
  mkdir -p "$DST/layers/layer${i}"
  cp "$SRC/layers/layer${i}/penguinvl_llm_layer${i}.ncnn.param" "$DST/layers/layer${i}/layer.ncnn.param"
  cp "$SRC/layers/layer${i}/penguinvl_llm_layer${i}.ncnn.bin" "$DST/layers/layer${i}/layer.ncnn.bin"
done

cp "$SRC/norm/penguinvl_llm_norm.ncnn.param" "$DST/norm.ncnn.param"
cp "$SRC/norm/penguinvl_llm_norm.ncnn.bin" "$DST/norm.ncnn.bin"

cp "$SRC/manual/penguinvl_lm_head.ncnn.param" "$DST/lm_head.ncnn.param"
cp "$SRC/manual/penguinvl_embed_lmhead.ncnn.bin" "$DST/lm_head.ncnn.bin"

find "$DST" -type f | sort
du -sh "$DST"
