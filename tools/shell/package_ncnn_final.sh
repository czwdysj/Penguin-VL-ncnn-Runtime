#!/usr/bin/env bash
# 文件用途：从 pnnx 转换目录中提取最终 .opt.ncnn.param/.bin，并打包到 models/ncnn/penguinvl_2b。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/models/pnnx/penguinvl_2b"
DST="$ROOT/models/ncnn/penguinvl_2b"

mkdir -p "$DST"
rm -rf "$DST/vision_layers"
rm -f "$DST/vision_embedding.ncnn.param" "$DST/vision_embedding.ncnn.bin"
rm -f "$DST/vision_norm.ncnn.param" "$DST/vision_norm.ncnn.bin"
rm -f "$DST/projector.ncnn.param" "$DST/projector.ncnn.bin"
mkdir -p "$DST/vision_layers"

cp "$SRC/vision_embedding/penguinvl_vision_embedding.ncnn.param" "$DST/vision_embedding.ncnn.param"
cp "$SRC/vision_embedding/penguinvl_vision_embedding.ncnn.bin" "$DST/vision_embedding.ncnn.bin"

for i in $(seq 0 27); do
  cp "$SRC/vision_layer/penguinvl_vision_layer${i}.ncnn.param" "$DST/vision_layers/layer${i}.ncnn.param"
  cp "$SRC/vision_layer/penguinvl_vision_layer${i}.ncnn.bin" "$DST/vision_layers/layer${i}.ncnn.bin"
done

cp "$SRC/vision_norm/penguinvl_vision_norm.ncnn.param" "$DST/vision_norm.ncnn.param"
cp "$SRC/vision_norm/penguinvl_vision_norm.ncnn.bin" "$DST/vision_norm.ncnn.bin"

cp "$SRC/projector/penguinvl_projector.ncnn.param" "$DST/projector.ncnn.param"
cp "$SRC/projector/penguinvl_projector.ncnn.bin" "$DST/projector.ncnn.bin"

find "$DST" -type f | sort
du -sh "$DST"
