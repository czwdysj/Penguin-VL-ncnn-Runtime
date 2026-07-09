# Penguin-VL ncnn 转换记录

文件用途：记录 Penguin-VL-2B 视觉侧和 projector 当前 ncnn 转换方案、最终产物、验证结果和后续风险。

本文记录当前 Penguin-VL-2B 视觉侧和 projector 的 ncnn 转换结果。

## 最终产物

最终 ncnn 文件只保留在：

```text
models/ncnn/penguinvl_2b/
```

目录结构：

```text
projector.ncnn.param
projector.ncnn.bin
vision_embedding.ncnn.param
vision_embedding.ncnn.bin
vision_norm.ncnn.param
vision_norm.ncnn.bin
vision_layers/
  layer0.ncnn.param
  layer0.ncnn.bin
  ...
  layer27.ncnn.param
  layer27.ncnn.bin
```

该目录约 `1.7GB`。`models/` 已在 `.gitignore` 中忽略，不提交到 git。

## 为什么不是整网单文件

直接把完整 vision encoder 转成一个 ncnn 图有两个问题：

1. 原始动态图会把 `grid_sizes/merge_sizes`、`torch.arange`、动态 reshape 和动态 crop 放进 pnnx 图里，`ncnnoptimize` 无法稳定加载。
2. 固定输入版虽然能转出图，但它把 `grid=[1,18,18]`、`merge=[1]` 和 RoPE 常量固化到模型里，不能作为可换图片输入的最终方案。

当前采用 split 方案：

1. 运行时根据输入图片生成 `pixel_values`。
2. 运行时根据 `grid_sizes/merge_sizes` 生成预重排后的 `rope_cos/rope_sin`。
3. ncnn 顺序执行：
   - `vision_embedding`
   - `vision_layers/layer0` 到 `layer27`
   - `vision_norm`
   - `projector`

这样做的核心原因是把动态 shape 和位置编码从 pnnx 图里拿出来，保留可换输入图片的空间。

## 已解决的问题

### 1. HuggingFace 动态模块名

Penguin-VL 远程代码缓存路径包含 `Penguin-VL-2B`，TorchScript 序列化后 pnnx 解析会失败。导出脚本会在 trace 前把这些动态模块名替换成合法 Python 标识。

### 2. patch embedding 的 batch 维错误

原始视觉 patch embedding 是 `Conv2d(3 -> 1024, kernel=14, stride=14)`。pnnx 会把 `[num_patches, 588]` reshape 成带 batch 的 4D 卷积输入，但 ncnn 没有 PyTorch batch 语义，运行时会段错误。

当前把它改成数学等价的：

```text
Linear(588 -> 1024)
```

每个 14x14x3 patch 本来就是一行 588 维向量，所以这个替换等价，并且更适合 ncnn。

### 3. RoPE 和 SDPA

原始 attention 走 `flash_attn_varlen_func`。直接 trace 会生成 `SDPA` 或 `RotaryEmbed` 等不稳定图。当前处理方式：

1. 运行时预先生成并重排 `rope_cos/rope_sin`。
2. layer 内部用普通逐元素乘加实现 RoPE。
3. attention 用显式 `MatMul -> Softmax -> MatMul`，避免 ncnn `SDPA` 路径。

## 构建脚本

完整转换脚本：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
scripts/build_ncnn_modules.sh
scripts/package_ncnn_final.sh
```

`build_ncnn_modules.sh` 会生成 pnnx/TorchScript/验证中间产物；`package_ncnn_final.sh` 会把最终 `.opt.ncnn.param/.bin` 复制到 `models/ncnn/penguinvl_2b/`。

中间产物已按要求删除：

```text
models/pnnx/
reference_outputs/
build/
```

## 验证结果

已通过的 ncnn 单模块验证：

| 模块 | 结果 |
| --- | --- |
| `vision_embedding` | 可运行，`allclose(atol=1e-2, rtol=1e-2)=true` |
| `vision_layers/layer0` | 可运行，`allclose(atol=1e-2, rtol=1e-2)=true` |
| `vision_layers/layer1` | 可运行，`allclose(atol=1e-2, rtol=1e-2)=true` |
| `vision_layers/layer13` | 可运行，`allclose(atol=1e-2, rtol=1e-2)=true` |
| `vision_layers/layer27` | 可运行，`allclose(atol=1e-2, rtol=1e-2)=true` |
| `vision_norm` | 可运行，`allclose(atol=1e-2, rtol=1e-2)=true` |
| `projector` | 可运行，`max_abs≈1.07e-4` |

运行要求：

```cpp
net.opt.use_fp16_packed = false;
net.opt.use_fp16_storage = false;
net.opt.use_fp16_arithmetic = false;
net.opt.use_bf16_packed = false;
net.opt.use_bf16_storage = false;
net.opt.use_int8_arithmetic = false;
net.opt.use_int8_inference = false;
net.opt.use_int8_packed = false;
net.opt.use_int8_storage = false;
net.opt.use_packing_layout = false;
```

此前 layer1/layer13/layer27 误差逐层变大的原因是 ncnn 默认开启 `use_packing_layout` 和 int8 相关选项。虽然模型本身不是 int8，但这些选项会让 ncnn 选择 packed layout 的内部执行路径，视觉 transformer 后层的 MatMul/Gemm/RMSNorm 会放大布局和计算分支差异。验证脚本和 C++ probe 已统一关闭这些选项，改用 float32/plain layout。

因此当前产物是“ncnn 可加载、可运行，并且抽样层数值对齐通过的拆分模型集合”。后续重点不再是 layer 后半段误差，而是把视觉侧 runtime 接入 `ncnn_llm` decoder。

## 当前边界

当前只完成视觉侧和 projector 的 ncnn 转换。LLM decoder 还没有接入 `ncnn_llm`，所以还不能直接完成“输入图片和问题，输出文本”的完整 VLM 推理。
