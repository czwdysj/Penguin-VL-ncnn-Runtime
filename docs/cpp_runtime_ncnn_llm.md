# Penguin-VL C++ Runtime 与 ncnn_llm 接入记录

文件用途：记录当前 C++ ncnn 视觉侧 runtime 的实现、验证结果、ncnn_llm 融合方式和仍缺失的 LLM decoder 资产。

## 当前已经完成

已经新增最小 C++ runtime：

```text
tools/penguinvl_vision_runtime.cpp
CMakeLists.txt
```

它使用 ncnn C++ API 顺序运行：

```text
vision_embedding -> vision_layers/layer0 ... layer27 -> vision_norm -> projector
```

当前输入不是直接图片，而是由 Python processor 生成的 runtime 张量：

```text
runtime_inputs/penguinvl_ncnn_icon/pixel_values.npy
runtime_inputs/penguinvl_ncnn_icon/rope_cos.npy
runtime_inputs/penguinvl_ncnn_icon/rope_sin.npy
```

生成这些输入的脚本：

```text
scripts/dump_cpp_runtime_inputs.py
```

生成与 pnnx 拆分导出一致的 PyTorch 参考输出：

```text
scripts/dump_split_vision_reference.py
```

`runtime_inputs/` 是可再生成产物，已加入 `.gitignore`。

## 构建与运行

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
cmake -S . -B build/runtime
cmake --build build/runtime -j2

./build/runtime/penguinvl_vision_runtime \
  models/ncnn/penguinvl_2b \
  runtime_inputs/penguinvl_ncnn_icon/pixel_values.npy \
  runtime_inputs/penguinvl_ncnn_icon/rope_cos.npy \
  runtime_inputs/penguinvl_ncnn_icon/rope_sin.npy \
  runtime_inputs/penguinvl_ncnn_icon_split_ref/split_projected_image_features.npy \
  1
```

## C++ 视觉链路验证结果

当前 C++ 输出：

```text
projector out dims=2 w=2048 h=324 c=1 total=663552 first=3.55406046
```

和 split PyTorch 参考对比：

```text
max_abs=0.000261306763
mean_abs=1.55828738e-05
allclose_atol_1e_2_rtol_1e_2=true
```

这说明以下内容已经在 C++ ncnn 端跑通：

1. 加载最终 ncnn param/bin。
2. 关闭 fp16/bf16/int8/packing，使用 float32/plain layout。
3. 正确处理 `vision_embedding` 输出的 `c=1` 伪 batch 维。
4. 顺序执行 28 个 vision layer。
5. 输出 `[324, 2048]` 的 image embedding，可用于替换 LLM prompt 中的 `<image>` token embedding。

## 与原始 PyTorch bfloat16 输出的差异

原始 PyTorch 参考使用 Penguin-VL 默认视觉路径和 bfloat16；C++ ncnn 当前对齐的是 pnnx 导出时的拆分路径：

```text
patch embedding: Conv2d 等价改写为 Linear
attention: flash_attn_varlen_func 改写为 MatMul -> Softmax -> MatMul
RoPE: 运行时输入 rope_cos/rope_sin
dtype: float32/plain layout
```

原始 PyTorch bfloat16 输出与 split PyTorch 输出的差异：

```text
max_abs=2.374359130859375
mean_abs=0.10467363148927689
allclose(1e-2)=false
```

C++ ncnn 与 split PyTorch 已经对齐，所以当前 C++ runtime 的 ncnn 调用和张量维度是正确的。后续如果要求和原始 bfloat16 full model 完全一致，需要继续分析 flash attention/bfloat16 与显式 float32 attention 的差异，或者把 PyTorch reference 也固定到相同的 patched split 路径。

## 如何接入 ncnn_llm

Penguin-VL 配置：

```text
model_type = penguinvl_qwen3
hidden_size = 2048
num_hidden_layers = 28
num_attention_heads = 16
num_key_value_heads = 8
head_dim = 128
vocab_size = 151936
image_token_id = 151669
image_token_count = 324
```

ncnn_llm prefill 需要支持外部 embedding 输入：

```text
input_ids -> token embedding
image -> PenguinVisionEncoder -> [324, 2048]
把 input_ids == 151669 的位置替换成 image embedding
融合后的 [seq_len, 2048] embedding -> decoder prefill
decode 阶段只输入新 token 和 KV cache
```

伪代码：

```cpp
std::vector<int> input_ids = tokenizer.encode(prompt);
ncnn::Mat image_embeds = penguin_vision.encode(...); // [2048, 324]
ncnn::Mat token_embeds = llm.embed(input_ids);       // [2048, seq_len]

replace_image_token_embeddings(token_embeds, input_ids, 151669, image_embeds);

auto ctx = llm.prefill_embeddings(token_embeds);
auto output_ids = llm.greedy_decode(ctx, max_new_tokens);
```

## 当前不能完成完整 C++ 文本生成的原因

本地还没有 Penguin-VL 的 ncnn LLM decoder 资产：

```text
embed.ncnn.param/bin
decoder.ncnn.param/bin
lm_head 或 proj_out.ncnn.param/bin
model.json
tokenizer 配置
```

已有 ncnn 官方 benchmark 目录里存在其他 LLM 的 decoder，例如 Qwen3/Youtu/MiniCPM/TinyLlama，但这些权重不是 Penguin-VL 的语言模型，不能和 Penguin-VL projector 输出混用。

因此当前 C++ 端已经得到的结果是：

```text
ncnn_icon.png 对应的 image embedding: [324, 2048]
```

完整文本参考结果仍来自 PyTorch：

```text
new_token_ids = [99487, 20412, 2073, 99729, 55807, 151645]
decoded_text = 这个是“喜欢”。
```

要让这个文本也由 C++ ncnn_llm 产生，下一步必须先完成 Penguin-VL Qwen3 decoder 的 ncnn_llm 格式导出，并实现或复用 ncnn_llm 的 `prefill_embeddings` 接口。
