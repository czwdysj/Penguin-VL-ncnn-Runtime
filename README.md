# Penguin-VL ncnn 移植工作区

文件用途：记录本项目当前已经完成的工作、最终产物位置、复现方式、已知问题和后续待办事项。

## 项目目标

本项目目标是把 `tencent/Penguin-VL-2B` 移植到 ncnn 生态，最终形成可以接入 `ncnn_llm` 的多模态推理实现，并具备 Linux/Windows 可构建、可验证、可说明的工程产物。

当前阶段重点不是提交大模型产物到 git，而是把转换脚本、验证脚本、文档和后续工程路线整理清楚。`models/`、`reference_outputs/`、`build/` 等生成产物已经在 `.gitignore` 中忽略。

## 当前完成内容

### 1. PyTorch 参考推理

已经完成原始 Penguin-VL PyTorch 参考推理流程，测试输入为：

- 图片：`assets/ncnn_icon.png`
- 问题：`这个是什么？`
- 模型：`tencent/Penguin-VL-2B`

参考推理和中间张量脚本：

- `scripts/run_torch_reference.py`
- `scripts/dump_torch_intermediates.py`

相关文档：

- `docs/torch_reference_result.md`
- `docs/torch_intermediates.md`

### 2. ncnn/pnnx 工具链

当前使用：

- WSL：`Ubuntu-24.04`
- pnnx：`20260526`
- ncnn release：`20260526`
- ncnn Python binding：`ncnn==1.0.20260526`

工具链说明：

- `docs/ncnn_toolchain.md`

### 3. 视觉侧 ncnn 拆分转换

完整 vision encoder 不能直接稳定转成单个 ncnn 图。当前采用拆分方案：

1. `vision_embedding`
2. `vision_layers/layer0` 到 `vision_layers/layer27` 
3. `vision_norm`
4. `projector` 

最终 ncnn 文件目录：

```text
models/ncnn/penguinvl_2b/
```

该目录包含：

```text
projector.ncnn.param
projector.ncnn.bin
vision_embedding.ncnn.param
vision_embedding.ncnn.bin
vision_norm.ncnn.param
vision_norm.ncnn.bin
vision_layers/layer0.ncnn.param
vision_layers/layer0.ncnn.bin
...
vision_layers/layer27.ncnn.param
vision_layers/layer27.ncnn.bin
```

注意：`models/` 是生成产物，不提交到 git。

### 4. 已解决的转换问题

已经处理的问题：

- HuggingFace 动态模块路径含 `Penguin-VL-2B`，pnnx 解析 TorchScript 失败。
- 原始 patch embedding 是 `Conv2d`，pnnx/ncnn 对 batch 维处理不适合当前输入，运行会段错误。
- patch embedding 已改写为数学等价的 `Linear(588 -> 1024)`。
- 原始 `flash_attn_varlen_func` 不适合直接导出。
- `SDPA` 和 `RotaryEmbed` 路径在 ncnn 运行中不稳定。
- 当前 layer 内 attention 改成显式 `MatMul -> Softmax -> MatMul`。
- RoPE 改成运行时预生成 `rope_cos/rope_sin`，layer 内只做普通逐元素运算。

### 5. 脚本

转换和打包：

- `scripts/export_pnnx_modules.py`：导出 projector、vision embedding、单层 vision layer、vision norm。
- `scripts/build_ncnn_modules.sh`：完整重新构建 ncnn 拆分模块。
- `scripts/package_ncnn_final.sh`：只提取最终 `.opt.ncnn.param/.bin` 到 `models/ncnn/penguinvl_2b/`。

验证和检查：

- `scripts/validate_ncnn_export.py`：运行 ncnn 模块并和 `.npy` 参考输出比较。
- `scripts/inspect_ncnn_param.py`：统计 ncnn param 中的 op，检查是否残留 pnnx/torch 自定义层。
- `scripts/compare_arrays.py`：比较两个 `.npy` 数组。
- `tools/ncnn_probe.cpp`：最小 C++ ncnn 运行探针。

## 当前验证结果

已经通过的单模块验证：

| 模块 | 状态 |
| --- | --- |
| `vision_embedding` | 可运行，`allclose(1e-2)=true` |
| `vision_layers/layer0` | 可运行，`allclose(1e-2)=true` |
| `vision_layers/layer1` | 可运行，`allclose(1e-2)=true` |
| `vision_layers/layer13` | 可运行，`allclose(1e-2)=true` |
| `vision_layers/layer27` | 可运行，`allclose(1e-2)=true` |
| `vision_norm` | 可运行，`allclose(1e-2)=true` |
| `projector` | 可运行，最大误差约 `1.07e-4` |

当前 ncnn 运行必须使用严格 float32/plain layout 选项：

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

之前 layer1/layer13/layer27 后层误差变大的原因不是模型权重转换错误，而是 ncnn 默认启用了 packed layout 和 int8 相关运行路径。该路径会改变内部矩阵布局和部分算子的执行分支，视觉 transformer 后层的 MatMul/Gemm/RMSNorm 组合会放大这些差异。关闭 packing/int8/fp16/bf16 后，抽样层恢复到 `allclose(1e-2)=true`。

因此当前状态是：**已经生成 ncnn 可加载、可运行，并且抽样层数值对齐通过的视觉侧拆分模型集合；但还没有接入 LLM decoder。**

## 当前不是最终 PR 状态的原因

现在还不能说已经完成完整 Penguin-VL ncnn 推理，因为：

1. 还没有把视觉输出接入 `ncnn_llm` decoder。
2. 还没有实现完整 C++ pipeline：图片预处理、RoPE 生成、视觉层顺序执行、projector、LLM prefill/generate。
3. 还没有完成 Linux/Windows 双平台构建验证。

## 复现流程

重新生成中间张量：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/dump_torch_intermediates.py --device cuda --dtype bfloat16 --max-new-tokens 64
```

重新构建 ncnn 模块：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
scripts/build_ncnn_modules.sh
scripts/package_ncnn_final.sh
```

清理中间产物时只保留：

```text
models/ncnn/penguinvl_2b/
```

## 待进行工作

优先级从高到低：

1. 实现视觉侧 C++ runtime。
   - 输入图片预处理成 `pixel_values`。
   - 根据 `grid_sizes/merge_sizes` 动态生成 `rope_cos/rope_sin`。
   - 顺序运行 `vision_embedding -> 28 layers -> vision_norm -> projector`。
   - 必须关闭 ncnn packing/int8/fp16/bf16 相关选项，保持 float32/plain layout。

2. 接入 `ncnn_llm`。
   - 把 projector 输出的视觉 embedding 写入 LLM prompt 中的 image token 位置。
   - 对齐 first-token logits。
   - 实现 greedy generation。

3. 完成端到端验证。
   - 输入 `assets/ncnn_icon.png` 和问题 `这个是什么？`。
   - ncnn 输出文本和 PyTorch 参考结果对齐。

4. 做多平台构建。
   - Linux CMake 构建。
   - Windows CMake 构建。
   - 明确 CPU/Vulkan 路径支持情况。

5. 准备 PR。
   - 如果代码主要接入 `ncnn_llm`，PR 目标模块应是 `ncnn_llm` 的模型示例或多模态模型支持目录。
   - PR 前必须提供转换脚本、构建命令、输入样例、误差说明和最终输出。

## C++ runtime 当前状态

已经新增并验证 C++ 视觉侧 runtime：

```text
tools/penguinvl_vision_runtime.cpp
CMakeLists.txt
scripts/dump_cpp_runtime_inputs.py
scripts/dump_split_vision_reference.py
docs/cpp_runtime_ncnn_llm.md
```

构建命令：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
cmake -S . -B build/runtime
cmake --build build/runtime -j2
```

当前 C++ 程序已在 ncnn 端顺序跑通：

```text
vision_embedding -> layer0..layer27 -> vision_norm -> projector
```

对 `assets/ncnn_icon.png` 对应的 runtime 输入，C++ 输出的 projector image embedding 为 `[324, 2048]`。和 split PyTorch reference 对齐结果：

```text
max_abs=0.000261306763
mean_abs=1.55828738e-05
allclose_atol_1e_2_rtol_1e_2=true
```

当前还不能声称已经完成完整 C++ 文本生成，因为本地还没有 Penguin-VL Qwen3 LLM decoder 的 ncnn_llm 资产：

```text
embed.ncnn.param/bin
decoder.ncnn.param/bin
lm_head 或 proj_out.ncnn.param/bin
model.json
tokenizer 配置
```

PyTorch 完整参考输出仍为：

```text
new_token_ids = [99487, 20412, 2073, 99729, 55807, 151645]
decoded_text = 这个是“喜欢”。
```

详细记录见：

```text
docs/cpp_runtime_ncnn_llm.md
```

## ncnn_llm bring-up 当前状态

已经按外部依赖目录规范把 ncnn_llm 相关内容放在：

```text
third_party/ncnn_llm/
```

其中官方 Qwen3 示例模型已经下载到：

```text
third_party/ncnn_llm/assets/qwen3_0.6b/
```

该目录包含 `model.json`、`vocab.txt`、`merges.txt`、`qwen3_embed_token.ncnn.*`、`qwen3_decoder.ncnn.*`、`qwen3_proj_out.ncnn.param`，总大小约 `2.3G`。`third_party/ncnn_llm/` 已加入 `.gitignore`，不提交官方模型权重或第三方源码 checkout。

本地已安装 xmake：

```text
/home/czw1/.local/bin/xmake
```

原 `futz12/ncnn_llm` 不再可用，当前已经改用 `nihui/ncnn_llm`，clone 信息：

```text
remote = https://github.com/nihui/ncnn_llm.git
commit = f2f29e4
```

已经完成：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn_llm
/home/czw1/.local/bin/xmake f -m release -y
/home/czw1/.local/bin/xmake build llm_ncnn_run
/home/czw1/.local/bin/xmake build qwen3_smoke
```

本地新增了一个最小 C++ smoke 程序：

```text
third_party/ncnn_llm/examples/qwen3_smoke.cpp
```

它已经用官方 `qwen3_0.6b` 在 CPU 上跑通 C++ 文本推理链路，实际输出：

```text
NCNN is a neural network library for Python that provides efficient and scalable implementations of deep learning models.
```

注意：这句话本身对 ncnn 的描述不完全准确，但足以证明 ncnn_llm 的 C++ 链路已经跑通。后续重点是把 Penguin-VL 的 vision projector 输出接入 ncnn_llm prefill。

详细记录见：

```text
docs/ncnn_llm_bringup.md
```
## 2026-07-09 当前端到端 prefill 结果

文件用途：记录当前已经跑通的 ncnn 端到端路径、验证命令、关键修复点和剩余工作。

当前已经完成一个可运行的 C++ prefill runtime：

```text
tools/penguinvl_end_to_end_runtime.cpp
```

该程序完成的链路是：

```text
runtime_inputs/penguinvl_ncnn_icon/*.npy
-> ncnn vision_embedding
-> ncnn vision layer0..layer27
-> ncnn vision_norm
-> ncnn projector
-> image token embedding 注入 prompt
-> ncnn Qwen3 LLM layer0..layer27
-> ncnn norm
-> ncnn lm_head
-> argmax first token
```

构建命令：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
cmake -S . -B build/runtime -DNCNN_ROOT=third_party/ncnn-20260526-ubuntu-2404
cmake --build build/runtime -j2 --target penguinvl_end_to_end_runtime
```

完整 ncnn 路径验证命令：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
./build/runtime/penguinvl_end_to_end_runtime \
  models/ncnn/penguinvl_2b \
  runtime_inputs/penguinvl_ncnn_icon \
  1
```

当前输出结果：

```text
vision_projector: w=2048 h=324 first=3.55406952
llm_embed: dims=2 w=2048 h=346 first=0.00668335
ncnn_first_token_id=99487
torch_first_token_id=99487
first_token_match=true
```

PyTorch 参考输出仍是：

```text
new_token_ids = [99487, 20412, 2073, 99729, 55807, 151645]
decoded_text = 这个是“喜欢”。
```

也就是说，当前 ncnn C++ 端已经完成了和 PyTorch 输入一致的 prefill 首 token 对齐；首 token id `99487` 一致。当前还没有实现完整 autoregressive generate/KV cache 循环，所以 ncnn 端尚未直接输出完整句子 `这个是“喜欢”。`。

本轮修复的关键问题：

1. LLM layer 不能使用 `ncnnoptimize` 后的 `.opt.ncnn.param`。优化后的 param 会把 attention scale 和 mask add 融合成错误的 `Eltwise` 表达，导致 layer0 就出现明显误差，layer24 之后还可能段错误。现在 `scripts/package_llm_ncnn_final.sh` 打包未优化的 `*.ncnn.param/bin`。
2. 手写 `embed/lm_head` 的 `.ncnn.bin` 必须在权重数据前写入 4 字节 little-endian tag。之前直接写裸 float，ncnn 读取权重错位，导致 embedding 首元素从 PyTorch 的 `0.00668335` 变成 `0.02062988`。现在 `scripts/export_penguinvl_embed_lmhead_ncnn.py` 已补 `0x00000000` tag。
3. `lm_head` 的 Gemm param 中 `constantA` 必须是 0，`constantB` 必须是 1；A 是运行时 hidden，B 才是常量 tied embedding weight。
4. 视觉侧拆分路径和原始 PyTorch vision encoder 的 projector 输出仍存在数值差异，当前对首 token 没有改变最终 argmax。完整 fixed vision encoder 已尝试导出，但 ncnn 运行会段错误，因此暂时保留拆分视觉路径。

新增验证工具：

```text
tools/penguinvl_llm_layer_probe.cpp
tools/ncnn_one_input_probe.cpp
scripts/run_llm_split_reference.py
```

已验证的关键中间结论：

```text
LLM layer0 单层: max_abs=2.2888184e-05
LLM layer24 单层: max_abs=0.00045394897
使用 PyTorch projected_image_features 注入时:
  ncnn_first_token_id=99487
  torch_first_token_id=99487
  first_token_match=true
完整 ncnn vision + ncnn LLM 时:
  ncnn_first_token_id=99487
  torch_first_token_id=99487
  first_token_match=true
```

下一步工作：

1. 把当前 prefill runtime 改造成 ncnn_llm 风格的 decoder 接口，接入 KV cache。
2. 实现 greedy generate 循环，逐 token 生成 `[99487, 20412, 2073, 99729, 55807, 151645]`。
3. 继续处理视觉侧和原始 PyTorch projector 输出的数值差异，目标是 projector tensor 也和 PyTorch reference 对齐。
## 2026-07-09 decode 阶段完成结果

文件用途：记录 ncnn C++ 端 full-prefill greedy decode 已经完成，并和 PyTorch 参考 token 序列逐 token 对齐。

核心文件仍是：

```text
tools/penguinvl_end_to_end_runtime.cpp
```

当前实现的是 correctness-first 的 full-prefill decode，不是 KV cache decode。每一步生成流程如下：

```text
step0: prompt -> LLM full prefill -> token0
step1: prompt + token0 -> LLM full prefill -> token1
step2: prompt + token0 + token1 -> LLM full prefill -> token2
...
```

这种方式会重复计算历史 token，速度慢，但能先验证 ncnn 转换后的 vision、projector、embedding、decoder、norm、lm_head 能完整复现 PyTorch 的贪心生成结果。

验证命令：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
cmake --build build/runtime -j2 --target penguinvl_end_to_end_runtime
./build/runtime/penguinvl_end_to_end_runtime \
  models/ncnn/penguinvl_2b \
  runtime_inputs/penguinvl_ncnn_icon \
  1
```

当前完整 ncnn vision + ncnn LLM 输出：

```text
decode_step=0 ncnn_token_id=99487 torch_token_id=99487 match=true
decode_step=1 ncnn_token_id=20412 torch_token_id=20412 match=true
decode_step=2 ncnn_token_id=2073 torch_token_id=2073 match=true
decode_step=3 ncnn_token_id=99729 torch_token_id=99729 match=true
decode_step=4 ncnn_token_id=55807 torch_token_id=55807 match=true
decode_step=5 ncnn_token_id=151645 torch_token_id=151645 match=true
ncnn_new_token_ids=[99487, 20412, 2073, 99729, 55807, 151645]
torch_new_token_ids=[99487, 20412, 2073, 99729, 55807, 151645]
decode_all_match=true
```

PyTorch tokenizer 对这组 token 的参考解码文本是：

```text
这个是“喜欢”。
```

当前难点和处理方式：

1. 当前 LLM ncnn layer 是固定长度 `seq_len=346` 的 full-attention 图，不包含 KV cache 输入输出。为了先完成结果验证，decode 阶段采用 full-prefill 重算，而不是立即改成 ncnn_llm 式 KV cache。
2. 每轮 decode 都要重新把 prompt token、已生成 token、image token embedding 组装成完整 hidden，再跑 28 层 decoder。实现上通过 `generated` 数组记录历史输出，并在每轮重建 `token_ids`。
3. 当前只在 C++ 端比较 token id；文本 decode 仍使用 PyTorch tokenizer 的参考结果。后续接 ncnn_llm 时再统一 tokenizer 和 KV cache generate。

后续若要进入 PR 级 runtime，应继续做：

```text
full-prefill decode -> KV cache decode -> ncnn_llm model.json/runtime 接入
```
