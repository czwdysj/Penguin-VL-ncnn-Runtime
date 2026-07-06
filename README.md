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
