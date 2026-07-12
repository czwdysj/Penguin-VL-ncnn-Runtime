# Penguin-VL ncnn Runtime

本项目将 `tencent/Penguin-VL-2B` 转换为 ncnn 模型，并提供直接读取图片和任意文本提示词的 C++ 多模态推理程序。正式入口不读取 `.npy`，也不使用固定 prompt 或固定 full-context 子图。

```bash
./penguinvl --image assets/ncnn_icon.png --prompt "描述这个图片" --max-new-tokens 6
```

当前已在 Linux 上跑通完整链路，并在上述样例上与 PyTorch greedy decode 的前 6 个 token 对齐。

## 实现流程

```text
PNG 图片 + 用户 prompt
  -> C++ 图片解码、252x252 resize、归一化、14x14 patch flatten
  -> C++ Qwen byte-level BPE tokenizer 和 Penguin-VL chat template
  -> ncnn vision encoder + projector，生成 324 个 image embeddings
  -> 文本 embedding 中注入 image embeddings
  -> 512-token 并行 prefill，生成每层 K/V cache
  -> 裁掉 prefill 右侧 padding 对应的 K/V
  -> seq_len=1 KV-cache decode
  -> RMSNorm + lm_head + greedy argmax
  -> C++ tokenizer decode 为文本
```

短 prompt 会右填充到 512 后并行 prefill。prefill 完成后必须把 28 层 K/V cache 都裁回真实 prompt 长度，否则后续 token 会关注 padding cache，导致 ncnn 从第二、三个生成 token 开始偏离 PyTorch。

当前机器内存不足以常驻全部 28 层权重，因此 runtime 使用 streamed-weight 策略：每次只加载一层、执行后立即释放。它降低峰值内存，但 decode 会反复读取权重，速度明显慢于 resident-weight runtime。

## 目录

```text
src/app/                  命令行入口和参数解析
src/core/                 图片处理、prompt 构造、Qwen tokenizer
src/runtime/              ncnn vision runtime 和 KV-cache text runtime
tools/python/             PyTorch 基准、TorchScript/pnnx 导出和 KV 图 patch
tools/shell/              vision、prefill、decode 的转换与打包脚本
tools/reference_outputs/  小型 PyTorch 参考结果
assets/                   可提交的测试图片
```

`models/`、`runtime_inputs/`、`downloads/`、`build/`、第三方源码和模型权重均为可下载或可再生成产物，不提交 Git。

## 依赖

- CMake 3.16+
- 支持 C++17 的编译器
- ncnn release，包含头文件、静态库和 `ncnnoptimize`
- OpenMP、zlib
- Python 3.10+、PyTorch、Transformers、Hugging Face Hub、safetensors、NumPy
- pnnx
- 转换 2B 模型建议使用 CUDA；C++ 推理本身可以只使用 CPU

创建 Python 环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r tools/python/requirements_torch_reference.txt
```

把 pnnx 放入 `PATH`。ncnn release 可放在任意目录，构建时通过 `NCNN_ROOT` 指定；转换脚本也接受同名环境变量。

## 生成模型

所有大文件输出到被 Git 忽略的 `models/`。转换脚本默认使用仓库内的 `.venv`，并从 Hugging Face 下载 `tencent/Penguin-VL-2B`。

1. 转换 vision encoder 和 projector：

```bash
NCNN_ROOT=/path/to/ncnn tools/shell/build_ncnn_modules.sh
tools/shell/package_ncnn_final.sh
```

导出器在没有调试中间张量时会使用确定性的 shape-only 输入，因此新克隆仓库不依赖本机 `.npy` 文件。

2. 转换 seq_len=1 KV-cache decode 图：

```bash
NCNN_ROOT=/path/to/ncnn tools/shell/build_llm_kvcache_modules.sh
tools/shell/package_llm_kvcache_final.sh
```

3. 转换 512-token 并行 prefill 图：

```bash
NCNN_ROOT=/path/to/ncnn PREFILL_SEQ_LEN=512 \
  tools/shell/build_llm_kvcache_prefill_modules.sh
tools/shell/package_llm_kvcache_prefill_final.sh
```

脚本默认 `PYTHON_DEVICE=cuda`、`PYTHON_DTYPE=bfloat16`，可通过环境变量覆盖。低内存机器按 28 个 layer 逐层导出，避免同时保留完整转换产物在内存中。

4. 生成静态 LLM 文件和 tokenizer：

```bash
python tools/python/export_penguinvl_embed_lmhead_ncnn.py
```

该命令直接从 safetensors 生成 runtime 需要的 `llm/embed`、`llm/norm`、`llm/lm_head`，并下载 Qwen tokenizer 的 `vocab.json`、`merges.txt`、`tokenizer_config.json` 到最终模型目录。

## 模型目录契约

```text
models/ncnn/penguinvl_2b/
  tokenizer/{vocab.json,merges.txt,tokenizer_config.json}
  vision_embedding.ncnn.{param,bin}
  vision_norm.ncnn.{param,bin}
  projector.ncnn.{param,bin}
  vision_layers/layer0..layer27.ncnn.{param,bin}
  llm/embed.ncnn.{param,bin}
  llm/norm.ncnn.{param,bin}
  llm/lm_head.ncnn.{param,bin}
  llm_kv_prefill/layers/layer0..layer27/*.prefill.ncnn.{param,bin}
  llm_kv/layers/layer0..layer27/*.kv.ncnn.{param,bin}
```

## 构建

Linux：

```bash
cmake -S . -B build/linux-native -DNCNN_ROOT=/path/to/ncnn
cmake --build build/linux-native -j2
```

Windows（PowerShell）：

```powershell
cmake -S . -B build/windows-native -DNCNN_ROOT=D:\path\to\ncnn
cmake --build build/windows-native --config Release -j 2
```

CMake 同时识别 ncnn release 的根目录布局和 Windows `x64/`、`x86/`、`arm64/` 子目录布局。MSVC 构建会启用 UTF-8，并定义 `NOMINMAX`。

## 运行与验证

```bash
./build/linux-native/penguinvl \
  --model models/ncnn/penguinvl_2b \
  --image assets/ncnn_icon.png \
  --prompt "描述这个图片" \
  --threads 1 \
  --max-new-tokens 6
```

已验证输出：

```text
ncnn_new_token_ids=[108893, 45930, 101987, 104059, 104517, 102122]
decoded_text=这张图片展示了一个室内场景
```

PyTorch 基准：

```bash
python tools/python/run_torch_reference.py \
  --image assets/ncnn_icon.png \
  --prompt "描述这个图片" \
  --max-new-tokens 6
```

## 当前限制

- 图片解码目前只支持 PNG，视觉输入固定为单张 252x252 图片和 324 个 image token。
- prompt 总长度不超过 512 时使用并行 prefill；超过 512 会回退到逐 token streamed prefill，能够运行但很慢。后续应实现多 chunk prefill。
- `--max-new-tokens` 默认是 6，可由用户修改；遇到 EOS token `151645` 会提前停止。
- 当前只实现 greedy argmax，没有 temperature、top-k、top-p 等随机采样。
- streamed-weight 适合约 8GB 内存环境，但 6-token 样例约需 90 秒。内存充足时可进一步实现 resident-weight runtime。

## 核心文件

- `src/app/main.cpp`：完整端到端调用顺序。
- `src/core/qwen_tokenizer.cpp`：Qwen byte-level BPE encode/decode。
- `src/core/image_processor.cpp`：与 PyTorch processor 对齐的图片预处理和 vision RoPE。
- `src/runtime/vision_encoder.cpp`：逐层执行 vision encoder 和 projector。
- `src/runtime/text_decoder.cpp`：512 prefill、padding cache 裁剪、逐 token KV decode 和 streamed-weight 调度。
- `tools/python/patch_ncnn_kvcache.py`：把 pnnx decoder 图改造成显式 K/V cache 输入输出。

旧 `.npy` C++ runtime、固定 prompt/full-context 子图、数值探针、下载探针和一次性排错脚本已经删除；它们不属于可复用的正式推理实现。
