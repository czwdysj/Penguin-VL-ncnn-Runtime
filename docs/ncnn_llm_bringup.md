# ncnn_llm bring-up 记录

文件用途：记录 ncnn_llm 下载、构建、官方模型验证、`model.json`、decoder、KV cache 和 prefill 接口的当前调查结果。

## 目标

本阶段目标是先独立熟悉 `ncnn_llm`，不要直接把 Penguin-VL 的视觉侧代码硬接进去。正确顺序是：

1. 下载并构建 `nihui/ncnn_llm`。
2. 跑通一个官方已有模型，例如 `qwen3_0.6b` 或 `qwen2.5_vl_3b`。
3. 看清 `model.json` 如何描述模型，decoder 如何接收输入，KV cache 如何在 prefill/generate 之间传递。

## 目录规划

本项目采用类似主流 C++/ML 开源项目的目录排布：

```text
Penguin-VL-ncnn/
├── docs/                         # 项目文档和验证记录，提交到 git
├── scripts/                      # 可复现脚本，提交到 git
├── tools/                        # 本项目 C++ 工具程序，提交到 git
├── third_party/                  # 外部依赖源码、预编译包、官方示例模型，不提交大文件
│   ├── ncnn-20260526-ubuntu-2404/
│   └── ncnn_llm/
│       └── assets/
│           └── qwen3_0.6b/
├── models/                       # 本项目转换出的模型产物，不提交
└── build/                        # 构建目录，不提交
```

`third_party/ncnn_llm/` 已写入 `.gitignore`。这里既可能放 ncnn_llm 源码 checkout，也放官方模型资产，因为它们都属于外部可重新获取的大文件/第三方内容。

## 已完成内容

### xmake

`ncnn_llm` 使用 xmake 构建。当前机器没有 sudo 权限，因此 xmake 安装在用户目录：

```bash
/home/czw1/.local/bin/xmake --version
```

当前验证到的版本：

```text
xmake v3.0.9+20260709
```

后续构建 ncnn_llm 时建议显式使用：

```bash
PATH="$HOME/.local/bin:$PATH" xmake build llm_ncnn_run
```

### 官方 Qwen3 模型

已从 ncnn model zoo 镜像下载官方模型：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
python3 scripts/download_ncnn_modelzoo_model.py qwen3_0.6b \
  --output-dir third_party/ncnn_llm/assets/qwen3_0.6b
```

当前模型目录：

```text
third_party/ncnn_llm/assets/qwen3_0.6b/
├── merges.txt
├── model.json
├── qwen3_decoder.ncnn.bin
├── qwen3_decoder.ncnn.param
├── qwen3_embed_token.ncnn.bin
├── qwen3_embed_token.ncnn.param
├── qwen3_proj_out.ncnn.param
└── vocab.txt
```

总大小约 `2.3G`。

## 当前阻塞点

原先 `futz12/ncnn_llm` 已不可用，后续改用 `nihui/ncnn_llm`：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
git clone --depth 1 https://github.com/nihui/ncnn_llm.git third_party/ncnn_llm
```

当前本地 clone 信息：

```text
remote: https://github.com/nihui/ncnn_llm.git
commit: f2f29e4
```

官方 `qwen3_0.6b` 资产保留在：

```text
third_party/ncnn_llm/assets/qwen3_0.6b/
```

## ncnn_llm 官方结构

上游 README 描述的核心结构是：

```text
ncnn_llm/
├── assets/                 # 本地模型目录和测试资产
├── benchmark/              # benchmark 入口
├── examples/
│   └── llm_ncnn_run/       # 统一文本/VL CLI runner
├── export/                 # 导出脚本
├── src/
│   ├── ncnn_llm_gpt.*      # LLM / VLM runtime
│   ├── ncnn_llm_ocr.*      # OCR image prefill
│   ├── ncnn_embedding.*    # embedding runtime
│   ├── ncnn_text_runtime.* # 文本 decode 公共逻辑
│   └── utils/              # tokenizer、RoPE、图像、prompt 工具
└── xmake.lua
```

这说明 Penguin-VL 最终不应该随便塞进根目录，而应该按 ncnn_llm 的风格接入模型 runtime、示例 runner、模型配置和文档。

## `model.json` 怎么看

当前 `qwen3_0.6b/model.json` 的关键字段：

```json
{
  "type": "qwen3",
  "params": {
    "embed_token_param": "qwen3_embed_token.ncnn.param",
    "embed_token_bin": "qwen3_embed_token.ncnn.bin",
    "decoder_param": "qwen3_decoder.ncnn.param",
    "decoder_bin": "qwen3_decoder.ncnn.bin",
    "proj_out_param": "qwen3_proj_out.ncnn.param",
    "proj_out_bin": "qwen3_embed_token.ncnn.bin"
  },
  "tokenizer": {
    "type": "bbpe",
    "vocab_file": "vocab.txt",
    "merges_file": "merges.txt"
  },
  "setting": {
    "attn_cnt": 28,
    "rope": {
      "type": "RoPE",
      "rope_head_dim": 128,
      "rope_theta": 100000.0
    },
    "vision": {
      "type": "close"
    }
  }
}
```

含义：

1. `embed_token_*`：把 token id 变成 hidden embedding。
2. `decoder_*`：真正的 Transformer decoder，负责 attention、MLP、RMSNorm、KV cache 更新。
3. `proj_out_*`：把最后一个 hidden 投影到词表 logits。
4. `proj_out_bin` 复用 `qwen3_embed_token.ncnn.bin`，说明 lm head 和 embedding 使用 tied weight。
5. `attn_cnt=28` 表示 decoder 有 28 层 attention，因此 KV cache 是 28 组 key/value。
6. `vision.type=close` 表示这个 Qwen3 示例是纯文本模型，没有图像输入路径。

## decoder 输入和 KV cache

`qwen3_decoder.ncnn.param` 的开头显示 decoder 主要输入：

```text
Input in0
Input in1
Input in2
Input in3
Input kv_cache
```

结合 ncnn_llm 的设计，这些输入含义是：

| 输入 | 含义 |
| --- | --- |
| `in0` | 当前 token 序列的 embedding，形状可理解为 `[cur_seqlen, hidden_size]` |
| `in1` | causal attention mask，用于禁止看到未来 token |
| `in2` | RoPE cos cache |
| `in3` | RoPE sin cache |
| `kv_cache` | 过去 token 的每层 key/value cache |

decoder 输出除了最终 hidden `out0`，还会输出每层更新后的 `out_cache_k*`、`out_cache_v*`。generate 阶段每次只送入新 token embedding，然后复用之前的 KV cache，避免重复计算历史 token。

## prefill 和 generate 的区别

在 LLM 推理里，通常分两段：

1. `prefill`：一次性处理完整 prompt，建立第一份 KV cache，并得到最后一个位置的 logits。
2. `generate/decode`：每轮只输入上一个 token，用 KV cache 增量生成下一个 token。

`ncnn_llm_gpt` 暴露的核心接口可以理解为：

```cpp
ncnn_llm_gpt model(model_path, use_vulkan, num_threads, vulkan_device);
auto ctx = model.prefill(input_text);
auto next_ctx = model.generate(ctx, cfg, callback);
```

多模态路径多一个图像输入：

```cpp
auto ctx = model.prefill(input_text, bgr, old_ctx);
```

对 Penguin-VL 来说，后续要做的是把本项目已经跑通的 `projector` 输出 `[image_token_count, hidden_size]`，填进 prompt 中 `<image>` 对应的 token embedding 位置，然后交给 decoder 的 prefill。也就是说，视觉侧不应该每生成一个 token 都重复跑；它只参与 prefill。

## 当前结论

已经完成：

1. 确认 ncnn_llm 是 xmake 构建、`llm_ncnn_run` 是统一 CLI runner。
2. 安装并验证本地 xmake。
3. 下载并检查官方 `qwen3_0.6b` ncnn 模型。
4. 理清 `model.json`、decoder 输入、KV cache、prefill/generate 的职责。
5. 将 `third_party/ncnn_llm/` 加入 git 忽略，避免误提交官方模型和第三方源码。

还没有完成：

1. Penguin-VL 的 LLM decoder 转换。
2. Penguin-VL vision projector 输出到 ncnn_llm prefill 的正式接入。
3. Penguin-VL 端到端文本生成。

下一步优先在 `nihui/ncnn_llm` 的现有 `ncnn_llm_gpt`/vision prefill 结构上新增 Penguin-VL vision 类型，而不是从零写通用 LLM runtime。

## C++ smoke 程序

为避免交互式 CLI 一直生成，本地在 `nihui/ncnn_llm` clone 中新增了一个最小 C++ 验证程序：

```text
third_party/ncnn_llm/examples/qwen3_smoke.cpp
```

并在 `third_party/ncnn_llm/xmake.lua` 中新增目标：

```text
qwen3_smoke
```

它做的事情：

1. 读取 `model.json` 并加载 Qwen3 的 `embed_token`、`decoder`、`proj_out`。
2. 使用 ChatML prompt。
3. 先执行 `prefill`，建立 KV cache。
4. 再执行 `generate`，每步复用 KV cache。
5. 限制 `max_new_tokens`，用于快速 smoke test。

构建官方 runner 和 smoke 程序：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn_llm
/home/czw1/.local/bin/xmake f -m release -y
/home/czw1/.local/bin/xmake build llm_ncnn_run
/home/czw1/.local/bin/xmake build qwen3_smoke
```

直接运行 smoke 程序需要设置 `libomp.so` 路径：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn_llm
export LD_LIBRARY_PATH="$HOME/.xmake/packages/l/libomp/19.1.0/bb9ab46cd4224349b3812e3641b8a552/lib:$LD_LIBRARY_PATH"
./build/linux/x86_64/release/qwen3_smoke \
  --model ./assets/qwen3_0.6b \
  --prompt What is ncnn? Answer in one short sentence. \
  --threads 4 \
  --max-new-tokens 48
```

本次实际输出：

```text
NCNN is a neural network library for Python that provides efficient and scalable implementations of deep learning models.
```

这个回答事实不完全准确，ncnn 更准确地说是面向移动端/边缘端的高性能神经网络推理框架，不是 Python 库。但 smoke test 的目标不是评估知识正确性，而是验证 C++ 端完整推理链路已经工作：

```text
tokenizer -> embed_token -> decoder prefill -> KV cache -> decoder generate -> proj_out -> token decode
```
