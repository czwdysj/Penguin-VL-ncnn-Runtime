# Linux CMake 构建与运行验证

文件用途：记录 Penguin-VL ncnn runtime 在 Linux/WSL Ubuntu-24.04 下的原生 CMake 构建、运行命令、验证结果和当前限制。

## 验证环境

```text
系统：WSL Ubuntu-24.04
编译器：GNU C++ 13.3.0
CMake：系统 cmake
ncnn：third_party/ncnn-20260526-ubuntu-2404
构建目录：build/linux-native
```

## CMake 改动

当前 `CMakeLists.txt` 已按后续跨平台提交标准做了整理：

1. `NCNN_ROOT` 通过 CMake cache 变量指定。
2. configure 阶段检查 `include/ncnn/net.h` 和 `lib/` 是否存在。
3. 抽出 `add_penguinvl_ncnn_tool()`，避免每个 target 重复 include/link 配置。
4. `pthread` 和 `dl` 只在 Linux/Unix 下链接，避免后续 Windows 构建被 Linux-only 库阻塞。
5. 当前构建的工具包括：

```text
penguinvl_vision_runtime
penguinvl_end_to_end_runtime
penguinvl_llm_layer_probe
ncnn_one_input_probe
```

## Runtime 动态化改动

为了减少最终提交前的硬编码，当前 C++ runtime 已做如下调整：

1. `prompt_len` 从 `input_ids.npy` shape 动态读取。
2. LLM `seq_len` 和 `head_dim` 从 `llm/layers/layer0/layer.ncnn.param` 中的 `Reshape` 参数解析。
3. vision layer 数量通过扫描 `vision_layers/layer*.ncnn.param` 自动统计。
4. LLM layer 数量通过扫描 `llm/layers/layer*/` 自动统计。
5. image token 不再依赖固定 token id `151669`，而是通过 `image_token_positions.npy` 标记后置 0，再注入 image embedding。
6. hidden size 不再固定为 `2048`，而是从 ncnn Mat 的 `w` 动态读取，并在注入图像 embedding 前检查 shape。

当前仍保留的模型结构常量：

```text
rope_theta = 1000000.0
```

这个值来自 Penguin-VL/Qwen3 配置。后续接入 ncnn_llm 或整理模型包时，应放入 `model.json` 或独立 runtime config。

## 构建命令

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
cmake -S . -B build/linux-native \
  -DNCNN_ROOT=third_party/ncnn-20260526-ubuntu-2404
cmake --build build/linux-native -j2
```

构建结果：

```text
[100%] Built target penguinvl_llm_layer_probe
[100%] Built target ncnn_one_input_probe
```

## 运行验证 1：默认问题

输入目录：

```text
runtime_inputs/penguinvl_ncnn_icon
```

对应 prompt：

```text
这个是什么？
```

运行命令：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
./build/linux-native/penguinvl_end_to_end_runtime \
  models/ncnn/penguinvl_2b \
  runtime_inputs/penguinvl_ncnn_icon \
  1
```

输出摘要：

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

## 运行验证 2：描述图片

输入目录：

```text
runtime_inputs/penguinvl_ncnn_icon_describe
```

对应 prompt：

```text
描述这个图片
```

运行命令：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
./build/linux-native/penguinvl_end_to_end_runtime \
  models/ncnn/penguinvl_2b \
  runtime_inputs/penguinvl_ncnn_icon_describe \
  1
```

输出摘要：

```text
decode_step=0 ncnn_token_id=108893 torch_token_id=108893 match=true
decode_step=1 ncnn_token_id=45930 torch_token_id=45930 match=true
decode_step=2 ncnn_token_id=101987 torch_token_id=101987 match=true
decode_step=3 ncnn_token_id=104059 torch_token_id=104059 match=true
decode_step=4 ncnn_token_id=104517 torch_token_id=104517 match=true
decode_step=5 ncnn_token_id=102122 torch_token_id=102122 match=true
ncnn_new_token_ids=[108893, 45930, 101987, 104059, 104517, 102122]
torch_new_token_ids=[108893, 45930, 101987, 104059, 104517, 102122]
decode_all_match=true
```

## 当前结论

Linux 原生 CMake 构建和运行验证已经通过。当前 runtime 能在 Linux 下完整执行：

```text
ncnn vision -> projector -> image token 注入 -> ncnn LLM full-prefill decode
```

并且两个固定样例都和 PyTorch 参考 token 完全一致。

## 当前限制

1. 现在是 full-prefill decode，每生成一个 token 都重跑完整 prompt，不是 KV cache decode。
2. runtime 输入 `.npy` 和模型文件位于 `runtime_inputs/`、`models/`，属于可再生成产物，不提交 git。
3. 还没有完成 Windows 原生 CMake 构建验证。
4. 还没有接入 ncnn_llm 的 `model.json`、tokenizer 和 KV cache runtime。
