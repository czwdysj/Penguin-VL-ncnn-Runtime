# Penguin-VL ncnn 移植工作区

文件用途：记录当前 Penguin-VL ncnn 移植工程的目录结构、构建方式、推理入口、验证结果、当前限制和后续 PR 路线。

## 当前目标

本项目把 `tencent/Penguin-VL-2B` 拆分并转换为 ncnn 可加载的 vision 与 LLM 模块，并提供一个接近 `ncnn-llm` 使用方式的 C++ 推理入口：

```bash
./penguinvl --image assets/ncnn_icon.png --prompt "描述这个图片"
```

当前端到端链路已经跑通：

```text
图片输入 -> Penguin-VL chat 模板 -> image token 注入 -> ncnn vision/projector -> ncnn LLM full-prefill decode
```

在已验证样例上，ncnn 输出 token 与 PyTorch reference 完全一致。

## 目录结构

```text
.
├── penguinvl                 仓库根目录启动脚本，调用 build/linux-native/penguinvl
├── assets/                   小型示例资源，例如 ncnn_icon.png
├── src/
│   ├── penguinvl.cpp         用户侧推理入口，支持 --image/--prompt
│   ├── cli.*                 命令行参数解析
│   ├── image_processor.*     PNG 解码、resize、normalize、patch flatten、vision RoPE
│   ├── prompt.*              当前 prompt 模板、image token 位置和已知 token 解码
│   └── inference/
│       ├── penguinvl_ncnn_common.h         ncnn 加载、执行和通用张量工具
│       ├── penguinvl_pipeline.*            vision/projector/LLM decode pipeline
│       ├── penguinvl_npy_runtime.cpp      ncnn 端到端验证 runtime
│       └── penguinvl_vision_runtime.cpp   vision 转 image token embedding runtime
├── tools/
│   ├── cpp/                  C++ 探针与排错工具
│   ├── python/               PyTorch reference、pnnx 导出、ncnn 检查工具
│   └── shell/                一键转换和打包工具
├── CMakeLists.txt
├── README.md
├── AGENTS.md
└── .gitignore
```

目录边界：

```text
src/              真实推理代码
src/inference/    推理子模块和保留的验证 runtime
tools/            转换、探针、验证、打包工具
README.md         唯一提交的详细说明文档
```

不提交的本地产物：

```text
build/
docs/
downloads/
models/
reference_outputs/
runtime_inputs/
third_party/ncnn-*/
third_party/ncnn_llm/
*.log
*.npy
*.npz
*.pt
*.pth
*.onnx
*.safetensors
```

## 构建

Linux/WSL：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
cmake -S . -B build/linux-native \
  -DNCNN_ROOT=third_party/ncnn-20260526-ubuntu-2404
cmake --build build/linux-native -j2
```

Windows 示例：

```powershell
$cmake = "E:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$root = "D:\CODE\open_source\Penguin-VL-ncnn"

& $cmake -S $root `
  -B "$root\build\windows-native" `
  "-DNCNN_ROOT=$root\third_party\ncnn-20260526-windows-vs2022" `
  -G "Visual Studio 17 2022" `
  -A x64

& $cmake --build "$root\build\windows-native" --config Release -j 2
```

CMake 会自动处理两种 ncnn release 布局：

```text
Linux:   <NCNN_ROOT>/include + <NCNN_ROOT>/lib
Windows: <NCNN_ROOT>/x64/include + <NCNN_ROOT>/x64/lib
```

## 推理入口

推荐入口：

```bash
./penguinvl --image assets/ncnn_icon.png --prompt "描述这个图片" --threads 1
```

等价直接调用：

```bash
./build/linux-native/penguinvl \
  --image assets/ncnn_icon.png \
  --prompt "描述这个图片" \
  --threads 1
```

当前实测输出：

```text
image=assets/ncnn_icon.png
prompt=描述这个图片
ncnn_new_token_ids=[108893, 45930, 101987, 104059, 104517, 102122]
decoded_text=这张图片展示了一个室内场景
```

另一个已验证 prompt：

```bash
./penguinvl --image assets/ncnn_icon.png --prompt "这个是什么？" --threads 1
```

对应输出 token：

```text
ncnn_new_token_ids=[99487, 20412, 2073, 99729, 55807, 151645]
decoded_text=这个是“喜欢”。
```

## 当前实现边界

`src/penguinvl.cpp` 是面向用户的推理入口，已经支持 `--image` 和 `--prompt` 形式。它不读取 `.npy` 输入，而是在 C++ 中直接完成：

1. PNG 图片解码。
2. bicubic resize 到 252x252。
3. `mean=0.5/std=0.5` 归一化。
4. 14x14 patch flatten，生成 `pixel_values`。
5. 生成 18x18 vision RoPE。
6. 构造当前已验证 prompt 的 input ids 和 image token positions。
7. 调用 ncnn vision/projector/LLM/lm_head 完成 greedy decode。

当前仍保留一个过渡层：

```text
src/inference/penguinvl_npy_runtime.cpp
```

这个 runtime 会读取 `runtime_inputs/<case>/` 中的预生成 `.npy`，只作为历史验证工具保留，不是正式 `penguinvl` 推理入口。

当前 C++ prompt shim 只支持已经导出并验证的两个 prompt：

```text
描述这个图片
这个是什么？
```

后续仍需要接入完整 tokenizer，并把 PNG-only 解码扩展到 JPEG 等常见格式。

## 验证结果

Linux 构建已通过：

```text
[100%] Built target penguinvl
```

命令：

```bash
./penguinvl --image assets/ncnn_icon.png --prompt "描述这个图片" --threads 1
```

结果：

```text
ncnn_new_token_ids=[108893, 45930, 101987, 104059, 104517, 102122]
decoded_text=这张图片展示了一个室内场景
```

该 token 序列与 PyTorch reference 一致。

## 工具说明

转换 vision 模块：

```bash
tools/shell/build_ncnn_modules.sh
tools/shell/package_ncnn_final.sh
```

转换 LLM 模块：

```bash
tools/shell/build_llm_ncnn_modules.sh
tools/shell/package_llm_ncnn_final.sh
```

生成 C++ runtime 输入：

```bash
python tools/python/dump_cpp_runtime_inputs.py
```

常用验证工具：

```text
tools/python/run_torch_reference.py
tools/python/dump_torch_intermediates.py
tools/python/validate_ncnn_export.py
tools/python/inspect_ncnn_param.py
tools/python/compare_arrays.py
tools/cpp/ncnn_one_input_probe.cpp
tools/cpp/penguinvl_llm_layer_probe.cpp
```

## 已解决的问题

1. pnnx 不能稳定处理原始 HuggingFace 动态模块路径和部分多模态前处理逻辑，因此采用分模块导出。
2. vision patch embedding 原始 `Conv2d` 路径在当前输入布局下不适合直接导出，已改为数学等价的线性形式。
3. vision attention 中的 `flash_attn_varlen_func`、SDPA 和动态图 RoPE 不适合直接导出，已改为显式 attention，RoPE 由 runtime 输入提供。
4. ncnn 默认 packing、fp16、bf16、int8 路径会放大后层误差，当前 runtime 强制使用 float32/plain layout。
5. LLM 的 `embed/lm_head` 手写 ncnn bin 需要写入 little-endian weight tag，否则权重读取会错位。
6. LLM layer 当前使用未优化 param/bin，避免 `ncnnoptimize` 对 attention mask/scale 的错误融合风险。
7. Windows 下已处理 `NOMINMAX` 和 MSVC `/utf-8`。

## 后续路线

1. 把 tokenizer 接入 C++，支持任意 prompt，而不是当前两个已验证 prompt。
2. 把 PNG-only 解码扩展到 JPEG 等常见格式。
3. 把 prompt 模板、image token id、vision size、patch size、RoPE 参数整理到 `model.json` 或等价配置。
4. 把 full-prefill decode 改成 KV cache decode。
5. 对齐 `ncnn_llm` 的 `model.json`、prefill/generate、KV cache 接口。
6. 扩展 Linux/Windows 双平台运行测试。
7. 准备最终 PR，提交范围控制在 `src/`、`tools/`、`assets/`、`CMakeLists.txt`、`README.md` 和必要配置。
