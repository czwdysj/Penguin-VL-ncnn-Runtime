# PyTorch 参考推理结果

文件用途：记录 ncnn 图标测试样例在原始 Penguin-VL PyTorch 模型上的参考输出。

本文档记录 Penguin-VL-2B 在 ncnn 图标输入上的 PyTorch 原版推理结果。这个结果是后续 ncnn 移植的第一份对齐基准。

## 环境

- WSL 发行版：`Ubuntu-24.04`
- 工作区：`/home/czw1/ncnn_learn/Penguin-VL-ncnn`
- GPU：`NVIDIA GeForce RTX 5060 Laptop GPU`，显存约 `8151 MiB`
- PyTorch：`2.12.1+cu129`
- Torch CUDA runtime：`12.9`
- Transformers：`4.51.3`
- 模型：`tencent/Penguin-VL-2B`

CUDA 版 PyTorch 安装命令：

```bash
source .venv/bin/activate
pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu129
```

Penguin-VL 远程代码里的视觉编码器会无条件调用 `flash_attn_varlen_func`。当前环境没有安装 `flash-attn`，所以 [scripts/run_torch_reference.py](/home/czw1/ncnn_learn/Penguin-VL-ncnn/scripts/run_torch_reference.py) 里补了一个基于 PyTorch SDPA 的 fallback，用来跑通这个单图参考样例。

## 运行命令

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/run_torch_reference.py --device cuda --dtype bfloat16 --max-new-tokens 64
```

## 输入

- 图片：`assets/ncnn_icon.png`
- 问题：`这个是什么？`

## 输出文件

```text
reference_outputs/torch_penguinvl_ncnn_icon.json
```

该文件属于可重新生成的验证输出，已被 `.gitignore` 忽略，不提交到 git。

## 关键数值

- `image_token_id`：`151669`
- 图片 token 数量：`324`
- `input_ids` shape：`[1, 340]`
- `pixel_values` shape：`[324, 588]`
- `grid_sizes`：`[1, 18, 18]`
- `merge_sizes`：`[1]`
- 运行设备：`cuda`
- 模型 dtype：`bfloat16`

## 模型回答

```text
这个是像素风格的卡通形象，看起来像是一只猫或类似的动物。它有黑色的耳朵和眼睛，白色的面部，以及一些黑色的斑点。整体设计简洁，使用了黑白灰三种颜色，给人一种复古或游戏化的视觉效果。
```

## 作用

这份结果用于回答三个问题：

1. processor 是否把图片处理成了正确数量的视觉 token。
2. 多模态 prompt 里的 `<image>` token 是否和视觉特征数量对齐。
3. 后续 ncnn 推理的最终文本是否能和 PyTorch 原版保持一致。
