# PyTorch 中间张量

文件用途：记录 PyTorch 中间张量导出内容，用作后续 ncnn 逐模块数值对齐基准。

本文档记录 Penguin-VL-2B 在 ncnn 图标样例上的 PyTorch 中间张量导出结果。这些张量用于逐模块对齐 ncnn 实现。

## 运行命令

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/dump_torch_intermediates.py --device cuda --dtype bfloat16 --max-new-tokens 64
```

## 输出目录

```text
reference_outputs/intermediates/
```

该目录属于可重新生成的验证输出，已被 `.gitignore` 忽略，不提交到 git。

## 输入配置

- 模型：`tencent/Penguin-VL-2B`
- 图片：`assets/ncnn_icon.png`
- 问题：`这个是什么？`
- 运行设备：`cuda`
- 模型 dtype：`torch.bfloat16`

## 导出的文件

| 文件 | Shape | 用途 |
| --- | ---: | --- |
| `input_ids.npy` | `[1, 340]` | chat template 和 tokenizer 之后的 token 序列，包含展开后的图片 token。 |
| `attention_mask.npy` | `[1, 340]` | processor 生成的文本 attention mask。 |
| `pixel_values.npy` | `[324, 588]` | 图片经过 RGB、resize、normalize、14x14 patch flatten 后的输入。 |
| `grid_sizes.npy` | `[1, 3]` | 图片网格信息，值为 `[1, 18, 18]`。 |
| `merge_sizes.npy` | `[1]` | 视觉 token merge 信息，值为 `[1]`。 |
| `image_token_positions.npy` | `[324]` | `input_ids == 151669` 的位置。 |
| `vision_features.npy` | `[324, 1024]` | vision encoder 输出，尚未进入 projector。 |
| `projected_image_features.npy` | `[324, 2048]` | projector 输出，hidden size 已对齐 LLM，可替换图片 token embedding。 |
| `first_logits.npy` | `[151936]` | decoder 第一个生成 token 的 logits。 |
| `generated_ids.npy` | `[1, 55]` | `model.generate` 返回的完整生成 token。 |
| `new_token_ids.npy` | `[1, 55]` | 去掉 prompt 后的回答 token。 |
| `summary.json` | object | 元信息、top-k logits、解码文本和关键检查结果。 |

## 关键检查

- `image_token_id`：`151669`
- 图片 token 数量：`324`
- 第一个生成 token id：`99487`
- `first_logits` 的 argmax：`99487`
- `new_token_ids.npy` 和 PyTorch 参考 JSON 一致
- 解码文本和 PyTorch 参考输出一致

## 解码文本

```text
这个是像素风格的卡通形象，看起来像是一只猫或类似的动物。它有黑色的耳朵和眼睛，白色的面部，以及一些黑色的斑点。整体设计简洁，使用了黑白灰三种颜色，给人一种复古或游戏化的视觉效果。
```

## ncnn 对齐顺序

后续 ncnn 移植按以下顺序对齐：

1. 对比 C++ 图片预处理输出和 `pixel_values.npy`、`grid_sizes.npy`、`merge_sizes.npy`。
2. 对比 tokenizer/chat-template 输出和 `input_ids.npy`。
3. 对比 ncnn vision encoder 输出和 `vision_features.npy`。
4. 对比 ncnn projector 输出和 `projected_image_features.npy`。
5. 对比 decoder prefill logits 和 `first_logits.npy`。
6. 对比 greedy generation 结果和 `new_token_ids.npy`、`summary.json`。

注意：Penguin-VL 的多模态准备逻辑会原地修改 `input_ids`，把图片 token id 替换为 `0`。导出脚本在 forward 和 generate 前分别 clone 输入，避免一次调用污染另一次调用。
