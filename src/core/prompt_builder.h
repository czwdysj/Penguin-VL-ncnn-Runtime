// 文件用途：声明 Penguin-VL/Qwen chat template、image token 位置和 prompt token 拼接。
#pragma once

#include <string>
#include <vector>

#include "core/qwen_tokenizer.h"

struct PromptIds
{
    // 完整 LLM 输入 token 序列，包含 chat template、image 占位 token 和用户文本。
    std::vector<int> input_ids;

    // input_ids 中哪些位置需要用 vision/projector 输出的 image embedding 替换。
    std::vector<int> image_positions;
};

PromptIds make_prompt_ids(const std::string& prompt, const QwenTokenizer& tokenizer, int max_prompt_tokens = -1);
PromptIds make_prompt_ids_from_tokens(const std::vector<int>& prompt_ids);
