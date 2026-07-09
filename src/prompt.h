// 文件用途：声明 Penguin-VL 当前 C++ prompt 模板、image token 位置和已知 token 解码。
#pragma once

#include <string>
#include <vector>

struct PromptIds
{
    std::vector<int> input_ids;
    std::vector<int> image_positions;
};

PromptIds make_prompt_ids(const std::string& prompt);
std::string decode_known_tokens(const std::vector<int>& ids);
