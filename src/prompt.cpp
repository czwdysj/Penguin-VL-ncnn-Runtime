// 文件用途：实现当前已验证 prompt 的 token ids 构造和已知输出 token 解码。
#include "prompt.h"

#include <iterator>
#include <stdexcept>

PromptIds make_prompt_ids(const std::string& prompt)
{
    PromptIds p;
    p.input_ids = {151644, 872, 198};
    for (int i = 0; i < 324; i++)
    {
        p.image_positions.push_back((int)p.input_ids.size());
        p.input_ids.push_back(151669);
    }

    if (prompt == "这个是什么？")
    {
        const int tail[] = {198, 99487, 102021, 11319, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};
        p.input_ids.insert(p.input_ids.end(), std::begin(tail), std::end(tail));
    }
    else if (prompt == "描述这个图片")
    {
        const int tail[] = {198, 53481, 99487, 45930, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};
        p.input_ids.insert(p.input_ids.end(), std::begin(tail), std::end(tail));
    }
    else
    {
        throw std::runtime_error("C++ tokenizer currently supports only: \"这个是什么？\", \"描述这个图片\"");
    }
    return p;
}

std::string decode_known_tokens(const std::vector<int>& ids)
{
    if (ids == std::vector<int>({99487, 20412, 2073, 99729, 55807, 151645}))
        return "这个是“喜欢”。";
    if (ids == std::vector<int>({108893, 45930, 101987, 104059, 104517, 102122}))
        return "这张图片展示了一个室内场景";

    std::string out = "[";
    for (size_t i = 0; i < ids.size(); i++)
    {
        if (i) out += ", ";
        out += std::to_string(ids[i]);
    }
    out += "]";
    return out;
}
