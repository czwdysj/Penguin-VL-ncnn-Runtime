// 文件用途：实现 Penguin-VL/Qwen chat template 的 token ids 构造。
#include "core/prompt_builder.h"

PromptIds make_prompt_ids_from_tokens(const std::vector<int>& prompt_ids)
{
    PromptIds p;

    // <|im_start|> user \n
    p.input_ids = {151644, 872, 198};

    // Penguin-VL 当前导出的视觉侧固定产生 18x18=324 个 image token embedding。
    for (int i = 0; i < 324; i++)
    {
        p.image_positions.push_back((int)p.input_ids.size());
        p.input_ids.push_back(151669);
    }

    // image token 后接用户文本，再接 assistant 生成起始模板。
    p.input_ids.push_back(198);
    p.input_ids.insert(p.input_ids.end(), prompt_ids.begin(), prompt_ids.end());
    const int tail[] = {151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};
    p.input_ids.insert(p.input_ids.end(), std::begin(tail), std::end(tail));
    return p;
}

PromptIds make_prompt_ids(const std::string& prompt, const QwenTokenizer& tokenizer, int max_prompt_tokens)
{
    std::vector<int> prompt_ids = tokenizer.encode(prompt);
    // full-context 旧导出模型上下文很短，调用方可以传预算来裁剪用户文本 token。
    if (max_prompt_tokens >= 0 && (int)prompt_ids.size() > max_prompt_tokens)
        prompt_ids.resize((size_t)max_prompt_tokens);
    return make_prompt_ids_from_tokens(prompt_ids);
}
