// 文件用途：声明 Qwen/Penguin-VL byte-level BPE tokenizer。
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

class QwenTokenizer
{
public:
    // 从模型目录下的 tokenizer/ 加载 vocab.json 与 merges.txt。
    void load(const std::string& tokenizer_dir);

    // 用户文本 <-> 模型 token id；decode 默认跳过 <|...|> special token。
    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const;

    int token_to_id(const std::string& token) const;

private:
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<int, std::string> id_to_token_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::unordered_map<unsigned char, std::string> byte_encoder_;
    std::unordered_map<std::string, unsigned char> byte_decoder_;

    std::vector<std::string> byte_encode(const std::string& text) const;
    std::vector<std::string> bpe(const std::vector<std::string>& pieces) const;
};
