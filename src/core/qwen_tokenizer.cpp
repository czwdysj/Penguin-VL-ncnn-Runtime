// 文件用途：实现 Qwen/Penguin-VL GPT2 风格 byte-level BPE tokenizer。
#include "core/qwen_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

static std::string read_text_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static std::string utf8_from_codepoint(uint32_t cp)
{
    std::string s;
    if (cp <= 0x7f)
        s.push_back((char)cp);
    else if (cp <= 0x7ff)
    {
        s.push_back((char)(0xc0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3f)));
    }
    else if (cp <= 0xffff)
    {
        s.push_back((char)(0xe0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        s.push_back((char)(0x80 | (cp & 0x3f)));
    }
    else
    {
        s.push_back((char)(0xf0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3f)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        s.push_back((char)(0x80 | (cp & 0x3f)));
    }
    return s;
}

static int hex_value(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static uint32_t parse_u4(const std::string& s, size_t pos)
{
    if (pos + 4 > s.size()) throw std::runtime_error("truncated json unicode escape");
    uint32_t cp = 0;
    for (int i = 0; i < 4; i++)
    {
        const int v = hex_value(s[pos + i]);
        if (v < 0) throw std::runtime_error("invalid json unicode escape");
        cp = (cp << 4) | (uint32_t)v;
    }
    return cp;
}

static std::string parse_json_string(const std::string& s, size_t& pos)
{
    if (pos >= s.size() || s[pos] != '"') throw std::runtime_error("expected json string");
    pos++;
    std::string out;
    while (pos < s.size())
    {
        const char c = s[pos++];
        if (c == '"') return out;
        if (c != '\\')
        {
            out.push_back(c);
            continue;
        }
        if (pos >= s.size()) throw std::runtime_error("truncated json escape");
        const char e = s[pos++];
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'b') out.push_back('\b');
        else if (e == 'f') out.push_back('\f');
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u')
        {
            uint32_t cp = parse_u4(s, pos);
            pos += 4;
            if (cp >= 0xd800 && cp <= 0xdbff && pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u')
            {
                pos += 2;
                const uint32_t lo = parse_u4(s, pos);
                pos += 4;
                if (lo >= 0xdc00 && lo <= 0xdfff)
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
            }
            out += utf8_from_codepoint(cp);
        }
        else
            throw std::runtime_error("unsupported json escape");
    }
    throw std::runtime_error("unterminated json string");
}

static void skip_ws(const std::string& s, size_t& pos)
{
    while (pos < s.size() && std::isspace((unsigned char)s[pos])) pos++;
}

static std::unordered_map<std::string, int> parse_vocab_json(const std::string& path)
{
    // vocab.json 是一个巨大的 {"token": id} 对象；这里用最小 JSON parser 避免引入第三方依赖。
    const std::string s = read_text_file(path);
    std::unordered_map<std::string, int> vocab;
    size_t pos = 0;
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') throw std::runtime_error("vocab json must be an object");
    pos++;
    while (pos < s.size())
    {
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') break;
        const std::string key = parse_json_string(s, pos);
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != ':') throw std::runtime_error("expected ':' in vocab json");
        skip_ws(s, pos);
        int sign = 1;
        if (s[pos] == '-')
        {
            sign = -1;
            pos++;
        }
        int value = 0;
        while (pos < s.size() && std::isdigit((unsigned char)s[pos]))
        {
            value = value * 10 + (s[pos] - '0');
            pos++;
        }
        vocab[key] = sign * value;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') pos++;
    }
    return vocab;
}

static std::string pair_key(const std::string& a, const std::string& b)
{
    return a + '\001' + b;
}

static void build_byte_maps(std::unordered_map<unsigned char, std::string>& enc, std::unordered_map<std::string, unsigned char>& dec)
{
    // GPT-2/Qwen byte-level BPE 先把任意 UTF-8 byte 映射成可打印 unicode 字符。
    std::vector<int> bs;
    for (int i = '!'; i <= '~'; i++) bs.push_back(i);
    for (int i = 0xa1; i <= 0xac; i++) bs.push_back(i);
    for (int i = 0xae; i <= 0xff; i++) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; b++)
    {
        if (std::find(bs.begin(), bs.end(), b) == bs.end())
        {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    for (size_t i = 0; i < bs.size(); i++)
    {
        const std::string u = utf8_from_codepoint((uint32_t)cs[i]);
        enc[(unsigned char)bs[i]] = u;
        dec[u] = (unsigned char)bs[i];
    }
}

void QwenTokenizer::load(const std::string& tokenizer_dir)
{
    // tokenizer 运行时只依赖 vocab.json 和 merges.txt；tokenizer_config.json 用于记录模板信息。
    vocab_ = parse_vocab_json(tokenizer_dir + "/vocab.json");
    id_to_token_.clear();
    for (const auto& kv : vocab_) id_to_token_[kv.second] = kv.first;

    merge_ranks_.clear();
    std::ifstream merges(tokenizer_dir + "/merges.txt");
    if (!merges) throw std::runtime_error("failed to open " + tokenizer_dir + "/merges.txt");
    std::string line;
    int rank = 0;
    while (std::getline(merges, line))
    {
        if (line.empty() || line[0] == '#') continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        merge_ranks_[pair_key(line.substr(0, sp), line.substr(sp + 1))] = rank++;
    }

    build_byte_maps(byte_encoder_, byte_decoder_);
}

int QwenTokenizer::token_to_id(const std::string& token) const
{
    auto it = vocab_.find(token);
    if (it == vocab_.end()) throw std::runtime_error("token not found in vocab: " + token);
    return it->second;
}

std::vector<std::string> QwenTokenizer::byte_encode(const std::string& text) const
{
    std::vector<std::string> pieces;
    pieces.reserve(text.size());
    for (unsigned char b : text)
    {
        auto it = byte_encoder_.find(b);
        if (it == byte_encoder_.end()) throw std::runtime_error("byte encoder missing entry");
        pieces.push_back(it->second);
    }
    return pieces;
}

std::vector<std::string> QwenTokenizer::bpe(const std::vector<std::string>& pieces) const
{
    if (pieces.size() <= 1) return pieces;
    std::vector<std::string> word = pieces;

    while (true)
    {
        // 每轮选择 rank 最小的相邻 pair 合并，直到没有可合并 pair。
        int best_rank = std::numeric_limits<int>::max();
        size_t best = (size_t)-1;
        for (size_t i = 0; i + 1 < word.size(); i++)
        {
            auto it = merge_ranks_.find(pair_key(word[i], word[i + 1]));
            if (it != merge_ranks_.end() && it->second < best_rank)
            {
                best_rank = it->second;
                best = i;
            }
        }
        if (best == (size_t)-1) break;

        std::vector<std::string> merged;
        merged.reserve(word.size() - 1);
        for (size_t i = 0; i < word.size(); i++)
        {
            if (i == best)
            {
                merged.push_back(word[i] + word[i + 1]);
                i++;
            }
            else
                merged.push_back(word[i]);
        }
        word.swap(merged);
        if (word.size() == 1) break;
    }
    return word;
}

std::vector<int> QwenTokenizer::encode(const std::string& text) const
{
    std::vector<int> ids;
    const std::vector<std::string> tokens = bpe(byte_encode(text));
    ids.reserve(tokens.size());
    for (const std::string& t : tokens)
    {
        auto it = vocab_.find(t);
        if (it == vocab_.end()) throw std::runtime_error("BPE token not found in vocab");
        ids.push_back(it->second);
    }
    return ids;
}

std::string QwenTokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const
{
    std::string bytes;
    for (int id : ids)
    {
        // decode 是 encode 的反向：id -> vocab token -> byte unicode -> 原始 UTF-8 byte。
        auto it = id_to_token_.find(id);
        if (it == id_to_token_.end()) continue;
        const std::string& tok = it->second;
        if (skip_special_tokens && tok.size() >= 2 && tok[0] == '<' && tok[1] == '|') continue;

        size_t pos = 0;
        bool decoded_any = false;
        while (pos < tok.size())
        {
            size_t len = 1;
            const unsigned char c = (unsigned char)tok[pos];
            if ((c & 0xe0) == 0xc0) len = 2;
            else if ((c & 0xf0) == 0xe0) len = 3;
            else if ((c & 0xf8) == 0xf0) len = 4;
            const std::string piece = tok.substr(pos, len);
            auto bit = byte_decoder_.find(piece);
            if (bit != byte_decoder_.end())
            {
                bytes.push_back((char)bit->second);
                decoded_any = true;
            }
            else
            {
                bytes += piece;
            }
            pos += len;
        }
        (void)decoded_any;
    }
    return bytes;
}
