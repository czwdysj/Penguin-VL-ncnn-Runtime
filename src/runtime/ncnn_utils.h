// 文件用途：Penguin-VL ncnn 推理公共函数，供正式入口和验证 runtime 复用。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "net.h"

struct LlmShape
{
    // 从 layer0 param 里推断出的固定上下文长度和 RoPE head_dim。
    int max_seq_len = 0;
    int head_dim = 0;
};

static bool file_exists(const std::string& path)
{
    return std::filesystem::exists(std::filesystem::u8path(path));
}

static long long available_memory_bytes()
{
#if defined(_WIN32)
    return -1;
#else
    std::ifstream in("/proc/meminfo");
    std::string key;
    long long value_kb = 0;
    std::string unit;
    while (in >> key >> value_kb >> unit)
    {
        if (key == "MemAvailable:") return value_kb * 1024ll;
    }
    return -1;
#endif
}

static int count_numbered_files(const std::string& pattern_prefix, const std::string& pattern_suffix)
{
    int count = 0;
    while (file_exists(pattern_prefix + std::to_string(count) + pattern_suffix))
        count++;
    return count;
}

static int count_numbered_dirs(const std::string& pattern_prefix)
{
    int count = 0;
    while (std::filesystem::is_directory(std::filesystem::u8path(pattern_prefix + std::to_string(count))))
        count++;
    return count;
}

static int parse_param_int(const std::string& line, const std::string& key)
{
    const size_t pos = line.find(key);
    if (pos == std::string::npos) return -1;
    const char* start = line.c_str() + pos + key.size();
    char* end = nullptr;
    const long value = std::strtol(start, &end, 10);
    if (end == start) return -1;
    return (int)value;
}

static LlmShape parse_llm_shape_from_layer0(const std::string& param_path)
{
    // 当前 pnnx 导出的 layer 在 Reshape 参数里保留了 seq_len/head_dim。
    std::ifstream in(param_path);
    if (!in) throw std::runtime_error("failed to open " + param_path);

    std::string line;
    while (std::getline(in, line))
    {
        if (line.find("Reshape") == std::string::npos) continue;
        const int head_dim = parse_param_int(line, "0=");
        const int seq_len = parse_param_int(line, "2=");
        if (head_dim > 0 && seq_len > 0)
            return {seq_len, head_dim};
    }
    throw std::runtime_error("failed to infer LLM seq_len/head_dim from " + param_path);
}

static void configure_net(ncnn::Net& net, int threads)
{
    // 为了和 PyTorch reference 对齐，正式 full 路径禁用 packing/fp16/bf16/int8。
    net.opt.num_threads = threads;
    net.opt.use_vulkan_compute = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = false;
    net.opt.use_bf16_storage = false;
    net.opt.use_int8_arithmetic = false;
    net.opt.use_int8_inference = false;
    net.opt.use_int8_packed = false;
    net.opt.use_int8_storage = false;
    net.opt.use_packing_layout = false;
}

static void load_net(ncnn::Net& net, const std::string& param_path, const std::string& bin_path, int threads)
{
    configure_net(net, threads);
    if (net.load_param(param_path.c_str()) != 0) throw std::runtime_error("load_param failed: " + param_path);
    if (net.load_model(bin_path.c_str()) != 0) throw std::runtime_error("load_model failed: " + bin_path);
}

static ncnn::Mat squeeze_single_channel(const ncnn::Mat& mat)
{
    if (mat.dims != 3 || mat.c != 1) return mat;
    ncnn::Mat out(mat.w, mat.h);
    std::memcpy(out, mat, mat.total() * sizeof(float));
    return out;
}

static ncnn::Mat run_one(ncnn::Net& net, const ncnn::Mat& in0, const char* output = "out0")
{
    // 约定单输入单输出 ncnn 子图的输入名为 in0，输出名默认为 out0。
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", in0) != 0) throw std::runtime_error("input in0 failed");
    ncnn::Mat out;
    if (ex.extract(output, out) != 0) throw std::runtime_error("extract failed");
    return squeeze_single_channel(out);
}

static ncnn::Mat run_vision_layer(ncnn::Net& net, const ncnn::Mat& hidden, const ncnn::Mat& rope_cos, const ncnn::Mat& rope_sin)
{
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", hidden);
    ex.input("in1", rope_cos);
    ex.input("in2", rope_sin);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0) throw std::runtime_error("vision layer extract failed");
    return squeeze_single_channel(out);
}

static ncnn::Mat run_llm_layer(ncnn::Net& net, const ncnn::Mat& hidden, const ncnn::Mat& rope_cos, const ncnn::Mat& rope_sin, const ncnn::Mat& mask)
{
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", hidden);
    ex.input("in1", rope_cos);
    ex.input("in2", rope_sin);
    ex.input("in3", mask);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0) throw std::runtime_error("llm layer extract failed");
    return squeeze_single_channel(out);
}

static ncnn::Mat make_text_rope(int seq_len, int head_dim, float theta)
{
    const int half = head_dim / 2;
    ncnn::Mat rope(head_dim, seq_len);
    for (int i = 0; i < seq_len; i++)
    {
        float* row = rope.row(i);
        for (int j = 0; j < half; j++)
        {
            const float inv = 1.f / std::pow(theta, (float)(j * 2) / (float)head_dim);
            row[j] = std::cos((float)i * inv);
            row[j + half] = row[j];
        }
    }
    return rope;
}

static ncnn::Mat make_text_rope_sin(int seq_len, int head_dim, float theta)
{
    const int half = head_dim / 2;
    ncnn::Mat rope(head_dim, seq_len);
    for (int i = 0; i < seq_len; i++)
    {
        float* row = rope.row(i);
        for (int j = 0; j < half; j++)
        {
            const float inv = 1.f / std::pow(theta, (float)(j * 2) / (float)head_dim);
            row[j] = std::sin((float)i * inv);
            row[j + half] = row[j];
        }
    }
    return rope;
}

static ncnn::Mat make_causal_mask(int seq_len)
{
    // full-context decoder 使用标准 causal mask，禁止当前位置看未来 token。
    ncnn::Mat mask(seq_len, seq_len);
    for (int i = 0; i < seq_len; i++)
    {
        float* row = mask.row(i);
        for (int j = 0; j < seq_len; j++) row[j] = j > i ? -1e38f : 0.f;
    }
    return mask;
}

static int argmax(const ncnn::Mat& logits)
{
    const float* p = logits;
    int best = 0;
    float bestv = p[0];
    for (int i = 1; i < logits.w; i++)
    {
        if (p[i] > bestv)
        {
            bestv = p[i];
            best = i;
        }
    }
    return best;
}
