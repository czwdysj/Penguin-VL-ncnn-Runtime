// 文件用途：用 ncnn 顺序执行 Penguin-VL 视觉侧和语言侧 prefill，复现 PyTorch 输入并比较首 token。
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "net.h"

struct FloatArray
{
    std::vector<int> shape;
    std::vector<float> data;
};

struct Int64Array
{
    std::vector<int> shape;
    std::vector<int64_t> data;
};

struct LlmShape
{
    int max_seq_len = 0;
    int head_dim = 0;
};

static std::string read_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static std::vector<int> parse_shape(const std::string& header)
{
    const size_t l = header.find('(');
    const size_t r = header.find(')', l);
    if (l == std::string::npos || r == std::string::npos) throw std::runtime_error("invalid npy shape");
    std::vector<int> shape;
    size_t pos = l + 1;
    while (pos < r)
    {
        while (pos < r && (header[pos] == ' ' || header[pos] == ',')) pos++;
        if (pos >= r) break;
        char* end = nullptr;
        long v = std::strtol(header.c_str() + pos, &end, 10);
        if (end == header.c_str() + pos) break;
        shape.push_back((int)v);
        pos = (size_t)(end - header.c_str());
    }
    return shape;
}

static std::pair<std::vector<int>, size_t> parse_npy_header(const std::string& bytes, const char* descr)
{
    if (bytes.size() < 16 || std::memcmp(bytes.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("not a npy file");
    const unsigned char major = (unsigned char)bytes[6];
    size_t offset = 8;
    uint32_t header_len = 0;
    if (major == 1)
    {
        header_len = (unsigned char)bytes[offset] | ((unsigned char)bytes[offset + 1] << 8);
        offset += 2;
    }
    else
    {
        header_len = (unsigned char)bytes[offset] | ((unsigned char)bytes[offset + 1] << 8) |
                     ((unsigned char)bytes[offset + 2] << 16) | ((unsigned char)bytes[offset + 3] << 24);
        offset += 4;
    }
    const std::string header = bytes.substr(offset, header_len);
    offset += header_len;
    if (header.find(descr) == std::string::npos) throw std::runtime_error(std::string("unexpected npy dtype, expected ") + descr);
    if (header.find("True") != std::string::npos) throw std::runtime_error("fortran-order npy is not supported");
    return {parse_shape(header), offset};
}

static FloatArray load_npy_float32(const std::string& path)
{
    const std::string bytes = read_file(path);
    auto parsed = parse_npy_header(bytes, "'descr': '<f4'");
    FloatArray a;
    a.shape = parsed.first;
    size_t count = 1;
    for (int d : a.shape) count *= (size_t)d;
    a.data.resize(count);
    std::memcpy(a.data.data(), bytes.data() + parsed.second, count * sizeof(float));
    return a;
}

static Int64Array load_npy_int64(const std::string& path)
{
    const std::string bytes = read_file(path);
    auto parsed = parse_npy_header(bytes, "'descr': '<i8'");
    Int64Array a;
    a.shape = parsed.first;
    size_t count = 1;
    for (int d : a.shape) count *= (size_t)d;
    a.data.resize(count);
    std::memcpy(a.data.data(), bytes.data() + parsed.second, count * sizeof(int64_t));
    return a;
}

static ncnn::Mat mat_from_float_2d(const FloatArray& a)
{
    if (a.shape.size() == 3 && a.shape[0] == 1)
    {
        ncnn::Mat m(a.shape[2], a.shape[1]);
        std::memcpy(m, a.data.data(), a.data.size() * sizeof(float));
        return m;
    }
    if (a.shape.size() != 2) throw std::runtime_error("expected 2d float array");
    ncnn::Mat m(a.shape[1], a.shape[0]);
    std::memcpy(m, a.data.data(), a.data.size() * sizeof(float));
    return m;
}

static bool file_exists(const std::string& path)
{
    return std::filesystem::exists(std::filesystem::u8path(path));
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

static void report_mat(const char* name, int index, const ncnn::Mat& mat)
{
    const float* p = mat;
    bool finite = true;
    const size_t n = mat.total();
    for (size_t i = 0; i < std::min<size_t>(n, 4096); i++)
    {
        if (!std::isfinite(p[i]))
        {
            finite = false;
            break;
        }
    }
    std::fprintf(stderr, "[mat] %s%d dims=%d w=%d h=%d c=%d total=%zu first=%.8f finite_head=%s\n",
                 name, index, mat.dims, mat.w, mat.h, mat.c, mat.total(), mat.empty() ? 0.f : p[0], finite ? "true" : "false");
}

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::fprintf(stderr, "usage: %s model_dir runtime_input_dir [threads]\n", argv[0]);
        return 2;
    }

    try
    {
        const std::string model_dir = argv[1];
        const std::string input_dir = argv[2];
        const int threads = argc >= 4 ? std::atoi(argv[3]) : 2;
        const bool use_ref_image = argc >= 5 && std::string(argv[4]) == "--use-ref-image";
        const int vision_layer_count = count_numbered_files(model_dir + "/vision_layers/layer", ".ncnn.param");
        const int llm_layer_count = count_numbered_dirs(model_dir + "/llm/layers/layer");
        if (vision_layer_count <= 0) throw std::runtime_error("no vision layer files found");
        if (llm_layer_count <= 0) throw std::runtime_error("no llm layer directories found");
        const LlmShape llm_shape = parse_llm_shape_from_layer0(model_dir + "/llm/layers/layer0/layer.ncnn.param");
        const int seq_len = llm_shape.max_seq_len;
        const int head_dim = llm_shape.head_dim;
        const float rope_theta = 1000000.f;

        std::fprintf(stderr, "[stage] load runtime npy\n");
        const ncnn::Mat pixel_values = mat_from_float_2d(load_npy_float32(input_dir + "/pixel_values.npy"));
        const ncnn::Mat vision_rope_cos = mat_from_float_2d(load_npy_float32(input_dir + "/rope_cos.npy"));
        const ncnn::Mat vision_rope_sin = mat_from_float_2d(load_npy_float32(input_dir + "/rope_sin.npy"));
        const Int64Array input_ids_arr = load_npy_int64(input_dir + "/input_ids.npy");
        const Int64Array image_pos_arr = load_npy_int64(input_dir + "/image_token_positions.npy");
        const Int64Array ref_new_ids = load_npy_int64(input_dir + "/new_token_ids.npy");
        if (input_ids_arr.shape.size() != 2 || input_ids_arr.shape[0] != 1)
            throw std::runtime_error("expected input_ids shape [1, prompt_len]");
        const int prompt_len = input_ids_arr.shape[1];
        if (prompt_len + (int)ref_new_ids.data.size() > seq_len)
            throw std::runtime_error("prompt_len + generated tokens exceeds fixed ncnn seq_len");

        ncnn::Mat image_embeds;
        if (use_ref_image)
        {
            std::fprintf(stderr, "[stage] load reference projected image features\n");
            image_embeds = mat_from_float_2d(load_npy_float32(input_dir + "/projected_image_features.npy"));
        }
        else
        {
            std::fprintf(stderr, "[stage] vision embedding\n");
            ncnn::Net embedding;
            load_net(embedding, model_dir + "/vision_embedding.ncnn.param", model_dir + "/vision_embedding.ncnn.bin", threads);
            ncnn::Mat hidden = run_one(embedding, pixel_values);
            for (int i = 0; i < vision_layer_count; i++)
            {
                std::fprintf(stderr, "[stage] vision layer %d\n", i);
                ncnn::Net layer;
                const std::string prefix = model_dir + "/vision_layers/layer" + std::to_string(i);
                load_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
                hidden = run_vision_layer(layer, hidden, vision_rope_cos, vision_rope_sin);
            }
            std::fprintf(stderr, "[stage] vision norm\n");
            ncnn::Net norm;
            load_net(norm, model_dir + "/vision_norm.ncnn.param", model_dir + "/vision_norm.ncnn.bin", threads);
            ncnn::Mat vision_features = run_one(norm, hidden);
            std::fprintf(stderr, "[stage] vision projector\n");
            ncnn::Net projector;
            load_net(projector, model_dir + "/projector.ncnn.param", model_dir + "/projector.ncnn.bin", threads);
            image_embeds = run_one(projector, vision_features);
        }
        std::printf("vision_projector: w=%d h=%d first=%.8f\n", image_embeds.w, image_embeds.h, image_embeds[0]);

        std::fprintf(stderr, "[stage] make text rope/mask\n");
        const ncnn::Mat rope_cos = make_text_rope(seq_len, head_dim, rope_theta);
        const ncnn::Mat rope_sin = make_text_rope_sin(seq_len, head_dim, rope_theta);
        const ncnn::Mat causal_mask = make_causal_mask(seq_len);

        std::vector<int> generated;
        generated.reserve(ref_new_ids.data.size());

        for (int step = 0; step < (int)ref_new_ids.data.size(); step++)
        {
            const int decode_pos = prompt_len + step - 1;
            std::fprintf(stderr, "[stage] decode step %d decode_pos %d\n", step, decode_pos);

            std::vector<int> token_ids(seq_len, 0);
            std::vector<unsigned char> is_image_position(seq_len, 0);
            for (int64_t pos64 : image_pos_arr.data)
            {
                if (pos64 < 0 || pos64 >= seq_len) throw std::runtime_error("image token position is outside seq_len");
                is_image_position[(int)pos64] = 1;
            }
            for (int i = 0; i < prompt_len; i++)
            {
                int id = (int)input_ids_arr.data[i];
                if (is_image_position[i]) id = 0;
                token_ids[i] = id;
            }
            for (int i = 0; i < (int)generated.size(); i++)
            {
                token_ids[prompt_len + i] = generated[i];
            }

            ncnn::Mat hidden;
            {
                std::fprintf(stderr, "[stage] step %d llm embed load/run\n", step);
                ncnn::Mat ids(seq_len, 1, (void*)token_ids.data());
                ids = ids.clone();
                ncnn::Net embed;
                load_net(embed, model_dir + "/llm/embed.ncnn.param", model_dir + "/llm/embed.ncnn.bin", threads);
                hidden = run_one(embed, ids);
            }
            if (step == 0)
            {
                std::printf("llm_embed: dims=%d w=%d h=%d first=%.8f\n", hidden.dims, hidden.w, hidden.h, hidden[0]);
            }

            std::fprintf(stderr, "[stage] step %d inject image embeds\n", step);
            if (hidden.w != image_embeds.w)
                throw std::runtime_error("image embedding hidden size does not match text hidden size");
            for (int i = 0; i < (int)image_pos_arr.data.size(); i++)
            {
                const int pos = (int)image_pos_arr.data[i];
                std::memcpy(hidden.row(pos), image_embeds.row(i), (size_t)hidden.w * sizeof(float));
            }

            for (int i = 0; i < llm_layer_count; i++)
            {
                std::fprintf(stderr, "[stage] step %d llm layer %d\n", step, i);
                ncnn::Net layer;
                const std::string prefix = model_dir + "/llm/layers/layer" + std::to_string(i) + "/layer";
                load_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
                hidden = run_llm_layer(layer, hidden, rope_cos, rope_sin, causal_mask);
                if (step == 0)
                {
                    report_mat("llm_layer", i, hidden);
                    std::printf("llm_layer%d: first=%.8f last_prompt=%.8f\n", i, hidden[0], hidden.row(prompt_len - 1)[0]);
                }
            }

            {
                std::fprintf(stderr, "[stage] step %d llm norm\n", step);
                ncnn::Net norm;
                load_net(norm, model_dir + "/llm/norm.ncnn.param", model_dir + "/llm/norm.ncnn.bin", threads);
                hidden = run_one(norm, hidden);
            }

            ncnn::Mat last_hidden(hidden.w);
            std::memcpy(last_hidden, hidden.row(decode_pos), (size_t)hidden.w * sizeof(float));
            ncnn::Mat logits;
            {
                std::fprintf(stderr, "[stage] step %d lm_head\n", step);
                ncnn::Net lm_head;
                load_net(lm_head, model_dir + "/llm/lm_head.ncnn.param", model_dir + "/llm/lm_head.ncnn.bin", threads);
                logits = run_one(lm_head, last_hidden);
            }

            const int pred = argmax(logits);
            const int ref = (int)ref_new_ids.data[step];
            generated.push_back(pred);
            std::printf("decode_step=%d ncnn_token_id=%d torch_token_id=%d match=%s\n",
                        step, pred, ref, pred == ref ? "true" : "false");
        }

        bool all_match = generated.size() == ref_new_ids.data.size();
        std::printf("ncnn_new_token_ids=[");
        for (int i = 0; i < (int)generated.size(); i++)
        {
            if (i) std::printf(", ");
            std::printf("%d", generated[i]);
            if (generated[i] != (int)ref_new_ids.data[i]) all_match = false;
        }
        std::printf("]\n");

        std::printf("torch_new_token_ids=[");
        for (int i = 0; i < (int)ref_new_ids.data.size(); i++)
        {
            if (i) std::printf(", ");
            std::printf("%d", (int)ref_new_ids.data[i]);
        }
        std::printf("]\n");
        std::printf("decode_all_match=%s\n", all_match ? "true" : "false");
        return all_match ? 0 : 3;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
