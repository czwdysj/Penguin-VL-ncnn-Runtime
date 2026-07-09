// File purpose: run one converted Penguin-VL LLM decoder layer with saved pnnx inputs and compare it with PyTorch output.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static std::pair<std::vector<int>, size_t> parse_npy_header(const std::string& bytes)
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
    if (header.find("'descr': '<f4'") == std::string::npos)
        throw std::runtime_error("unexpected npy dtype, expected float32");
    if (header.find("True") != std::string::npos)
        throw std::runtime_error("fortran-order npy is not supported");
    return {parse_shape(header), offset};
}

static FloatArray load_npy_float32(const std::string& path)
{
    const std::string bytes = read_file(path);
    auto parsed = parse_npy_header(bytes);
    FloatArray a;
    a.shape = parsed.first;
    size_t count = 1;
    for (int d : a.shape) count *= (size_t)d;
    a.data.resize(count);
    std::memcpy(a.data.data(), bytes.data() + parsed.second, count * sizeof(float));
    return a;
}

static ncnn::Mat mat_from_float(const FloatArray& a)
{
    if (a.shape.size() == 3 && a.shape[0] == 1)
    {
        ncnn::Mat m(a.shape[2], a.shape[1]);
        std::memcpy(m, a.data.data(), a.data.size() * sizeof(float));
        return m;
    }
    if (a.shape.size() == 2)
    {
        ncnn::Mat m(a.shape[1], a.shape[0]);
        std::memcpy(m, a.data.data(), a.data.size() * sizeof(float));
        return m;
    }
    if (a.shape.size() == 1)
    {
        ncnn::Mat m(a.shape[0]);
        std::memcpy(m, a.data.data(), a.data.size() * sizeof(float));
        return m;
    }
    throw std::runtime_error("unsupported float npy rank");
}

static ncnn::Mat squeeze_single_channel(const ncnn::Mat& mat)
{
    if (mat.dims != 3 || mat.c != 1) return mat;
    ncnn::Mat out(mat.w, mat.h);
    std::memcpy(out, mat, mat.total() * sizeof(float));
    return out;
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

static void print_stats(const char* name, const ncnn::Mat& m)
{
    const float* p = m;
    float minv = std::numeric_limits<float>::infinity();
    float maxv = -std::numeric_limits<float>::infinity();
    double sum_abs = 0.0;
    size_t finite = 0;
    for (size_t i = 0; i < m.total(); i++)
    {
        if (!std::isfinite(p[i])) continue;
        minv = std::min(minv, p[i]);
        maxv = std::max(maxv, p[i]);
        sum_abs += std::fabs(p[i]);
        finite++;
    }
    std::printf("%s: dims=%d w=%d h=%d c=%d total=%zu finite=%zu min=%.8g max=%.8g mean_abs=%.8g first=%.8g\n",
                name, m.dims, m.w, m.h, m.c, m.total(), finite, minv, maxv,
                finite ? (sum_abs / finite) : 0.0, m.empty() ? 0.f : p[0]);
}

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        std::fprintf(stderr, "usage: %s layer_model_prefix layer_pnnx_dir layer_index [threads]\n", argv[0]);
        return 2;
    }

    try
    {
        const std::string model_prefix = argv[1];
        const std::string pnnx_dir = argv[2];
        const std::string layer_index = argv[3];
        const int threads = argc >= 5 ? std::atoi(argv[4]) : 1;

        const ncnn::Mat hidden = mat_from_float(load_npy_float32(pnnx_dir + "/layer" + layer_index + "_input_hidden_states.npy"));
        const ncnn::Mat rope_cos = mat_from_float(load_npy_float32(pnnx_dir + "/layer" + layer_index + "_input_rope_cos.npy"));
        const ncnn::Mat rope_sin = mat_from_float(load_npy_float32(pnnx_dir + "/layer" + layer_index + "_input_rope_sin.npy"));
        const ncnn::Mat mask = mat_from_float(load_npy_float32(pnnx_dir + "/layer" + layer_index + "_input_causal_mask.npy"));
        const ncnn::Mat ref = mat_from_float(load_npy_float32(pnnx_dir + "/llm_layer" + layer_index + "_output.npy"));

        ncnn::Net net;
        configure_net(net, threads);
        if (net.load_param((model_prefix + ".ncnn.param").c_str()) != 0) throw std::runtime_error("load_param failed");
        if (net.load_model((model_prefix + ".ncnn.bin").c_str()) != 0) throw std::runtime_error("load_model failed");

        ncnn::Extractor ex = net.create_extractor();
        ex.input("in0", hidden);
        ex.input("in1", rope_cos);
        ex.input("in2", rope_sin);
        ex.input("in3", mask);

        ncnn::Mat out;
        if (ex.extract("out0", out) != 0) throw std::runtime_error("extract failed");
        out = squeeze_single_channel(out);

        print_stats("input_hidden", hidden);
        print_stats("ncnn_out", out);
        print_stats("torch_ref", ref);

        const float* a = out;
        const float* b = ref;
        if (out.total() != ref.total()) throw std::runtime_error("output shape mismatch");
        double sum = 0.0;
        float max_abs = 0.f;
        size_t bad_1e3 = 0;
        for (size_t i = 0; i < out.total(); i++)
        {
            const float d = std::fabs(a[i] - b[i]);
            max_abs = std::max(max_abs, d);
            sum += d;
            if (d > 1e-3f) bad_1e3++;
        }
        std::printf("compare: max_abs=%.8g mean_abs=%.8g bad_gt_1e3=%zu/%zu\n",
                    max_abs, sum / out.total(), bad_1e3, out.total());
        return max_abs < 1e-2f ? 0 : 3;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
