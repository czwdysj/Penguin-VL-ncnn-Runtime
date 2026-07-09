// File purpose: run one ncnn module with a float32 npy input and compare its output with a float32 npy reference.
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

static FloatArray load_npy_float32(const std::string& path)
{
    const std::string bytes = read_file(path);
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

    FloatArray a;
    a.shape = parse_shape(header);
    size_t count = 1;
    for (int d : a.shape) count *= (size_t)d;
    a.data.resize(count);
    std::memcpy(a.data.data(), bytes.data() + offset, count * sizeof(float));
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
    net.opt.use_packing_layout = false;
}

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: %s model_prefix input.npy ref.npy [threads]\n", argv[0]);
        return 2;
    }
    try
    {
        const std::string prefix = argv[1];
        const ncnn::Mat input = mat_from_float(load_npy_float32(argv[2]));
        const ncnn::Mat ref = mat_from_float(load_npy_float32(argv[3]));
        const int threads = argc >= 5 ? std::atoi(argv[4]) : 1;

        ncnn::Net net;
        configure_net(net, threads);
        if (net.load_param((prefix + ".ncnn.param").c_str()) != 0) throw std::runtime_error("load_param failed");
        if (net.load_model((prefix + ".ncnn.bin").c_str()) != 0) throw std::runtime_error("load_model failed");
        ncnn::Extractor ex = net.create_extractor();
        if (ex.input("in0", input) != 0) throw std::runtime_error("input failed");
        ncnn::Mat out;
        if (ex.extract("out0", out) != 0) throw std::runtime_error("extract failed");
        out = squeeze_single_channel(out);

        if (out.total() != ref.total()) throw std::runtime_error("output shape mismatch");
        const float* a = out;
        const float* b = ref;
        double sum = 0.0;
        float max_abs = 0.f;
        for (size_t i = 0; i < out.total(); i++)
        {
            const float d = std::fabs(a[i] - b[i]);
            max_abs = std::max(max_abs, d);
            sum += d;
        }
        std::printf("out: dims=%d w=%d h=%d c=%d total=%zu first=%.8g\n", out.dims, out.w, out.h, out.c, out.total(), out.empty() ? 0.f : a[0]);
        std::printf("ref: dims=%d w=%d h=%d c=%d total=%zu first=%.8g\n", ref.dims, ref.w, ref.h, ref.c, ref.total(), ref.empty() ? 0.f : b[0]);
        std::printf("compare: max_abs=%.8g mean_abs=%.8g\n", max_abs, sum / out.total());
        return max_abs < 1e-2f ? 0 : 3;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
