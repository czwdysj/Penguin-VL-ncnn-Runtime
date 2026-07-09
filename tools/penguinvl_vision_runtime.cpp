// 文件用途：C++ 端顺序加载 Penguin-VL 视觉侧 ncnn 模块，输出 projector 后的图像 token embedding。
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

struct NpyArray
{
    std::vector<int> shape;
    std::vector<float> data;
};

static std::string read_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("failed to open " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static std::vector<int> parse_shape(const std::string& header)
{
    const size_t l = header.find('(');
    const size_t r = header.find(')', l);
    if (l == std::string::npos || r == std::string::npos)
        throw std::runtime_error("invalid npy shape header");

    std::vector<int> shape;
    size_t pos = l + 1;
    while (pos < r)
    {
        while (pos < r && (header[pos] == ' ' || header[pos] == ','))
            pos++;
        if (pos >= r)
            break;
        char* end = nullptr;
        const long value = std::strtol(header.c_str() + pos, &end, 10);
        if (end == header.c_str() + pos)
            break;
        shape.push_back(static_cast<int>(value));
        pos = static_cast<size_t>(end - header.c_str());
    }
    return shape;
}

static NpyArray load_npy_float32(const std::string& path)
{
    const std::string bytes = read_file(path);
    if (bytes.size() < 16 || std::memcmp(bytes.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("not a npy file: " + path);

    const unsigned char major = static_cast<unsigned char>(bytes[6]);
    size_t offset = 8;
    uint32_t header_len = 0;
    if (major == 1)
    {
        header_len = static_cast<unsigned char>(bytes[offset]) |
                     (static_cast<unsigned char>(bytes[offset + 1]) << 8);
        offset += 2;
    }
    else
    {
        header_len = static_cast<unsigned char>(bytes[offset]) |
                     (static_cast<unsigned char>(bytes[offset + 1]) << 8) |
                     (static_cast<unsigned char>(bytes[offset + 2]) << 16) |
                     (static_cast<unsigned char>(bytes[offset + 3]) << 24);
        offset += 4;
    }

    const std::string header = bytes.substr(offset, header_len);
    offset += header_len;
    if (header.find("'descr': '<f4'") == std::string::npos && header.find("\"descr\": \"<f4\"") == std::string::npos)
        throw std::runtime_error("only little-endian float32 npy is supported: " + path);
    if (header.find("True") != std::string::npos)
        throw std::runtime_error("fortran-order npy is not supported: " + path);

    NpyArray array;
    array.shape = parse_shape(header);
    size_t count = 1;
    for (int dim : array.shape)
        count *= static_cast<size_t>(dim);
    if (offset + count * sizeof(float) > bytes.size())
        throw std::runtime_error("truncated npy data: " + path);

    array.data.resize(count);
    std::memcpy(array.data.data(), bytes.data() + offset, count * sizeof(float));
    return array;
}

static ncnn::Mat mat_from_npy_2d(const NpyArray& array)
{
    if (array.shape.size() == 3 && array.shape[0] == 1)
    {
        const int h = array.shape[1];
        const int w = array.shape[2];
        ncnn::Mat mat(w, h);
        std::memcpy(mat, array.data.data(), array.data.size() * sizeof(float));
        return mat;
    }

    if (array.shape.size() != 2)
        throw std::runtime_error("expected 2D npy array");
    const int h = array.shape[0];
    const int w = array.shape[1];
    ncnn::Mat mat(w, h);
    std::memcpy(mat, array.data.data(), array.data.size() * sizeof(float));
    return mat;
}

static ncnn::Mat mat_from_npy_hidden(const NpyArray& array)
{
    if (array.shape.size() == 2)
        return mat_from_npy_2d(array);
    if (array.shape.size() != 3 || array.shape[0] != 1)
        throw std::runtime_error("expected hidden array shape [1, seq, hidden] or [seq, hidden]");
    const int h = array.shape[1];
    const int w = array.shape[2];
    ncnn::Mat mat(w, h);
    std::memcpy(mat, array.data.data(), array.data.size() * sizeof(float));
    return mat;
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
    int ret = net.load_param(param_path.c_str());
    if (ret != 0)
        throw std::runtime_error("load_param failed: " + param_path);
    ret = net.load_model(bin_path.c_str());
    if (ret != 0)
        throw std::runtime_error("load_model failed: " + bin_path);
}

static int count_vision_layers(const std::string& model_dir)
{
    int count = 0;
    while (std::filesystem::exists(std::filesystem::u8path(model_dir + "/vision_layers/layer" + std::to_string(count) + ".ncnn.param")))
        count++;
    if (count == 0)
        throw std::runtime_error("no vision layer files found under " + model_dir + "/vision_layers");
    return count;
}

static ncnn::Mat run_one(ncnn::Net& net, const ncnn::Mat& in0, const char* output_name = "out0")
{
    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input("in0", in0);
    if (ret != 0)
        throw std::runtime_error("ncnn input in0 failed");
    ncnn::Mat out;
    ret = ex.extract(output_name, out);
    if (ret != 0)
        throw std::runtime_error("ncnn extract failed");
    return out;
}

static ncnn::Mat squeeze_single_channel(const ncnn::Mat& mat)
{
    if (mat.dims != 3 || mat.c != 1)
        return mat;

    ncnn::Mat squeezed(mat.w, mat.h);
    std::memcpy(squeezed, mat, mat.total() * sizeof(float));
    return squeezed;
}

static ncnn::Mat run_layer(ncnn::Net& net, const ncnn::Mat& hidden, const ncnn::Mat& rope_cos, const ncnn::Mat& rope_sin)
{
    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input("in0", hidden);
    if (ret != 0)
        throw std::runtime_error("ncnn layer input in0 failed");
    ret = ex.input("in1", rope_cos);
    if (ret != 0)
        throw std::runtime_error("ncnn layer input in1 failed");
    ret = ex.input("in2", rope_sin);
    if (ret != 0)
        throw std::runtime_error("ncnn layer input in2 failed");
    ncnn::Mat out;
    ret = ex.extract("out0", out);
    if (ret != 0)
        throw std::runtime_error("ncnn layer extract failed");
    return squeeze_single_channel(out);
}

static std::vector<float> mat_to_vector(const ncnn::Mat& mat)
{
    const size_t count = mat.total();
    std::vector<float> values(count);
    std::memcpy(values.data(), mat, count * sizeof(float));
    return values;
}

static void compare_with_reference(const ncnn::Mat& actual, const std::string& reference_path)
{
    if (reference_path.empty())
        return;
    const NpyArray ref = load_npy_float32(reference_path);
    const std::vector<float> actual_values = mat_to_vector(actual);
    if (actual_values.size() != ref.data.size())
        throw std::runtime_error("reference size mismatch");

    double max_abs = 0.0;
    double mean_abs = 0.0;
    bool allclose_1e2 = true;
    for (size_t i = 0; i < actual_values.size(); i++)
    {
        const double a = actual_values[i];
        const double b = ref.data[i];
        if (!std::isfinite(a) || !std::isfinite(b))
        {
            allclose_1e2 = false;
            max_abs = std::numeric_limits<double>::infinity();
            mean_abs = std::numeric_limits<double>::quiet_NaN();
            break;
        }
        const double diff = std::abs(a - b);
        max_abs = std::max(max_abs, diff);
        mean_abs += diff;
        if (diff > 1e-2 + 1e-2 * std::abs(b))
            allclose_1e2 = false;
    }
    mean_abs /= static_cast<double>(actual_values.size());
    std::printf("reference=%s\n", reference_path.c_str());
    std::printf("max_abs=%.9g mean_abs=%.9g allclose_atol_1e_2_rtol_1e_2=%s\n",
                max_abs, mean_abs, allclose_1e2 ? "true" : "false");
}

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr,
                     "usage: %s model_dir pixel_values.npy rope_cos.npy rope_sin.npy [projected_image_features.npy] [threads]\n",
                     argv[0]);
        return 2;
    }

    try
    {
        const std::string model_dir = argv[1];
        const std::string pixel_path = argv[2];
        const std::string rope_cos_path = argv[3];
        const std::string rope_sin_path = argv[4];
        const std::string reference_path = argc >= 6 ? argv[5] : "";
        const int threads = argc >= 7 ? std::atoi(argv[6]) : 1;

        const ncnn::Mat pixel_values = mat_from_npy_2d(load_npy_float32(pixel_path));
        const ncnn::Mat rope_cos = mat_from_npy_2d(load_npy_float32(rope_cos_path));
        const ncnn::Mat rope_sin = mat_from_npy_2d(load_npy_float32(rope_sin_path));
        const int vision_layer_count = count_vision_layers(model_dir);

        ncnn::Net embedding;
        load_net(embedding, model_dir + "/vision_embedding.ncnn.param", model_dir + "/vision_embedding.ncnn.bin", threads);
        ncnn::Mat hidden = squeeze_single_channel(run_one(embedding, pixel_values));
        std::printf("vision_embedding out dims=%d w=%d h=%d c=%d total=%zu\n", hidden.dims, hidden.w, hidden.h, hidden.c, hidden.total());

        for (int i = 0; i < vision_layer_count; i++)
        {
            ncnn::Net layer;
            const std::string prefix = model_dir + "/vision_layers/layer" + std::to_string(i);
            load_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
            hidden = run_layer(layer, hidden, rope_cos, rope_sin);
            std::printf("vision_layer%d out dims=%d w=%d h=%d c=%d total=%zu first=%.8f\n",
                        i, hidden.dims, hidden.w, hidden.h, hidden.c, hidden.total(), hidden.empty() ? 0.f : hidden[0]);
        }

        ncnn::Net norm;
        load_net(norm, model_dir + "/vision_norm.ncnn.param", model_dir + "/vision_norm.ncnn.bin", threads);
        ncnn::Mat vision_features = squeeze_single_channel(run_one(norm, hidden));
        std::printf("vision_norm out dims=%d w=%d h=%d c=%d total=%zu\n",
                    vision_features.dims, vision_features.w, vision_features.h, vision_features.c, vision_features.total());

        ncnn::Net projector;
        load_net(projector, model_dir + "/projector.ncnn.param", model_dir + "/projector.ncnn.bin", threads);
        ncnn::Mat projected = run_one(projector, vision_features);
        std::printf("projector out dims=%d w=%d h=%d c=%d total=%zu first=%.8f\n",
                    projected.dims, projected.w, projected.h, projected.c, projected.total(), projected.empty() ? 0.f : projected[0]);

        compare_with_reference(projected, reference_path);
        std::printf("status=ok\n");
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    return 0;
}
