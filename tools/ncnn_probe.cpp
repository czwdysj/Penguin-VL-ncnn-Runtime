// 文件用途：最小 ncnn C++ 探针，用随机输入加载并运行指定 param/bin，排查 Python binding 之外的 ncnn 运行问题。
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>

#include "net.h"

int main(int argc, char** argv)
{
    if (argc < 7)
    {
        std::fprintf(stderr, "usage: %s param bin input_name output_name width height\n", argv[0]);
        return 2;
    }

    const char* param_path = argv[1];
    const char* bin_path = argv[2];
    const char* input_name = argv[3];
    const char* output_name = argv[4];
    const int width = std::atoi(argv[5]);
    const int height = std::atoi(argv[6]);

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.num_threads = 1;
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

    int ret = net.load_param(param_path);
    if (ret != 0)
    {
        std::fprintf(stderr, "load_param failed: %d\n", ret);
        return 1;
    }
    ret = net.load_model(bin_path);
    if (ret != 0)
    {
        std::fprintf(stderr, "load_model failed: %d\n", ret);
        return 1;
    }

    ncnn::Mat input;
    if (height <= 1)
        input.create(width);
    else
        input.create(width, height);

    for (int y = 0; y < std::max(height, 1); y++)
    {
        float* row = height <= 1 ? input : input.row(y);
        for (int x = 0; x < width; x++)
            row[x] = ((x * 13 + y * 17) % 255) / 255.f;
    }

    ncnn::Extractor ex = net.create_extractor();
    ret = ex.input(input_name, input);
    if (ret != 0)
    {
        std::fprintf(stderr, "input failed: %d\n", ret);
        return 1;
    }

    ncnn::Mat output;
    ret = ex.extract(output_name, output);
    if (ret != 0)
    {
        std::fprintf(stderr, "extract failed: %d\n", ret);
        return 1;
    }

    std::printf("output dims=%d w=%d h=%d c=%d elemsize=%zu first=%f\n",
                output.dims, output.w, output.h, output.c, output.elemsize, output.empty() ? 0.f : output[0]);
    return 0;
}
