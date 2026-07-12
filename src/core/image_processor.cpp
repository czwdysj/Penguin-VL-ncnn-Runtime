// 文件用途：实现 PNG 解码、bicubic resize、归一化、patch flatten 和 vision RoPE 生成。
#include "core/image_processor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <zlib.h>

struct ImageRgb
{
    int width = 0;
    int height = 0;
    std::vector<unsigned char> rgb;
};

static uint32_t read_be32(const unsigned char* p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static std::vector<unsigned char> read_binary_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open " + path);
    return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static unsigned char paeth(unsigned char a, unsigned char b, unsigned char c)
{
    const int p = (int)a + (int)b - (int)c;
    const int pa = std::abs(p - (int)a);
    const int pb = std::abs(p - (int)b);
    const int pc = std::abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

static ImageRgb load_png_rgb(const std::string& path)
{
    const std::vector<unsigned char> bytes = read_binary_file(path);
    if (bytes.size() < 24 || std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) != 0)
        throw std::runtime_error("only PNG input is currently supported by the C++ image path");

    int width = 0;
    int height = 0;
    int bit_depth = 0;
    int color_type = 0;
    int interlace = 0;
    std::vector<unsigned char> idat;

    // 只解析推理需要的 IHDR/IDAT/IEND；CRC 校验暂不做，输入错误由后续解码失败暴露。
    size_t pos = 8;
    while (pos + 12 <= bytes.size())
    {
        const uint32_t len = read_be32(bytes.data() + pos);
        const unsigned char* type = bytes.data() + pos + 4;
        const unsigned char* data = bytes.data() + pos + 8;
        if (pos + 12 + len > bytes.size()) throw std::runtime_error("truncated PNG chunk");

        if (std::memcmp(type, "IHDR", 4) == 0)
        {
            width = (int)read_be32(data);
            height = (int)read_be32(data + 4);
            bit_depth = data[8];
            color_type = data[9];
            interlace = data[12];
        }
        else if (std::memcmp(type, "IDAT", 4) == 0)
            idat.insert(idat.end(), data, data + len);
        else if (std::memcmp(type, "IEND", 4) == 0)
            break;
        pos += 12 + len;
    }

    if (width <= 0 || height <= 0) throw std::runtime_error("invalid PNG size");
    if (bit_depth != 8) throw std::runtime_error("only 8-bit PNG is supported");
    if (interlace != 0) throw std::runtime_error("interlaced PNG is not supported");
    if (color_type != 2 && color_type != 6) throw std::runtime_error("only RGB/RGBA PNG is supported");

    const int channels = color_type == 6 ? 4 : 3;
    const size_t stride = (size_t)width * channels;
    const size_t raw_size = (stride + 1) * (size_t)height;
    std::vector<unsigned char> raw(raw_size);
    uLongf dest_len = (uLongf)raw.size();
    const int zret = uncompress(raw.data(), &dest_len, idat.data(), (uLong)idat.size());
    if (zret != Z_OK || dest_len != raw_size) throw std::runtime_error("PNG zlib inflate failed");

    std::vector<unsigned char> recon((size_t)height * stride);
    for (int y = 0; y < height; y++)
    {
        // PNG scanline filter 需要用左、上、左上像素恢复真实 RGB/RGBA 数据。
        const unsigned char filter = raw[(stride + 1) * (size_t)y];
        const unsigned char* src = raw.data() + (stride + 1) * (size_t)y + 1;
        unsigned char* dst = recon.data() + stride * (size_t)y;
        const unsigned char* prev = y > 0 ? recon.data() + stride * (size_t)(y - 1) : nullptr;
        for (size_t x = 0; x < stride; x++)
        {
            const unsigned char left = x >= (size_t)channels ? dst[x - channels] : 0;
            const unsigned char up = prev ? prev[x] : 0;
            const unsigned char up_left = (prev && x >= (size_t)channels) ? prev[x - channels] : 0;
            unsigned char predict = 0;
            if (filter == 0) predict = 0;
            else if (filter == 1) predict = left;
            else if (filter == 2) predict = up;
            else if (filter == 3) predict = (unsigned char)(((int)left + (int)up) / 2);
            else if (filter == 4) predict = paeth(left, up, up_left);
            else throw std::runtime_error("unsupported PNG filter");
            dst[x] = (unsigned char)(src[x] + predict);
        }
    }

    ImageRgb out;
    out.width = width;
    out.height = height;
    out.rgb.resize((size_t)width * height * 3);
    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            const unsigned char* p = recon.data() + ((size_t)y * width + x) * channels;
            unsigned char* q = out.rgb.data() + ((size_t)y * width + x) * 3;
            q[0] = p[0];
            q[1] = p[1];
            q[2] = p[2];
        }
    }
    return out;
}

static float cubic_weight(float x)
{
    const float a = -0.5f;
    x = std::fabs(x);
    if (x < 1.f) return (a + 2.f) * x * x * x - (a + 3.f) * x * x + 1.f;
    if (x < 2.f) return a * x * x * x - 5.f * a * x * x + 8.f * a * x - 4.f * a;
    return 0.f;
}

static ImageRgb resize_bicubic_rgb(const ImageRgb& src, int out_w, int out_h)
{
    ImageRgb dst;
    dst.width = out_w;
    dst.height = out_h;
    dst.rgb.resize((size_t)out_w * out_h * 3);
    const float scale_x = (float)src.width / (float)out_w;
    const float scale_y = (float)src.height / (float)out_h;

    for (int y = 0; y < out_h; y++)
    {
        // 和 PyTorch processor 对齐：按像素中心映射坐标，再用 bicubic 权重采样。
        const float fy = ((float)y + 0.5f) * scale_y - 0.5f;
        const int iy = (int)std::floor(fy);
        for (int x = 0; x < out_w; x++)
        {
            const float fx = ((float)x + 0.5f) * scale_x - 0.5f;
            const int ix = (int)std::floor(fx);
            for (int c = 0; c < 3; c++)
            {
                float value = 0.f;
                float weight_sum = 0.f;
                for (int ky = -1; ky <= 2; ky++)
                {
                    const int sy = std::min(std::max(iy + ky, 0), src.height - 1);
                    const float wy = cubic_weight(fy - (float)(iy + ky));
                    for (int kx = -1; kx <= 2; kx++)
                    {
                        const int sx = std::min(std::max(ix + kx, 0), src.width - 1);
                        const float wx = cubic_weight(fx - (float)(ix + kx));
                        const float w = wx * wy;
                        value += w * (float)src.rgb[((size_t)sy * src.width + sx) * 3 + c];
                        weight_sum += w;
                    }
                }
                value = weight_sum != 0.f ? value / weight_sum : value;
                value = std::min(std::max(value, 0.f), 255.f);
                dst.rgb[((size_t)y * out_w + x) * 3 + c] = (unsigned char)std::round(value);
            }
        }
    }
    return dst;
}

ncnn::Mat make_pixel_values_from_image(const std::string& image_path)
{
    const ImageRgb decoded = load_png_rgb(image_path);
    const ImageRgb resized = resize_bicubic_rgb(decoded, 252, 252);
    constexpr int patch = 14;
    constexpr int grid = 18;
    constexpr float mean[3] = {0.5f, 0.5f, 0.5f};
    constexpr float stdv[3] = {0.5f, 0.5f, 0.5f};

    ncnn::Mat pixel_values(3 * patch * patch, grid * grid);
    for (int gh = 0; gh < grid; gh++)
    {
        // 每一行是一个 14x14 patch，按 C/H/W 展平成 588 维，供 vision embedding 使用。
        for (int gw = 0; gw < grid; gw++)
        {
            float* row = pixel_values.row(gh * grid + gw);
            int k = 0;
            for (int c = 0; c < 3; c++)
            {
                for (int py = 0; py < patch; py++)
                {
                    for (int px = 0; px < patch; px++)
                    {
                        const int x = gw * patch + px;
                        const int y = gh * patch + py;
                        const float v = (float)resized.rgb[((size_t)y * resized.width + x) * 3 + c] / 255.f;
                        row[k++] = (v - mean[c]) / stdv[c];
                    }
                }
            }
        }
    }
    return pixel_values;
}

void make_vision_rope(ncnn::Mat& rope_cos, ncnn::Mat& rope_sin)
{
    constexpr int grid = 18;
    constexpr int seq = grid * grid;
    constexpr int head_dim = 128;
    constexpr int half = head_dim / 2;
    constexpr float theta = 1000000.f;
    rope_cos = ncnn::Mat(head_dim, seq);
    rope_sin = ncnn::Mat(head_dim, seq);
    for (int h = 0; h < grid; h++)
    {
        // 视觉 RoPE 同时编码 patch 的二维坐标：前半维用 h，后半维用 w。
        for (int w = 0; w < grid; w++)
        {
            float* cr = rope_cos.row(h * grid + w);
            float* sr = rope_sin.row(h * grid + w);
            for (int j = 0; j < half; j++)
            {
                const float inv = 1.f / std::pow(theta, (float)(j * 2) / (float)head_dim);
                cr[j] = std::cos((float)h * inv);
                sr[j] = std::sin((float)h * inv);
                cr[j + half] = std::cos((float)w * inv);
                sr[j + half] = std::sin((float)w * inv);
            }
        }
    }
}
