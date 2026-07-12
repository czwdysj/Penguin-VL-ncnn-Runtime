// 文件用途：声明 Penguin-VL C++ 图片预处理和 vision RoPE 生成接口。
#pragma once

#include <string>

#include "mat.h"

ncnn::Mat make_pixel_values_from_image(const std::string& image_path);

// 生成视觉 transformer layer 需要的二维 RoPE cos/sin，shape 与 18x18 patch 网格对齐。
void make_vision_rope(ncnn::Mat& rope_cos, ncnn::Mat& rope_sin);
