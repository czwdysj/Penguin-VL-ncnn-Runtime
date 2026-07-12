// 文件用途：声明 Penguin-VL ncnn 视觉编码和 projector 推理接口。
#pragma once

#include <string>

#include "mat.h"

ncnn::Mat run_vision(const std::string& model_dir, const ncnn::Mat& pixel_values, const ncnn::Mat& vision_rope_cos, const ncnn::Mat& vision_rope_sin, int threads);
