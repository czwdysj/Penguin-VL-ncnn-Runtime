// 文件用途：声明 Penguin-VL ncnn vision 和 LLM 推理 pipeline。
#pragma once

#include <string>
#include <vector>

#include "mat.h"
#include "../prompt.h"

ncnn::Mat run_vision(const std::string& model_dir, const ncnn::Mat& pixel_values, const ncnn::Mat& vision_rope_cos, const ncnn::Mat& vision_rope_sin, int threads);
std::vector<int> run_llm_decode(const std::string& model_dir, const PromptIds& prompt, const ncnn::Mat& image_embeds, int threads, int max_new_tokens);
