// 文件用途：声明 Penguin-VL 文本侧 full-context decode 与 KV-cache decode。
#pragma once

#include <string>
#include <vector>

#include "mat.h"
#include "core/prompt_builder.h"

bool has_kv_decoder_models(const std::string& model_dir);
bool has_kv_prefill_models(const std::string& model_dir);
bool has_complete_kv_models(const std::string& model_dir);
std::vector<int> run_llm_decode_kv(const std::string& model_dir, const PromptIds& prompt, const ncnn::Mat& image_embeds, int threads, int max_new_tokens);
