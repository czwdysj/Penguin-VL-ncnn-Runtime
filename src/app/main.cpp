// 文件用途：Penguin-VL ncnn 正式命令行入口，串联输入处理、视觉编码和文本解码。
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

#include "app/cli.h"
#include "core/image_processor.h"
#include "core/prompt_builder.h"
#include "core/qwen_tokenizer.h"
#include "runtime/text_decoder.h"
#include "runtime/vision_encoder.h"

int main(int argc, char** argv)
{
    try
    {
        // 1. 解析命令行，并加载 Qwen tokenizer 资源。
        const CliOptions opt = parse_cli(argc, argv);
        QwenTokenizer tokenizer;
        tokenizer.load(opt.model_dir + "/tokenizer");

        // 2. 正式推理使用并行 prefill 和 seq_len=1 KV-cache decode，不再走固定 full-context 子图。
        const bool kv_models_available = has_complete_kv_models(opt.model_dir);
        if (!kv_models_available)
            throw std::runtime_error("KV-cache decode models were not found. Build llm_kv first.");

        // 3. C++ 侧直接编码用户 prompt，正式入口不截断用户输入。
        const std::vector<int> prompt_tokens = tokenizer.encode(opt.prompt);
        const int runtime_max_new_tokens = opt.max_new_tokens;

        // 4. 构造多模态 prompt，并在 C++ 里完成图片预处理和视觉 RoPE。
        const PromptIds prompt = make_prompt_ids_from_tokens(prompt_tokens);
        const ncnn::Mat pixel_values = make_pixel_values_from_image(opt.image_path);

        ncnn::Mat vision_rope_cos;
        ncnn::Mat vision_rope_sin;
        make_vision_rope(vision_rope_cos, vision_rope_sin);

        // 5. vision/projector 先把图片变成 LLM hidden size 的 image embeddings。
        const ncnn::Mat image_embeds = run_vision(opt.model_dir, pixel_values, vision_rope_cos, vision_rope_sin, opt.threads);

        // 6. 文本侧 decoder 把 prompt token 与 image embeddings 融合后 greedy 生成。
        const std::vector<int> generated = run_llm_decode_kv(opt.model_dir, prompt, image_embeds, opt.threads, runtime_max_new_tokens);

        // 7. 输出 token id 和 tokenizer decode 后的文本，方便和 PyTorch reference 对齐。
        std::printf("image=%s\n", opt.image_path.c_str());
        std::printf("prompt=%s\n", opt.prompt.c_str());
        std::printf("decode_mode=kv\n");
        std::printf("ncnn_new_token_ids=[");
        for (size_t i = 0; i < generated.size(); i++)
        {
            if (i) std::printf(", ");
            std::printf("%d", generated[i]);
        }
        std::printf("]\n");
        std::printf("decoded_text=%s\n", tokenizer.decode(generated).c_str());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        print_usage();
        return 1;
    }
}
