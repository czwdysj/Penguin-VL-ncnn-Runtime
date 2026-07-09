// 文件用途：Penguin-VL ncnn 推理主入口，串联 CLI、图片预处理、prompt 构造和 ncnn pipeline。
#include <cstdio>
#include <exception>
#include <vector>

#include "cli.h"
#include "image_processor.h"
#include "inference/penguinvl_pipeline.h"
#include "prompt.h"

int main(int argc, char** argv)
{
    try
    {
        const CliOptions opt = parse_cli(argc, argv);
        const PromptIds prompt = make_prompt_ids(opt.prompt);
        const ncnn::Mat pixel_values = make_pixel_values_from_image(opt.image_path);

        ncnn::Mat vision_rope_cos;
        ncnn::Mat vision_rope_sin;
        make_vision_rope(vision_rope_cos, vision_rope_sin);

        const ncnn::Mat image_embeds = run_vision(opt.model_dir, pixel_values, vision_rope_cos, vision_rope_sin, opt.threads);
        const std::vector<int> generated = run_llm_decode(opt.model_dir, prompt, image_embeds, opt.threads, opt.max_new_tokens);

        std::printf("image=%s\n", opt.image_path.c_str());
        std::printf("prompt=%s\n", opt.prompt.c_str());
        std::printf("ncnn_new_token_ids=[");
        for (size_t i = 0; i < generated.size(); i++)
        {
            if (i) std::printf(", ");
            std::printf("%d", generated[i]);
        }
        std::printf("]\n");
        std::printf("decoded_text=%s\n", decode_known_tokens(generated).c_str());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        print_usage();
        return 1;
    }
}
