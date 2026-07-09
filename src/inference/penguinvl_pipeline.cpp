// 文件用途：实现 Penguin-VL ncnn vision/projector 和 LLM greedy decode。
#include "penguinvl_pipeline.h"

#include <cstring>
#include <stdexcept>

#include "penguinvl_ncnn_common.h"

ncnn::Mat run_vision(const std::string& model_dir, const ncnn::Mat& pixel_values, const ncnn::Mat& vision_rope_cos, const ncnn::Mat& vision_rope_sin, int threads)
{
    const int vision_layer_count = count_numbered_files(model_dir + "/vision_layers/layer", ".ncnn.param");
    if (vision_layer_count <= 0) throw std::runtime_error("no vision layer files found");

    ncnn::Net embedding;
    load_net(embedding, model_dir + "/vision_embedding.ncnn.param", model_dir + "/vision_embedding.ncnn.bin", threads);
    ncnn::Mat hidden = run_one(embedding, pixel_values);
    for (int i = 0; i < vision_layer_count; i++)
    {
        ncnn::Net layer;
        const std::string prefix = model_dir + "/vision_layers/layer" + std::to_string(i);
        load_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
        hidden = run_vision_layer(layer, hidden, vision_rope_cos, vision_rope_sin);
    }

    ncnn::Net norm;
    load_net(norm, model_dir + "/vision_norm.ncnn.param", model_dir + "/vision_norm.ncnn.bin", threads);
    ncnn::Mat vision_features = run_one(norm, hidden);

    ncnn::Net projector;
    load_net(projector, model_dir + "/projector.ncnn.param", model_dir + "/projector.ncnn.bin", threads);
    return run_one(projector, vision_features);
}

std::vector<int> run_llm_decode(const std::string& model_dir, const PromptIds& prompt, const ncnn::Mat& image_embeds, int threads, int max_new_tokens)
{
    const int llm_layer_count = count_numbered_dirs(model_dir + "/llm/layers/layer");
    if (llm_layer_count <= 0) throw std::runtime_error("no llm layer directories found");
    const LlmShape llm_shape = parse_llm_shape_from_layer0(model_dir + "/llm/layers/layer0/layer.ncnn.param");
    const int seq_len = llm_shape.max_seq_len;
    const int head_dim = llm_shape.head_dim;
    const int prompt_len = (int)prompt.input_ids.size();
    if (prompt_len + max_new_tokens > seq_len) throw std::runtime_error("prompt + generation exceeds fixed ncnn sequence length");

    const ncnn::Mat rope_cos = make_text_rope(seq_len, head_dim, 1000000.f);
    const ncnn::Mat rope_sin = make_text_rope_sin(seq_len, head_dim, 1000000.f);
    const ncnn::Mat causal_mask = make_causal_mask(seq_len);
    std::vector<int> generated;

    std::vector<unsigned char> is_image_position(seq_len, 0);
    for (int pos : prompt.image_positions)
    {
        if (pos < 0 || pos >= seq_len) throw std::runtime_error("image token position is outside seq_len");
        is_image_position[pos] = 1;
    }

    for (int step = 0; step < max_new_tokens; step++)
    {
        const int decode_pos = prompt_len + step - 1;
        std::vector<int> token_ids(seq_len, 0);
        for (int i = 0; i < prompt_len; i++)
        {
            int id = prompt.input_ids[i];
            if (is_image_position[i]) id = 0;
            token_ids[i] = id;
        }
        for (int i = 0; i < (int)generated.size(); i++)
            token_ids[prompt_len + i] = generated[i];

        ncnn::Mat hidden;
        {
            ncnn::Mat ids(seq_len, 1, (void*)token_ids.data());
            ids = ids.clone();
            ncnn::Net embed;
            load_net(embed, model_dir + "/llm/embed.ncnn.param", model_dir + "/llm/embed.ncnn.bin", threads);
            hidden = run_one(embed, ids);
        }

        if (hidden.w != image_embeds.w) throw std::runtime_error("image embedding hidden size does not match text hidden size");
        for (int i = 0; i < (int)prompt.image_positions.size(); i++)
            std::memcpy(hidden.row(prompt.image_positions[i]), image_embeds.row(i), (size_t)hidden.w * sizeof(float));

        for (int i = 0; i < llm_layer_count; i++)
        {
            ncnn::Net layer;
            const std::string prefix = model_dir + "/llm/layers/layer" + std::to_string(i) + "/layer";
            load_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
            hidden = run_llm_layer(layer, hidden, rope_cos, rope_sin, causal_mask);
        }

        {
            ncnn::Net norm;
            load_net(norm, model_dir + "/llm/norm.ncnn.param", model_dir + "/llm/norm.ncnn.bin", threads);
            hidden = run_one(norm, hidden);
        }

        ncnn::Mat last_hidden(hidden.w);
        std::memcpy(last_hidden, hidden.row(decode_pos), (size_t)hidden.w * sizeof(float));
        ncnn::Mat logits;
        {
            ncnn::Net lm_head;
            load_net(lm_head, model_dir + "/llm/lm_head.ncnn.param", model_dir + "/llm/lm_head.ncnn.bin", threads);
            logits = run_one(lm_head, last_hidden);
        }

        const int pred = argmax(logits);
        generated.push_back(pred);
        if (pred == 151645) break;
    }
    return generated;
}
