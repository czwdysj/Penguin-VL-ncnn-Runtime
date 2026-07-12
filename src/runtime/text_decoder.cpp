// 文件用途：实现 Penguin-VL 文本侧 ncnn-llm 风格 KV-cache decode。
#include "runtime/text_decoder.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "runtime/ncnn_utils.h"

struct LayerCache
{
    // 每个 decoder layer 各自保存 past key/value。
    ncnn::Mat key;
    ncnn::Mat value;
};

static ncnn::Mat make_token_id_mat(int token_id)
{
    ncnn::Mat ids(1, 1);
    ((int*)ids)[0] = token_id;
    return ids;
}

static ncnn::Mat make_image_hidden(const ncnn::Mat& image_embeds, int image_index)
{
    // KV decode 逐 token 执行时，image token 位置不走 embedding 表，直接取 vision projector 输出。
    if (image_index < 0 || image_index >= image_embeds.h) throw std::runtime_error("image token index is outside image embeddings");
    ncnn::Mat hidden(image_embeds.w, 1);
    std::memcpy(hidden.row(0), image_embeds.row(image_index), (size_t)image_embeds.w * sizeof(float));
    return hidden;
}

static ncnn::Mat make_decode_mask(int total_len)
{
    ncnn::Mat mask(total_len, 1);
    float* row = mask.row(0);
    for (int i = 0; i < total_len; i++) row[i] = 0.f;
    return mask;
}

static ncnn::Mat make_text_rope_one_position(int position, int head_dim, float theta, bool use_sin)
{
    const int half = head_dim / 2;
    ncnn::Mat rope(head_dim, 1);
    float* row = rope.row(0);
    for (int j = 0; j < half; j++)
    {
        const float inv = 1.f / std::pow(theta, (float)(j * 2) / (float)head_dim);
        const float v = (float)position * inv;
        row[j] = use_sin ? std::sin(v) : std::cos(v);
        row[j + half] = row[j];
    }
    return rope;
}

static ncnn::Mat embed_one_token(ncnn::Net& embed, int token_id)
{
    return run_one(embed, make_token_id_mat(token_id));
}

static ncnn::Mat make_prompt_hidden_512(ncnn::Net& embed, const PromptIds& prompt, const ncnn::Mat& image_embeds, int prefill_len)
{
    std::vector<int> embed_ids((size_t)prefill_len, 0);
    for (int i = 0; i < (int)prompt.input_ids.size() && i < prefill_len; i++)
        embed_ids[(size_t)i] = prompt.input_ids[(size_t)i];
    for (int pos : prompt.image_positions)
    {
        if (pos < 0 || pos >= prefill_len) throw std::runtime_error("image token position is outside 512-token prefill window");
        embed_ids[(size_t)pos] = 0;
    }

    ncnn::Mat ids(prefill_len, 1, (void*)embed_ids.data());
    ids = ids.clone();
    ncnn::Mat hidden = run_one(embed, ids);
    if (hidden.w != image_embeds.w) throw std::runtime_error("image embedding hidden size does not match text hidden size");
    for (int i = 0; i < (int)prompt.image_positions.size(); i++)
        std::memcpy(hidden.row(prompt.image_positions[(size_t)i]), image_embeds.row(i), (size_t)hidden.w * sizeof(float));
    return hidden;
}

static ncnn::Mat run_norm_lm_head(ncnn::Net& norm, ncnn::Net& lm_head, const ncnn::Mat& hidden)
{
    ncnn::Mat normed = run_one(norm, hidden);
    return run_one(lm_head, normed);
}

static ncnn::Mat run_kv_layer(ncnn::Net& layer, const ncnn::Mat& hidden, const ncnn::Mat& rope_cos, const ncnn::Mat& rope_sin, const ncnn::Mat& mask, LayerCache& cache)
{
    // ncnn KV layer 约定 cache 作为额外输入输出；present cache 会覆盖 LayerCache。
    ncnn::Extractor ex = layer.create_extractor();
    ex.input("in0", hidden);
    ex.input("in1", rope_cos);
    ex.input("in2", rope_sin);
    ex.input("in3", mask);
    ex.input("cache_k_in_0", cache.key);
    ex.input("cache_v_in_0", cache.value);

    ncnn::Mat out;
    if (ex.extract("out0", out) != 0) throw std::runtime_error("KV decoder layer output extract failed");
    if (ex.extract("cache_k_out_0", cache.key) != 0) throw std::runtime_error("KV decoder key cache extract failed");
    if (ex.extract("cache_v_out_0", cache.value) != 0) throw std::runtime_error("KV decoder value cache extract failed");
    return squeeze_single_channel(out);
}

static ncnn::Mat run_kv_prefill_layer(ncnn::Net& layer, const ncnn::Mat& hidden, const ncnn::Mat& rope_cos, const ncnn::Mat& rope_sin, const ncnn::Mat& mask, LayerCache& cache)
{
    ncnn::Extractor ex = layer.create_extractor();
    ex.input("in0", hidden);
    ex.input("in1", rope_cos);
    ex.input("in2", rope_sin);
    ex.input("in3", mask);
    ex.input("cache_k_in_0", cache.key);
    ex.input("cache_v_in_0", cache.value);

    ncnn::Mat out;
    if (ex.extract("out0", out) != 0) throw std::runtime_error("KV prefill layer output extract failed");
    if (ex.extract("cache_k_out_0", cache.key) != 0) throw std::runtime_error("KV prefill key cache extract failed");
    if (ex.extract("cache_v_out_0", cache.value) != 0) throw std::runtime_error("KV prefill value cache extract failed");
    return squeeze_single_channel(out);
}

static ncnn::Mat trim_cache_to_prompt(const ncnn::Mat& cache, int prompt_len)
{
    if (cache.empty()) return cache;
    if (cache.dims == 2)
    {
        if (cache.h <= prompt_len) return cache;
        ncnn::Mat trimmed(cache.w, prompt_len);
        for (int y = 0; y < prompt_len; y++)
            std::memcpy(trimmed.row(y), cache.row(y), (size_t)cache.w * sizeof(float));
        return trimmed;
    }
    if (cache.dims == 3)
    {
        if (cache.h <= prompt_len) return cache;
        ncnn::Mat trimmed(cache.w, prompt_len, cache.c);
        for (int q = 0; q < cache.c; q++)
        {
            const ncnn::Mat src_c = cache.channel(q);
            ncnn::Mat dst_c = trimmed.channel(q);
            for (int y = 0; y < prompt_len; y++)
                std::memcpy(dst_c.row(y), src_c.row(y), (size_t)cache.w * sizeof(float));
        }
        return trimmed;
    }
    return cache;
}

static void trim_all_caches_to_prompt(std::vector<LayerCache>& caches, int prompt_len)
{
    for (LayerCache& cache : caches)
    {
        cache.key = trim_cache_to_prompt(cache.key, prompt_len);
        cache.value = trim_cache_to_prompt(cache.value, prompt_len);
    }
}

static void load_kv_layer_net(ncnn::Net& net, const std::string& param_path, const std::string& bin_path, int threads)
{
    // KV decode 权重较大，使用 fp16 storage 降低内存占用；计算仍由 ncnn CPU 后端处理。
    configure_net(net, threads);
    net.opt.use_fp16_storage = true;
    if (net.load_param(param_path.c_str()) != 0) throw std::runtime_error("load_param failed: " + param_path);
    if (net.load_model(bin_path.c_str()) != 0) throw std::runtime_error("load_model failed: " + bin_path);
}

bool has_kv_decoder_models(const std::string& model_dir)
{
    return file_exists(model_dir + "/llm_kv/layers/layer0/penguinvl_llm_layer0.kv.ncnn.param") &&
           file_exists(model_dir + "/llm_kv/layers/layer0/penguinvl_llm_layer0.kv.ncnn.bin");
}

bool has_complete_kv_models(const std::string& model_dir)
{
    return has_kv_decoder_models(model_dir);
}

bool has_kv_prefill_models(const std::string& model_dir)
{
    return file_exists(model_dir + "/llm_kv_prefill/layers/layer0/penguinvl_llm_layer0.prefill.ncnn.param") &&
           file_exists(model_dir + "/llm_kv_prefill/layers/layer0/penguinvl_llm_layer0.prefill.ncnn.bin");
}

std::vector<int> run_llm_decode_kv(const std::string& model_dir, const PromptIds& prompt, const ncnn::Mat& image_embeds, int threads, int max_new_tokens)
{
    // 优先使用 512-token 并行 prefill 写入 KV cache，随后用 seq_len=1 decode 图逐 token 生成。
    // 如果本地还没有 512 prefill 图，则退回 streamed seq_len=1 prefill，保证正式入口仍可运行。
    const int llm_layer_count = count_numbered_dirs(model_dir + "/llm_kv/layers/layer");
    if (llm_layer_count <= 0) throw std::runtime_error("no KV-cache llm layer directories found");
    const LlmShape llm_shape = parse_llm_shape_from_layer0(model_dir + "/llm_kv/layers/layer0/penguinvl_llm_layer0.kv.ncnn.param");
    const int head_dim = llm_shape.head_dim;
    const int prompt_len = (int)prompt.input_ids.size();

    ncnn::Net embed;
    load_net(embed, model_dir + "/llm/embed.ncnn.param", model_dir + "/llm/embed.ncnn.bin", threads);
    ncnn::Net norm;
    load_net(norm, model_dir + "/llm/norm.ncnn.param", model_dir + "/llm/norm.ncnn.bin", threads);
    ncnn::Net lm_head;
    load_net(lm_head, model_dir + "/llm/lm_head.ncnn.param", model_dir + "/llm/lm_head.ncnn.bin", threads);

    std::vector<LayerCache> caches((size_t)llm_layer_count);
    int cache_base_len = prompt_len;
    const bool can_parallel_prefill = has_kv_prefill_models(model_dir) && prompt_len <= 512;

    auto forward_one_position = [&](int token_id, int position, int image_index) -> ncnn::Mat {
        ncnn::Mat hidden = image_index >= 0 ? make_image_hidden(image_embeds, image_index) : embed_one_token(embed, token_id);
        const ncnn::Mat rope_cos = make_text_rope_one_position(position, head_dim, 1000000.f, false);
        const ncnn::Mat rope_sin = make_text_rope_one_position(position, head_dim, 1000000.f, true);
        const int cache_visible_len = cache_base_len + (position - prompt_len) + 1;
        const ncnn::Mat mask = make_decode_mask(cache_visible_len);
        for (int i = 0; i < llm_layer_count; i++)
        {
            ncnn::Net layer;
            const std::string prefix = model_dir + "/llm_kv/layers/layer" + std::to_string(i) + "/penguinvl_llm_layer" + std::to_string(i) + ".kv";
            load_kv_layer_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
            hidden = run_kv_layer(layer, hidden, rope_cos, rope_sin, mask, caches[(size_t)i]);
        }
        return hidden;
    };

    ncnn::Mat hidden;
    if (can_parallel_prefill)
    {
        const int prefill_len = 512;
        cache_base_len = prefill_len;
        hidden = make_prompt_hidden_512(embed, prompt, image_embeds, prefill_len);
        const ncnn::Mat rope_cos = make_text_rope(prefill_len, head_dim, 1000000.f);
        const ncnn::Mat rope_sin = make_text_rope_sin(prefill_len, head_dim, 1000000.f);
        const ncnn::Mat mask = make_causal_mask(prefill_len);
        std::fprintf(stderr, "parallel kv prefill %d tokens in 512-token graph\n", prompt_len);
        for (int i = 0; i < llm_layer_count; i++)
        {
            ncnn::Net layer;
            const std::string prefix = model_dir + "/llm_kv_prefill/layers/layer" + std::to_string(i) + "/penguinvl_llm_layer" + std::to_string(i) + ".prefill";
            load_kv_layer_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
            hidden = run_kv_prefill_layer(layer, hidden, rope_cos, rope_sin, mask, caches[(size_t)i]);
            std::fprintf(stderr, "parallel kv prefill layer %d/%d\n", i + 1, llm_layer_count);
        }

        ncnn::Mat last_hidden(hidden.w);
        std::memcpy(last_hidden, hidden.row(prompt_len - 1), (size_t)hidden.w * sizeof(float));
        hidden = last_hidden;
        trim_all_caches_to_prompt(caches, prompt_len);
        cache_base_len = prompt_len;
    }
    else
    {
        for (int pos = 0; pos < prompt_len; pos++)
        {
            if (pos == 0 || (pos + 1) % 16 == 0 || pos + 1 == prompt_len)
                std::fprintf(stderr, "streamed kv prefill %d/%d\n", pos + 1, prompt_len);
            int image_index = -1;
            for (int i = 0; i < (int)prompt.image_positions.size(); i++)
            {
                if (prompt.image_positions[(size_t)i] == pos)
                {
                    image_index = i;
                    break;
                }
            }
            hidden = forward_one_position(prompt.input_ids[(size_t)pos], pos, image_index);
        }
    }

    std::vector<int> generated;
    for (int step = 0; step < max_new_tokens; step++)
    {
        const int pred = argmax(run_norm_lm_head(norm, lm_head, hidden));
        generated.push_back(pred);
        if (pred == 151645) break;
        hidden = forward_one_position(pred, (int)prompt.input_ids.size() + step, -1);
    }
    return generated;
}
