// 文件用途：实现 Penguin-VL ncnn 视觉编码器和 projector 推理。
#include "runtime/vision_encoder.h"

#include <stdexcept>

#include "runtime/ncnn_utils.h"

ncnn::Mat run_vision(const std::string& model_dir, const ncnn::Mat& pixel_values, const ncnn::Mat& vision_rope_cos, const ncnn::Mat& vision_rope_sin, int threads)
{
    const int vision_layer_count = count_numbered_files(model_dir + "/vision_layers/layer", ".ncnn.param");
    if (vision_layer_count <= 0) throw std::runtime_error("no vision layer files found");

    // vision_embedding: patch flatten 输入 -> 初始视觉 hidden。
    ncnn::Net embedding;
    load_net(embedding, model_dir + "/vision_embedding.ncnn.param", model_dir + "/vision_embedding.ncnn.bin", threads);
    ncnn::Mat hidden = run_one(embedding, pixel_values);
    for (int i = 0; i < vision_layer_count; i++)
    {
        // 每个 vision layer 都显式输入 RoPE cos/sin，避免在 ncnn 图里保留动态位置逻辑。
        ncnn::Net layer;
        const std::string prefix = model_dir + "/vision_layers/layer" + std::to_string(i);
        load_net(layer, prefix + ".ncnn.param", prefix + ".ncnn.bin", threads);
        hidden = run_vision_layer(layer, hidden, vision_rope_cos, vision_rope_sin);
    }

    // vision_norm + projector: 视觉 hidden -> LLM hidden size 的 image embeddings。
    ncnn::Net norm;
    load_net(norm, model_dir + "/vision_norm.ncnn.param", model_dir + "/vision_norm.ncnn.bin", threads);
    ncnn::Mat vision_features = run_one(norm, hidden);

    ncnn::Net projector;
    load_net(projector, model_dir + "/projector.ncnn.param", model_dir + "/projector.ncnn.bin", threads);
    return run_one(projector, vision_features);
}
