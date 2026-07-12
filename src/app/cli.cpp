// 文件用途：实现 Penguin-VL ncnn 命令行参数解析。
#include "cli.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

void print_usage()
{
    std::fprintf(stderr,
                 "usage: penguinvl --image <image_path> --prompt <text> [--model <model_dir>] [--threads <n>] [--max-new-tokens <n>]\n"
                 "\n"
                 "example:\n"
                 "  ./penguinvl --image assets/ncnn_icon.png --prompt \"描述这个图片\"\n");
}

CliOptions parse_cli(int argc, char** argv)
{
    CliOptions opt;
    for (int i = 1; i < argc; i++)
    {
        const std::string arg = argv[i];
        // 所有带值参数都通过这个 helper 统一检查，避免漏报缺少参数值。
        auto require_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };

        if (arg == "--image")
            opt.image_path = require_value("--image");
        else if (arg == "--prompt")
            opt.prompt = require_value("--prompt");
        else if (arg == "--model")
            opt.model_dir = require_value("--model");
        else if (arg == "--threads")
            opt.threads = std::atoi(require_value("--threads").c_str());
        else if (arg == "--max-new-tokens")
            opt.max_new_tokens = std::atoi(require_value("--max-new-tokens").c_str());
        else if (arg == "--help" || arg == "-h")
        {
            print_usage();
            std::exit(0);
        }
        else
            throw std::runtime_error("unknown argument: " + arg);
    }

    // 入口层只做参数合法性检查，模型文件是否存在交给 runtime 报更具体的错误。
    if (opt.image_path.empty()) throw std::runtime_error("--image is required");
    if (opt.prompt.empty()) throw std::runtime_error("--prompt is required");
    if (opt.threads <= 0) throw std::runtime_error("--threads must be positive");
    if (opt.max_new_tokens <= 0) throw std::runtime_error("--max-new-tokens must be positive");
    return opt;
}
