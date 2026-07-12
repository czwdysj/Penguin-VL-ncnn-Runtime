// 文件用途：声明 Penguin-VL ncnn 命令行参数结构和解析函数。
#pragma once

#include <string>

struct CliOptions
{
    // 用户输入：一张图片和一段自然语言 prompt。
    std::string image_path;
    std::string prompt;

    // 模型目录默认指向本地打包好的 ncnn 模型包。
    std::string model_dir = "models/ncnn/penguinvl_2b";

    int threads = 1;
    int max_new_tokens = 6;
};

void print_usage();
CliOptions parse_cli(int argc, char** argv);
