// 文件用途：声明 Penguin-VL ncnn 命令行参数结构和解析函数。
#pragma once

#include <string>

struct CliOptions
{
    std::string image_path;
    std::string prompt;
    std::string model_dir = "models/ncnn/penguinvl_2b";
    int threads = 1;
    int max_new_tokens = 6;
};

void print_usage();
CliOptions parse_cli(int argc, char** argv);
