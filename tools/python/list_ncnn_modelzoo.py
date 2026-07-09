#!/usr/bin/env python3
"""文件用途：列出 ncnn_modelzoo 指定模型目录的文件链接，辅助下载 ncnn_llm 示例模型。"""

from __future__ import annotations

import argparse
import re
import urllib.parse
import urllib.request


BASE_URL = "https://mirrors.sdu.edu.cn/ncnn_modelzoo/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="List files in ncnn_modelzoo model directories.")
    parser.add_argument("models", nargs="+", help="Model directory names, such as qwen3_0.6b.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for model in args.models:
        url = urllib.parse.urljoin(BASE_URL, f"{model}/")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
        print(f"=== {model}")
        for href in re.findall(r'href="([^"]+)"', html):
            if href.startswith("?") or href in {"../", "/"}:
                continue
            print(urllib.parse.urljoin(url, href))


if __name__ == "__main__":
    main()
