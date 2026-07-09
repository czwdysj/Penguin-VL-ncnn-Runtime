#!/usr/bin/env python3
"""文件用途：从 ncnn_modelzoo 下载指定模型目录到本地 assets 结构。"""

from __future__ import annotations

import argparse
import re
import urllib.parse
import urllib.request
from pathlib import Path


BASE_URL = "https://mirrors.sdu.edu.cn/ncnn_modelzoo/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download one ncnn_modelzoo model directory.")
    parser.add_argument("model", help="Model directory name, such as qwen3_0.6b.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination model directory.")
    parser.add_argument("--fp16", action="store_true", help="Prefer fp16 files when both fp32/fp16 exist.")
    return parser.parse_args()


def list_files(model: str) -> list[str]:
    url = urllib.parse.urljoin(BASE_URL, f"{model}/")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    files = []
    for href in re.findall(r'href="([^"]+)"', html):
        if href.startswith("?") or href.startswith("/") or href.startswith("javascript:"):
            continue
        name = urllib.parse.unquote(href.rstrip("/").split("/")[-1])
        if not name or name in {model, "ncnn_modelzoo"}:
            continue
        if any(name.endswith(ext) for ext in (".json", ".txt", ".param", ".bin")):
            files.append(name)
    return sorted(set(files))


def select_files(files: list[str], fp16: bool) -> list[str]:
    if fp16:
        return [name for name in files if ".fp16." in name or not name.startswith(("qwen", "minicpm", "llama", "youtu"))]
    return [name for name in files if ".fp16." not in name and name != "model_fp16.json"]


def download(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        total = int(response.headers.get("content-length") or 0)
        out_tmp = out.with_suffix(out.suffix + ".tmp")
        done = 0
        with out_tmp.open("wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"{out.name}: {done / total * 100:5.1f}%", end="\r", flush=True)
        out_tmp.replace(out)
        if total:
            print(f"{out.name}: done{' ' * 20}")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = select_files(list_files(args.model), args.fp16)
    if not files:
        raise RuntimeError(f"No downloadable files found for {args.model}")

    base = urllib.parse.urljoin(BASE_URL, f"{args.model}/")
    for name in files:
        out = output_dir / name
        if out.exists() and out.stat().st_size > 0:
            print(f"skip existing {out}")
            continue
        print(f"download {name}")
        download(urllib.parse.urljoin(base, name), out)


if __name__ == "__main__":
    main()
