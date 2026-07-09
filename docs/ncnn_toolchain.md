# ncnn 工具链

文件用途：记录当前项目使用的 ncnn/pnnx 安装方式、工具路径和验证命令。

本文档记录当前项目使用的 ncnn 和 pnnx 工具链。

## 环境

- WSL 发行版：`Ubuntu-24.04`
- 工作区：`/home/czw1/ncnn_learn/Penguin-VL-ncnn`
- ncnn release：`20260526`
- pnnx Python 包：`pnnx==20260526`
- ncnn Python binding：`ncnn==1.0.20260526`

## 为什么使用预编译 ncnn

在当前 WSL 环境里，从源码完整编译 ncnn 多次导致 WSL 服务返回 `Wsl/Service/E_UNEXPECTED`。该 WSL 实例可用内存约 7.6 GiB，而 ncnn x86 完整构建会生成并编译大量源码文件。

当前移植阶段最需要的是：

- `pnnx`：把 TorchScript 模型转换成 pnnx/ncnn 图。
- `ncnnoptimize`：检查并优化 ncnn param/bin。
- `ncnn2mem`：后续把模型打包进 C++ 内存数组时使用。

为了保证流程稳定，当前项目采用：

- PyPI 安装的 `pnnx`
- 官方 Ubuntu 24.04 预编译 ncnn release 包
- PyPI 安装的 `ncnn` Python binding，用于小模块运行验证

## 安装命令

安装 Python 依赖：

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
pip install pnnx==20260526
pip install ncnn==1.0.20260526
```

下载并解压官方 ncnn Ubuntu 24.04 包：

```bash
mkdir -p /home/czw1/ncnn_learn/downloads
cd /home/czw1/ncnn_learn/downloads
curl -L --fail --retry 5 --retry-delay 5 \
  -o ncnn-20260526-ubuntu-2404.zip \
  https://github.com/Tencent/ncnn/releases/download/20260526/ncnn-20260526-ubuntu-2404.zip

cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile
zip_path = Path('/home/czw1/ncnn_learn/downloads/ncnn-20260526-ubuntu-2404.zip')
with ZipFile(zip_path) as z:
    z.extractall('third_party')
PY
chmod +x third_party/ncnn-20260526-ubuntu-2404/bin/*
```

`downloads/` 和 `third_party/ncnn-*` 都是本地依赖产物，不提交到 git。

## 工具路径

```text
pnnx:
/home/czw1/ncnn_learn/Penguin-VL-ncnn/.venv/bin/pnnx

ncnnoptimize:
/home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn-20260526-ubuntu-2404/bin/ncnnoptimize

ncnn2mem:
/home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn-20260526-ubuntu-2404/bin/ncnn2mem

ncnn headers:
/home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn-20260526-ubuntu-2404/include

ncnn static library:
/home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn-20260526-ubuntu-2404/lib/libncnn.a

pkg-config file:
/home/czw1/ncnn_learn/Penguin-VL-ncnn/third_party/ncnn-20260526-ubuntu-2404/lib/pkgconfig/ncnn.pc
```

## 验证命令

```bash
cd /home/czw1/ncnn_learn/Penguin-VL-ncnn
source .venv/bin/activate
pnnx
third_party/ncnn-20260526-ubuntu-2404/bin/ncnnoptimize
third_party/ncnn-20260526-ubuntu-2404/bin/ncnn2mem
python -c "import ncnn; print(ncnn)"
```

如果以上命令能正常输出帮助信息或模块路径，说明工具链可用。
