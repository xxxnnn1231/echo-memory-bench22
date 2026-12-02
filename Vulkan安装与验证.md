# 配套 Vulkan 服务的安装与验证

这是 Bench 2.2 独立记忆系统的轻量发行。ZIP 内有运行代码、依赖版本及校验值；模型、推理后端和 NumPy 安装文件由操作者备好。唯一模型是 **Qwen3-Embedding-4B-Q4_K_M**。它生成 1024 维向量，不负责聊天；不要下载 Qwen3-4B-Instruct，也不需要 BGE、模型 API 或供应商密钥。

**1．在可联网的准备机下载三个文件：模型、对应后端及对应的 NumPy wheel。** 打开下面的链接，文件保留原名，放进同一目录。模型是 2,496,703,776 字节；后端按**最终运行机器**选一个。

- [千问官方 GGUF，固定修订](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/f4602530db1d980e16da9d7d3a70294cf5c190be/Qwen3-Embedding-4B-Q4_K_M.gguf)，SHA-256：`2b0cf8f17b4c723c27303015383c27ec4bf2d8314bb677d05e920dd70bb0f16b`。
- [Windows x64 后端](https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-win-vulkan-x64.zip) 或 [Linux x64 后端](https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-ubuntu-vulkan-x64.tar.gz)。保留压缩包，不要自行解压。后端包和其内每个文件的散列见 `model_service/native-backends.json`。

**NumPy 按运行平台只选一个，保留 wheel 原名。**

- [Linux x86_64（glibc） · NumPy 2.2.6 / CPython 3.12](https://files.pythonhosted.org/packages/8c/3d/1e1db36cfd41f895d266b103df00ca5b3cbe965184df824dec5c08c6b803/numpy-2.2.6-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl)，SHA-256：`fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249`。
- [Windows x64 · NumPy 2.2.6 / CPython 3.12](https://files.pythonhosted.org/packages/36/fa/8c9210162ca1b88529ab76b41ba02d433fd54fecaf6feb70ef9f124683f1/numpy-2.2.6-cp312-cp312-win_amd64.whl)，SHA-256：`c1f9540be57940698ed329904db803cf7a402f3fc200bfe599334c9bd84a40b2`。

把本 ZIP 和这三个文件带到模型主机。评测机分开部署时，评测进程也需用对应平台的 wheel 离线安装。进入解压后含 `bench.py` 的目录。需要 64 位 CPython 3.12、x64 Windows 或 Linux，以及可用的 Vulkan 驱动。原始下载和持久缓存若在同一卷，建议预留 6 GB。评测过程可以断开公网；干净检出若没有预置资产，本包不会临时联网下载，也不会退回无向量模式。正式使用前请与网关操作者安排资产预置。

**2．建空环境，安装并校验。** 路径是示例，请换成自己机器的下载和持久缓存目录。模型服务的账户必须能读取缓存。

Windows PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --only-binary=:all: --require-hashes --find-links 'D:\echo-assets\downloads' -r requirements.lock
$env:ECHO_READER_HOME = 'D:\echo-assets\cache'
.\.venv\Scripts\python.exe model_service\prepare_assets.py --assets 'D:\echo-assets\downloads' --cache $env:ECHO_READER_HOME
.\.venv\Scripts\python.exe bench.py prepare
.\.venv\Scripts\python.exe bench.py serve --port 18781
```

Linux：

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --only-binary=:all: --require-hashes --find-links "$HOME/echo-assets/downloads" -r requirements.lock
export ECHO_READER_HOME="$HOME/echo-assets/cache"
.venv/bin/python model_service/prepare_assets.py --assets "$HOME/echo-assets/downloads" --cache "$ECHO_READER_HOME"
.venv/bin/python bench.py prepare
.venv/bin/python bench.py serve --port 18781
```

`prepare_assets.py` 读取两个本地文件，在独立缓存里安装，核对模型、后端压缩包和解压文件的 SHA-256。以后重启模型服务时，把 `ECHO_READER_HOME` 指回同一处即可。看到 SHA-256 不符时，核对模型名称、量化规格和文件大小，请勿跳过校验。

**3．确认网关看到了写入和查询。** 保持模型服务运行。若模型与网关在同一网络命名空间，网关操作者在**启动网关之前**配置 `BENCH22_LOCAL_URL=http://127.0.0.1:18781/v1`；如果分机或分容器，由操作者提供从网关可达的本地服务连接。在评测进程中设置 `BENCH22_HOME` 为主办方的 `benchmark-2.2` 目录，`OPENAI_BASE_URL` 为**计量网关**的地址；不要把它设成 18781 的模型服务。

在已建好的虚拟环境中运行 `python bench.py check --run echo-preflight-01`。必须看到 `Qwen3-Embedding-4B-Q4_K_M: ingest, retrieve verified through the metering gateway`，且网关账本两种 phase 都有记录。模型名称、维数、token 用量或任一阶段不符时先处理报错。`/health` 只说明服务启动，不能代替这项测试。

**4．运行公开 Dev。** 网关和两处真实账本就绪后，使用 `python bench.py evaluate --split dev --run echo-dev-01`。正式答题和判分由评测端提供，入口为 `echo-memory-comp-single-encoder`。账本路径与隔离约定见《离线安装与评测.md》。

评测令牌只在主办方评测进程；记忆工作进程和模型主机不需要该令牌。`bench.py check` 同时检查真实模型两阶段返回；使用独立的预检编号即可与正式运行分开核账。


Linux 后端的共享库在原始发布包中有版本别名。预置工具会从固定后端归档读取这些别名指向的文件，逐一核对清单中的 SHA-256，并把同等内容安装为普通文件。请使用同平台的完整官方归档；不能用单独的 `llama-server` 替代。运行账户还需要能执行缓存中的 `backend/llama-server`，并且能够使用本机的 Vulkan 驱动。
