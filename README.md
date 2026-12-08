# 在 Windows 上运行 DeepSWE

将整个 `deepswe-wsl` 文件夹复制到任意 Windows 目录。在该目录打开 PowerShell，只需运行 `run-deepswe-wsl.ps1`。Python 执行程序、项目配置模块和 AISBench/Harbor 版本配置都随目录提供。

```powershell
.\run-deepswe-wsl.ps1 `
  -Dataset DeepSWE-mini `
  -ApiBase 'https://your-gateway.example/v1' `
  -Model 'your-model-id' `
  -Attempts 1 `
  -Concurrency 5 `
  -TimeoutMultiplier 1.0 `
  -LlmCallKwargs 'temperature=1, top_p=0.95, max_tokens=16384'
```

- `-Dataset` 接受 `DeepSWE` 或 `DeepSWE-mini`。已有题集时，可用 `-DatasetPath` 指向包含各题子目录的 Windows 或 WSL 路径。
- API 地址须能从题目容器访问。脚本从 `OPENAI_API_KEY` 读取密钥，未设置时会提示隐藏输入。服务无鉴权时加 `-NoAuth`。
- `-Distribution` 可以指定 WSL 发行版。`-WslUser` 可以指定具备 Docker 访问权限的 WSL 用户。加 `-PrepareOnly` 可下载并检查运行环境，不调用模型。
- Windows 结果默认写入当前目录的 `deepswe-results`，包含 `benchmark.log` 和 `summary.json`。完整题目产物保存在 `summary.json` 的 `wsl_artifacts` 所指目录。

运行前需要 x86_64 WSL 2，发行版内有 Python 3.10 或更新版本、Git、curl、tar，以及支持 Compose 和 Buildx 的 Linux Docker。首次运行会联网下载评测框架、题集、Agent 依赖和题目镜像，后续复用 WSL 缓存。模型通过填写的 API 服务访问。

`versions.env` 和 `lib/app/shared` 是本项目的运行时配置和共享模块快照，复制整个目录时请一并保留。
