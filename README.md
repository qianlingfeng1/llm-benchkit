# 在 Windows 上运行 AISBench 测评

将整个 `deepswe-wsl` 文件夹复制到任意 Windows 目录。在该目录打开 PowerShell，只需运行 `run-deepswe-wsl.ps1`。Python 执行程序、项目配置模块和 AISBench/Harbor 版本配置都随目录提供。

## Agent 测评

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

## 性能测试

```powershell
.\run-deepswe-wsl.ps1 -Mode Perf -Dataset Custom -DatasetPath .\requests.jsonl `
  -ApiBase 'https://your-gateway.example/v1' -Model 'your-model-id' `
  -TokenizerPath .\tokenizer -Concurrency 60 -RequestRate 0 -OutputLength 2048
```

- `Custom` 支持 AISBench 的 JSONL 和 CSV。例如 JSONL 中的一行可以是 `{"question":"请介绍这个主题","max_out_len":128}`。原生题目字段 `max_out_len` 或 `max_tokens` 可指定该请求的输出长度。`-DatasetCount` 留空时使用完整文件。
- `Fixed` 使用 `-TokenizerPath` 指定本地 Hugging Face tokenizer，生成由 `-InputLength`、`-OutputLength` 和 `-DatasetCount` 定义的等长合成请求，默认分别为 2048、2048 和 120。输入长度按提示词文本计算，请求层 chat 模板可能额外增加 token。等长模式默认发送 `ignore_eos=True`，推理服务需支持该参数。
- `TextVQA` 使用 AISBench 的 TextVQA 题集和流式 Chat 接口。`-DatasetPath` 指向题目 JSONL（例如 `textvqa_val.jsonl`），同目录提供 `textvqa_val_annotations.json`。题目中 `image` 填 WSL 可读的绝对图片路径，客户端会将本地图片编码后发送。
- 性能测试都需要 `-TokenizerPath`，AISBench 汇总指标时会加载 tokenizer。`-RequestRate 0` 表示不限速。默认 `-ApiType Chat`，文本性能还可选择 `Completion`。待测 API 需返回 OpenAI 兼容的流式响应和 token usage。

## 精度测试

```powershell
.\run-deepswe-wsl.ps1 -Mode Acc -Dataset GSM8K -DatasetPath .\datasets\gsm8k `
  -ApiBase 'https://your-gateway.example/v1' -Model 'your-model-id' -Concurrency 8
```

- `GPQA`、`AIME2025`、`AIME2026`、`GSM8K`、`LiveCodeBench`、`TextVQA`、`MMMU` 和 `MMMU-Pro` 使用原项目对应的 AISBench 题集配置。通过 `-DatasetPath` 指定已有的原生数据文件或目录。例如 GSM8K 目录包含 `train.jsonl` 和 `test.jsonl`，MMMU-Pro 的路径指向 `MMMU_Pro_10c.tsv`。
- `Custom` 使用带 `question`、`answer` 和 `max_out_len` 字段的 JSONL 或 CSV，采用 AISBench 自定义题集评分。`-DatasetCount` 留空时使用全量题集。可用 `-LlmCallKwargs` 覆盖 `temperature`、`top_p` 等参数。

性能和精度模式使用 WSL 内的 AISBench 直接请求模型服务。Windows 输出目录包含 `benchmark.log`、带原生指标的 `summary.json` 和 `aisbench-results.zip`。性能压缩包包含原始吞吐、延迟和逐请求结果，精度压缩包包含评分及预测明细，具体内容取决于题集和执行结果。

运行前需要 x86_64 WSL 2，发行版内有 Python 3.10 或更新版本、Git 和 curl。Agent 模式还需要 tar，以及支持 Compose 和 Buildx 的 Linux Docker。首次运行会联网安装运行依赖，Agent 模式还会下载题集、离线包和题目镜像，后续复用 WSL 缓存。性能和精度模式可用 `-PrepareOnly` 检查并生成配置，无需请求模型。

`versions.env` 和 `lib/app/shared` 是本项目的运行时配置和共享模块快照，复制整个目录时请一并保留。
