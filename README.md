# llm-benchkit

在 Linux 服务器上使用 AISBench 和 Harbor 评测大模型的推理性能、回答准确率和 Agent 任务完成能力。

```bash
git clone https://github.com/qianlingfeng1/llm-benchkit.git
cd llm-benchkit
python3 run-benchmark.py --help
```

在测评服务器的仓库目录下运行 `python3 run-benchmark.py`。Python 脚本、AISBench/Harbor 的锁定版本和共享配置都随仓库提供。测评请求、Agent 题目容器和测评产物都由当前登录的 Linux 服务器处理。

**Agent 模式需要 x86_64 Linux。性能和精度模式支持 x86_64 和 aarch64 Linux。** 三种模式都需要 Python 3.10 或更新版本、Git 和 curl。Agent 模式额外需要 tar，以及当前用户可调用的 Linux Docker、Compose 和 Buildx。首次运行会联网安装运行依赖，Agent 模式还会取得题集、Agent 离线包和题目镜像。后续复用 `${XDG_CACHE_HOME:-$HOME/.cache}/llm-benchkit`。

通过 `OPENAI_API_KEY` 环境变量提供模型密钥，或运行时通过终端隐藏输入。服务无鉴权时加 `--no-auth`。`--prepare-only` 只准备题集和运行配置，适合检查执行环境。

离线服务器可以用已安装 AISBench 的 Python 执行脚本，并加 `--use-current-runtime`，直接使用该环境中的运行库。Agent 模式还需要已安装 Harbor，并可用 `--agent-deps-path` 指定与题目镜像系统和架构匹配的离线包目录。运行摘要会标出使用的是当前 Python 环境。

## Agent 测评

DeepSWE 和 DeepSWE-mini 的正式题目使用 Debian 12 x86_64 容器。启动前可用 `uname -m` 查看**测评机**架构。脚本会在安装依赖、下载题集和启动测评前检查架构，指定本地题集或使用 `--prepare-only` 时也会检查。模型服务可以运行在 ARM64 昇腾服务器上，只要 x86_64 测评机上的题目容器能访问模型 API。

```bash
python3 run-benchmark.py --mode agent --dataset DeepSWE-mini \
  --api-base 'http://model-host:8000/v1' --model 'your-model-id' \
  --attempts 1 --concurrency 5 --timeout-multiplier 1.0 \
  --output-directory "$HOME/llm-benchkit-results"
```

- `--dataset` 支持 `DeepSWE` 和 `DeepSWE-mini`。复用已有题集时，用 `--dataset-path` 指向直接包含各题子目录的 Linux 路径。
- 模型 API 必须可从题目容器访问。模型和测评同机时，使用容器可访问的服务器地址。

## 性能测试

### GSM8K 定长压测

下面的命令使用极光原版的普通定长模式，输入 128K（131072 token），输出 1024 token，共 128 条请求，并发 32。示例假设服务无鉴权。

```bash
python3 run-benchmark.py --mode perf --dataset GSM8K \
  --tokenizer-path /data/tokenizer \
  --api-base 'http://model-host:8000/v1' --model 'your-model-id' --no-auth \
  --input-length 131072 --output-length 1024 --dataset-count 128 \
  --concurrency 32 --request-rate 0
```

- 仓库内置 [GSM8K 测试集](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl) 的 1319 条题目（[许可](shared/aisbench/perf/fixed/prefix_cache/raw/LICENSE)）。也可以用 `--dataset-path` 指定包含 `question` 的 JSONL 文件，或指定含 `GSM8K.jsonl` 或 `test.jsonl` 的目录，优先读取前者。
- 每条请求有放回地随机抽取一道题。用服务对应的 tokenizer 编码，不添加特殊 token，将同一道题的 token 序列重复并截到目标长度，解码后重新编码检查，长度有偏差时再校正一次。使用 AISBench 的 `gsm8k_gen_0_shot_cot_str_perf` 模板，仅发送题目。此模式不构造共享前缀，默认跳过预热。
- 默认输入和输出均为 2048 token，120 条请求，并发 60。默认使用流式 Chat，可加 `--api-type completion`。输出通过 `max_tokens`、`temperature=0` 和 `ignore_eos=True` 控制。服务需要支持 `ignore_eos`，上下文窗口需容纳输入、模板开销和输出。输入长度按加模板前的文本计算，实际收发 token 数以服务返回的 usage 为准。
- 相同题库、tokenizer、输入长度和条数会复用已生成的题目，调整输出长度或并发不会重新抽题。加 `--prepare-only` 可先检查结果目录下的 `runtime/gsm8k/test.jsonl` 和 `runtime/configs/models/llm_benchkit_api.py`。若本地 tokenizer 依赖自定义 Python 代码，确认来源可信后加 `--trust-remote-code`。

### GSM8K Prefix Cache 压测

在 GSM8K 性能命令上加 `--prefix-cache`。下面以 128K 输入、1024 输出、并发 32、2 组前缀、Prefill DP 为 4 的服务为例。压测端负责构造和发送请求，服务端需要已经启用前缀缓存。

```bash
python3 run-benchmark.py --mode perf --dataset GSM8K \
  --tokenizer-path /data/tokenizer \
  --api-base 'http://model-host:8000/v1' --model 'your-model-id' --no-auth \
  --input-length 131072 --output-length 1024 --dataset-count 128 \
  --concurrency 32 --request-rate 0 \
  --prefix-cache --repeat-rate 99.5% --prefix-num 2 --dp 4 --seed 1024
```

1. **前缀预热**会发送 2 × 4 = 8 条请求。每个前缀连续复制 4 次，以并发 4、不限速、输出 1 token 预热。请按实际 Prefill DP 设置 `--dp`，请求如何分配由服务端决定。
2. **正式压测**单独发送 128 条请求，轮流使用两个前缀。每条由 130416 个公共前缀 token、3 个分别解码的随机 token 和 653 个 GSM8K 后缀 token 拼成。拼接后重新分词、Chat 模板、缓存块对齐和实际路由都可能影响结果。99.5% 是构造比例，实测命中率要看计数器。

| 参数 | 与极光原版一致的行为 |
|---|---|
| `--prefix-cache` | 开启共享前缀，也可写成 `--dataset_type prefix_cache`。普通 GSM8K 压测默认关闭。 |
| `--repeat-rate` | 默认为 90%，可写 `90%`、`90` 或 `0.9`。定长前缀向下取整。低于 100% 时至少为分隔符预留 3 个 token，否则原版拼接算法可能超出目标长度。100%（`1`）时直接循环预热数据，无分隔符和后缀。 |
| `--prefix-num`、`--dp` | 默认各为 1。前者指定不重复抽取的前缀题数，后者控制预热的复制次数和并发。 |
| `--prefix-test`、`--no-prefix-test` | 默认先预热并采集命中率。关闭后只跑正式压测，仍然构造共享前缀，跳过命中率采集。`--warmup` 独立控制 AISBench 内置预热，默认关闭。 |
| `--seed` | 默认或 0 会随机选取正整数，实际值写入 `summary.json`。它控制分隔 token、后缀抽样和变长采样，前缀题号另按历史记录抽取。 |
| `--prefix-session` | 同一模型、API 和题库默认跨轮次记录已选题号。换会话名可开始新一轮抽题，不会清空服务端 KV 缓存。 |
| `--length-min`、`--length-max` | 成对指定时按整数均匀分布生成变长输入。与 `--length-mean`、`--length-std` 同时使用时，对高斯采样结果做上下限裁剪。变长模式用最长公共前缀预热。 |
| `--pod-info` | 默认读取 API 主机的 `/metrics`。PD 分离时指定实际 Prefill 指标端点，例如 `--pod-info 'p1:8000,p2:8000'`。指标请求不携带模型 API 密钥。 |
| `--npu-num` | 用于计算单卡吞吐，默认 1。按实际部署总卡数填写。 |

加 `--prepare-only` 可离线检查已安装环境下的两套数据和配置，不发送模型或指标请求，也不占用新的前缀题号。预热数据在 `runtime/prefix_warmup/gsm8k/test.jsonl`，正式数据和本轮前缀题号在 `runtime/gsm8k/test.jsonl` 和 `runtime/gsm8k/prefix_ids.json`。前缀模式每轮重新构造数据。

正式压测的性能保存在 `summary.json` 的 `metrics`，预热结果单独保存在 `prefix_warmup` 和 `runtime/prefix_warmup/`。预热请求失败或条数不完整时会停止并返回非零退出码。`aisbench_result.csv` 按执行顺序记录每个阶段，`prefix_cache_metrics.json` 的 `prefix_cache_metrics` 对应正式压测。两个兼容报表沿用原版的缺失值标记 `9999` 和 `99999`，例如单 token 预热不产生 TPOT。核实指标时请查看对应阶段的 AISBench 原始 JSON 和 CSV。

每个阶段前后分别读取各 POD 的 HBM 和 external 查询、命中累计 token 数。对所有有效 POD 的各 engine 先求增量再汇总，`hbm_hit_rate` 和 `external_hit_rate` 分别为该层命中增量除以查询增量。缺少任一计数器或 engine 集合不一致的 POD 会列入日志的 `Skipped PODs`。若没有有效 POD，命中率结果为空，不能按 0% 解读。

### 其他性能数据集

```bash
python3 run-benchmark.py --mode perf --dataset Custom \
  --dataset-path /data/requests.jsonl --tokenizer-path /data/tokenizer \
  --api-base 'http://model-host:8000/v1' --model 'your-model-id' \
  --concurrency 60 --request-rate 0 --output-length 2048
```

- `Custom` 支持 JSONL 和 CSV，例如 `{"question":"请介绍这个主题","max_out_len":128}`。题目可用 `max_out_len` 或 `max_tokens` 指定本次请求的输出长度。
- `Fixed` 使用 tokenizer 生成等长输入，默认输入 2048 token、输出 2048 token、120 条请求。等长模式默认发送 `ignore_eos=True`。
- `TextVQA` 使用题目 JSONL 和同目录的 annotations 文件。题目中的 `image` 使用当前 Linux 服务器可读的绝对路径。
- 性能测试需要 `--tokenizer-path`。`--request-rate 0` 表示不限速。待测 API 需支持 OpenAI 兼容的流式响应和 token usage。文本场景可以选择 `--api-type completion`。

## 精度测试

```bash
python3 run-benchmark.py --mode acc --dataset GSM8K \
  --dataset-path /data/gsm8k \
  --api-base 'http://model-host:8000/v1' --model 'your-model-id' --concurrency 8
```

- 支持 `GSM8K`、`GPQA`、`AIME2025`、`AIME2026`、`LiveCodeBench`、`TextVQA`、`MMMU`、`MMMU-Pro` 和 `Custom`。用 `--dataset-path` 指定 Linux 上已有的文件或目录。GSM8K 目录包含 `train.jsonl` 和 `test.jsonl`。
- `Custom` 使用带 `question`、`answer` 和 `max_out_len` 的 JSONL 或 CSV。默认使用全量题集，可用 `--dataset-count` 限制条数，或用 `--llm-call-kwargs` 调整生成参数。

## 结果位置

每次运行的结果保存在 `--output-directory` 下的独立目录，默认父目录为当前 Linux 目录下的 `llm-benchkit-results`。运行时会打印结果目录的绝对路径。

- `summary.json` 保存本次状态、运行参数及汇总指标，`benchmark.log` 保存实际测评日志。
- `runtime/aisbench/` 保存 AISBench 原始产物和 Agent 的 Harbor 逐题结果。精度和性能模式在取得成绩文件后还会写出 `aisbench-results.zip`。
- `--prepare-only` 写出配置和状态为 `prepared` 的 `summary.json`。实际测评不完整时，脚本返回非零退出码。
