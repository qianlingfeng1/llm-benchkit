"""
AISBench 配置文件模板
用于生成 vllm_api_stream_chat.py 配置
"""

import ast
import json
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from app.shared.terminal_proxy import (
    LITELLM_API_BASE_PLACEHOLDER,
    LITELLM_HOST_PLACEHOLDER,
)

TERMINAL_REASONING_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
DEFAULT_TERMINAL_REASONING_EFFORT = "xhigh"
DEFAULT_TERMINAL_LLM_CALL_KWARGS = "temperature=1, top_p=0.95, max_tokens=8192"
# DeepSWE 上游配置历史默认 max_tokens=16384（长周期任务需要更大的输出预算），
# 保留 temperature/top_p 与 Terminal 一致，用户可在表单中覆盖。
DEFAULT_DEEPSWE_LLM_CALL_KWARGS = "temperature=1, top_p=0.95, max_tokens=16384"
# Harbor Agent 家族支持的 Agent 集合；DeepSWE 首版仅开放官方默认的 mini-swe-agent。
DEEPSWE_AGENT_NAMES = frozenset({"mini-swe-agent"})
# SWE-Bench Harbor 版默认 LLM 参数与 DeepSWE 对齐（软件工程任务需要更大的输出预算）。
DEFAULT_SWEBENCH_LLM_CALL_KWARGS = "temperature=1, top_p=0.95, max_tokens=16384"
# Harbor Agent 家族支持的 Agent 集合；SWE-Bench 首版仅开放 mini-swe-agent（已实测）。
SWEBENCH_AGENT_NAMES = frozenset({"mini-swe-agent"})
# Harbor Agent 家族的 litellm 重试预算（agent 默认统一 8 次）：
# - mini-swe-agent：平铺 model_kwargs.num_retries → litellm completion
# - terminus-2：构造参数 llm_call_kwargs dict → **展开进 litellm completion
# - claude-code：CLI 自身客户端走 Anthropic SDK，经 CLAUDE_CODE_MAX_RETRIES
#   环境变量注入（原内置默认 10，统一收敛到 8）
# litellm 默认 2 次，中转站长流式会话偶发断连时 2 次扛不住会杀死 trial
# （2026-09-28 DeepSWE 外部服务实测 4/8 trial 死于 Connection error）。
DEFAULT_AGENT_LLM_NUM_RETRIES = 8


def normalize_terminalbench_reasoning_effort(value: object) -> str:
    """Normalize the user-selected Claude Code effort level.

    The option set mirrors Harbor's ClaudeCodeOptions reasoning_effort literal.
    The model is user-configured and each model family accepts a different
    subset (e.g. DeepSeek V4.1 rejects ``medium``; Qwen3.8 legacy templates
    reject ``high``/``max``), so the platform deliberately does not validate
    against the selected backend — unknown or legacy values fall back to the
    cross-model default instead of failing config generation.
    """
    normalized = str(value or "").strip().lower()
    return normalized if normalized in TERMINAL_REASONING_EFFORTS else DEFAULT_TERMINAL_REASONING_EFFORT


VLLM_API_STREAM_CHAT_TEMPLATE = """from ais_bench.benchmark.models import VLLMCustomAPIChatStream

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="vllm-api-stream-chat",
        path="{path}",
        model="{model}",
        request_rate={request_rate},
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="{host_ip}",
        host_port={host_port},
        url="",
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code=True,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True
        )
    )
]
"""

VLLM_API_STREAM_CHAT_ACC_TEMPLATE = """from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="vllm-api-stream-chat",
        path="{path}",
        model="{model}",
        request_rate=0,
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="{host_ip}",
        host_port={host_port},
        url="",
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code={trust_remote_code},
        generation_kwargs=dict(
{generation_kwargs}
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
"""

VLLM_API_STREAM_CHAT_TEXTVQA_PERF_TEMPLATE = """from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="vllm-api-stream-chat",
        path="{path}",
        model="{model}",
        request_rate={request_rate},
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="{host_ip}",
        host_port={host_port},
        url="",
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code=True,
        generation_kwargs=dict(
{generation_kwargs}
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
"""

DEFAULT_ACC_GENERATION_KWARGS = """temperature=0.6,  # 后处理参数配置
top_p=0.95"""


def _extract_nested_dicts(s: str) -> tuple[str, list[str]]:
    """Extract nested dict literals {...} from *s*, replacing them with placeholders.

    Only balanced brace pairs are extracted; unbalanced braces are left untouched.
    Returns (modified_text, list_of_extracted_dict_literals_in_order).
    """
    result = s
    extracted: list[str] = []
    idx = 0
    while True:
        start = result.find("{")
        if start == -1:
            break
        # Find the matching closing brace by tracking brace depth
        depth = 0
        end = start
        for i in range(start, len(result)):
            if result[i] == "{":
                depth += 1
            elif result[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if depth != 0:
            # Unbalanced braces — stop trying to extract
            break
        dict_literal = result[start : end + 1]
        placeholder = f"__NESTED_DICT_{idx}__"
        extracted.append(dict_literal)
        result = result[:start] + placeholder + result[end + 1 :]
        idx += 1
    return result, extracted


def normalize_generation_kwargs_text(raw_text: str) -> str:
    text = str(raw_text or "").strip()

    if text.startswith("dict(") and text.endswith(")"):
        text = text[5:-1].strip()
    elif text.startswith("{") and text.endswith("}"):
        text = text[1:-1].strip()

    # Protect nested dict literals {...} so the regex does not corrupt them.
    # e.g. chat_template_kwargs={"enable_thinking": True} must keep the inner
    # dict intact rather than converting "enable_thinking": True → enable_thinking=True
    text, nested_dicts = _extract_nested_dicts(text)

    # 兼容 JSON 风格输入： "temperature": 0.6, "top_p": 0.95
    text = re.sub(
        r'(^|[,\n]\s*)["\']?([A-Za-z_][A-Za-z0-9_]*)["\']?\s*:\s*',
        r'\1\2=',
        text,
    )

    # Restore nested dict literals from placeholders
    for idx, dict_literal in enumerate(nested_dicts):
        placeholder = f"__NESTED_DICT_{idx}__"
        text = text.replace(placeholder, dict_literal)

    lines: List[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.rstrip()
        if stripped.strip():
            lines.append(stripped)

    return "\n".join(f"            {line}" for line in lines)


def generate_config(
    path: str,
    model: str,
    request_rate: int | float,
    host_ip: str,
    host_port: int,
    max_out_len: int,
    batch_size: int,
) -> str:
    return VLLM_API_STREAM_CHAT_TEMPLATE.format(
        path=path,
        model=model,
        request_rate=request_rate,
        host_ip=host_ip,
        host_port=host_port,
        max_out_len=max_out_len,
        batch_size=batch_size,
    )


# ── 外部官方多模态 API（OpenAI 兼容）的自定义模型类 ──────────────────────────
# 该类必须落在真实可导入的模块文件里（由 prepare_config_cmd 随外部配置一起
# 写入 ais_bench 安装目录），不能直接定义在模型配置文件内：
#
# 1. mmengine Config.fromfile 依据文件内容判定加载模式（_is_lazy_import）：
#    配置文件里出现任何非内置模块的 import 即进入 lazy 模式，lazy 模式用
#    LazyAttr 替换导入对象，"class X(基类)" 形式的类定义会直接 RuntimeError
#    （run bfa1b639 的失败根因）。类定义只能放在真实模块里。
# 2. ais_bench 每次运行前会 dump → reload 配置（config_manager.
#    _dump_and_reload_config：recur_convert_config_type 先把 type 转成
#    "module.Class" 点分字符串再落盘重载）。配置文件内定义的类 __module__
#    为 __main__，reload 后无法定位；真实模块的点分路径可被 MODELS.build
#    解析（mmengine Registry 支持完整模块路径查找）。
#
# 全链路已在 ais_bench 容器内验证：fromfile 加载 → dump → reload →
# build_model_from_cfg 实例化 VLLMExternalVLChat（get_request_body 为协程）。
# 模块内容静态（不含运行参数），写入幂等。
EXTERNAL_VL_CHAT_MODULE_IMPORT_PATH = "ais_bench.benchmark.models.api_models.vllm_external_vl_chat"
EXTERNAL_VL_CHAT_MODULE_REL_PATH = "benchmark/models/api_models/vllm_external_vl_chat.py"
EXTRACT_NON_REASONING_CONTENT_TYPE_PATH = (
    "ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content"
)

EXTERNAL_VL_CHAT_MODULE_SOURCE = '''import urllib.parse

from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import VLLMCustomAPIChat


def _file_urls_to_base64(input_data):
    """Convert file:// image URLs to inline base64 data URLs.

    Public multimodal APIs (GLM-4.5V / Qwen-VL-Max / GPT-4o class) only accept
    data: or https: image URLs, while ais_bench multimodal datasets emit
    local file paths (dump_image). The conversion happens client-side right
    before the request body is built, so no ais_bench source change is needed.

    Defensive by design: unknown message shapes are skipped, so an ais_bench
    upgrade that changes the prompt structure degrades to passthrough (the
    upstream API then rejects the file:// URL with a clear error) instead of
    crashing the run.
    """
    import base64
    import os

    if not isinstance(input_data, list):
        return
    for item in input_data:
        if not isinstance(item, dict):
            continue
        content = item.get("prompt")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            if not isinstance(image_url, dict):
                continue
            url = image_url.get("url")
            if not isinstance(url, str) or not url.startswith("file://"):
                continue
            local_path = url[len("file://"):]
            with open(local_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            ext = os.path.splitext(local_path)[1].lstrip(".").lower()
            mime = "image/png" if ext == "png" else "image/jpeg"
            image_url["url"] = "data:" + mime + ";base64," + encoded


class VLLMExternalVLChat(VLLMCustomAPIChat):
    """OpenAI-compatible chat against an external official multimodal API."""

    def _get_url(self) -> str:
        # 官方 API 的 base 形如 https://open.bigmodel.cn/api/paas/v4（端点
        # = base + /chat/completions）。父类的 _get_url 固定拼
        # urljoin(base_url, "v1/chat/completions")，而 _get_base_url 会给
        # base 补尾部斜杠，最终得到 .../v4/v1/chat/completions（404）。
        # 这里改为相对拼接 chat/completions：对 .../v4 与 .../v1 风格的
        # base 都得到正确的 .../<ver>/chat/completions。
        return urllib.parse.urljoin(self.base_url, "chat/completions")

    async def get_request_body(self, input, max_out_len, output, **args):
        _file_urls_to_base64(input)
        return await super().get_request_body(input, max_out_len, output, **args)
'''


# 该配置刻意不包含任何 import（见上）：纯数据 + 点分字符串 type 走普通
# exec 模式，加载 / dump / reload 全链路兼容。
VLLM_API_STREAM_CHAT_ACC_EXTERNAL_TEMPLATE = '''models = [
    dict(
        attr="service",
        type={type_repr},
        abbr="vllm-api-stream-chat",
        path="",
        model={model_repr},
        request_rate=0,
        use_timestamp=False,
        retry=2,
        api_key={api_key_repr},
        host_ip="localhost",
        host_port=8080,
        url={api_base_repr},
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code={trust_remote_code},
        generation_kwargs=dict(
{generation_kwargs}
        ),
        pred_postprocessor=dict(type={postprocessor_repr})
    )
]
'''


def generate_acc_external_config(
    *,
    model: str,
    api_base: str,
    api_key: str,
    max_out_len: int,
    batch_size: int,
    trust_remote_code: bool,
    generation_kwargs_text: str,
) -> str:
    """External official multimodal API (OpenAI-compatible) acc model config.

    生成纯数据配置（无 import）：type / pred_postprocessor 用点分字符串
    指向 EXTERNAL_VL_CHAT_MODULE_SOURCE 写入的真实模块；url/api_key/model
    用 json.dumps 字面量内嵌，任意残留特殊字符都留在 Python 字符串内；
    file:// 图片由该模块里的包装类客户端转 base64。

    调用方必须同时通过 prepare_config_cmd 把 EXTERNAL_VL_CHAT_MODULE_SOURCE
    写到 work_dir 下 EXTERNAL_VL_CHAT_MODULE_REL_PATH，否则模型类无法定位。
    """
    return VLLM_API_STREAM_CHAT_ACC_EXTERNAL_TEMPLATE.format(
        type_repr=json.dumps(f"{EXTERNAL_VL_CHAT_MODULE_IMPORT_PATH}.VLLMExternalVLChat"),
        postprocessor_repr=json.dumps(EXTRACT_NON_REASONING_CONTENT_TYPE_PATH),
        model_repr=json.dumps(str(model)),
        api_base_repr=json.dumps(str(api_base)),
        api_key_repr=json.dumps(str(api_key)),
        max_out_len=max_out_len,
        batch_size=batch_size,
        trust_remote_code="True" if trust_remote_code else "False",
        generation_kwargs=normalize_generation_kwargs_text(generation_kwargs_text),
    )


def generate_acc_config(
    path: str,
    model: str,
    host_ip: str,
    host_port: int,
    max_out_len: int,
    batch_size: int,
    trust_remote_code: bool,
    generation_kwargs_text: str,
) -> str:
    return VLLM_API_STREAM_CHAT_ACC_TEMPLATE.format(
        path=path,
        model=model,
        host_ip=host_ip,
        host_port=host_port,
        max_out_len=max_out_len,
        batch_size=batch_size,
        trust_remote_code="True" if trust_remote_code else "False",
        generation_kwargs=normalize_generation_kwargs_text(generation_kwargs_text),
    )


def generate_textvqa_perf_config(
    path: str,
    model: str,
    request_rate: int | float,
    host_ip: str,
    host_port: int,
    max_out_len: int,
    batch_size: int,
    generation_kwargs_text: str,
) -> str:
    return VLLM_API_STREAM_CHAT_TEXTVQA_PERF_TEMPLATE.format(
        path=path,
        model=model,
        request_rate=request_rate,
        host_ip=host_ip,
        host_port=host_port,
        max_out_len=max_out_len,
        batch_size=batch_size,
        generation_kwargs=normalize_generation_kwargs_text(generation_kwargs_text),
    )

MINDIE_API_STREAM_CHAT_TEMPLATE = """from ais_bench.benchmark.models import VLLMCustomAPIChatStream

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="vllm-api-stream-chat",
        path="{path}",
        model="{model}",
        request_rate={request_rate},
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="{host_ip}",
        host_port={host_port},
        url="",
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code=True,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True
        )
    )
]
"""

MINDIE_API_STREAM_CHAT_ACC_TEMPLATE = """from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="vllm-api-stream-chat",
        path="{path}",
        model="{model}",
        request_rate=0,
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="{host_ip}",
        host_port={host_port},
        url="",
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code=True,
        generation_kwargs=dict(
{generation_kwargs}
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
"""

MINDIE_API_STREAM_CHAT_TEXTVQA_PERF_TEMPLATE = """from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr="vllm-api-stream-chat",
        path="{path}",
        model="{model}",
        request_rate={request_rate},
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip="{host_ip}",
        host_port={host_port},
        url="",
        max_out_len={max_out_len},
        batch_size={batch_size},
        trust_remote_code=True,
        generation_kwargs=dict(
{generation_kwargs}
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
"""


def generate_mindie_config(
    path: str,
    model: str,
    request_rate: int | float,
    host_ip: str,
    host_port: int,
    max_out_len: int,
    batch_size: int,
) -> str:
    return MINDIE_API_STREAM_CHAT_TEMPLATE.format(
        path=path,
        model=model,
        request_rate=request_rate,
        host_ip=host_ip,
        host_port=host_port,
        max_out_len=max_out_len,
        batch_size=batch_size,
    )


def generate_mindie_acc_config(
    path: str,
    model: str,
    host_ip: str,
    host_port: int,
    max_out_len: int,
    batch_size: int,
    generation_kwargs_text: str,
) -> str:
    return MINDIE_API_STREAM_CHAT_ACC_TEMPLATE.format(
        path=path,
        model=model,
        host_ip=host_ip,
        host_port=host_port,
        max_out_len=max_out_len,
        batch_size=batch_size,
        generation_kwargs=normalize_generation_kwargs_text(generation_kwargs_text),
    )


def generate_mindie_textvqa_perf_config(
    path: str,
    model: str,
    request_rate: int | float,
    host_ip: str,
    host_port: int,
    max_out_len: int,
    batch_size: int,
    generation_kwargs_text: str,
) -> str:
    return MINDIE_API_STREAM_CHAT_TEXTVQA_PERF_TEMPLATE.format(
        path=path,
        model=model,
        request_rate=request_rate,
        host_ip=host_ip,
        host_port=host_port,
        max_out_len=max_out_len,
        batch_size=batch_size,
        generation_kwargs=normalize_generation_kwargs_text(generation_kwargs_text),
    )


TERMINAL_BENCH_CONFIG_TEMPLATE = r"""from mmengine.config import read_base
from ais_bench.benchmark.tasks.custom_tasks.harbor_agent_task import HarborAgentTask
from ais_bench.benchmark.runners.harbor_runner import HarborRunner
from ais_bench.benchmark.tasks.base import EmptyTask
from ais_bench.benchmark.summarizers.harbor import HarborSummarizer

with read_base():
    from ais_bench.benchmark.configs.summarizers.example import summarizer

_terminalbench_proxy_env = {{
    "http_proxy": {proxy_url},
    "https_proxy": {proxy_url},
    "HTTP_PROXY": {proxy_url},
    "HTTPS_PROXY": {proxy_url},
    "no_proxy": {no_proxy},
    "NO_PROXY": {no_proxy},
{agent_effort_env}{agent_retry_env}}}

models = [
    dict(
        abbr="{agent_name}",
        agent_name="{agent_name}",
        model_names=["{agent_model_name}"],
        api_base="{agent_api_base}",
        api_key={agent_api_key!r},
{agent_kwargs_line}        llm_kwargs={{
{llm_call_kwargs}
        }},
        model_info={{
            "max_input_tokens": 128000,
            "max_output_tokens": 4096,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        }},
        agent_env=_terminalbench_proxy_env,
        deps_path={agent_deps_path},
{extra_allowed_hosts_line}    )
]

datasets = [
    dict(
        abbr='harbor_{task_name}',
        args=dict(
            n_attempts={n_attempts},
            timeout_multiplier={timeout_multiplier},
            agent_timeout_multiplier=None,
            verifier_timeout_multiplier=None,
            agent_setup_timeout_multiplier=None,
            environment_build_timeout_multiplier=None,
            debug=False,
            n_concurrent_trials={n_concurrent_trials},
            quiet=False,
            max_retries=0,
            retry_include_exceptions=None,
            retry_exclude_exceptions=[
                "RewardFileEmptyError",
                "VerifierOutputParseError",
            ],
            environment_type="docker",
            environment_force_build=False,
            environment_delete=False,
            environment_kwargs={{
                "host_network": False,
                "extra_docker_compose": ["{ownership_compose_path}"],
            }},
            environment_env=_terminalbench_proxy_env,
            path="{dataset_path}",
            dataset_name_version=None,
            task_names=None,
            exclude_task_names=None,
            n_tasks=None,
            disable_verification=False,
            verifier_env=None,
            yes=True,
            env_file=None,
        ),
    )
]

infer = dict(
    runner=dict(
        task=dict(type=EmptyTask)
    ),
)

eval = dict(
    runner=dict(
        type=HarborRunner,
        monitor_port=0,
        task=dict(type=HarborAgentTask),
    ),
)

summarizer = dict(
    attr="accuracy",
    type=HarborSummarizer,
)
"""


def _format_curly_dict_entries(raw_text: str, indent_level: int = 3) -> str:
    """
    Parse a flat key=value string (with possible nested dict/list values) into
    Python dict literal entries suitable for template interpolation.

    Top-level syntax uses '=' as key-value separator:
        temperature=0.6, top_p=0.95, enabled=true

    Nested dicts use ':' as separator (Python dict literal syntax):
        extra={foo: 1, bar: [1, 2]}, nested={a: {b: 1}}

    Lists are also supported:
        stop=["<|end|>", "<|stop|>"]

    Types automatically inferred: number, true/false, none/null, strings,
    nested dicts, and lists. Unquoted strings that don't match other types
    become quoted strings.
    """
    text = str(raw_text or "").strip()
    if not text:
        return ""

    indent = "    " * indent_level

    def _format_value(val: str) -> str:
        val = val.strip()
        if not val:
            return '""'
        if val in ('true', 'True'):
            return 'True'
        if val in ('false', 'False'):
            return 'False'
        if val in ('none', 'None', 'null'):
            return 'None'
        # dict literal: pass through (already valid Python syntax)
        if val.startswith('{') and val.endswith('}'):
            inner = val[1:-1].strip()
            if not inner:
                return '{}'
            inner_pairs = _parse_pairs(inner, sep=':')
            if not inner_pairs:
                return '{}'
            formatted_pairs = []
            for k_raw, v in inner_pairs:
                k_stripped = k_raw.strip()
                if k_stripped.startswith('"') and k_stripped.endswith('"'):
                    k_final = k_stripped
                elif k_stripped.startswith("'") and k_stripped.endswith("'"):
                    k_final = f'"{k_stripped[1:-1]}"'
                else:
                    k_final = f'"{k_stripped}"'
                formatted_pairs.append(f'{k_final}: {_format_value(v)}')
            return '{' + ', '.join(formatted_pairs) + '}'
        # list literal
        if val.startswith('[') and val.endswith(']'):
            return val
        # quoted string
        if val.startswith('"') and val.endswith('"'):
            return val
        if val.startswith("'") and val.endswith("'"):
            return f'"{val[1:-1]}"'
        # number
        try:
            float(val)
            return val
        except ValueError:
            pass
        # else: quote as string
        return f'"{val}"'

    def _split_top_level(s: str) -> List[str]:
        """Split on commas, but respect brackets and quotes."""
        parts: List[str] = []
        current: List[str] = []
        depth = 0
        in_sq = False
        in_dq = False
        for ch in s:
            if ch == '"' and not in_sq:
                in_dq = not in_dq
                current.append(ch)
            elif ch == "'" and not in_dq:
                in_sq = not in_sq
                current.append(ch)
            elif in_sq or in_dq:
                current.append(ch)
            elif ch in ('{', '[', '('):
                depth += 1
                current.append(ch)
            elif ch in ('}', ']', ')'):
                depth -= 1
                current.append(ch)
            elif ch == ',' and depth == 0:
                parts.append(''.join(current).strip())
                current = []
            else:
                current.append(ch)
        if current:
            parts.append(''.join(current).strip())
        return [p for p in parts if p]

    def _parse_pairs(s: str, sep: str = '=') -> List[tuple]:
        """Parse 'key<sep>value' pairs (top-level or nested)."""
        result: List[tuple] = []
        for part in _split_top_level(s):
            if sep not in part:
                continue
            k, v = part.split(sep, 1)
            result.append((k.strip(), v.strip()))
        return result

    pairs = _parse_pairs(text, sep='=')
    if not pairs:
        return ""

    formatted_lines = []
    for k, v in pairs:
        formatted_lines.append(f'{indent}"{k}": {_format_value(v)}')
    return ",\n".join(formatted_lines) + ","


def parse_terminal_llm_kwargs(raw_text: str) -> dict[str, Any]:
    """Parse the Terminal-Bench ``key=value`` parameter string once.

    The same parsed mapping is used for the declarative AISBench config and
    the Claude Code LiteLLM transport config.  Keeping the parser here avoids
    the two generated configs drifting when users provide nested values.
    """
    formatted = _format_curly_dict_entries(raw_text, indent_level=0)
    if not formatted.strip():
        return {}
    try:
        parsed = ast.literal_eval("{\n" + formatted + "\n}")
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError("invalid Terminal-Bench LLM call parameters") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Terminal-Bench LLM call parameters must be a mapping")
    return parsed


def _format_terminal_llm_kwargs(
    raw_text: str,
    *,
    legacy_temperature: Optional[float] = None,
    extra_defaults: Optional[Dict[str, Any]] = None,
    nested_extra: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    """Render parsed LLM parameters as Python dict entries for the template.

    ``legacy_temperature`` is only used by historical callers that supplied
    the former standalone field.  New requests should provide all values in
    ``raw_text`` and leave it unset.

    ``extra_defaults``：注入平铺默认参数（如 mini-swe-agent 的 litellm
    ``num_retries``）；用户在 ``raw_text`` 里显式写同名键时以用户值为准。

    ``nested_extra``：注入嵌套 dict 参数（如 terminus-2 的构造参数
    ``llm_call_kwargs={"num_retries": 8}``）。用户在 ``raw_text`` 里平铺
    写到子键（``num_retries=N``）时，子键从平铺区弹出、以用户值合入
    嵌套 dict——避免同一参数渲染两份。
    """
    values = parse_terminal_llm_kwargs(raw_text)
    if legacy_temperature is not None and "temperature" not in values:
        values = {"temperature": legacy_temperature, **values}
    if extra_defaults:
        values = {**extra_defaults, **values}
    nested: List[tuple] = []
    if nested_extra:
        for nested_key, nested_defaults in nested_extra.items():
            merged = dict(nested_defaults)
            for sub_key in list(nested_defaults.keys()):
                if sub_key in values:
                    merged[sub_key] = values.pop(sub_key)
            nested.append((nested_key, merged))
    if not values and not nested:
        return ""
    indent = "    " * 4
    lines = [f"{indent}{json.dumps(str(key))}: {value!r}," for key, value in values.items()]
    lines += [f"{indent}{json.dumps(str(key))}: {value!r}," for key, value in nested]
    return "\n".join(lines)


def _validated_agent_api_key(api_key: str) -> str:
    """Validate a models-dict API key before it is rendered via repr()."""
    text = str(api_key or "").strip()
    if any(ch in text for ch in ('"', "'", "\n", "\r", "\\")):
        raise ValueError("agent api_key must not contain quotes, backslashes, or newlines")
    return text or "EMPTY"


def normalize_terminalbench_agent_api_base(agent_name: str, api_base: str) -> str:
    """Return the base URL expected by the selected Terminal-Bench Agent.

    Claude Code appends ``/v1/messages`` itself, so its Anthropic-compatible
    base URL must not already end in ``/v1``. Other Agents keep the AISBench
    OpenAI-compatible ``/v1`` base unchanged.
    """
    normalized = str(api_base or "").strip().rstrip("/")
    if str(agent_name or "").strip().lower() == "claude-code" and normalized.lower().endswith("/v1"):
        return normalized[:-3]
    return normalized


def _extract_host_from_url(url: str) -> str:
    """Extract the lowercase host portion of *url* (generation-time helper).

    Only used by platform code to compute egress allowlist / ``no_proxy``
    literals before rendering; the generated config stays declarative.
    """
    raw = str(url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"http://{raw}"
    try:
        host = urlsplit(raw).hostname
    except ValueError:
        return ""
    return (host or "").strip().lower()


def generate_harbor_agent_config(
    model: str,
    api_base: str,
    task_name: str,
    n_attempts: int,
    timeout_multiplier: float,
    n_concurrent_trials: int,
    dataset_path: str,
    llm_call_kwargs_text: str,
    agent_name: str = "terminus-2",
    agent_deps_path: Optional[str] = None,
    api_key: str = "EMPTY",
    temperature: Optional[float] = None,
    reasoning_effort: str = DEFAULT_TERMINAL_REASONING_EFFORT,
    ownership_compose_path: str = "/tmp/jiguang/inference/terminalbench-harbor-aiclusterhub.yaml",
    proxy_url: str = "",
    no_proxy: str = "127.0.0.1,localhost,0.0.0.0,local,.local",
    extra_allowed_hosts: Optional[List[str]] = None,
) -> str:
    """Render the generic AISBench Harbor Agent config.

    Terminal-Bench, DeepSWE and SWE-Bench (Harbor) share this contract
    (``HarborRunner`` + ``HarborAgentTask`` + ``HarborSummarizer``); only the
    task name, dataset path, agent, LLM defaults and egress allowlist differ
    per scenario.
    """
    # Agent 默认重试统一 8 次（litellm 默认 2 次扛不住中转站长流式偶发
    # 断连，2026-09-28 DeepSWE 外部服务实测 4/8 trial 死于 Connection
    # error）。各 agent 的注入通道不同：
    # - mini-swe-agent：llm_kwargs 平铺 → model.model_kwargs.num_retries
    #   → litellm completion；用户 llm_call_kwargs 显式指定时以用户值为准。
    # - terminus-2：llm_kwargs 嵌套 llm_call_kwargs dict → 构造参数
    #   （terminus_2.py:713/:1006 **self._llm_call_kwargs 展开进调用）；
    #   用户平铺写 num_retries=N 时合入嵌套 dict。
    normalized_agent_name = str(agent_name or "").strip().lower()
    llm_call_kwargs = _format_terminal_llm_kwargs(
        llm_call_kwargs_text,
        legacy_temperature=temperature,
        extra_defaults=(
            {"num_retries": DEFAULT_AGENT_LLM_NUM_RETRIES}
            if normalized_agent_name == "mini-swe-agent"
            else None
        ),
        nested_extra=(
            {"llm_call_kwargs": {"num_retries": DEFAULT_AGENT_LLM_NUM_RETRIES}}
            if normalized_agent_name == "terminus-2"
            else None
        ),
    )
    normalized_model = str(model or "").strip()
    normalized_effort = normalize_terminalbench_reasoning_effort(reasoning_effort)
    agent_effort_env = (
        f'    "CLAUDE_CODE_EFFORT_LEVEL": {normalized_effort!r},\n'
        if normalized_agent_name == "claude-code"
        else ""
    )
    # claude-code 客户端重试（Anthropic SDK）经 CLI 官方环境变量注入，
    # 与 mini-swe-agent / terminus-2 的 8 次对齐（CLI 内置默认 10）。
    # env 值必须是字符串字面量：harbor AgentConfig.env 是 Dict[str, str]，
    # int 字面量会 pydantic ValidationError（正式环境 2026-09-28
    # terminal-bench + claude-code 首跑实测）。
    agent_retry_env = (
        f'    "CLAUDE_CODE_MAX_RETRIES": {str(DEFAULT_AGENT_LLM_NUM_RETRIES)!r},\n'
        if normalized_agent_name == "claude-code"
        else ""
    )
    # terminus-2 专用透传通道：harbor Terminus2.__init__ 没有 api_key /
    # top_p / max_tokens 命名参数——AISBench 适配器把 api_key 映射到顶层
    # 构造 kwarg 后落进 **kwargs 被 BaseAgent 丢弃，LiteLLM 以无 key 构造
    # → 上游 401（relay "Invalid token"、DashScope "invalid_api_key"，
    # 2026-09-29 DashScope 换 key 实测逐字节复现）。agent_kwargs 是
    # AgentParamAdapter.translate 唯一不加工的通道（harbor_agent_task
    # ._build_agents 原样合并进 AgentConfig.kwargs），其中 llm_kwargs 键
    # 恰是 Terminus2.__init__ 的命名参数 → _init_llm(llm_kwargs=) →
    # LiteLLM(**constructor_kwargs) 生效。temperature / llm_call_kwargs
    # 本身就是命名参数（顶层已生效），不重复注入。
    agent_kwargs_line = ""
    if normalized_agent_name == "terminus-2":
        parsed_llm_kwargs = parse_terminal_llm_kwargs(llm_call_kwargs_text)
        # 排除已生效的键：temperature / llm_call_kwargs 是 Terminus2 命名参数；
        # num_retries 由 _format_terminal_llm_kwargs 嵌套进 llm_call_kwargs
        # （单一来源，通道重复渲染会破坏"仅嵌套一份"契约）。
        channel_llm_kwargs = {
            key: value
            for key, value in parsed_llm_kwargs.items()
            if key not in ("temperature", "llm_call_kwargs", "num_retries")
        }
        channel_llm_kwargs["api_key"] = _validated_agent_api_key(api_key)
        agent_kwargs_line = (
            f"        agent_kwargs={{'llm_kwargs': {channel_llm_kwargs!r}}},\n"
        )
    # LiteLLM exposes the raw served-model-name to Claude Code. The endpoint is
    # patched after the run-owned proxy has atomically selected a listening port.
    if agent_name == "claude-code":
        agent_model_name = normalized_model.removeprefix("hosted_vllm/")
        agent_api_base = LITELLM_API_BASE_PLACEHOLDER
        no_proxy_parts = [part.strip() for part in str(no_proxy or "").split(",") if part.strip()]
        if LITELLM_HOST_PLACEHOLDER not in no_proxy_parts:
            no_proxy_parts.append(LITELLM_HOST_PLACEHOLDER)
        no_proxy = ",".join(no_proxy_parts)
    else:
        agent_api_base = normalize_terminalbench_agent_api_base(agent_name, api_base)
        if str(agent_name or "").strip().lower() == "mini-swe-agent":
            # mini-swe-agent consumes the OpenAI-compatible env contract that
            # the AISBench adapter translates (OPENAI_API_KEY/OPENAI_BASE_URL);
            # litellm only reads those envs natively for the openai/ prefix.
            # hosted_vllm/ has no PROVIDERS entry in Harbor (key resolution
            # always fails) and litellm ignores OPENAI_BASE_URL for it, so bare
            # and hosted_vllm-prefixed names are both rewritten to openai/.
            if normalized_model.startswith("hosted_vllm/"):
                agent_model_name = f"openai/{normalized_model.removeprefix('hosted_vllm/')}"
            elif "/" in normalized_model:
                agent_model_name = normalized_model
            else:
                agent_model_name = f"openai/{normalized_model}"
        else:
            agent_model_name = (
                normalized_model
                if normalized_model.startswith("hosted_vllm/")
                else f"hosted_vllm/{normalized_model}"
            )
    extra_allowed_hosts_line = ""
    if extra_allowed_hosts:
        hosts = [str(host).strip() for host in extra_allowed_hosts if str(host or "").strip()]
        if hosts:
            extra_allowed_hosts_line = f"        extra_allowed_hosts={hosts!r},\n"
    return TERMINAL_BENCH_CONFIG_TEMPLATE.format(
        model=model,
        agent_model_name=agent_model_name,
        agent_name=agent_name,
        agent_deps_path=repr(agent_deps_path) if agent_deps_path else "None",
        agent_api_base=agent_api_base,
        agent_api_key=_validated_agent_api_key(api_key),
        agent_kwargs_line=agent_kwargs_line,
        task_name=task_name,
        n_attempts=n_attempts,
        timeout_multiplier=timeout_multiplier,
        n_concurrent_trials=n_concurrent_trials,
        dataset_path=dataset_path,
        llm_call_kwargs=llm_call_kwargs,
        agent_effort_env=agent_effort_env,
        agent_retry_env=agent_retry_env,
        ownership_compose_path=ownership_compose_path,
        proxy_url=repr(proxy_url),
        no_proxy=repr(no_proxy),
        extra_allowed_hosts_line=extra_allowed_hosts_line,
    )


def generate_terminalbench_config(
    model: str,
    api_base: str,
    task_name: str,
    n_attempts: int,
    timeout_multiplier: float,
    n_concurrent_trials: int,
    dataset_path: str,
    llm_call_kwargs_text: str,
    agent_name: str = "terminus-2",
    agent_deps_path: Optional[str] = None,
    api_key: str = "EMPTY",
    temperature: Optional[float] = None,
    reasoning_effort: str = DEFAULT_TERMINAL_REASONING_EFFORT,
    ownership_compose_path: str = "/tmp/jiguang/inference/terminalbench-harbor-aiclusterhub.yaml",
    proxy_url: str = "",
    no_proxy: str = "127.0.0.1,localhost,0.0.0.0,local,.local",
    extra_allowed_hosts: Optional[List[str]] = None,
) -> str:
    """Compatibility wrapper for the Terminal-Bench scenario."""
    return generate_harbor_agent_config(
        model=model,
        api_base=api_base,
        task_name=task_name,
        n_attempts=n_attempts,
        timeout_multiplier=timeout_multiplier,
        n_concurrent_trials=n_concurrent_trials,
        dataset_path=dataset_path,
        llm_call_kwargs_text=llm_call_kwargs_text,
        agent_name=agent_name,
        agent_deps_path=agent_deps_path,
        api_key=api_key,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        ownership_compose_path=ownership_compose_path,
        proxy_url=proxy_url,
        no_proxy=no_proxy,
        extra_allowed_hosts=extra_allowed_hosts,
    )


def generate_deepswe_config(
    model: str,
    api_base: str,
    task_name: str,
    n_attempts: int,
    timeout_multiplier: float,
    n_concurrent_trials: int,
    dataset_path: str,
    llm_call_kwargs_text: str,
    agent_name: str = "mini-swe-agent",
    agent_deps_path: Optional[str] = None,
    api_key: str = "EMPTY",
    ownership_compose_path: str = "/tmp/jiguang/inference/terminalbench-harbor-aiclusterhub.yaml",
    proxy_url: str = "",
    no_proxy: str = "127.0.0.1,localhost,0.0.0.0,local,.local",
) -> str:
    """Render the DeepSWE scenario config through the generic Harbor contract.

    DeepSWE 首版仅开放官方默认 Agent（mini-swe-agent，与上游 leaderboard
    一致）；``reasoning_effort`` 仅对 Claude Code 生效，此处不暴露。
    外部官方服务：``api_base`` 换成外部端点、``api_key`` 传真实 Key，
    mini-swe-agent 走 OpenAI 兼容协议直连（中转站天然适配）。

    DeepSWE 任务声明 ``no-network``，Harbor 启动 egress sidecar 隔离出网；
    agent 阶段必须把推理服务主机（以及配置了代理时的代理主机）加入
    ``extra_allowed_hosts`` 白名单，同时把推理服务主机追加进 ``no_proxy``
    让 LLM 流量直连（不绕道代理）——外部端点主机随 ``api_base`` 自动
    进入白名单与 no_proxy。
    """
    if str(agent_name or "").strip().lower() not in DEEPSWE_AGENT_NAMES:
        supported = ", ".join(sorted(DEEPSWE_AGENT_NAMES))
        raise ValueError(
            f"Unsupported DeepSWE agent '{agent_name}'. Supported agents: {supported}"
        )
    api_host = _extract_host_from_url(api_base)
    allowlist: List[str] = []
    if api_host:
        allowlist.append(api_host)
    proxy_host = _extract_host_from_url(proxy_url) if proxy_url else ""
    if proxy_host and proxy_host not in allowlist:
        allowlist.append(proxy_host)
    no_proxy_parts = [part.strip() for part in str(no_proxy or "").split(",") if part.strip()]
    if api_host and api_host not in no_proxy_parts:
        no_proxy_parts.append(api_host)
    return generate_harbor_agent_config(
        model=model,
        api_base=api_base,
        api_key=api_key,
        task_name=task_name,
        n_attempts=n_attempts,
        timeout_multiplier=timeout_multiplier,
        n_concurrent_trials=n_concurrent_trials,
        dataset_path=dataset_path,
        llm_call_kwargs_text=llm_call_kwargs_text,
        agent_name=str(agent_name or "").strip().lower(),
        agent_deps_path=agent_deps_path,
        reasoning_effort=DEFAULT_TERMINAL_REASONING_EFFORT,
        ownership_compose_path=ownership_compose_path,
        proxy_url=proxy_url,
        no_proxy=",".join(no_proxy_parts),
        extra_allowed_hosts=allowlist,
    )


def generate_swebench_config(
    model: str,
    api_base: str,
    task_name: str,
    n_attempts: int,
    timeout_multiplier: float,
    n_concurrent_trials: int,
    dataset_path: str,
    llm_call_kwargs_text: str,
    agent_name: str = "mini-swe-agent",
    agent_deps_path: Optional[str] = None,
    ownership_compose_path: str = "/tmp/jiguang/inference/terminalbench-harbor-aiclusterhub.yaml",
    proxy_url: str = "",
    no_proxy: str = "127.0.0.1,localhost,0.0.0.0,local,.local",
) -> str:
    """Render the SWE-Bench (Harbor) scenario config.

    SWE-Bench Harbor 版任务为 public 网络（task.toml 无网络声明），任务容器
    走默认 bridge 直连推理服务：无需 egress 白名单，也不注入平台代理。
    首版仅开放 mini-swe-agent（与上游 harbor-datasets quickstart 一致，
    已端到端实测）。
    """
    if str(agent_name or "").strip().lower() not in SWEBENCH_AGENT_NAMES:
        supported = ", ".join(sorted(SWEBENCH_AGENT_NAMES))
        raise ValueError(
            f"Unsupported SWE-Bench agent '{agent_name}'. Supported agents: {supported}"
        )
    return generate_harbor_agent_config(
        model=model,
        api_base=api_base,
        task_name=task_name,
        n_attempts=n_attempts,
        timeout_multiplier=timeout_multiplier,
        n_concurrent_trials=n_concurrent_trials,
        dataset_path=dataset_path,
        llm_call_kwargs_text=llm_call_kwargs_text,
        agent_name=str(agent_name or "").strip().lower(),
        agent_deps_path=agent_deps_path,
        reasoning_effort=DEFAULT_TERMINAL_REASONING_EFFORT,
        ownership_compose_path=ownership_compose_path,
        proxy_url=proxy_url,
        no_proxy=no_proxy,
    )
