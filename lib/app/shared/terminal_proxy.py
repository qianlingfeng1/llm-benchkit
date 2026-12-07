"""Terminal-Bench per-run proxy validation and parameter handling."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping
from hashlib import sha256
from typing import Any
from urllib.parse import urlsplit

_MAX_PROXY_URL_LENGTH = 2048
_PROXY_SCHEMES = {"http", "https"}
# 探活用 1x1 红色像素 PNG（bigmodel 实测：视觉模型 200、纯文本模型对
# image_url 内容返回 400「messages.content.type 参数非法」）。
_EXTERNAL_PROBE_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlE"
    "QVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_PROXY_URL_WITH_CREDENTIALS_RE = re.compile(
    r"(?P<prefix>https?://)(?P<credentials>[^\s/@]+(?::[^\s/@]*)?@)"
)

LITELLM_API_BASE_PLACEHOLDER = "__AICLUSTERHUB_LITELLM_API_BASE__"
LITELLM_HOST_PLACEHOLDER = "__AICLUSTERHUB_LITELLM_HOST__"
LITELLM_CONFIG_FILENAME = "litellm_transport_cfg.yaml"
LITELLM_LOG_FILENAME = "litellm_proxy.log"
LITELLM_PID_FILENAME = "litellm_proxy.pid"
LITELLM_PORT_FILENAME = "litellm_proxy.port"
LITELLM_BIN_ENV = "AICLUSTERHUB_LITELLM_BIN"
LITELLM_DEFAULT_BIN = "/usr/local/bin/aiclusterhub-litellm"
LITELLM_RUNTIME_INFO = "litellm=1.96.2 pydantic=2.12.5 fastapi=0.136.3"
LITELLM_BUNDLE_ROOT = "/home/jiguang/inference/runtime-bundles/litellm"
LITELLM_BUNDLE_VERSION_DIR = f"{LITELLM_BUNDLE_ROOT}/1.96.2"
LITELLM_BOOTSTRAP_LOCK_PATH = (
    "/home/jiguang/inference/.aiclusterhub-locks/terminal-litellm-bootstrap.lock"
)
LITELLM_PORT_LOCK_PATH = (
    "/home/jiguang/inference/.aiclusterhub-locks/terminal-litellm-port.lock"
)
_LITELLM_PORT_MIN = 41000
_LITELLM_PORT_COUNT = 10000


def build_terminal_litellm_prepare_command(
    *,
    proxy_url: str = "",
    failure_exit_code: int | None = 1,
) -> str:
    """Build a one-time isolated LiteLLM bundle bootstrap.

    Official AISBench images provide Harbor but do not ship the platform's
    pinned Anthropic-to-OpenAI bridge. The bundle is stored on the shared
    ``/home`` mount and is reused by later runs. Existing administrator
    overrides are never replaced.
    """
    q = shlex.quote
    failure = f"exit {int(failure_exit_code)}" if failure_exit_code is not None else "false"
    proxy_setup = ""
    if proxy_url:
        quoted_proxy = q(proxy_url)
        proxy_setup = (
            f"export http_proxy={quoted_proxy} https_proxy={quoted_proxy} "
            f"HTTP_PROXY={quoted_proxy} HTTPS_PROXY={quoted_proxy}; "
        )
    wrapper_body = (
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = --aiclusterhub-runtime-info ]; then\n"
        "  exec \"$(dirname \"$0\")/python\" -c "
        "'from importlib.metadata import version; print(\"litellm=\" + version(\"litellm\") + \" pydantic=\" + version(\"pydantic\") + \" fastapi=\" + version(\"fastapi\"))'\n"
        "fi\n"
        "exec \"$(dirname \"$0\")/python\" -c "
        "'from litellm.proxy.proxy_cli import run_server; run_server()' \"$@\"\n"
    )
    return (
        f"if [ -z \"${{{LITELLM_BIN_ENV}:-}}\" ]; then "
        f"_TB_LLM_ROOT={q(LITELLM_BUNDLE_VERSION_DIR)}; "
        "_TB_LLM_ARCH=$(uname -m 2>/dev/null || true); "
        "_TB_LLM_FINAL=\"$_TB_LLM_ROOT/ubuntu24.04-py312-$_TB_LLM_ARCH\"; "
        "_TB_LLM_EXPECTED=" + q(LITELLM_RUNTIME_INFO) + "; "
        "_tb_litellm_valid() { "
        "_TB_LLM_CHECK_BIN=\"$1/bin/aiclusterhub-litellm\"; "
        "[ -x \"$_TB_LLM_CHECK_BIN\" ] && "
        "[ \"$(\"$_TB_LLM_CHECK_BIN\" --aiclusterhub-runtime-info 2>/dev/null || true)\" "
        "= \"$_TB_LLM_EXPECTED\" ]; }; "
        "if ! _tb_litellm_valid \"$_TB_LLM_FINAL\"; then "
        f"mkdir -p {q(LITELLM_BUNDLE_VERSION_DIR)} "
        f"{q(LITELLM_BOOTSTRAP_LOCK_PATH.rsplit('/', 1)[0])} || {{ "
        "echo '[LiteLLM] unable to create bootstrap directories' >&2; "
        f"{failure}; }}; "
        f"exec 8>{q(LITELLM_BOOTSTRAP_LOCK_PATH)} || {{ "
        "echo '[LiteLLM] unable to open bootstrap lock' >&2; "
        f"{failure}; }}; "
        "if ! flock -w 7200 -x 8; then "
        "echo '[LiteLLM] timed out waiting for bootstrap lock' >&2; "
        f"{failure}; fi; "
        # Recheck after locking because another container may have completed
        # the shared bundle while this process was waiting.
        "if ! _tb_litellm_valid \"$_TB_LLM_FINAL\"; then "
        f"_TB_LLM_TMP=\"$_TB_LLM_ROOT/.bootstrap-py312-$(uname -m)-$$\"; "
        "trap '_TB_LLM_RC=$?; trap - EXIT INT TERM; "
        "if [ -n \"${_TB_LLM_TMP:-}\" ]; then rm -rf -- \"$_TB_LLM_TMP\"; fi; "
        "exit \"$_TB_LLM_RC\"' EXIT; "
        "trap 'exit 130' INT; trap 'exit 143' TERM; "
        "rm -rf -- \"$_TB_LLM_TMP\"; "
        f"python3 -m venv \"$_TB_LLM_TMP\" || {{ "
        "echo '[LiteLLM] failed to create isolated bootstrap environment' >&2; "
        f"{failure}; }}; "
        f"{proxy_setup}"
        "\"$_TB_LLM_TMP/bin/pip\" install --no-cache-dir "
        "'litellm[proxy]==1.96.2' 'pydantic==2.12.5' 'fastapi==0.136.3' || { "
        "echo '[LiteLLM] pinned dependency installation failed' >&2; "
        + failure + "; }; "
        f"printf '%s' {q(wrapper_body)} > \"$_TB_LLM_TMP/bin/aiclusterhub-litellm\"; "
        "chmod 0755 \"$_TB_LLM_TMP/bin/aiclusterhub-litellm\"; "
        "if ! _tb_litellm_valid \"$_TB_LLM_TMP\"; then "
        "echo '[LiteLLM] bootstrapped bundle failed runtime verification' >&2; "
        + failure + "; fi; "
        # A pre-lock implementation or another deployment may still publish
        # concurrently. Prefer its valid result instead of treating that race
        # as a failed benchmark preflight.
        "if _tb_litellm_valid \"$_TB_LLM_FINAL\"; then "
        "rm -rf -- \"$_TB_LLM_TMP\"; _TB_LLM_TMP=''; "
        "else "
        "_TB_LLM_QUARANTINE=\"$_TB_LLM_ROOT/.invalid-ubuntu24.04-py312-$_TB_LLM_ARCH\"; "
        "rm -rf -- \"$_TB_LLM_QUARANTINE\"; "
        "if [ -e \"$_TB_LLM_FINAL\" ] || [ -L \"$_TB_LLM_FINAL\" ]; then "
        "if ! mv -T \"$_TB_LLM_FINAL\" \"$_TB_LLM_QUARANTINE\"; then "
        "echo '[LiteLLM] unable to quarantine invalid cached bundle' >&2; "
        f"{failure}; fi; fi; "
        "if ! mv -T \"$_TB_LLM_TMP\" \"$_TB_LLM_FINAL\"; then "
        "echo '[LiteLLM] unable to publish verified bundle' >&2; "
        "if [ ! -e \"$_TB_LLM_FINAL\" ] && [ -e \"$_TB_LLM_QUARANTINE\" ]; then "
        "mv -T \"$_TB_LLM_QUARANTINE\" \"$_TB_LLM_FINAL\" 2>/dev/null || true; fi; "
        f"{failure}; fi; "
        "_TB_LLM_TMP=''; "
        "if ! _tb_litellm_valid \"$_TB_LLM_FINAL\"; then "
        "echo '[LiteLLM] published bundle failed runtime verification' >&2; "
        f"{failure}; fi; "
        "fi; fi; fi; fi"
    )


def build_terminal_litellm_resolver_command(
    *,
    error_log_path: str = "",
    failure_exit_code: int | None = 46,
    verify_runtime: bool = True,
) -> str:
    """Resolve the administrator-overridable stable LiteLLM executable.

    The executable owns a small runtime-info protocol so platform code can
    verify the validated dependency tuple without knowing its virtualenv.
    """
    q = shlex.quote
    redirect = f" >> {q(error_log_path)}" if error_log_path else " >&2"
    failure = (
        f"exit {int(failure_exit_code)}"
        if failure_exit_code is not None
        else "_AICLUSTERHUB_LITELLM_RESOLVED=0"
    )
    command = (
        f'_AICLUSTERHUB_LITELLM_OVERRIDE="${{{LITELLM_BIN_ENV}:-}}"; '
        f'_AICLUSTERHUB_LITELLM_BIN="${{{LITELLM_BIN_ENV}:-{LITELLM_DEFAULT_BIN}}}"; '
        "_AICLUSTERHUB_LITELLM_RESOLVED=1; "
        'case "$_AICLUSTERHUB_LITELLM_BIN" in /*) ;; *) '
        f"echo '[LiteLLM] {LITELLM_BIN_ENV} must be an absolute executable path'"
        f"{redirect}; {failure};; esac; "
        'if [ -z "$_AICLUSTERHUB_LITELLM_OVERRIDE" ] && '
        '{ [ ! -f "$_AICLUSTERHUB_LITELLM_BIN" ] || [ ! -x "$_AICLUSTERHUB_LITELLM_BIN" ]; }; then '
        f'_AICLUSTERHUB_LITELLM_BUNDLE_BIN={q(LITELLM_BUNDLE_VERSION_DIR)}'
        '/ubuntu24.04-py312-$(uname -m)/bin/aiclusterhub-litellm; '
        'if [ -x "$_AICLUSTERHUB_LITELLM_BUNDLE_BIN" ] && '
        '[ "$("$_AICLUSTERHUB_LITELLM_BUNDLE_BIN" --aiclusterhub-runtime-info '
        f'2>/dev/null || true)" = {q(LITELLM_RUNTIME_INFO)} ]; then '
        '_AICLUSTERHUB_LITELLM_BIN="$_AICLUSTERHUB_LITELLM_BUNDLE_BIN"; fi; fi; '
        'if [ "$_AICLUSTERHUB_LITELLM_RESOLVED" = 1 ] && '
        '{ [ ! -f "$_AICLUSTERHUB_LITELLM_BIN" ] || [ ! -x "$_AICLUSTERHUB_LITELLM_BIN" ]; }; then '
        f'echo "[LiteLLM] executable not found or not executable: $_AICLUSTERHUB_LITELLM_BIN"{redirect}; '
        f"{failure}; fi"
    )
    if verify_runtime:
        command += (
            '; if [ "$_AICLUSTERHUB_LITELLM_RESOLVED" = 1 ]; then '
            '_AICLUSTERHUB_LITELLM_INFO=$("$_AICLUSTERHUB_LITELLM_BIN" '
            '--aiclusterhub-runtime-info 2>&1) || { '
            f'echo "[LiteLLM] runtime verification failed: $_AICLUSTERHUB_LITELLM_INFO"{redirect}; '
            f"{failure}; }}; "
            'if [ "$_AICLUSTERHUB_LITELLM_RESOLVED" = 1 ] && '
            f'[ "$_AICLUSTERHUB_LITELLM_INFO" != {q(LITELLM_RUNTIME_INFO)} ]; then '
            f'echo "[LiteLLM] incompatible runtime; expected {LITELLM_RUNTIME_INFO}, got: '
            '$_AICLUSTERHUB_LITELLM_INFO"'
            f"{redirect}; {failure}; fi; fi"
        )
    return command


def normalize_terminal_proxy_url(value: Any) -> str:
    """Validate and normalize a user-provided Terminal-Bench proxy URL.

    The URL is intentionally required to include an explicit HTTP(S) scheme,
    hostname, and port.  Paths, query strings, and fragments are not valid
    proxy endpoints and are rejected before a remote compose file is changed.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) > _MAX_PROXY_URL_LENGTH:
        raise ValueError("自定义代理地址不能超过 2048 个字符")
    if any(char.isspace() or ord(char) < 32 for char in text):
        raise ValueError("自定义代理地址不能包含空白或控制字符")

    try:
        parsed = urlsplit(text)
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("自定义代理地址格式无效，请填写 http(s)://[用户名:密码@]主机:端口") from exc

    if scheme not in _PROXY_SCHEMES or not hostname:
        raise ValueError("自定义代理地址格式无效，请填写 http(s)://[用户名:密码@]主机:端口")
    if port is None or not 1 <= port <= 65535:
        raise ValueError("自定义代理端口必须是 1-65535 之间的整数")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("自定义代理地址不能包含路径、查询参数或片段")

    return text.rstrip("/")


def normalize_terminal_proxy_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of benchmark params with a canonical proxy field."""
    normalized = dict(params or {})
    dataset_id = str(
        normalized.get("datasetId", normalized.get("dataset_id", "")) or ""
    ).strip().lower()
    if not dataset_id.startswith("terminal_bench_"):
        return normalized

    raw_value = normalized.get(
        "terminalProxyUrl",
        normalized.get("terminal_proxy_url", ""),
    )
    proxy_url = normalize_terminal_proxy_url(raw_value)
    if raw_value is not None or "terminalProxyUrl" in normalized or "terminal_proxy_url" in normalized:
        normalized["terminalProxyUrl"] = proxy_url
        normalized.pop("terminal_proxy_url", None)
    return normalized


def apply_terminal_proxy_override(
    params: Mapping[str, Any] | None,
    override: Any,
) -> dict[str, Any]:
    """Apply an optional retry-time proxy override to copied run parameters.

    ``None`` means the caller did not request an override, so the source run's
    proxy setting is preserved. An explicit value, including an empty string,
    is normalized and replaces the inherited setting for the new run only.
    """
    normalized = dict(params or {})
    if override is None:
        return normalized
    normalized["terminalProxyUrl"] = normalize_terminal_proxy_url(override)
    normalized.pop("terminal_proxy_url", None)
    return normalized


_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[^\s\"']+")
_X_API_KEY_HEADER_RE = re.compile(r"(x-api-key['\"]?\s*:\s*['\"]?)[^\s\"',)]+")
_LITELLM_YAML_API_KEY_RE = re.compile(r"(api_key:\s*\")[^\"]*(\")")
_EXTERNAL_KEY_PARAM_RE = re.compile(
    r'((?:externalApiKey|external_api_key)"?\s*[:=]\s*"?)[^"\s,}]+'
)
# 外部官方服务的 benchmark 命令把 API Key export 进 ais_bench 进程 env
# （Harbor 敏感 env 落盘需要进程 env 同值，详见 tasks.py
# _TERMINALBENCH_AGENT_API_KEY_ENV）：日志脱敏必须覆盖该 export 形式。
_AGENT_API_KEY_EXPORT_RE = re.compile(
    r"(export\s+(?:ANTHROPIC_AUTH_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY)=)[^;\s]+"
)


def redact_terminal_proxy_secrets(value: str) -> str:
    """Redact credentials from a command or diagnostic string."""
    text = _PROXY_URL_WITH_CREDENTIALS_RE.sub(r"\g<prefix>***:***@", str(value or ""))
    text = _BEARER_TOKEN_RE.sub(r"\1***", text)
    text = _X_API_KEY_HEADER_RE.sub(r"\1***", text)
    text = _LITELLM_YAML_API_KEY_RE.sub(r"\1***\2", text)
    text = _EXTERNAL_KEY_PARAM_RE.sub(r"\1***", text)
    return _AGENT_API_KEY_EXPORT_RE.sub(r"\1***", text)


def redact_terminal_proxy_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy benchmark params while hiding credentials in diagnostic output."""
    redacted = dict(params or {})
    for key in ("terminalProxyUrl", "terminal_proxy_url"):
        if key in redacted:
            redacted[key] = redact_terminal_proxy_secrets(str(redacted[key] or ""))
    for key in ("externalApiKey", "external_api_key"):
        if key in redacted:
            redacted[key] = "***"
    return redacted


def build_external_llm_probe_command(
    *,
    api_base: str,
    model: str,
    api_key: str,
    timeout_seconds: int = 10,
    max_tokens: int | None = None,
    multimodal: bool = False,
) -> str:
    """Build the pre-run upstream probe for external official LLM services.

    Posts one streaming chat completion directly from the execution host (the
    same egress path LiteLLM / direct agents will use) and exits non-zero on
    anything but HTTP 200 — a wrong key, unreachable endpoint, unknown model,
    or a wedged upstream fails the run in seconds instead of burning every
    trial's timeout budget (the glm53_flash 600s lesson).

    ``max_tokens``：默认 1（最小探活）；传真实输出长度时用于参数预检——
    上游对超限值（如 bigmodel 视觉模型上限 16384）在请求解析阶段即返回
    400，探活把真实报错透传给用户而不是跑到运行期逐条失败。

    ``multimodal``：消息附 1x1 PNG 图片——纯文本模型（如 glm-5.3）对
    image_url 内容返回 400，多模态数据集配错模型在提交后秒级失败。

    请求固定 ``stream: true``：合法请求只需等响应头（无需等生成完成），
    curl 超时中断响应流不影响 200 判定；错误响应（400/401 等）不是流，
    响应体落盘供 400 分支截取展示。
    """
    base = str(api_base or "").strip().rstrip("/")
    upstream_model = _validate_litellm_secret(model, field="external model name")
    key = _validate_litellm_secret(api_key, field="external API key")
    if not base or not upstream_model or not key:
        raise ValueError("external LLM probe requires api_base, model, and api_key")
    parsed = urlsplit(base)
    if parsed.scheme not in _PROXY_SCHEMES or not parsed.hostname:
        raise ValueError("external api_base must be an explicit HTTP(S) URL")
    token_budget = 1 if max_tokens is None else max(int(max_tokens), 1)
    content: list[dict[str, Any]] = [{"type": "text", "text": "ping"}]
    if multimodal:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + _EXTERNAL_PROBE_TINY_PNG_B64},
            }
        )
    q = shlex.quote
    body = q(
        json.dumps(
            {
                "model": upstream_model,
                "max_tokens": token_budget,
                "stream": True,
                "messages": [{"role": "user", "content": content}],
            }
        )
    )
    url = q(f"{base}/chat/completions")
    auth = q(f"Authorization: Bearer {key}")
    return (
        'probe_body="/tmp/.aisbench_ext_probe_$$.body"; '
        "trap 'rm -f \"$probe_body\"' EXIT; "
        f"code=$(curl -sS -m {int(timeout_seconds)} -o \"$probe_body\" -w '%{{http_code}}' "
        f"-X POST {url} -H {q('Content-Type: application/json')} "
        f"-H {auth} -d {body} 2>/dev/null); "
        "case \"$code\" in "
        "200) echo '[external-llm-probe] upstream healthy (HTTP 200)' ;; "
        "000) echo '[external-llm-probe] upstream unreachable (timeout or network blocked)' >&2; exit 1 ;; "
        "401|403) echo '[external-llm-probe] API key rejected (HTTP '\"$code\"')' >&2; exit 1 ;; "
        "404) echo '[external-llm-probe] endpoint or model not found (HTTP 404)' >&2; exit 1 ;; "
        "429) echo '[external-llm-probe] rate limited (HTTP 429)' >&2; exit 1 ;; "
        "400) echo '[external-llm-probe] request rejected (HTTP 400): 模型不支持该请求形态"
        "（如纯文本模型收到图片）或参数超限（如 max_tokens），上游返回:' >&2; "
        "head -c 400 \"$probe_body\" >&2 2>/dev/null; echo >&2; exit 1 ;; "
        "*) echo '[external-llm-probe] unexpected upstream status HTTP '\"$code\"' (expected 200):' >&2; "
        "head -c 400 \"$probe_body\" >&2 2>/dev/null; echo >&2; exit 1 ;; "
        "esac"
    )


def build_external_anthropic_probe_command(
    *,
    api_base: str,
    model: str,
    api_key: str,
    timeout_seconds: int = 10,
) -> str:
    """Build an Anthropic-protocol probe against ``{api_base}/messages``.

    OpenAI 协议探活（``build_external_llm_probe_command``）失败后的回退
    探测：部分多协议网关按模型族分端点（如 OpenCode Zen 的 Claude 系只
    在 Anthropic 端点 ``/zen/v1/messages`` 上服务，OpenAI ``/chat/
    completions`` 对这些模型 404）。claude-code 直连走 Anthropic 协议，
    该端点健康即可跑通；其余 agent（LiteLLM 翻译，OpenAI 协议）不适用，
    调用方按 agent 类型决定是否启用回退。
    """
    base = str(api_base or "").strip().rstrip("/")
    upstream_model = _validate_litellm_secret(model, field="external model name")
    key = _validate_litellm_secret(api_key, field="external API key")
    if not base or not upstream_model or not key:
        raise ValueError("anthropic probe requires api_base, model, and api_key")
    parsed = urlsplit(base)
    if parsed.scheme not in _PROXY_SCHEMES or not parsed.hostname:
        raise ValueError("external api_base must be an explicit HTTP(S) URL")
    q = shlex.quote
    body = q(
        json.dumps(
            {
                "model": upstream_model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "ping"}],
            }
        )
    )
    url = q(f"{base}/messages")
    return (
        f"code=$(curl -sS -m {int(timeout_seconds)} -o /dev/null -w '%{{http_code}}' "
        f"-X POST {url} -H {q('content-type: application/json')} "
        f"-H {q(f'x-api-key: {key}')} -H {q('anthropic-version: 2023-06-01')} "
        f"-d {body} 2>/dev/null); "
        "case \"$code\" in "
        "200) echo '[external-llm-probe] anthropic endpoint healthy (HTTP 200)' ;; "
        "000) echo '[external-llm-probe] anthropic endpoint unreachable (timeout or network blocked)' >&2; exit 1 ;; "
        "401|403) echo '[external-llm-probe] API key rejected by anthropic endpoint (HTTP '\"$code\"')' >&2; exit 1 ;; "
        "404) echo '[external-llm-probe] anthropic endpoint or model not found (HTTP 404)' >&2; exit 1 ;; "
        "429) echo '[external-llm-probe] rate limited (HTTP 429)' >&2; exit 1 ;; "
        "*) echo '[external-llm-probe] unexpected anthropic endpoint status HTTP '\"$code\"'"
        " (expected 200)' >&2; exit 1 ;; "
        "esac"
    )


def build_aisbench_run_paths(
    *,
    owner_kind: str,
    owner_id: Any,
    run_id: str,
) -> dict[str, str]:
    """Return the shared task/session paths for one managed AISBench run."""
    if owner_kind not in {"task", "session"}:
        raise ValueError("AISBench run owner must be task or session")
    normalized_run_id = str(run_id or "").strip()
    if not normalized_run_id or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", normalized_run_id):
        raise ValueError("invalid AISBench run id")
    root = f"/tmp/jiguang/inference/{owner_kind}_{owner_id}/{normalized_run_id}"
    return {
        "root": root,
        "log": f"{root}/aisbench.log",
        "output_parent": f"{root}/outputs/default",
        "litellm_config": f"{root}/{LITELLM_CONFIG_FILENAME}",
        "litellm_log": f"{root}/{LITELLM_LOG_FILENAME}",
        "litellm_pid": f"{root}/{LITELLM_PID_FILENAME}",
        "litellm_port": f"{root}/{LITELLM_PORT_FILENAME}",
    }


def _validate_litellm_secret(value: str, *, field: str) -> str:
    """Validate a secret that is embedded into generated YAML/config text."""
    text = str(value or "")
    if any(ch in text for ch in ('"', "'", "\n", "\r", "\\")):
        raise ValueError(f"{field} must not contain quotes, backslashes, or newlines")
    return text


def _resolve_upstream_port(parsed) -> int:
    """Default the upstream port by scheme (official APIs omit :443)."""
    if parsed.port is not None:
        return int(parsed.port)
    if str(parsed.scheme or "").lower() == "https":
        return 443
    return 80


def render_terminal_litellm_config(
    *,
    model_name: str,
    upstream_api_base: str,
    llm_kwargs: Mapping[str, Any] | None = None,
    api_key: str = "local",
    model_prefix: str = "hosted_vllm",
) -> str:
    """Render the validated LiteLLM 1.96.2 routing contract as plain YAML.

    Sampling and request parameters are intentionally supplied by the caller.
    The platform no longer hides a second set of LiteLLM defaults, so the
    generated file exactly reflects the Terminal-Bench LLM parameter input.
    JSON scalars and flow collections are valid YAML and preserve nested user
    values without introducing a YAML dependency into the backend.

    ``model_prefix`` selects the LiteLLM provider contract: ``hosted_vllm``
    (self-hosted vLLM — ``/v1`` is appended to the base URL when missing) or
    ``openai`` (external OpenAI-compatible official services — the base URL
    is used verbatim because providers like GLM expose versioned paths such
    as ``/api/paas/v4``). ``api_key`` is the upstream credential (``local``
    for keyless self-hosted services).
    """
    alias = str(model_name or "").strip().removeprefix("hosted_vllm/")
    upstream = str(upstream_api_base or "").strip().rstrip("/")
    if not alias:
        raise ValueError("LiteLLM model name is required")
    parsed = urlsplit(upstream)
    if parsed.scheme not in _PROXY_SCHEMES or not parsed.hostname:
        raise ValueError("LiteLLM upstream must be an explicit HTTP(S) URL")
    _resolve_upstream_port(parsed)
    prefix = str(model_prefix or "").strip() or "hosted_vllm"
    if prefix == "hosted_vllm" and not upstream.endswith("/v1"):
        upstream = f"{upstream}/v1"
    api_key = _validate_litellm_secret(api_key, field="LiteLLM upstream api_key")
    # JSON strings are valid YAML scalars and avoid model/path interpolation bugs.
    parameter_lines = "".join(
        f"      {key_text}: {json.dumps(value, ensure_ascii=False)}\n"
        for key, value in (llm_kwargs or {}).items()
        for key_text in (
            str(key) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", str(key))
            else json.dumps(str(key), ensure_ascii=False),
        )
    )
    return (
        "model_list:\n"
        f"  - model_name: {json.dumps(alias)}\n"
        "    litellm_params:\n"
        f"      model: {json.dumps(f'{prefix}/{alias}')}\n"
        f"      api_base: {json.dumps(upstream)}\n"
        f"      api_key: {json.dumps(api_key)}\n"
        "      use_responses: false\n"
        f"{parameter_lines}"
        "litellm_settings:\n"
        "  drop_params: true\n"
    )


def _terminal_litellm_paths(run_dir: str) -> dict[str, str]:
    root = str(run_dir or "").strip().rstrip("/")
    if not root.startswith("/tmp/jiguang/inference/") or "/../" in f"{root}/":
        raise ValueError("LiteLLM run directory must be a managed absolute path")
    return {
        "config": f"{root}/{LITELLM_CONFIG_FILENAME}",
        "log": f"{root}/{LITELLM_LOG_FILENAME}",
        "pid": f"{root}/{LITELLM_PID_FILENAME}",
        "port": f"{root}/{LITELLM_PORT_FILENAME}",
    }


def derive_external_anthropic_bases(api_base: str) -> list[str]:
    """Derive candidate Anthropic-compatible endpoints for an external service.

    Known vendors and multi-protocol gateways expose official Anthropic-protocol
    endpoints that let claude-code skip the LiteLLM Anthropic→OpenAI translation
    entirely (that translation loses tool_call/tool_result pairing on parallel
    tool calls against strict providers — the DeepSeek "No tool output found for
    tool call" 400). Conventions, tried in order:

    - ``{scheme}://{netloc}/anthropic``  — DeepSeek (api.deepseek.com/anthropic)
    - ``{scheme}://{netloc}/api/anthropic`` — GLM (open.bigmodel.cn/api/anthropic)
    - ``{scheme}://{netloc}{path-with-/v1-stripped}`` — 路径派生（多协议
      网关，如 OpenCode Zen：OpenAI base ``https://opencode.ai/zen/v1`` 的
      Anthropic 端点是 ``https://opencode.ai/zen/v1/messages``，即去掉尾部
      ``/v1`` 的 base + ``/v1/messages``）。
    - ``{scheme}://{netloc}`` — 裸 origin（聚合中转站，如 new-api/one-api：
      OpenAI base 常为 ``https://relay.com/v1``，其 Anthropic 端点是
      ``https://relay.com/v1/messages``，即 origin + ``/v1/messages``）。
      探测与直连都以 ``{candidate}/v1/messages`` 为目标，故该候选对中转站
      形态正中；对官方 API（DeepSeek/GLM）多一次 404 探测，无害。

    The caller probes each candidate (in parallel) and falls back to the
    LiteLLM sidecar when none answers, so unknown providers keep today's
    behavior.
    """
    parsed = urlsplit(str(api_base or "").strip())
    if parsed.scheme not in _PROXY_SCHEMES or not parsed.netloc:
        return []
    candidates = [
        f"{parsed.scheme}://{parsed.netloc}/anthropic",
        f"{parsed.scheme}://{parsed.netloc}/api/anthropic",
    ]
    stripped_path = (parsed.path or "").rstrip("/")
    if stripped_path == "/v1":
        stripped_path = ""
    else:
        stripped_path = stripped_path.removesuffix("/v1")
    if stripped_path:
        derived = f"{parsed.scheme}://{parsed.netloc}{stripped_path}"
        if derived not in candidates:
            candidates.append(derived)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in candidates:
        candidates.append(origin)
    return candidates


def build_terminal_litellm_start_command(
    *,
    run_dir: str,
    aisbench_config_path: str,
    upstream_api_base: str,
    run_id: str,
    aisbench_log_path: str,
    external_anthropic: Mapping[str, str] | None = None,
) -> str:
    """Build a run-owned LiteLLM startup, port allocation, and config patch command.

    ``external_anthropic`` (external official service + claude-code) switches
    the command to a probe-decided hybrid: candidates from
    :func:`derive_external_anthropic_bases` are probed **in parallel** with one
    ``max_tokens=1`` Anthropic messages call each from the execution host; the
    first candidate (in priority order) returning HTTP 200 **with a JSON body
    containing ``"type"``** patches the AISBench config to point claude-code
    directly at the provider's Anthropic endpoint (protocol stays Anthropic
    end to end — no translation, no tool-pairing loss). The body check guards
    against aggregator gateways (new-api) that serve their HTML admin page
    with HTTP 200 on unknown paths. When no candidate passes, the original
    LiteLLM sidecar path runs unchanged.
    """
    paths = _terminal_litellm_paths(run_dir)
    parsed = urlsplit(str(upstream_api_base or "").strip())
    if not parsed.hostname:
        raise ValueError("LiteLLM upstream must include a host")
    upstream_port = _resolve_upstream_port(parsed)
    seed = int.from_bytes(sha256(str(run_id).encode("utf-8")).digest()[:4], "big")
    start_port = _LITELLM_PORT_MIN + seed % _LITELLM_PORT_COUNT
    q = shlex.quote
    python_patch = (
        "from pathlib import Path; import sys; "
        "p=Path(sys.argv[1]); s=p.read_text(encoding='utf-8'); "
        f"api={LITELLM_API_BASE_PLACEHOLDER!r}; host={LITELLM_HOST_PLACEHOLDER!r}; "
        "assert api in s and host in s, 'LiteLLM endpoint placeholders are missing'; "
        "s=s.replace(api, sys.argv[2]).replace(host, sys.argv[3]); "
        "p.write_text(s, encoding='utf-8')"
    )
    host_probe = (
        "import socket,sys; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); "
        "s.connect((sys.argv[1],int(sys.argv[2]))); print(s.getsockname()[0]); s.close()"
    )
    lock_parent = LITELLM_PORT_LOCK_PATH.rsplit("/", 1)[0]
    resolve_runtime = build_terminal_litellm_resolver_command(
        error_log_path=aisbench_log_path,
        failure_exit_code=46,
        verify_runtime=True,
    )
    core = (
        f"mkdir -p {q(run_dir)} {q(lock_parent)} || {{ "
        "echo '[LiteLLM] failed to create runtime directories' >&2; exit 46; }; "
        f"touch {q(aisbench_log_path)} || {{ "
        "echo '[LiteLLM] failed to create AISBench log' >&2; exit 46; }; "
        f"{resolve_runtime}; "
        f"PROXY_HOST=$(python3 -c {q(host_probe)} {q(parsed.hostname)} {upstream_port} 2>/dev/null) || true; "
        "if [ -z \"$PROXY_HOST\" ]; then PROXY_HOST=$(hostname -I 2>/dev/null | awk '{print $1}'); fi; "
        "if [ -z \"$PROXY_HOST\" ]; then "
        f"echo '[LiteLLM] unable to resolve a host address reachable by Harbor containers' >> {q(aisbench_log_path)}; exit 46; fi; "
        f"exec 9>{q(LITELLM_PORT_LOCK_PATH)}; "
        "flock -w 130 -x 9 || { "
        f"echo '[LiteLLM] failed to acquire proxy port allocation lock' >> {q(aisbench_log_path)}; exit 46; }}; "
        "PROXY_READY=0; PROXY_FATAL=0; PROXY_DEADLINE=$(($(date +%s) + 120)); "
        f"for OFFSET in $(seq 0 127); do PORT=$(({start_port} + OFFSET)); "
        f"if [ \"$PORT\" -gt {_LITELLM_PORT_MIN + _LITELLM_PORT_COUNT - 1} ]; then PORT=$((PORT - {_LITELLM_PORT_COUNT})); fi; "
        "python3 -c 'import socket,sys; s=socket.socket(); s.bind((\"0.0.0.0\",int(sys.argv[1]))); s.close()' \"$PORT\" 2>/dev/null || continue; "
        f": > {q(paths['log'])}; env -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY "
        f"-u all_proxy -u ALL_PROXY -u ftp_proxy -u FTP_PROXY NO_PROXY={q(parsed.hostname)} no_proxy={q(parsed.hostname)} "
        f'"$_AICLUSTERHUB_LITELLM_BIN" --config {q(paths["config"])} '
        f"--host 0.0.0.0 --port \"$PORT\" >> {q(paths['log'])} 2>&1 & PROXY_PID=$!; "
        "PROXY_START=$(sed -E 's/^[0-9]+ \\(.*\\) //' \"/proc/$PROXY_PID/stat\" "
        "2>/dev/null | awk '{print $20}' || true); "
        "case \"$PROXY_START\" in ''|*[!0-9]*) "
        "kill -TERM \"$PROXY_PID\" 2>/dev/null || true; wait \"$PROXY_PID\" 2>/dev/null || true; PROXY_FATAL=1; break;; esac; "
        f"printf '%s\\n%s\\n%s\\n' \"$PROXY_PID\" \"$PROXY_START\" "
        f'"$_AICLUSTERHUB_LITELLM_BIN" > {q(paths["pid"])}; '
        f"echo \"$PORT\" > {q(paths['port'])}; "
        "for _WAIT in $(seq 1 120); do "
        "if ! kill -0 \"$PROXY_PID\" 2>/dev/null; then break; fi; "
        "if curl --noproxy '*' -fsS --connect-timeout 1 \"http://127.0.0.1:$PORT/health/liveliness\" >/dev/null 2>&1; then PROXY_READY=1; break; fi; "
        "if [ \"$(date +%s)\" -ge \"$PROXY_DEADLINE\" ]; then PROXY_FATAL=1; break; fi; sleep 1; done; "
        "if [ \"$PROXY_READY\" = 1 ]; then break; fi; "
        "if kill -0 \"$PROXY_PID\" 2>/dev/null || [ \"$(date +%s)\" -ge \"$PROXY_DEADLINE\" ]; then PROXY_FATAL=1; break; fi; "
        "kill -TERM \"$PROXY_PID\" 2>/dev/null || true; wait \"$PROXY_PID\" 2>/dev/null || true; "
        f"if ! grep -Eqi 'address already in use|errno 98' {q(paths['log'])}; then PROXY_FATAL=1; fi; "
        f"rm -f {q(paths['pid'])} {q(paths['port'])}; [ \"$PROXY_FATAL\" = 1 ] && break; done; "
        "flock -u 9; exec 9>&-; "
        "if [ \"$PROXY_READY\" != 1 ]; then "
        f"echo '[LiteLLM] proxy failed to become ready; last log lines:' >> {q(aisbench_log_path)}; tail -n 80 {q(paths['log'])} >> {q(aisbench_log_path)} 2>&1 || true; exit 46; fi; "
        f"PROXY_BASE=\"http://$PROXY_HOST:$PORT\"; python3 -c {q(python_patch)} {q(aisbench_config_path)} \"$PROXY_BASE\" \"$PROXY_HOST\" || {{ "
        f"echo '[LiteLLM] failed to inject proxy endpoint into AISBench config' >> {q(aisbench_log_path)}; exit 46; }}; "
        f"echo \"[LiteLLM] proxy ready at $PROXY_BASE (pid=$PROXY_PID)\" >> {q(aisbench_log_path)}"
    )
    if not external_anthropic:
        return core

    # 外部官方服务 + claude-code：优先探测厂商 Anthropic 兼容端点（DeepSeek
    # /anthropic、GLM /api/anthropic），命中则把 claude-code 直连过去——协议
    # 端到端 Anthropic，绕开 LiteLLM 翻译在并行工具调用回合丢 tool_call/
    # tool_result 配对的问题（DeepSeek "No tool output found for tool call"
    # 400）。探测带真实 Key 认证，未命中自动回落上方 sidecar 路径。
    anthropic_key = _validate_litellm_secret(
        str(external_anthropic.get("api_key", "")), field="external API key"
    )
    anthropic_model = _validate_litellm_secret(
        str(external_anthropic.get("model", "")), field="external model name"
    )
    candidates = derive_external_anthropic_bases(upstream_api_base)
    if not anthropic_key or not anthropic_model or not candidates:
        return core
    anthropic_body = q(json.dumps({"model": anthropic_model, "max_tokens": 1, "messages": [
        {"role": "user", "content": "ping"},
    ]}))
    # 并行探测：所有候选同时发请求，总耗时收敛到单次探测预算——候选共享
    # 同一主机，串行探测在主机不可达时会把等待按候选数放大（每候选 -m 10）。
    # 命中判定仍按候选优先级取首个通过校验的候选（厂商约定 > 路径派生 >
    # 裸 origin）。三重校验防假阳性：HTTP 200 + Content-Type application/json
    # + 响应体含 "type"（Anthropic messages 响应标志）——new-api 等聚合网关
    # 对未知路径回落 200 的 HTML 管理页，仅看状态码会把 claude-code 指向
    # 不存在的端点。probe_dir 含 $$（shell 展开 PID），不进 shlex.quote。
    probe_dir = "/tmp/.tb_anthropic_probe.$$"
    probe_prologue = f"DIRECT_BASE=; mkdir -p {probe_dir}; "
    for idx, candidate in enumerate(candidates):
        probe_prologue += (
            f"curl -sS -m 10 -o {probe_dir}/{idx}.body "
            "-w '%{http_code} %{content_type}' -X POST "
            f"{q(f'{candidate}/v1/messages')} -H {q('content-type: application/json')} "
            f"-H {q(f'x-api-key: {anthropic_key}')} -H {q('anthropic-version: 2023-06-01')} "
            f"-d {anthropic_body} >{probe_dir}/{idx} 2>/dev/null & "
        )
    probe_prologue += "wait; "
    for idx, candidate in enumerate(candidates):
        probe_prologue += (
            'if [ -z "$DIRECT_BASE" ]; then '
            # read 到 EOF 无换行时已填充变量但返回非零——不可用 || 回退清值
            f'_PROBE_CODE=; _PROBE_CTYPE=; read -r _PROBE_CODE _PROBE_CTYPE < {probe_dir}/{idx} 2>/dev/null || true; '
            'if [ "$_PROBE_CODE" = 200 ] '
            '&& [ "${_PROBE_CTYPE#application/json}" != "$_PROBE_CTYPE" ] '
            f'&& grep -q \'"type"\' {probe_dir}/{idx}.body 2>/dev/null; then '
            f"DIRECT_BASE={q(candidate)}; fi; fi; "
        )
    probe_prologue += f"rm -rf {probe_dir}; "
    direct_patch = (
        "from pathlib import Path; import sys; "
        "p=Path(sys.argv[1]); s=p.read_text(encoding='utf-8'); "
        f"api={LITELLM_API_BASE_PLACEHOLDER!r}; host={LITELLM_HOST_PLACEHOLDER!r}; "
        "assert api in s and host in s, 'AISBench config placeholders are missing'; "
        "s=s.replace(api, sys.argv[2]).replace(host, sys.argv[3]); "
        "p.write_text(s, encoding='utf-8')"
    )
    return (
        probe_prologue
        + 'if [ -n "$DIRECT_BASE" ]; then '
        f"python3 -c {q(direct_patch)} {q(aisbench_config_path)} \"$DIRECT_BASE\" {q(parsed.hostname)} || {{ "
        f"echo '[claude-code] failed to inject direct anthropic endpoint' >> {q(aisbench_log_path)}; exit 46; }}; "
        f"echo \"[claude-code] direct anthropic upstream: $DIRECT_BASE (probe HTTP 200)\" >> {q(aisbench_log_path)}; "
        f"else {core}; fi"
    )


def build_terminal_litellm_cleanup_command(*, run_dir: str) -> str:
    """Build an idempotent cleanup for the LiteLLM process owned by one run."""
    paths = _terminal_litellm_paths(run_dir)
    q = shlex.quote
    return (
        f"if [ -r {q(paths['pid'])} ]; then "
        f"_LITELLM_PID=$(sed -n '1p' {q(paths['pid'])}); "
        f"_LITELLM_START=$(sed -n '2p' {q(paths['pid'])}); "
        f"_LITELLM_OWNER_BIN=$(sed -n '3p' {q(paths['pid'])}); "
        "case \"$_LITELLM_PID:$_LITELLM_START\" in *[!0-9:]*|:*|*:) ;; *) "
        'case "$_LITELLM_OWNER_BIN" in /*) '
        "_LITELLM_CURRENT_START=$(sed -E 's/^[0-9]+ \\(.*\\) //' \"/proc/$_LITELLM_PID/stat\" "
        "2>/dev/null | awk '{print $20}' || true); "
        f"if [ -r \"/proc/$_LITELLM_PID/cmdline\" ] && "
        '[ "$_LITELLM_CURRENT_START" = "$_LITELLM_START" ] && '
        'tr \'\\0\' \' \' < "/proc/$_LITELLM_PID/cmdline" | grep -F -- "$_LITELLM_OWNER_BIN" >/dev/null 2>&1 && '
        f"tr '\\0' ' ' < \"/proc/$_LITELLM_PID/cmdline\" | grep -F -- {q(paths['config'])} >/dev/null 2>&1; then "
        "kill -TERM \"$_LITELLM_PID\" 2>/dev/null || true; "
        "for _KILL_WAIT in $(seq 1 20); do kill -0 \"$_LITELLM_PID\" 2>/dev/null || break; sleep 0.1; done; "
        "kill -KILL \"$_LITELLM_PID\" 2>/dev/null || true; fi;; esac;; esac; fi; "
        f"rm -f {q(paths['pid'])} {q(paths['port'])} {q(paths['config'])}"
    )
