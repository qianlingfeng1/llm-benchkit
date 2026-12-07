"""Runtime helpers for the official AISBench Harbor agent image.

The official image keeps AISBench and Harbor in ``/opt/venvs/harbor`` while
the platform invokes non-interactive ``docker exec`` shells.  This module
keeps the shell contract in one place and manages the documented offline
agent bundles on the shared ``/home`` mount.
"""

from __future__ import annotations

import shlex

TERMINALBENCH_AGENT_DEPS_ROOT = "/home/jiguang/inference/agent-deps"
TERMINALBENCH_AGENT_DEPS_LOCK = "/home/jiguang/inference/.aiclusterhub-locks/terminal-agent-deps.lock"
# 锁等待上限：持有者正常下载（每包 curl --max-time 7200）远小于此值时必然
# 释放；超时即失败，不再让上层 SSH 命令无限期阻塞。
TERMINALBENCH_AGENT_DEPS_LOCK_WAIT_SECONDS = 1800
# 僵尸锁判定：持有者被 SIGKILL 或容器被销毁时 trap 无法释放锁目录，且 PID
# 跨容器命名空间不可比对，因此判活依据 owner 文件的时间戳（持有者每开始
# 下载一个新包都会 touch 刷新）。强抢是安全的：下载先写 .part.$$ 唯一临时
# 文件再原子 mv，并发至多造成重复下载，不会产生损坏的包。
TERMINALBENCH_AGENT_DEPS_LOCK_STALE_MINUTES = 10
# mkdir 成功与 owner 写入之间的竞争窗口：无 owner 的新锁在宽限期内不可抢。
TERMINALBENCH_AGENT_DEPS_LOCK_GRACE_MINUTES = 1
TERMINALBENCH_AGENT_DEPS_BASE_URL = (
    "https://aisbench.obs.cn-north-4.myhuaweicloud.com/others/agent_offline_pack"
)
# These are the OS variants currently published in the agent offline-pack
# bucket for both supported Harbor agents. Keep this list aligned with the
# registry rather than probing nonexistent optional archives: the preflight
# must not fail a run because an unused OS variant returns 404.
TERMINALBENCH_AGENT_DEPS_OS_IDS = (
    "ubuntu-22.04",
    "ubuntu-24.04",
    "debian-12",
)
TERMINALBENCH_AGENT_DEPS_ARCHES = {
    "ubuntu-22.04": ("x86_64", "aarch64"),
    "ubuntu-24.04": ("x86_64", "aarch64"),
    "debian-12": ("x86_64", "aarch64"),
}
TERMINALBENCH_AGENT_DEPS_AGENTS = frozenset({"mini-swe-agent", "claude-code"})


def build_terminalbench_harbor_activation_prefix() -> str:
    """Return a shell prefix that activates the official Harbor venv.

    ``agent_env`` is defined in ``/etc/bash.bashrc`` after an interactive
    shell guard, so it is not available to the platform's non-interactive
    ``bash -c`` calls.  Sourcing the activation script directly is equivalent
    and remains compatible with older images where the script is absent.
    """

    return (
        "if [ -r /opt/venvs/harbor/bin/activate ]; then "
        ". /opt/venvs/harbor/bin/activate; "
        "fi; "
    )


def build_terminalbench_agent_deps_prepare_command(
    agent_name: str,
    agent_deps_path: str,
    *,
    proxy_url: str = "",
    failure_exit_code: int | None = 1,
) -> str:
    """Build an idempotent command that prepares all documented bundles.

    The command intentionally downloads every supported OS variant for the
    detected architecture. Harbor selects the matching archive inside each
    trial container, whose base image is not known during platform preflight.
    """

    if agent_name not in TERMINALBENCH_AGENT_DEPS_AGENTS:
        raise ValueError(f"agent does not use an offline dependency bundle: {agent_name}")
    if not agent_deps_path.startswith("/home/jiguang/inference/"):
        raise ValueError("agent dependency path must be under /home/jiguang/inference")

    q = shlex.quote
    failure = f"exit {int(failure_exit_code)}" if failure_exit_code is not None else "false"
    proxy_setup = ""
    # 企业代理普遍做 TLS 拦截（自签 CA 重签证书），系统 CA 校验必失败
    # （curl: (60) self-signed certificate in certificate chain）。代理在场时
    # 放宽下载工具的 TLS 校验；直连保持严格校验（命令串与原先一致）。
    curl_tls = "-k " if proxy_url else ""
    wget_tls = "--no-check-certificate " if proxy_url else ""
    if proxy_url:
        quoted_proxy = q(proxy_url)
        proxy_setup = (
            f"export http_proxy={quoted_proxy} https_proxy={quoted_proxy} "
            f"HTTP_PROXY={quoted_proxy} HTTPS_PROXY={quoted_proxy}; "
        )

    # A mkdir lock avoids concurrent first-run downloads without relying on a
    # host package. The lock directory carries an `owner` timestamp file that
    # the holder refreshes before every bundle download; waiters reclaim the
    # lock when the marker expires (holder SIGKILLed or container destroyed,
    # which the EXIT trap cannot cover). Stealing is safe because downloads
    # write unique `.part.$$` temporaries and finish with an atomic `mv`.
    lock = q(TERMINALBENCH_AGENT_DEPS_LOCK)
    root = q(agent_deps_path)
    os_ids = " ".join(q(value) for value in TERMINALBENCH_AGENT_DEPS_OS_IDS)
    base_url = q(TERMINALBENCH_AGENT_DEPS_BASE_URL)
    agent = q(agent_name)
    # 僵尸判定探针：锁目录（无 owner，宽限期）/ owner 文件（超过阈值即过期）。
    grace_probe = (
        "$(find \"$_TB_LOCK\" -maxdepth 0 "
        f"-mmin +{TERMINALBENCH_AGENT_DEPS_LOCK_GRACE_MINUTES} -print 2>/dev/null)"
    )
    stale_probe = (
        "$(find \"$_TB_LOCK/owner\" "
        f"-mmin +{TERMINALBENCH_AGENT_DEPS_LOCK_STALE_MINUTES} -print 2>/dev/null)"
    )
    return (
        f"mkdir -p {root} {q(TERMINALBENCH_AGENT_DEPS_LOCK.rsplit('/', 1)[0])} || {{ "
        f"echo '[Terminal-Bench] unable to create agent dependency directory' >&2; {failure}; }}; "
        "case \"$(uname -m 2>/dev/null || true)\" in "
        "x86_64|amd64) _TB_ARCH=x86_64 ;; "
        "aarch64|arm64) _TB_ARCH=aarch64 ;; "
        "*) echo '[Terminal-Bench] unsupported host architecture for agent dependencies' >&2; "
        f"{failure} ;; esac; "
        # 无锁快路径：下载协议（.part.$$ 临时文件 + 原子 mv）保证已存在的包
        # 必然完整，全部命中且 tar 校验通过时直接放行，不参与锁竞争。
        "_TB_ALL_CACHED=1; "
        "for _TB_OS in " + os_ids + "; do "
        f"_TB_FILE={root}/{agent}-$_TB_OS-$_TB_ARCH.tar.gz; "
        "if ! [ -s \"$_TB_FILE\" ] || ! tar -tzf \"$_TB_FILE\" >/dev/null 2>&1; then "
        "_TB_ALL_CACHED=0; break; fi; done; "
        "if [ \"$_TB_ALL_CACHED\" != 1 ]; then "
        f"_TB_LOCK={lock}; _TB_LOCK_HELD=0; "
        "_TB_DEADLINE=$(( $(date +%s) + " + str(TERMINALBENCH_AGENT_DEPS_LOCK_WAIT_SECONDS) + " )); "
        "while [ \"$(date +%s)\" -lt \"$_TB_DEADLINE\" ]; do "
        "if mkdir \"$_TB_LOCK\" 2>/dev/null; then _TB_LOCK_HELD=1; break; fi; "
        "if [ ! -f \"$_TB_LOCK/owner\" ]; then "
        f"if [ -n \"{grace_probe}\" ]; then "
        "rm -rf \"$_TB_LOCK\" 2>/dev/null || true; "
        "echo '[Terminal-Bench] reclaimed stale agent dependency lock (no owner marker)' >&2; fi; "
        f"elif [ -n \"{stale_probe}\" ]; then "
        "rm -rf \"$_TB_LOCK\" 2>/dev/null || true; "
        "echo '[Terminal-Bench] reclaimed stale agent dependency lock (owner marker expired)' >&2; fi; "
        "sleep 5; done; "
        "if [ \"$_TB_LOCK_HELD\" != 1 ]; then "
        "echo \"[Terminal-Bench] timed out waiting for agent dependency lock: $_TB_LOCK\" >&2; "
        "echo '[Terminal-Bench] another run may still be downloading, or a stale lock must be removed manually' >&2; "
        f"{failure}; fi; "
        "printf '%s %s %s\\n' \"$$\" \"$(date +%s)\" \"$(hostname 2>/dev/null || echo unknown)\" "
        "> \"$_TB_LOCK/owner\" 2>/dev/null || true; "
        # 释放时机：仅在成功获取之后注册——等待超时者从未持有锁，无锁可释放；
        # trap 前移反而会让超时者误删其他进程持有的锁（偷锁）。owner 文件使
        # 锁目录非空，故用 rm -rf 而非 rmdir。
        "trap 'rm -rf \"$_TB_LOCK\" 2>/dev/null || true' EXIT INT TERM; "
        f"{proxy_setup}"
        "for _TB_OS in " + os_ids + "; do "
        f"_TB_FILE={root}/{agent}-$_TB_OS-$_TB_ARCH.tar.gz; "
        "if [ -s \"$_TB_FILE\" ] && tar -tzf \"$_TB_FILE\" >/dev/null 2>&1; then "
        "echo \"[Terminal-Bench] agent dependency cached: $_TB_FILE\"; continue; fi; "
        # 每开始一个新包下载就刷新 owner 时间戳：慢链路长下载不被误判为僵尸。
        "touch \"$_TB_LOCK/owner\" 2>/dev/null || true; "
        "_TB_TMP=\"$_TB_FILE.part.$$.$RANDOM\"; rm -f \"$_TB_TMP\"; "
        f"_TB_URL={base_url}/{agent}/\"{agent_name}-$_TB_OS-$_TB_ARCH.tar.gz\"; "
        "echo \"[Terminal-Bench] downloading agent dependency: $_TB_URL\"; "
        "if command -v curl >/dev/null 2>&1; then "
        "if ! curl " + curl_tls + "--fail --location --retry 5 --retry-delay 5 --connect-timeout 30 "
        "--max-time 7200 --output \"$_TB_TMP\" \"$_TB_URL\"; then "
        "rm -f \"$_TB_TMP\"; " + failure + "; fi; "
        "elif command -v wget >/dev/null 2>&1; then "
        "if ! wget " + wget_tls + "--timeout=30 --tries=5 --waitretry=5 -O \"$_TB_TMP\" \"$_TB_URL\"; then "
        "rm -f \"$_TB_TMP\"; " + failure + "; fi; "
        "else echo '[Terminal-Bench] curl or wget is required to download agent dependencies' >&2; "
        f"rm -f \"$_TB_TMP\"; {failure}; fi; "
        "if ! tar -tzf \"$_TB_TMP\" >/dev/null 2>&1; then "
        "echo \"[Terminal-Bench] downloaded agent dependency is not a valid tar.gz: $_TB_FILE\" >&2; "
        f"rm -f \"$_TB_TMP\"; {failure}; fi; "
        "mv -f \"$_TB_TMP\" \"$_TB_FILE\"; "
        "done; "
        "else echo \"[Terminal-Bench] agent dependencies already cached: all bundles "
        "validated for $_TB_ARCH\"; "
        "fi"
    )
