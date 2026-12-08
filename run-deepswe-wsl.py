"""WSL worker for run-deepswe-wsl.ps1."""

import base64
import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit
from uuid import uuid4

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR / "lib"))

from app.shared.aisbench_catalog import (  # noqa: E402
    DEEPSWE_MINI_ROOT,
    DEEPSWE_ROOT,
    find_harbor_dataset_acquisition,
)
from app.shared.aisbench_config_template import (  # noqa: E402
    generate_deepswe_config,
    parse_terminal_llm_kwargs,
)
from app.shared.harbor_agent_network import (  # noqa: E402
    _render_harbor_egress_gost_config,
    _render_harbor_ownership_compose,
)
from app.shared.terminal_agent_runtime import TERMINALBENCH_AGENT_DEPS_BASE_URL  # noqa: E402
from api_benchmark import api_results, check_inputs, prepare_api_benchmark  # noqa: E402

AGENT = "mini-swe-agent"
ARROW_REQUIREMENT = "pyarrow==20.0.0"
UV_VERSION = "0.9.5"
UV_WHEEL_HASH = "6507bbbcd788553ec4ad5a96fa19364dc0f58b023e31d79868773559a83ec181"
DATASETS = {
    "deepswe": ("deep-swe", DEEPSWE_ROOT),
    "deepswe-mini": ("deep-swe-mini", DEEPSWE_MINI_ROOT),
}


def run(*args, capture=False, **kwargs):
    result = subprocess.run(
        args, check=True, text=True, stdout=subprocess.PIPE if capture else None, **kwargs
    )
    return result.stdout.strip() if capture else None


def preflight(agent_mode):
    if platform.machine() != "x86_64" or sys.version_info < (3, 10):
        raise ValueError("Use an x86_64 WSL 2 distribution with Python 3.10 or newer.")
    required = ("git", "curl", "tar", "docker") if agent_mode else ("git", "curl")
    missing = [command for command in required if not shutil.which(command)]
    if missing:
        raise ValueError("Missing WSL commands: " + ", ".join(missing))
    if not agent_mode:
        return
    try:
        docker_os = run("docker", "info", "--format", "{{.OSType}}", capture=True,
                        stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip()
        if "permission denied" in detail.lower():
            raise ValueError(
                "The selected WSL user cannot access Docker. "
                "Use -WslUser with an account that has Docker access."
            ) from error
        raise ValueError(f"Cannot connect to Docker in WSL: {detail}") from error
    if docker_os != "linux":
        raise ValueError("Enable Linux Docker Engine access in the selected WSL distribution.")
    run("docker", "compose", "version")
    run("docker", "buildx", "version")


def wsl_path(path):
    if path.startswith("/"):
        return Path(path).resolve()
    return Path(run("wslpath", "-a", "-u", path, capture=True)).resolve()


def prepare_dataset(cache, root, local_path):
    acquisition = find_harbor_dataset_acquisition(root)
    if local_path:
        dataset = wsl_path(local_path)
    else:
        checkout = cache / acquisition.target_dir_name
        if not checkout.exists():
            print(f"Downloading dataset from {acquisition.url}", flush=True)
            with TemporaryDirectory(dir=cache) as staging:
                clone = Path(staging) / "source"
                run("git", "clone", "--depth", "1", acquisition.url, clone)
                if not list((clone / acquisition.subpath).glob("*/task.toml")):
                    raise ValueError("The downloaded dataset has no Harbor tasks.")
                clone.rename(checkout)
        dataset = checkout / acquisition.subpath
    manifests = sorted(dataset.glob("*/task.toml"))
    if not manifests:
        raise ValueError(f"No Harbor tasks found directly under {dataset}")
    try:
        revision = run("git", "-C", dataset, "rev-parse", "HEAD", capture=True,
                       stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        revision = None
    return dataset, revision, len(manifests)


def prepare_uv(cache):
    uv = cache / f"uv-{UV_VERSION}"
    if uv.is_file():
        return uv
    with urllib.request.urlopen(f"https://pypi.org/pypi/uv/{UV_VERSION}/json", timeout=30) as response:
        packages = json.load(response)["urls"]
    url = next(package["url"] for package in packages if package["digests"]["sha256"] == UV_WHEEL_HASH)
    with TemporaryDirectory(dir=cache) as staging:
        wheel = Path(staging) / "uv.whl"
        run("curl", "-fsSL", "--retry", "3", "-o", wheel, url)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != UV_WHEEL_HASH:
            raise ValueError("uv wheel checksum mismatch.")
        with zipfile.ZipFile(wheel) as archive:
            member = next(name for name in archive.namelist() if name.endswith(".data/scripts/uv"))
            binary = Path(staging) / "uv"
            binary.write_bytes(archive.read(member))
        binary.chmod(0o755)
        binary.rename(uv)
    return uv


def prepare_runtime(cache, versions):
    fingerprint = hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()[:16]
    runtime = cache / f"runtime-{fingerprint}"
    venv = runtime / "venv"
    executable = venv / "bin" / "ais_bench"
    marker = runtime / ".ready"
    if marker.is_file() and executable.is_file():
        return executable
    print("Installing the repository-pinned AISBench and Harbor runtime", flush=True)
    runtime.mkdir(exist_ok=True)
    uv = prepare_uv(cache)
    run(uv, "venv", "--python", "3.12", "--seed", "--clear", venv)
    pip = (venv / "bin" / "python", "-m", "pip")
    wheel = f"torch-{versions['TORCH_VERSION']}-cp312-cp312-manylinux_2_28_x86_64.whl"
    torch_base = "https://aisbench.obs.cn-north-4.myhuaweicloud.com/images/benchmark/dependencies/"
    run(*pip, "install", torch_base + quote(wheel))
    with TemporaryDirectory(dir=runtime) as staging:
        source = Path(staging)
        for name in ("AISBENCH", "HARBOR"):
            checkout = source / name.lower()
            run("git", "init", "-q", checkout)
            run("git", "-C", checkout, "fetch", "--depth", "1",
                versions[f"{name}_REPOSITORY"], versions[f"{name}_COMMIT"])
            run("git", "-C", checkout, "checkout", "-q", "--detach", "FETCH_HEAD")
        requirements = source / "agent.txt"
        original = (source / "aisbench" / "requirements" / "agent.txt").read_text(encoding="utf-8")
        requirements.write_text(
            "\n".join(line for line in original.splitlines() if "AISBench/harbor" not in line) + "\n",
            encoding="utf-8",
        )
        run(*pip, "install", source / "aisbench", "-r", requirements, source / "harbor",
            ARROW_REQUIREMENT)
    run(venv / "bin" / "python", "-c",
        "from importlib.metadata import version; import sys; "
        "assert version('harbor') == sys.argv[1]; "
        "from ais_bench.benchmark.tasks.custom_tasks.harbor_agent_task import HarborAgentTask",
        versions["HARBOR_VERSION"])
    marker.touch()
    return executable


def prepare_api_runtime(executable):
    python = executable.parent / "python"
    check = "import ais_bench.benchmark.datasets.custom"
    try:
        run(python, "-c", check, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        # Runtime caches created before API modes were added may contain an
        # Arrow wheel that requires NumPy 2, while AISBench requires NumPy 1.
        run(python, "-m", "pip", "install", ARROW_REQUIREMENT)
        run(python, "-c", check)


def prepare_agent(cache):
    # Both registered DeepSWE datasets use Debian 12 x86_64 task images.
    deps = cache / "agent-deps" / AGENT
    deps.mkdir(parents=True, exist_ok=True)
    filename = f"{AGENT}-debian-12-x86_64.tar.gz"
    bundle = deps / filename
    if not bundle.is_file():
        print(f"Downloading {filename}", flush=True)
        with TemporaryDirectory(dir=deps) as staging:
            archive = Path(staging) / filename
            run("curl", "-fSL", "--retry", "3", "--connect-timeout", "30",
                "-o", archive, f"{TERMINALBENCH_AGENT_DEPS_BASE_URL}/{AGENT}/{filename}")
            run("tar", "-tzf", archive, stdout=subprocess.DEVNULL)
            archive.rename(bundle)
    return deps


def write_config(job, task_name, dataset, deps, args):
    gost = job / "gost.yaml"
    compose = job / "harbor-compose.yaml"
    gost.write_text(_render_harbor_egress_gost_config(), encoding="utf-8")
    compose.write_text(
        _render_harbor_ownership_compose("deepswe", gost_config_path=str(gost)),
        encoding="utf-8",
    )
    model = args["model"].removeprefix("hosted_vllm/").removeprefix("openai/")
    base = args["api_base"].rstrip("/")
    config = generate_deepswe_config(
        model=f"openai/{model}",
        api_base=base,
        api_key="${OPENAI_API_KEY}",
        task_name=task_name,
        dataset_path=json.dumps(str(dataset), ensure_ascii=False)[1:-1],
        n_attempts=args["attempts"],
        n_concurrent_trials=args["concurrency"],
        timeout_multiplier=args["timeout_multiplier"],
        llm_call_kwargs_text=args["llm_call_kwargs"],
        agent_name=AGENT,
        agent_deps_path=str(deps),
        ownership_compose_path=json.dumps(str(compose), ensure_ascii=False)[1:-1],
    )
    path = job / "deepswe_config.py"
    compile(config, str(path), "exec")
    path.write_text(config, encoding="utf-8")
    return path


def run_evaluation(launcher, job, work, log_path, key, run_id, api_host):
    env = dict(
        os.environ,
        OPENAI_API_KEY=key,
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(filter(None, (str(job), os.environ.get("PYTHONPATH")))),
        PATH=str(launcher[0].parent) + os.pathsep + os.environ["PATH"],
        AICLUSTERHUB_TERMINAL_RUN_ID=run_id,
    )
    if api_host in {"localhost", "127.0.0.1", "::1"}:
        for variable in ("NO_PROXY", "no_proxy"):
            env[variable] = ",".join(filter(None, (env.get(variable), api_host)))
    command = [*launcher, "--work-dir", work]
    with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
        command, env=env, cwd=job, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        try:
            for line in process.stdout:
                safe = line.replace(key, "[redacted]") if key != "EMPTY" else line
                print(safe, end="", flush=True)
                log.write(safe)
                log.flush()
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            raise
        return process.wait()


def summarize(work, expected):
    counts = dict(passed=0, failed=0, exceptions=0)
    seen = set()
    for path in work.rglob("details/*/result.json"):
        trial = json.loads(path.read_text(encoding="utf-8"))
        name = trial["trial_name"]
        if name in seen:
            raise ValueError(f"Duplicate Harbor trial result: {name}")
        seen.add(name)
        score = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if trial.get("exception_info") or type(score) not in (int, float) or score not in (0, 1):
            counts["exceptions"] += 1
        else:
            counts["passed" if score == 1 else "failed"] += 1
    scored = counts["passed"] + counts["failed"]
    return dict(
        **counts,
        expected_trials=expected,
        completed_trials=len(seen),
        pass_rate=counts["passed"] / expected,
        average_reward=counts["passed"] / scored if scored else None,
    )


def main():
    args = json.loads(base64.b64decode(os.environ.pop("AICLUSTERHUB_DEEPSWE_INPUT")))
    key = args.pop("api_key")
    # The incoming key is only available to the AISBench process, not downloads or git.
    os.environ.pop("OPENAI_API_KEY", None)
    mode = args.get("mode", "agent")
    agent_mode = mode == "agent"
    if agent_mode:
        task_name, root = DATASETS[args["dataset"].lower()]
    else:
        inputs = check_inputs(args, wsl_path)
        task_name = f"{mode}-{inputs[0]}"
    base = urlsplit(args["api_base"])
    if agent_mode and base.hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Use a URL reachable from Docker, such as host.docker.internal on Docker Desktop.")
    if not math.isfinite(args["timeout_multiplier"]) or args["timeout_multiplier"] < 0.1:
        raise ValueError("TimeoutMultiplier must be finite and at least 0.1.")
    if any(char.isspace() or char in '"\\' for char in args["model"]):
        raise ValueError("Use the exact service model ID without spaces or quotes.")
    if any(char.isspace() or char in '"\\' for char in args["api_base"]):
        raise ValueError("Percent-encode spaces and quotes in the API base URL.")
    parse_terminal_llm_kwargs(args["llm_call_kwargs"])
    preflight(agent_mode)

    cache = Path.home() / ".cache" / "aiclusterhub-deepswe"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    versions = dict(
        line.split("=", 1)
        for line in (PACKAGE_DIR / "versions.env").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    )
    with (cache / "prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if agent_mode:
            dataset, revision, task_count = prepare_dataset(cache, root, args["dataset_path"])
        executable = prepare_runtime(cache, versions)
        if agent_mode:
            deps = prepare_agent(cache)
        else:
            prepare_api_runtime(executable)

    run_id = f"{task_name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    output = wsl_path(args["output_directory"]) / run_id
    output.mkdir(parents=True)
    job = cache / "runs" / run_id
    job.mkdir(mode=0o700, parents=True)
    if agent_mode:
        config = write_config(job, task_name, dataset, deps, args)
        launcher = [executable, config, "--mode", "agent", "--debug"]
        print(f"Dataset: {dataset} ({task_count} tasks; revision: {revision or 'local'})")
    else:
        launcher = prepare_api_benchmark(job, args, inputs, executable, run)
    print(f"Windows output: {run('wslpath', '-w', output, capture=True)}")
    print(f"WSL artifacts: {job}")
    summary = dict(mode=mode, dataset=args["dataset"], model=args["model"], concurrency=args["concurrency"],
                   aisbench_commit=versions["AISBENCH_COMMIT"], harbor_commit=versions["HARBOR_COMMIT"],
                   wsl_artifacts=str(job))
    if agent_mode:
        summary.update(dataset_revision=revision, task_count=task_count, agent=AGENT,
                       attempts=args["attempts"], timeout_multiplier=args["timeout_multiplier"])
    else:
        summary.update(dataset_count=args["dataset_count"] or None, output_length=args["output_length"],
                       api_type=args["api_type"])
        if mode == "perf":
            summary.update(request_rate=args["request_rate"])
            if inputs[0] == "fixed":
                summary.update(input_length=args["input_length"])
    if args["prepare_only"]:
        summary["status"] = "prepared"
        status = 0
    else:
        work = job / "aisbench"
        exit_code = run_evaluation(launcher, job, work, output / "benchmark.log", key, run_id,
                                   base.hostname)
        summary["aisbench_exit_code"] = exit_code
        if agent_mode:
            summary.update(summarize(work, task_count * args["attempts"]))
            incomplete = summary["exceptions"] or summary["completed_trials"] != summary["expected_trials"]
        else:
            summary["metrics"] = api_results(work, output, mode)
            incomplete = not summary["metrics"]
            if mode == "acc":
                failed = 0
                for path in work.glob("*/predictions/*/*_failed.jsonl"):
                    with path.open(encoding="utf-8") as stream:
                        failed += sum(bool(line.strip()) for line in stream)
                summary["failed_requests"] = failed
                incomplete = incomplete or bool(failed)
        status = int(bool(exit_code or incomplete))
        summary["status"] = "incomplete_or_error" if status else "completed"
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"DeepSWE setup or evaluation failed: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
