"""llm-benchkit: Run AISBench performance, accuracy, and DeepSWE on the current Linux host."""

import argparse
import getpass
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
from api_benchmark import FIXED_LENGTH_DATASETS, api_results, check_inputs, prepare_api_benchmark  # noqa: E402
import prefix_cache  # noqa: E402

AGENT = "mini-swe-agent"
ARROW_REQUIREMENT = "pyarrow==20.0.0"
UV_VERSION = "0.9.5"
UV_WHEEL_HASHES = {
    "x86_64": "6507bbbcd788553ec4ad5a96fa19364dc0f58b023e31d79868773559a83ec181",
    "aarch64": "48a3542835d37882ff57d1ff91b757085525d98756712fa61cf9941d3dda8ebf",
}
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
    architecture = platform.machine()
    if sys.platform != "linux" or architecture not in UV_WHEEL_HASHES or sys.version_info < (3, 10):
        raise ValueError("Use an x86_64 or aarch64 Linux host with Python 3.10 or newer.")
    if agent_mode and architecture != "x86_64":
        raise ValueError(
            f"DeepSWE and DeepSWE-mini Agent evaluations require an x86_64 Linux "
            f"execution host for their task images; detected {architecture}. "
            "Run the benchmark on x86_64 and point it at the model API."
        )
    required = ("git", "curl", "tar", "docker") if agent_mode else ("git", "curl")
    missing = [command for command in required if not shutil.which(command)]
    if missing:
        raise ValueError("Missing Linux commands: " + ", ".join(missing))
    if not agent_mode:
        return
    try:
        docker_os = run("docker", "info", "--format", "{{.OSType}}", capture=True,
                        stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip()
        if "permission denied" in detail.lower():
            raise ValueError(
                "The current Linux user cannot access Docker. Use an account with Docker access."
            ) from error
        raise ValueError(f"Cannot connect to Docker on the Linux host: {detail}") from error
    if docker_os != "linux":
        raise ValueError("Enable Linux Docker Engine access for the current user.")
    run("docker", "compose", "version")
    run("docker", "buildx", "version")


def prepare_dataset(cache, root, local_path):
    acquisition = find_harbor_dataset_acquisition(root)
    if local_path:
        dataset = Path(local_path).expanduser().resolve()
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
    architecture = platform.machine()
    expected_hash = UV_WHEEL_HASHES[architecture]
    uv = cache / f"uv-{UV_VERSION}-{architecture}"
    if uv.is_file():
        return uv
    with urllib.request.urlopen(f"https://pypi.org/pypi/uv/{UV_VERSION}/json", timeout=30) as response:
        packages = json.load(response)["urls"]
    url = next(package["url"] for package in packages if package["digests"]["sha256"] == expected_hash)
    with TemporaryDirectory(dir=cache) as staging:
        wheel = Path(staging) / "uv.whl"
        run("curl", "-fsSL", "--retry", "3", "-o", wheel, url)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected_hash:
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
    architecture = platform.machine()
    wheel = f"torch-{versions['TORCH_VERSION']}-cp312-cp312-manylinux_2_28_{architecture}.whl"
    if architecture == "aarch64":
        torch_base = "https://download.pytorch.org/whl/cpu/"
    else:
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


def prepare_api_runtime(python, *, install_missing):
    check = "import ais_bench.benchmark.datasets.custom"
    try:
        run(python, "-c", check, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        if not install_missing:
            raise ValueError(f"The current Python cannot load AISBench datasets: {error.stderr.strip()}") from error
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=str.lower, choices=("agent", "perf", "acc"), default="agent",
                        help="Agent requires x86_64 Linux; perf and acc also support aarch64 Linux")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--api-base", required=True, help="OpenAI API base URL, typically ending in /v1")
    parser.add_argument("--model", required=True, help="Model ID exposed by the serving API")
    parser.add_argument("--no-auth", action="store_true", help="Use an endpoint that requires no API key")
    parser.add_argument("--dataset-path", help="Local dataset file or directory. GSM8K perf defaults to bundled questions")
    parser.add_argument("--tokenizer-path", help="Tokenizer directory on this Linux host (required for perf)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow custom Python code from a trusted tokenizer directory for GSM8K perf")
    parser.add_argument("--agent-deps-path", help="Existing directory of Agent bundles for the task images")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, help="Defaults to 5 for agent, 60 for perf and acc")
    parser.add_argument("--timeout-multiplier", type=float, default=1.0)
    parser.add_argument("--llm-call-kwargs", help="Generation parameters, e.g. 'temperature=0, top_p=0.95'")
    parser.add_argument("--input-length", type=int, default=2048, help="Prompt tokens for Fixed or GSM8K perf (2048)")
    parser.add_argument("--output-length", type=int, default=2048, help="Maximum output tokens (2048)")
    parser.add_argument("--dataset-count", type=int, help="Defaults to 120 for Fixed or GSM8K perf, otherwise all")
    parser.add_argument("--request-rate", type=float, default=0, help="Requests per second, 0 for unlimited")
    parser.add_argument("--api-type", type=str.lower, choices=("chat", "completion"), default="chat")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output-directory", default="llm-benchkit-results", help="Parent directory on this Linux host")
    parser.add_argument("--use-current-runtime", action="store_true",
                        help="Use AISBench installed in the current Python without installing runtime packages")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare the run without making model requests")
    prefix_cache.add_arguments(parser)
    args = parser.parse_args()
    if args.mode == "agent" and args.dataset.lower() not in DATASETS:
        parser.error("--dataset must be DeepSWE or DeepSWE-mini for agent mode")
    if args.mode != "agent" and args.agent_deps_path:
        parser.error("--agent-deps-path requires --mode agent")
    if args.trust_remote_code and (args.mode != "perf" or args.dataset.lower() != "gsm8k"):
        parser.error("--trust-remote-code requires --mode perf --dataset GSM8K")
    if args.concurrency is None:
        args.concurrency = 5 if args.mode == "agent" else 60
    if args.dataset_count is None:
        args.dataset_count = 120 if args.mode == "perf" and args.dataset.lower() in FIXED_LENGTH_DATASETS else 0
    if args.llm_call_kwargs is None:
        args.llm_call_kwargs = {
            "agent": "temperature=1, top_p=0.95, max_tokens=16384",
            "perf": "temperature=0",
            "acc": "temperature=0.6, top_p=0.95",
        }[args.mode]
    if min(args.attempts, args.concurrency, args.input_length, args.output_length) < 1:
        parser.error("attempts, concurrency, input length, and output length must be positive")
    if args.dataset_count < 0 or not math.isfinite(args.request_rate) or args.request_rate < 0:
        parser.error("dataset count and request rate must be finite and nonnegative")
    if not math.isfinite(args.timeout_multiplier) or args.timeout_multiplier < 0.1:
        parser.error("--timeout-multiplier must be finite and at least 0.1")
    try:
        base = urlsplit(args.api_base)
        port = base.port
    except ValueError as error:
        parser.error(str(error))
    if (base.scheme not in {"http", "https"} or not base.hostname or port == 0 or
            base.username is not None or base.query or base.fragment or
            base.path.rstrip("/").endswith("/completions") or
            any(char.isspace() or char in '"\\' for char in args.api_base)):
        parser.error("--api-base must be an HTTP(S) API base URL such as http://model-host:8000/v1")
    if not args.model or any(char.isspace() or char in '"\\' for char in args.model):
        parser.error("--model must be the service model ID without spaces or quotes")
    try:
        args.prefix_cache = prefix_cache.options(args, base)
    except ValueError as error:
        parser.error(str(error))
    return vars(args), base


def main():
    args, base = parse_args()
    mode = args["mode"]
    agent_mode = mode == "agent"
    if agent_mode:
        task_name, root = DATASETS[args["dataset"].lower()]
    else:
        inputs = check_inputs(args)
        task_name = f"{mode}-{inputs[0]}"
    if agent_mode and base.hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Use a model API URL reachable from the Docker task containers.")
    parse_terminal_llm_kwargs(args["llm_call_kwargs"])
    preflight(agent_mode)

    import fcntl

    # Only the AISBench child process receives the model key.
    key = os.environ.pop("OPENAI_API_KEY", "")
    if args["prepare_only"]:
        key = ""
    elif args["no_auth"]:
        key = "EMPTY"
    elif not key.strip():
        if not sys.stdin.isatty():
            raise ValueError("Set OPENAI_API_KEY for unattended runs, or use --no-auth.")
        key = getpass.getpass("OpenAI-compatible API key: ")
        if not key.strip():
            raise ValueError("Supply an API key or use --no-auth.")

    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = cache_home / "llm-benchkit"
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
        existing_runtime = args["use_current_runtime"]
        python = Path(sys.executable) if existing_runtime else prepare_runtime(cache, versions).parent / "python"
        if agent_mode:
            if existing_runtime:
                run(python, "-c", "from ais_bench.benchmark.tasks.custom_tasks.harbor_agent_task import HarborAgentTask")
            if args["agent_deps_path"]:
                deps = Path(args["agent_deps_path"]).expanduser().resolve()
                if not list(deps.glob(f"{AGENT}-*.tar.gz")):
                    raise ValueError(f"No {AGENT} offline bundles found in {deps}")
            else:
                deps = prepare_agent(cache)
        else:
            prepare_api_runtime(python, install_missing=not existing_runtime)

    run_id = f"{task_name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    output = Path(args["output_directory"]).expanduser().resolve() / run_id
    output.mkdir(mode=0o700, parents=True)
    job = output / "runtime"
    job.mkdir(mode=0o700)
    work = job / "aisbench"
    prefix = args["prefix_cache"]
    warmup_launcher = None
    print(f"Output directory: {output}", flush=True)
    if agent_mode:
        config = write_config(job, task_name, dataset, deps, args)
        launcher = [
            python, "-B", "-c", "from ais_bench.benchmark.cli.main import main; raise SystemExit(main())",
            config, "--mode", "agent", "--debug",
        ]
        print(f"Dataset: {dataset} ({task_count} tasks; revision: {revision or 'local'})")
    else:
        launcher = prepare_api_benchmark(job, args, inputs, python, run, cache)
        if prefix and prefix["prefix_test"]:
            warmup_launcher = prepare_api_benchmark(job / "prefix_warmup", args, inputs, python, run, cache,
                                                    prefix_warmup=True)
    summary = dict(mode=mode, dataset=args["dataset"], model=args["model"], concurrency=args["concurrency"],
                   aisbench_commit=None if existing_runtime else versions["AISBENCH_COMMIT"],
                   harbor_commit=None if existing_runtime else versions["HARBOR_COMMIT"],
                   runtime_python=str(python), runtime_source="current_python" if existing_runtime else "pinned",
                   raw_artifacts=str(work) if not args["prepare_only"] else None)
    if agent_mode:
        summary.update(dataset_revision=revision, task_count=task_count, agent=AGENT,
                       attempts=args["attempts"], timeout_multiplier=args["timeout_multiplier"])
    else:
        summary.update(dataset_count=args["dataset_count"] or None, output_length=args["output_length"],
                       api_type=args["api_type"])
        if mode == "perf":
            summary.update(request_rate=args["request_rate"])
            if inputs[0] in FIXED_LENGTH_DATASETS:
                summary.update(input_length=args["input_length"])
            if inputs[0] == "gsm8k":
                summary.update(dataset_path=str(inputs[1]), generated_dataset=str(job / "gsm8k" / "test.jsonl"),
                               tokenizer_path=str(inputs[3]), trust_remote_code=args["trust_remote_code"])
    if prefix:
        prefix_file = job / "prefix_warmup" / "gsm8k" / "test.jsonl"
        summary.update(prefix_cache=prefix, generated_prefix=str(prefix_file),
                       prefix_ids=json.loads((job / "gsm8k" / "prefix_ids.json").read_text()))
    if args["prepare_only"]:
        summary["status"] = "prepared"
        status = 0
    elif prefix:
        def evaluate(command, phase_job, log):
            return run_evaluation(command, phase_job, phase_job / "aisbench", log, key, run_id, base.hostname)

        status = prefix_cache.run_phases(output, summary, warmup_launcher, launcher, evaluate)
    else:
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
        sys.exit(f"llm-benchkit setup or evaluation failed: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
