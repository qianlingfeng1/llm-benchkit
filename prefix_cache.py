"""Options and two-phase execution for GSM8K prefix cache performance runs."""

import argparse
import math
import random
from urllib.parse import urlsplit

from api_benchmark import api_results
from prefix_metrics import aggregate, save_phase, save_reports, snapshot


def parse_rate(text):
    text = text.strip()
    value = float(text.removesuffix("%"))
    percent = value * 100 if not text.endswith("%") and value <= 1 else value
    if not 0 <= percent <= 100:
        raise argparse.ArgumentTypeError("repeat rate must be between 0% and 100%")
    # The original backend passes the percentage to AISBench with six significant digits.
    return float(format(percent, ".6g")) / 100


def add_arguments(parser):
    group = parser.add_argument_group("GSM8K prefix cache performance")
    group.add_argument("--prefix-cache", action="store_const", dest="dataset_type", const="prefix_cache",
                       help="Generate shared prompts and run prefix warmup before the full test")
    group.add_argument("--dataset-type", "--dataset_type", choices=("normal", "prefix_cache"))
    group.add_argument("--repeat-rate", "--repeat_rate", type=parse_rate, help="Shared ratio, e.g. 90%% or 0.9")
    group.add_argument("--prefix-num", "--prefix_num", type=int, help="Distinct prefix questions (default 1)")
    group.add_argument("--dp", type=int, help="Warmup copies per prefix and warmup concurrency (default 1)")
    group.add_argument("--prefix-test", "--prefix_test", action=argparse.BooleanOptionalAction, default=None,
                       help="Run prefix warmup and measure cache counters (default on)")
    group.add_argument("--seed", type=int, help="Separator and length seed. 0 or omitted selects a random seed")
    group.add_argument("--prefix-session", help="Separate history of used prefix questions for this model and API")
    group.add_argument("--pod-info", "--pod_info", action="append",
                       help="Comma-separated host:port metrics endpoints. Defaults to the API host")
    group.add_argument("--npu-num", "--npu_num", type=int, help="Device count for per-device throughput")
    for name in ("mean", "std", "min", "max"):
        group.add_argument(f"--length-{name}", f"--length_{name}", type=float if name == "std" else int,
                           help="Optional Gaussian mean/std or uniform min/max input lengths")


def metrics_endpoints(values, base):
    if values is None:
        return [f"{base.scheme}://{base.netloc}/metrics"]
    endpoints = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            url = urlsplit(item if "://" in item else "http://" + item)
            if (url.scheme not in {"http", "https"} or not url.hostname or not url.port
                    or url.username is not None or url.query or url.fragment
                    or url.path not in {"", "/", "/metrics"} or any(c.isspace() for c in item)):
                raise ValueError("--pod-info expects comma-separated host:port endpoints")
            endpoints.append(f"{url.scheme}://{url.netloc}/metrics")
    return list(dict.fromkeys(endpoints))


def options(args, base):
    fields = ("repeat_rate", "prefix_num", "dp", "prefix_test", "seed", "prefix_session", "pod_info",
              "npu_num", "length_mean", "length_std", "length_min", "length_max")
    if args.dataset_type != "prefix_cache":
        if any(getattr(args, field) is not None for field in fields):
            raise ValueError("Prefix cache arguments require --prefix-cache")
        return None
    if args.mode != "perf" or args.dataset.lower() != "gsm8k":
        raise ValueError("--prefix-cache requires --mode perf --dataset GSM8K")
    for field in ("prefix_num", "dp", "npu_num", "length_mean", "length_min", "length_max"):
        if getattr(args, field) is not None and getattr(args, field) < 1:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    if args.seed is not None and args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    if (args.length_mean is None) != (args.length_std is None):
        raise ValueError("Supply --length-mean and --length-std together")
    if args.length_std is not None and (not math.isfinite(args.length_std) or args.length_std < 0):
        raise ValueError("--length-std must be finite and nonnegative")
    if (args.length_min is None) != (args.length_max is None):
        raise ValueError("Supply --length-min and --length-max together")
    low, high = args.length_min, args.length_max
    if low is not None and low > high:
        low, high = high, low
    return dict(
        prefix_test=args.prefix_test is not False, dp=args.dp or 1, prefix_num=args.prefix_num or 1,
        repeat_rate=0.9 if args.repeat_rate is None else args.repeat_rate,
        seed=args.seed or random.SystemRandom().randint(1, 2147483647),
        session=args.prefix_session or "default",
        pod_info=metrics_endpoints(args.pod_info, base), npu_num=args.npu_num or 1,
        length_mean=args.length_mean, length_std=args.length_std, length_min=low, length_max=high,
        prepare_only=args.prepare_only,
    )


def run_phases(output, summary, warmup_launcher, launcher, evaluate):
    config = summary["prefix_cache"]
    endpoints = config["pod_info"] if config["prefix_test"] else []
    job = output / "runtime"
    warmup = job / "prefix_warmup"
    phases = {
        "warmup": dict(status="not_run", experiment_dir=None),
        "full_test": dict(status="not_run", experiment_dir=None, metrics={}),
    }
    steps = []
    if config["prefix_test"]:
        steps.append(("warmup", warmup_launcher, warmup, warmup, config["dp"] * config["prefix_num"], 0))
    steps.append(("full_test", launcher, job, output, summary["dataset_count"], summary["request_rate"]))
    summary.update(metrics={}, prefix_cache_metrics={})
    for name, command, phase_job, destination, count, rate in steps:
        print(f"Starting {name}: {count} requests", flush=True)
        log = destination / "benchmark.log"
        before = snapshot(endpoints) if endpoints else None
        exit_code = evaluate(command, phase_job, log)
        hits = aggregate(before, snapshot(endpoints), log) if endpoints else {}
        work = phase_job / "aisbench"
        metrics = api_results(work, destination, "perf")
        report = metrics.get("gsm8k", {})
        complete = (exit_code == 0 and report.get("Total Requests", {}).get("total") == count
                    and report.get("Success Requests", {}).get("total") == count
                    and report.get("Failed Requests", {}).get("total") == 0)
        phase = phases[name]
        phase["status"] = "completed" if complete else "incomplete_or_error"
        phase["experiment_dir"], row = save_phase(output, work, log, report, rate, config["npu_num"])
        if name == "warmup":
            summary["prefix_warmup"] = dict(**phase, aisbench_exit_code=exit_code, metrics=metrics,
                                            prefix_cache_metrics=hits)
        else:
            phase["metrics"] = row
            summary.update(aisbench_exit_code=exit_code, metrics=metrics, prefix_cache_metrics=hits)
        if not complete:
            print(f"Incomplete {name}. Stopping prefix cache benchmark.", flush=True)
            break
    save_reports(output, phases, summary["prefix_cache_metrics"])
    summary["status"] = "completed" if phases["full_test"]["status"] == "completed" else "incomplete_or_error"
    return int(summary["status"] != "completed")
