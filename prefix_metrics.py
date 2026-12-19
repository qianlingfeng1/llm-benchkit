"""Read vLLM counter deltas and export the original prefix performance reports."""

import csv
import json
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener


COUNTERS = ("hbm_queries", "external_queries", "hbm_hits", "external_hits")


def parse_counters(text, kind):
    normal, external = {}, {}
    for line in text.splitlines():
        if "model_name" not in line or f"prefix_cache_{kind}_total" not in line:
            continue
        engine = re.search(r'engine="(\d+)"', line)
        if not engine:
            continue
        try:
            value = float(line.split()[-1])
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if f"external_prefix_cache_{kind}_total" in line:
            target = external
        elif f"vllm:prefix_cache_{kind}_total" in line:
            target = normal
        else:
            continue
        target[int(engine[1])] = int(value) if value.is_integer() else value
    return normal, external


def fetch_pod(endpoint):
    # Match the original sampler's query and hit reads. Never forward the model API key.
    opener = build_opener(ProxyHandler({}))
    metrics = {}
    for kind in ("queries", "hits"):
        try:
            with opener.open(endpoint, timeout=30) as response:
                normal, external = parse_counters(response.read().decode("utf-8"), kind)
        except (OSError, ValueError, HTTPException) as error:
            print(f"Cannot collect {kind} from {endpoint}: {error}", flush=True)
            normal, external = {}, {}
        metrics["hbm_" + kind] = normal
        metrics["external_" + kind] = external
    return urlsplit(endpoint).netloc, metrics


def snapshot(endpoints):
    with ThreadPoolExecutor(max_workers=min(8, len(endpoints))) as pool:
        return dict(pool.map(fetch_pod, endpoints))


def hit_rate(data, tier):
    queries = data[tier + "_queries"]
    return data[tier + "_hits"] / queries if queries else 0.0


def aggregate(before, after, log):
    totals = dict.fromkeys(COUNTERS, 0)
    skipped = []
    rows = []

    def row(name, data):
        rates = []
        for tier in ("hbm", "external"):
            hits, queries = data[tier + "_hits"], data[tier + "_queries"]
            rates.append(f"{hit_rate(data, tier):.2%}  {hits}/{queries}")
        return f"{name}  " + "  ".join(rates)

    for pod in sorted(before):
        start, end = before[pod], after.get(pod, {})
        engines = start.get("hbm_queries", {}).keys()
        # All four counters, at both boundaries, must cover the same nonempty engine set.
        if not engines or any(s.get(k, {}).keys() != engines for s in (start, end) for k in COUNTERS):
            skipped.append(pod)
            continue
        delta = {k: sum(end[k][e] - start[k][e] for e in engines) for k in COUNTERS}
        for key in COUNTERS:
            totals[key] += delta[key]
        rows.append(row(pod, delta))

    lines = ["Prefix cache hit summary", "scope  hbm_hit_rate  hbm(hit/query)  external_hit_rate  external(hit/query)"]
    if rows:
        lines.extend([*rows, row("ALL_PODS", totals)])
    else:
        lines.append("No valid prefix cache metrics found.")
    if skipped:
        lines.append("Skipped PODs: " + ", ".join(skipped))
    message = "\n".join(lines)
    print(message, flush=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\n" + message + "\n")
    if not rows:
        return {}
    return dict(hbm_hit_rate=hit_rate(totals, "hbm"), external_hit_rate=hit_rate(totals, "external"),
                **totals, skipped_pods=skipped)


def performance_row(report, experiment, request_rate, devices):
    """Map AISBench JSON and per-request CSV to the original aisbench_result.csv columns."""
    rows = {}
    for path in experiment.glob("performances/*/gsm8k.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["Performance Parameters"]: row for row in csv.DictReader(stream)}

    # Keep save_file.py's missing-value sentinels only in the compatibility exports.
    def value(data, key, column="total", *, divisor=1, missing=99999):
        raw = data.get(key, {}).get(column)
        if raw not in (None, "", "-", "N/A"):
            return float(str(raw).split()[0]) / divisor
        return missing

    qps = value(report, "Request Throughput", missing=None)
    return {
        "current_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_len": value(rows, "InputTokens", "Average"),
        "output_len": value(rows, "OutputTokens", "Average"),
        "total_req": value(report, "Total Requests"),
        "max_cc": str(report.get("Max Concurrency", {}).get("total", 99999)),
        "cc": value(report, "Concurrency"),
        "rr": format(request_rate, ".6g"),
        "TTFT avg": value(rows, "TTFT", "Average"),
        "TTFT P90": value(rows, "TTFT", "P90"),
        "TPOT avg": value(rows, "TPOT", "Average"),
        "TPOT SLO_P90": value(rows, "TPOT", "P90"),
        "E2E_time": value(report, "Benchmark Duration", divisor=1000),
        "output_throughput": value(report, "Output Token Throughput"),
        "single_output_throughput": value(report, "Output Token Throughput", divisor=devices),
        "E2E_throughput": value(report, "Total Token Throughput", missing=9999),
        "single_E2E_throughput": value(report, "Total Token Throughput", divisor=devices, missing=9999),
        "qps": qps if qps is not None else 9999,
        "qpm": qps * 60 if qps is not None else 9999,
        "input_token_throughput": value(report, "Input Token Throughput", missing=9999),
        "prefill_token_throughput": value(report, "Prefill Token Throughput", missing=9999),
        "E2EL avg": value(rows, "E2EL", "Average", missing=9999),
        "E2EL P90": value(rows, "E2EL", "P90", missing=9999),
    }


def save_phase(output, work, log, report, rate, devices):
    experiment = next(work.glob("*/performances/*/gsm8k.json"), None)
    if not experiment:
        return None, {}
    directory = experiment.parents[2]
    shutil.copyfile(log, directory / "aisbench_raw.log")
    shutil.copyfile(log, output / "aisbench_raw.log")
    with (output / "aisbench_all.log").open("ab") as combined, log.open("rb") as src:
        shutil.copyfileobj(src, combined)
        combined.write(b"\n")
    row = performance_row(report, directory, rate, devices)
    with (output / "aisbench_result.csv").open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    return str(directory), row


def save_reports(output, phases, hit_metrics):
    full = phases["full_test"]
    payload = dict(schema_version=1, warmup=phases["warmup"], full_test=full, prefix_cache_metrics=hit_metrics)
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    filename = "prefix_cache_metrics.json"
    (output / filename).write_text(data, encoding="utf-8")
    if full["experiment_dir"]:
        (Path(full["experiment_dir"]) / filename).write_text(data, encoding="utf-8")
