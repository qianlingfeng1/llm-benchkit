"""Build and export the native AISBench API performance and accuracy runs."""

import csv
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from app.shared.aisbench_catalog import resolve_dataset_and_mode
from app.shared.aisbench_config_template import (
    EXTERNAL_VL_CHAT_MODULE_SOURCE,
    parse_terminal_llm_kwargs,
)

FIXED_LENGTH_DATASETS = {"fixed", "gsm8k"}


MODEL_MODULE = EXTERNAL_VL_CHAT_MODULE_SOURCE + '''
import os

from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import VLLMCustomAPIChatStream
from ais_bench.benchmark.models.api_models.vllm_custom_api import VLLMCustomAPIStream


class _EnvironmentKey:
    def __init__(self, **kwargs):
        key = os.environ.get("OPENAI_API_KEY", "")
        super().__init__(api_key="" if key == "EMPTY" else key, **kwargs)


class AccuracyChat(_EnvironmentKey, VLLMExternalVLChat):
    pass


class PerformanceChat(_EnvironmentKey, VLLMCustomAPIChatStream):
    def _get_url(self):
        return urllib.parse.urljoin(self.base_url, "chat/completions")

    async def get_request_body(self, input, max_out_len, output, **kwargs):
        _file_urls_to_base64(input)
        return await super().get_request_body(input, max_out_len, output, **kwargs)


class PerformanceCompletion(_EnvironmentKey, VLLMCustomAPIStream):
    def _get_url(self):
        return urllib.parse.urljoin(self.base_url, "completions")
'''


def check_inputs(args):
    mode = args["mode"]
    dataset = args["dataset"].lower().replace("-", "_")
    dataset = "gsm8k_acc" if mode == "acc" and dataset == "gsm8k" else dataset
    source = Path(args["dataset_path"]).expanduser().resolve() if args["dataset_path"] else None
    tokenizer = Path(args["tokenizer_path"]).expanduser().resolve() if args["tokenizer_path"] else None
    if mode == "perf" and tokenizer is None:
        raise ValueError("Performance mode requires --tokenizer-path.")
    if tokenizer is not None and not tokenizer.is_dir():
        raise ValueError("--tokenizer-path must point to a local tokenizer directory.")
    native = None
    if mode == "perf" and dataset in FIXED_LENGTH_DATASETS:
        if not args["dataset_count"]:
            raise ValueError("Fixed-length performance requires a positive --dataset-count.")
        if dataset == "gsm8k":
            # The catalog groups both normal and shared-prefix runs under prefix_cache.
            spec, _ = resolve_dataset_and_mode(dataset, "prefix_cache")
            native = spec.benchmark_dataset_name(mode)
            source = source or spec.raw_path
            if source.is_dir():
                source = source / ("GSM8K.jsonl" if (source / "GSM8K.jsonl").is_file() else "test.jsonl")
            if not source.is_file() or source.suffix.lower() != ".jsonl":
                raise ValueError(f"Missing GSM8K JSONL file at {source}. Set --dataset-path to a JSONL file "
                                 "or a directory containing GSM8K.jsonl or test.jsonl.")
        elif source:
            raise ValueError("Use -Dataset Custom for an existing JSONL or CSV file.")
    else:
        if source is None or not source.exists():
            raise ValueError("Set -DatasetPath to a Windows upload or an existing remote Linux path.")
        if dataset == "custom":
            if not source.is_file() or source.suffix.lower() not in {".csv", ".jsonl"}:
                raise ValueError("A custom dataset must be a .jsonl or .csv file.")
        else:
            allowed = {"gpqa", "aime2025", "aime2026", "gsm8k_acc", "livecodebench",
                       "textvqa", "mmmu", "mmmu_pro"} if mode == "acc" else {"textvqa"}
            if dataset not in allowed:
                raise ValueError(f"Unsupported {mode} dataset. Choose from: {', '.join(sorted(allowed))}, Custom"
                                 + (", Fixed, GSM8K." if mode == "perf" else "."))
            spec, _ = resolve_dataset_and_mode(dataset, "raw_copy")
            # The file-based TextVQA template uses the same image conversion
            # at the transport layer for streaming and regular requests.
            native = spec.benchmark_dataset_name("acc" if dataset == "textvqa" else mode)
    if args["api_type"] == "completion" and (mode == "acc" or dataset == "textvqa"):
        raise ValueError("Accuracy and TextVQA use the Chat Completions API.")
    return dataset, source, native, tokenizer


def prepare_api_benchmark(job, args, inputs, python, run, cache, *, prefix_warmup=False):
    dataset, source, native, tokenizer = inputs
    mode = args["mode"]
    prefix = args.get("prefix_cache")
    if prefix_warmup:
        args = dict(args, concurrency=prefix["dp"], output_length=1, request_rate=0)
    configs = job / "configs"
    models = configs / "models"
    models.mkdir(parents=True)
    (job / "llm_benchkit_aisbench_api.py").write_text(MODEL_MODULE, encoding="utf-8")
    api_class = ("AccuracyChat" if mode == "acc"
                 else "PerformanceCompletion" if args["api_type"] == "completion" else "PerformanceChat")
    generation = parse_terminal_llm_kwargs(args["llm_call_kwargs"])
    if dataset in FIXED_LENGTH_DATASETS:
        generation.setdefault("ignore_eos", True)
    if dataset == "gsm8k":
        generation.setdefault("temperature", 0)
    model = dict(type=f"llm_benchkit_aisbench_api.{api_class}", attr="service", abbr="llm-benchkit-api",
                 path=str(tokenizer) if tokenizer else "", model=args["model"],
                 request_rate=args["request_rate"] if mode == "perf" else 0,
                 use_timestamp=False, retry=2, url=args["api_base"].rstrip("/"),
                 max_out_len=args["output_length"], batch_size=args["concurrency"],
                 trust_remote_code=args["trust_remote_code"], generation_kwargs=generation)
    if mode == "acc" or dataset == "gsm8k":
        model["pred_postprocessor"] = dict(
            type="ais_bench.benchmark.utils.postprocess.model_postprocessors.extract_non_reasoning_content"
        )
    (models / "llm_benchkit_api.py").write_text(f"models = {[model]!r}\n", encoding="utf-8")
    if dataset == "fixed":
        source = job / "fixed.jsonl"
        run(python, "-B", __file__, "fixed", tokenizer, source, str(args["input_length"]),
            str(args["output_length"]), str(args["dataset_count"]))
    elif dataset == "gsm8k":
        split_dir = job / "gsm8k"
        if not prefix_warmup:
            flags = ["--trust-remote-code"] if args["trust_remote_code"] else []
            if prefix:
                session = [args["api_base"].rstrip("/"), args["model"], prefix["session"]]
                flags.extend(["--prefix-config", json.dumps(dict(prefix, session=session))])
            run(python, "-B", Path(__file__).with_name("gsm8k_perf.py"), source, tokenizer, split_dir,
                cache / "gsm8k", str(args["input_length"]), str(args["dataset_count"]), *flags)
        source = split_dir
    dataset_configs = configs / "datasets"
    dataset_configs.mkdir()
    run(python, "-B", __file__, "dataset", native or "custom", source,
        dataset_configs / "llm_benchkit_dataset.py", mode)
    options = ["--config-dir", configs, "--models", "llm_benchkit_api", "--datasets", "llm_benchkit_dataset", "--debug"]
    if args["dataset_count"] and dataset != "gsm8k":
        options.extend(["--num-prompts", str(args["dataset_count"])])
    if not args["warmup"]:
        options.extend(["--num-warmups", "0"])
    if mode == "perf":
        options.extend(["--mode", "perf", "--summarizer", "default_perf"])
    else:
        options.extend(["--mode", "all", "--merge-ds", "--dump-eval-details"])
    return [python, "-B", __file__, "cli", *options]


def api_results(work, output, mode):
    artifact_dirs = {"performances", "predictions", "results", "summary"}
    files = sorted(path for path in work.rglob("*") if path.is_file()
                   and artifact_dirs.intersection(path.relative_to(work).parts))
    if files:
        with zipfile.ZipFile(output / "aisbench-results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(work).as_posix())
    if mode == "perf":
        reports = [path for path in files if "performances" in path.parts and path.suffix == ".json"]
        metrics = {}
        for path in reports:
            report = json.loads(path.read_text(encoding="utf-8"))
            table = path.with_suffix(".csv")
            if table.is_file():
                with table.open(encoding="utf-8-sig", newline="") as stream:
                    report["Latency"] = [
                        row for row in csv.DictReader(stream)
                        if row.get("Performance Parameters") in {"E2EL", "TTFT", "TPOT", "ITL"}
                    ]
            metrics[path.stem] = report
        return metrics
    reports = [path for path in files if path.parent.name == "summary" and path.suffix == ".csv"]
    if reports:
        with reports[-1].open(encoding="utf-8-sig", newline="") as stream:
            return [row for row in csv.DictReader(stream)
                    if row.get("llm-benchkit-api") not in {None, "", "-", "--", "N/A"}]
    return []


def write_dataset_config(name, source, output, mode):
    import ais_bench.benchmark
    from mmengine.config import Config

    if name == "custom":
        from ais_bench.benchmark.datasets.custom import make_custom_dataset_config

        if mode == "acc":
            check_answers(source)
        meta = source.with_name(source.name + ".meta.json")
        if source.suffix.lower() == ".csv":
            normalized = output.parent / source.with_suffix(".jsonl").name
            csv_to_jsonl(source, normalized)
            source = normalized
        config = {"path": str(source)}
        if meta.is_file():
            config["meta_path"] = str(meta)
        custom = make_custom_dataset_config(config)
        prompt = custom["infer_cfg"]["prompt_template"]
        if isinstance(prompt["template"], tuple):
            # This AISBench revision returns a one-element tuple for unlabeled QA.
            prompt["template"] = prompt["template"][0]
        answer = custom["reader_cfg"].get("output_column")
        if answer and isinstance(prompt["template"], str):
            prompt["template"] = prompt["template"].replace("{" + answer + "}", "")
        datasets = [custom]
    else:
        root = Path(ais_bench.benchmark.__file__).parent / "configs" / "datasets"
        config_file, = root.rglob(f"{name}.py")
        original = Config.fromfile(config_file)
        datasets = [item for key, values in original.items() if key.endswith("_datasets") for item in values]
        if not datasets:
            raise ValueError(f"No AISBench datasets were defined in {config_file}.")
    for item in datasets:
        if "path" in item:
            item["path"] = str(source)
    Config(dict(llm_benchkit_datasets=datasets), format_python_code=False).dump(output)


def csv_to_jsonl(source, output):
    # The AISBench CSV loader leaves request token limits as strings.
    with source.open(encoding="utf-8-sig", newline="") as csv_stream, output.open("w", encoding="utf-8") as jsonl:
        for line, row in enumerate(csv.DictReader(csv_stream), start=2):
            for field in ("max_out_len", "max_tokens"):
                if field in row:
                    try:
                        row[field] = int(row[field])
                    except (ValueError, TypeError) as error:
                        raise ValueError(f"CSV line {line} needs an integer {field}.") from error
            jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_fixed_dataset(tokenizer_path, output, input_length, output_length, count):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False, local_files_only=True)
    with output.open("w", encoding="utf-8") as stream:
        for index in range(count):
            text = f"Request {index + 1}:" + " Report a concise fact." * input_length
            ids = tokenizer.encode(text, add_special_tokens=False)[:input_length]
            prompt = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
            if len(tokenizer.encode(prompt, add_special_tokens=False)) != input_length:
                raise ValueError(f"The tokenizer could not round-trip exactly {input_length} prompt tokens.")
            stream.write(json.dumps(dict(question=prompt, max_out_len=output_length), ensure_ascii=False) + "\n")


def check_answers(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in stream if line.strip())
        else:
            rows = csv.DictReader(stream)
        count = 0
        for count, row in enumerate(rows, 1):
            if (not isinstance(row, dict) or not {"question", "answer"} <= row.keys()
                    or row["answer"] in (None, "")):
                raise ValueError(f"Custom accuracy row {count} needs question and a nonempty answer.")
        if not count:
            raise ValueError("The custom accuracy dataset has no rows.")


if __name__ == "__main__":
    operation, *arguments = sys.argv[1:]
    if operation == "dataset":
        name, source, output, mode = arguments
        write_dataset_config(name, Path(source), Path(output), mode)
    elif operation == "fixed":
        tokenizer, output, *sizes = arguments
        generate_fixed_dataset(tokenizer, Path(output), *map(int, sizes))
    elif operation == "cli":
        from ais_bench.benchmark.datasets.utils.datasets import MM_APIS

        # The pinned AISBench partitioner matches multimodal models by name.
        # Register the two Chat adapters within this runner process.
        MM_APIS.extend(["llm_benchkit_aisbench_api.AccuracyChat", "llm_benchkit_aisbench_api.PerformanceChat"])
        from ais_bench.benchmark.cli.main import main

        sys.argv[1:] = arguments
        sys.exit(main())
