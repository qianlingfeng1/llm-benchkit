"""Build normal or shared-prefix GSM8K splits for the native AISBench template."""

import argparse
import hashlib
import json
import os
import random
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def read_questions(source):
    questions = []
    with source.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            question = row.get("question") if isinstance(row, dict) else None
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{source}:{number} needs a nonempty question string.")
            questions.append(question)
    if not questions:
        raise ValueError(f"No GSM8K questions in {source}.")
    return questions


def resize_question(tokenizer, question, length, *, correct=True):
    # Match generate_dataset.create_dataset: repeat IDs without separators,
    # then correct once if decoding changed token boundaries.
    def resize(ids):
        if not ids:
            raise ValueError("A GSM8K question encoded to zero tokens.")
        if len(ids) < length:
            ids = ids * ((length + len(ids) - 1) // len(ids))
        return tokenizer.decode(ids[:length], skip_special_tokens=True)

    text = resize(tokenizer.encode(question, add_special_tokens=False))
    if not correct:
        return text
    corrected = tokenizer.encode(text, add_special_tokens=False)
    return text if len(corrected) == length else resize(corrected)


def resize_samples(tokenizer, samples, length):
    with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 4, 8)) as pool:
        yield from pool.map(lambda question: resize_question(tokenizer, question, length), samples)


def write_prompts(output, prompts):
    with output.open("w", encoding="utf-8") as stream:
        for prompt in prompts:
            stream.write(json.dumps({"question": prompt, "answer": "none"}, ensure_ascii=False) + "\n")


def generate_dataset(source, tokenizer, output, length, count):
    questions = read_questions(source)
    samples = [questions[random.randint(0, len(questions) - 1)] for _ in range(count)]
    write_prompts(output, resize_samples(tokenizer, samples, length))


def pick_prefix_ids(size, path, number, prepare_only):
    """Match DataPicker's session-wide draw without replacement across Linux processes."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        picked = set(map(int, path.read_text().split())) if path.exists() else set()
        if size - len(picked) < number:
            raise ValueError(f"Only {size - len(picked)} unused GSM8K prefixes remain. "
                             "Use a new --prefix-session to start a fresh draw.")
        indices = []
        for _ in range(number):
            index = random.choice(list(set(range(size)) - picked))
            picked.add(index)
            indices.append(index)
        if not prepare_only:
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(f"{i}\n" for i in sorted(picked)))
            temp.replace(path)
    return indices


def sample_lengths(config, count):
    # The variable-length generator has its own RNG, separate from the question picker.
    mean, std = config["length_mean"], config["length_std"]
    low, high = config["length_min"], config["length_max"]
    rng = random.Random(config["seed"])
    if mean is None:
        return [rng.randint(low, high) for _ in range(count)]
    lengths = []
    for _ in range(count):
        length = round(rng.gauss(mean, std)) if std else mean
        lengths.append(max(low or 1, min(length, high) if high else length))
    return lengths


def separator(tokenizer, rng):
    # Decode each of the three distinct IDs separately, including special tokens.
    seen, pieces = set(), []
    vocab_size = len(tokenizer)
    if vocab_size < 3:
        raise ValueError("Prefix generation requires at least 3 vocabulary entries.")
    for _ in range(30):
        token = rng.randint(0, vocab_size - 1)
        if token in seen:
            continue
        try:
            pieces.append(tokenizer.decode([token]))
        except Exception:
            # Custom tokenizers can raise their own exceptions for unused IDs.
            continue
        seen.add(token)
        if len(seen) == 3:
            break
    if len(seen) < 3:
        warnings.warn(f"Only {len(seen)} distinct separator tokens decoded in 30 attempts.")
    return "".join(pieces)


def prepare_prefix_splits(source, tokenizer, split_dir, cache, length, count, config):
    questions = read_questions(source)
    rate, dp, number = config["repeat_rate"], config["dp"], config["prefix_num"]
    variable = config["length_mean"] is not None or config["length_min"] is not None
    lengths = sample_lengths(config, count) if variable else [length] * count
    # The original variable mode rounds, while fixed mode truncates.
    common = [round(n * rate) if variable else int(n * rate) for n in lengths]
    max_common = max(common)
    indices = []
    if max_common or not variable:
        scope = hashlib.sha256(source.read_bytes() + json.dumps(config["session"]).encode()).hexdigest()
        history = cache / "prefix" / scope / "picked_ids.txt"
        indices = pick_prefix_ids(len(questions), history, number, config["prepare_only"])
        prefixes = list(resize_samples(tokenizer, [questions[i] for i in indices], max_common))
    else:
        prefixes = [""] * number

    warmup = split_dir.parent / "prefix_warmup" / "gsm8k"
    for directory in (warmup, split_dir):
        directory.mkdir(parents=True)
        (directory / "train.jsonl").touch()
    (split_dir / "prefix_ids.json").write_text(json.dumps(indices) + "\n")
    write_prompts(warmup / "test.jsonl", (text for text in prefixes for _ in range(dp)))
    output = split_dir / "test.jsonl"
    if rate == 1:
        # At 100% the full dataset cycles the DP-expanded warmup file.
        write_prompts(output, (prefixes[(i // dp) % number] for i in range(count)))
        return

    # Each row seeds its separator anew. Suffix sampling continues from the last row's RNG.
    rng = random.Random()
    separators = []
    for i in range(count):
        rng.seed(config["seed"] + i)
        separators.append(separator(tokenizer, rng))
    samples = [questions[rng.randint(0, len(questions) - 1)] for _ in range(count)]
    suffix_lengths = [n - c - 3 for n, c in zip(lengths, common)]
    if min(suffix_lengths) < 0:
        warnings.warn("Less than 3 tokens left for the separator. The original prefix algorithm "
                      "can exceed the target length. Reduce --repeat-rate or use 100%.")
    pool_length = max(1, max(suffix_lengths)) if variable else suffix_lengths[0]

    def prompts():
        for i, suffix in enumerate(resize_samples(tokenizer, samples, pool_length)):
            prefix = prefixes[i % number]
            if variable:
                prefix = resize_question(tokenizer, prefix, common[i], correct=False) if common[i] else ""
                size = suffix_lengths[i]
                suffix = resize_question(tokenizer, suffix, size, correct=False) if size > 0 else ""
            yield prefix + separators[i] + suffix

    write_prompts(output, prompts())


def cache_key(source, tokenizer_path, trust_remote_code):
    # A standalone runner can see different datasets and tokenizers with the same basename.
    digest = hashlib.sha256(source.read_bytes())
    digest.update(f"{tokenizer_path}:{version('transformers')}:{trust_remote_code}".encode())
    for path in sorted(tokenizer_path.iterdir()):
        if path.suffix in {".json", ".model", ".txt", ".tiktoken", ".py"} and path.is_file():
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_split(source, tokenizer_path, split_dir, cache, length, count, trust_remote_code, prefix_config=None):
    def load_tokenizer():
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=trust_remote_code, local_files_only=True)

    if prefix_config:
        prepare_prefix_splits(source, load_tokenizer(), split_dir, cache, length, count, prefix_config)
        return
    directory = cache / cache_key(source, tokenizer_path, trust_remote_code)
    directory.mkdir(parents=True, exist_ok=True)
    dataset = directory / f"GSM8K-in{length}-num{count}-{tokenizer_path.name}.jsonl"
    if not dataset.is_file():
        print(f"Generating {dataset}", flush=True)
        with TemporaryDirectory(dir=directory) as staging:
            temporary = Path(staging) / dataset.name
            generate_dataset(source, load_tokenizer(), temporary, length, count)
            # Publish a complete file only. Concurrent runs use the first completed draw.
            try:
                os.link(temporary, dataset)
            except FileExistsError:
                pass
    else:
        print(f"Reusing {dataset}", flush=True)
    split_dir.mkdir()
    (split_dir / "train.jsonl").touch()
    shutil.copyfile(dataset, split_dir / "test.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer_path", type=Path)
    parser.add_argument("split_dir", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("length", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--prefix-config", type=json.loads)
    prepare_split(**vars(parser.parse_args()))
