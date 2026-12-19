"""Build the normal fixed-length GSM8K split used by the original AISBench runner."""

import argparse
import hashlib
import json
import os
import random
import shutil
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


def resize_question(tokenizer, question, length):
    # Match generate_dataset.create_dataset: repeat IDs without separators,
    # then correct once if decoding changed token boundaries.
    def resize(ids):
        if not ids:
            raise ValueError("A GSM8K question encoded to zero tokens.")
        repeats = (length + len(ids) - 1) // len(ids)
        return tokenizer.decode((ids * repeats)[:length], skip_special_tokens=True)

    text = resize(tokenizer.encode(question, add_special_tokens=False))
    corrected = tokenizer.encode(text, add_special_tokens=False)
    return text if len(corrected) == length else resize(corrected)


def generate_dataset(source, tokenizer, output, length, count):
    questions = read_questions(source)
    samples = [questions[random.randint(0, len(questions) - 1)] for _ in range(count)]
    with output.open("w", encoding="utf-8") as stream, ThreadPoolExecutor(
        max_workers=min(os.cpu_count() or 4, 8)
    ) as pool:
        for prompt in pool.map(lambda question: resize_question(tokenizer, question, length), samples):
            stream.write(json.dumps({"question": prompt, "answer": "none"}, ensure_ascii=False) + "\n")


def cache_key(source, tokenizer_path, trust_remote_code):
    # A standalone runner can see different datasets and tokenizers with the same basename.
    digest = hashlib.sha256(source.read_bytes())
    digest.update(f"{tokenizer_path}:{version('transformers')}:{trust_remote_code}".encode())
    for path in sorted(tokenizer_path.iterdir()):
        if path.suffix in {".json", ".model", ".txt", ".tiktoken", ".py"} and path.is_file():
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_split(source, tokenizer_path, split_dir, cache, length, count, trust_remote_code):
    directory = cache / cache_key(source, tokenizer_path, trust_remote_code)
    directory.mkdir(parents=True, exist_ok=True)
    dataset = directory / f"GSM8K-in{length}-num{count}-{tokenizer_path.name}.jsonl"
    if not dataset.is_file():
        from transformers import AutoTokenizer

        print(f"Generating {dataset}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=trust_remote_code, local_files_only=True
        )
        with TemporaryDirectory(dir=directory) as staging:
            temporary = Path(staging) / dataset.name
            generate_dataset(source, tokenizer, temporary, length, count)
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
    prepare_split(**vars(parser.parse_args()))
