"""Offline checks for GSM8K routing, prompt construction and request settings."""

import json
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import api_benchmark
import gsm8k_perf

RUNNER = runpy.run_path(str(Path(api_benchmark.__file__).with_name("run-benchmark.py")))


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(map(chr, ids))


class Gsm8kPerfTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.tokenizer = self.root / "tokenizer"
        self.tokenizer.mkdir()
        self.source = self.root / "test.jsonl"
        self.source.write_text('{"question":"ab","answer":"42"}\n{"question":"1234567"}\n', encoding="utf-8")

    def parse(self, *extra, mode="perf"):
        argv = ["run-benchmark.py", "--mode", mode, "--dataset", "GSM8K", "--model", "example",
                "--api-base", "http://localhost:8000/v1", "--tokenizer-path", str(self.tokenizer), *extra]
        with patch.object(sys, "argv", argv):
            args, _ = RUNNER["parse_args"]()
        return args, api_benchmark.check_inputs(args)

    def test_perf_defaults_and_native_template(self):
        args, (dataset, source, native, _) = self.parse()
        self.assertEqual((args["input_length"], args["output_length"], args["dataset_count"]), (2048, 2048, 120))
        self.assertEqual((dataset, native), ("gsm8k", "gsm8k_gen_0_shot_cot_str_perf"))
        self.assertEqual(len(gsm8k_perf.read_questions(source)), 1319)

    def test_accuracy_still_uses_original_directory(self):
        args, (dataset, source, native, _) = self.parse("--dataset-path", str(self.root), mode="acc")
        self.assertEqual(args["dataset_count"], 0)
        self.assertEqual((dataset, source, native), ("gsm8k_acc", self.root, "gsm8k_gen_0_shot_cot_chat_prompt"))

    def test_explicit_lengths_and_completion_settings(self):
        args, inputs = self.parse("--dataset-path", str(self.root), "--api-type", "completion",
                                  "--input-length", "131072", "--output-length", "1024", "--dataset-count", "3")
        run = Mock()
        cmd = api_benchmark.prepare_api_benchmark(self.root, args, inputs, sys.executable, run, self.root / "cache")
        self.assertEqual(run.call_args_list[0].args[3:6], (self.source, self.tokenizer, self.root / "gsm8k"))
        self.assertEqual(run.call_args_list[0].args[-2:], ("131072", "3"))
        self.assertEqual(run.call_args.args[4:6], (inputs[2], self.root / "gsm8k"))
        model, = runpy.run_path(str(self.root / "configs/models/llm_benchkit_api.py"))["models"]
        self.assertEqual(model["type"], "llm_benchkit_aisbench_api.PerformanceCompletion")
        self.assertEqual(model["max_out_len"], 1024)
        self.assertEqual(model["generation_kwargs"], {"temperature": 0, "ignore_eos": True})
        self.assertIn("--num-warmups", cmd)
        self.assertNotIn("--num-prompts", cmd)

    def test_sampling_with_replacement_truncation_and_cache(self):
        transformers = Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = CharacterTokenizer()

        def prepare(name):
            gsm8k_perf.prepare_split(self.source, self.tokenizer, self.root / name, self.root / "cache", 5, 3, False)
            self.assertEqual((self.root / name / "train.jsonl").read_bytes(), b"")
            return [json.loads(line) for line in (self.root / name / "test.jsonl").read_text().splitlines()]

        with (
            patch.dict(sys.modules, transformers=transformers),
            patch("gsm8k_perf.version", return_value="test"),
            patch("gsm8k_perf.random.randint", side_effect=[0, 1, 0, 0, 0, 0]),
        ):
            rows = prepare("first")
            self.assertEqual(rows, [{"question": q, "answer": "none"} for q in ("ababa", "12345", "ababa")])
            self.assertEqual(prepare("second"), rows)
            self.source.write_text('{"question":"xy"}\n')
            self.assertEqual(prepare("changed")[0]["question"], "xyxyx")

    def test_one_round_trip_correction(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = [[1, 2], [3, 4, 5]]
        tokenizer.decode.side_effect = ["short", "corrected"]
        self.assertEqual(gsm8k_perf.resize_question(tokenizer, "text", 5), "corrected")
        tokenizer.decode.assert_called_with([3, 4, 5, 3, 4], skip_special_tokens=True)
        self.assertEqual(tokenizer.encode.call_count, 2)

    def test_reject_empty_inputs(self):
        with self.assertRaisesRegex(ValueError, "dataset-count"):
            self.parse("--dataset-count", "0")
        for text in ("", "{}", '{"question":""}'):
            self.source.write_text(text)
            with self.assertRaises(ValueError):
                gsm8k_perf.read_questions(self.source)
