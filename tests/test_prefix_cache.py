"""Offline tests for prefix data, phase isolation and the original vLLM counter rules."""

import csv
import json
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import api_benchmark
import gsm8k_perf
import prefix_cache
import prefix_metrics

RUNNER = runpy.run_path(str(Path(api_benchmark.__file__).with_name("run-benchmark.py")))


class Tokenizer:
    def __len__(self):
        return 10

    def encode(self, text, *, add_special_tokens):
        return list(map(ord, text))

    def decode(self, ids, skip_special_tokens=False):
        if not skip_special_tokens:
            return str(ids[0])
        return "".join(map(chr, ids))


class PrefixTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "test.jsonl"
        self.source.write_text('{"question":"A"}\n{"question":"B"}\n')

    def parse(self, *extra):
        argv = ["run-benchmark.py", "--mode", "perf", "--dataset", "GSM8K", "--prefix-cache",
                "--model", "test", "--api-base", "http://localhost:9000/v1", "--tokenizer-path", str(self.root)]
        with patch.object(sys, "argv", argv + list(extra)):
            return RUNNER["parse_args"]()[0]

    def test_defaults_and_original_options(self):
        opts = self.parse()["prefix_cache"]
        self.assertEqual((opts["repeat_rate"], opts["dp"], opts["prefix_num"]), (0.9, 1, 1))
        self.assertTrue(opts["prefix_test"])
        self.assertGreater(opts["seed"], 0)
        self.assertEqual(opts["pod_info"], ["http://localhost:9000/metrics"])
        opts = self.parse("--dataset_type", "prefix_cache", "--prefix_num", "3", "--no-prefix-test",
                          "--pod-info", "host:9001,[::1]:9002", "--repeat_rate", "99.5%")["prefix_cache"]
        self.assertFalse(opts["prefix_test"])
        self.assertEqual(opts["prefix_num"], 3)
        self.assertEqual(opts["pod_info"], ["http://host:9001/metrics", "http://[::1]:9002/metrics"])
        for rate in ("99.5%", "99.5", "0.995"):
            self.assertEqual(prefix_cache.parse_rate(rate), 0.995)

    def test_reject_invalid_settings(self):
        with patch("sys.stderr"):
            for args in [("--mode", "acc"), ("--dataset", "Fixed"), ("--prefix-num", "0"), ("--dp", "0"),
                         ("--repeat-rate", "101%"), ("--length-mean", "32"), ("--pod-info", "user:pass@host:1")]:
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    self.parse(*args)

    def generate(self, *extra):
        config = self.parse("--prefix-num", "2", "--dp", "2", "--seed", "123", *extra)["prefix_cache"]
        split = self.root / "gsm8k"
        with patch("gsm8k_perf.pick_prefix_ids", return_value=[0, 1]):
            gsm8k_perf.prepare_prefix_splits(self.source, Tokenizer(), split, self.root, 12, 5, config)

        def read(directory):
            self.assertEqual((directory / "train.jsonl").read_bytes(), b"")
            return [json.loads(s)["question"] for s in (directory / "test.jsonl").read_text().splitlines()]
        return read(self.root / "prefix_warmup/gsm8k"), read(split)

    def test_prefix_order_and_three_individually_decoded_ids(self):
        warmup, full = self.generate("--repeat-rate", "50%")
        self.assertEqual(warmup, ["AAAAAA", "AAAAAA", "BBBBBB", "BBBBBB"])
        self.assertEqual([s[:6] for s in full], [warmup[i] for i in (0, 2, 0, 2, 0)])
        self.assertEqual(full[0][6:9], "041")
        for prompt in full:
            self.assertEqual(len(set(prompt[6:9])), 3)
            self.assertIn(prompt[9:], ("AAA", "BBB"))

    def test_full_reuse_cycles_dp_expanded_prefixes(self):
        warmup, full = self.generate("--repeat-rate", "1")
        self.assertEqual(full, warmup + warmup[:1])
        self.assertEqual(full[0], "A" * 12)

    def test_variable_rounding_and_clipping(self):
        warmup, full = self.generate("--repeat-rate", "50%", "--length-mean", "30", "--length-std", "0",
                                     "--length-min", "10", "--length-max", "15")
        self.assertEqual(len(warmup[0]), 8)
        self.assertEqual([len(text) for text in full], [15] * 5)

    @unittest.skipUnless(sys.platform == "linux", "session locks use Linux flock")
    def test_session_draws_without_replacement(self):
        path = self.root / "picked_ids.txt"
        gsm8k_perf.pick_prefix_ids(2, path, 1, True)
        self.assertFalse(path.exists())
        a = gsm8k_perf.pick_prefix_ids(2, path, 1, False)
        b = gsm8k_perf.pick_prefix_ids(2, path, 1, False)
        self.assertNotEqual(a, b)
        with self.assertRaisesRegex(ValueError, "prefix-session"):
            gsm8k_perf.pick_prefix_ids(2, path, 1, False)

    def test_warmup_config_is_independent_of_full_test(self):
        args = self.parse("--dp", "4", "--concurrency", "32", "--request-rate", "7", "--output-length", "256")
        inputs = api_benchmark.check_inputs(args)
        warmup = self.root / "prefix_warmup"
        for job, warm, expected in ((self.root, False, (32, 7, 256)), (warmup, True, (4, 0, 1))):
            run = Mock()
            command = api_benchmark.prepare_api_benchmark(job, args, inputs, sys.executable, run,
                                                           self.root / "cache", prefix_warmup=warm)
            model, = runpy.run_path(str(job / "configs/models/llm_benchkit_api.py"))["models"]
            self.assertEqual((model["batch_size"], model["request_rate"], model["max_out_len"]), expected)
            self.assertEqual(run.call_args.args[5], job / "gsm8k")
            self.assertEqual(run.call_count, 1 if warm else 2)
            self.assertNotIn("--num-prompts", command)
            self.assertIn("--num-warmups", command)

    def test_counter_aggregation_requires_matching_engine_sets(self):
        text = ('vllm:prefix_cache_queries_total{model_name="m",engine="1"} 1.5e2\n'
                'vllm:external_prefix_cache_queries_total{engine="1",model_name="m"} 10\n')
        self.assertEqual(prefix_metrics.parse_counters(text, "queries"), ({1: 150}, {1: 10}))
        start = {k: {0: 100, 1: 200} for k in prefix_metrics.COUNTERS}
        end = dict(hbm_queries={0: 110, 1: 290}, hbm_hits={0: 100, 1: 280},
                   external_queries={0: 125, 1: 225}, external_hits={0: 120, 1: 220})
        other = dict(end, hbm_hits={0: 100, 1: 200})
        result = prefix_metrics.aggregate(
            {"a": start, "b": start, "bad": start},
            {"a": end, "b": other, "bad": dict(end, external_hits={0: 100})}, self.root / "log")
        self.assertEqual(result["skipped_pods"], ["bad"])
        self.assertEqual(result["hbm_hit_rate"], .4)
        self.assertEqual(result["external_hit_rate"], .8)
        self.assertEqual(result["hbm_queries"], 200)

    def test_incomplete_warmup_stops_before_full_test(self):
        summary = dict(prefix_cache=self.parse()["prefix_cache"], dataset_count=8, request_rate=0)
        warmup = self.root / "runtime/prefix_warmup"
        warmup.mkdir(parents=True)
        evaluate = Mock(return_value=1)
        with patch("prefix_cache.snapshot", return_value={}):
            self.assertEqual(prefix_cache.run_phases(self.root, summary, "warm", "full", evaluate), 1)
        evaluate.assert_called_once_with("warm", warmup, warmup / "benchmark.log")
        result = json.loads((self.root / "prefix_cache_metrics.json").read_text())
        self.assertEqual(result["full_test"]["status"], "not_run")
        self.assertFalse(summary["metrics"])

    def test_reports_keep_warmup_separate_from_full_test(self):
        config = self.parse("--prefix-num", "2", "--dp", "2", "--npu-num", "8")["prefix_cache"]
        summary = dict(prefix_cache=config, dataset_count=5, request_rate=100)
        (self.root / "runtime/prefix_warmup").mkdir(parents=True)

        def evaluate(command, job, log):
            count = 4 if command == "warm" else 5
            folder = job / "aisbench/experiment/performances/llm-benchkit-api"
            folder.mkdir(parents=True)
            report = {"Total Requests": {"total": count}, "Success Requests": {"total": count},
                      "Failed Requests": {"total": 0}, "Output Token Throughput": {"total": "800 token/s"}}
            (folder / "gsm8k.json").write_text(json.dumps(report))
            log.write_text(command)
            return 0

        def counters(queries, hits):
            return {"p": dict(hbm_queries={0: queries}, hbm_hits={0: hits},
                              external_queries={0: 0}, external_hits={0: 0})}

        samples = [counters(0, 0), counters(100, 25), counters(120, 40), counters(320, 220)]
        with patch("prefix_cache.snapshot", side_effect=samples):
            self.assertEqual(prefix_cache.run_phases(self.root, summary, "warm", "full", evaluate), 0)
        self.assertEqual(summary["prefix_warmup"]["prefix_cache_metrics"]["hbm_hit_rate"], .25)
        self.assertEqual(summary["prefix_cache_metrics"]["hbm_hit_rate"], .9)
        self.assertEqual(summary["metrics"]["gsm8k"]["Total Requests"]["total"], 5)
        with (self.root / "aisbench_result.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["rr"] for r in rows], ["0", "100"])
        self.assertEqual(float(rows[1]["single_output_throughput"]), 100)
        result = json.loads((self.root / "prefix_cache_metrics.json").read_text())
        self.assertEqual(result["full_test"]["metrics"]["total_req"], 5)
        self.assertEqual(result["prefix_cache_metrics"]["hbm_queries"], 200)
        self.assertTrue((Path(result["full_test"]["experiment_dir"]) / "prefix_cache_metrics.json").is_file())

    def test_disabled_warmup_skips_metrics(self):
        summary = dict(prefix_cache=self.parse("--no-prefix-test")["prefix_cache"], dataset_count=5, request_rate=0)
        evaluate = Mock(return_value=1)
        with patch("prefix_cache.snapshot") as snapshot:
            prefix_cache.run_phases(self.root, summary, None, "full", evaluate)
            snapshot.assert_not_called()
        evaluate.assert_called_once_with("full", self.root / "runtime", self.root / "benchmark.log")
        self.assertEqual(summary["prefix_cache_metrics"], {})
