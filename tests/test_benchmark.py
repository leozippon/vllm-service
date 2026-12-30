"""Offline unit tests for eval/benchmark.py parsing, scoring, and fail-fast guards."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from eval import benchmark


class BenchmarkUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_redact_masks_bearer_credentials(self) -> None:
        raw = "Authorization: Bearer sk-secret-token-value and bearer another_key"
        cleaned = benchmark.redact(raw)
        self.assertNotIn("sk-secret-token-value", cleaned)
        self.assertNotIn("another_key", cleaned)
        self.assertEqual(
            cleaned, "Authorization: Bearer <redacted> and Bearer <redacted>"
        )

    def test_atomic_write_json_refuses_to_overwrite_existing_file(self) -> None:
        target = self.tmp / "out" / "capture.json"
        benchmark.atomic_write_json(target, {"ok": True})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"ok": True})
        with self.assertRaisesRegex(benchmark.BenchmarkError, "refusing to overwrite"):
            benchmark.atomic_write_json(target, {"ok": False})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"ok": True})

    def test_parse_prom_handles_braces_inside_label_values(self) -> None:
        sample = "\n".join(
            [
                "# HELP vllm:num_requests_running Running requests",
                "vllm:num_requests_running{model=\"qwen\",cfg=\"{\\\"indexer\\\":\\\"fp8\\\"}\"} 3",
                "vllm:kv_cache_usage_perc{engine=\"0\"} 0.25",
                "vllm:kv_cache_usage_perc{engine=\"1\"} 0.40",
                "vllm:prompt_tokens_total 1024",
            ]
        )
        sums, maxes = benchmark.parse_prom(sample)
        bundle = benchmark.metric_bundle(sums, maxes)
        self.assertEqual(bundle["running"], 3.0)
        self.assertEqual(bundle["kv"], 0.40)
        self.assertEqual(bundle["prompt_tokens"], 1024.0)

    def test_chosen_logprobs_and_prompt_argmax_id(self) -> None:
        slots = [
            None,
            {"10": {"logprob": -0.8, "rank": 2}, "11": {"logprob": -0.2, "rank": 1}},
            {"20": {"logprob": -0.1}, "21": {"logprob": -1.5}},
        ]
        chosen = benchmark.chosen_logprobs(slots, [9, 10, 20], 1)
        self.assertEqual([c["token_id"] for c in chosen], [10, 20])
        self.assertAlmostEqual(chosen[0]["logprob"], -0.8)
        self.assertEqual(benchmark.prompt_argmax_id(slots[1]), 11)
        self.assertEqual(benchmark.prompt_argmax_id(slots[2]), 20)

    def test_accuracy_fails_fast_on_invalid_arguments_before_network(self) -> None:
        out = str(self.tmp / "unused.json")
        bad_cases = [
            (["accuracy", "--name", "x", "--output", out, "--tokenizer-path", "/nonexistent", "--checks", ""], "at least one accuracy check"),
            (["accuracy", "--name", "x", "--output", out, "--tokenizer-path", "/nonexistent", "--checks", "tf_short,unknown_check"], "unknown accuracy check"),
            (["accuracy", "--name", "x", "--output", out, "--tokenizer-path", "/nonexistent", "--checks", "trace_replay"], "--traces is required"),
            (["accuracy", "--name", "x", "--output", out, "--tokenizer-path", "/nonexistent", "--needle-slots", "0"], "--needle-slots must be"),
            (["accuracy", "--name", "x", "--output", out, "--tokenizer-path", "/nonexistent", "--tf-deep-positions", "200"], "--tf-deep-positions must be"),
            (["accuracy", "--name", "x", "--output", out, "--tokenizer-path", "/nonexistent", "--tf-deep-depths", "0,-5"], "--tf-deep-depths must contain positive"),
        ]
        for argv, expected in bad_cases:
            with self.subTest(argv=argv):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc = benchmark.main(argv)
                self.assertEqual(rc, 1)
                self.assertIn(expected, err.getvalue())
                self.assertFalse(Path(out).exists())

    def test_acc_score_detects_flips_corpus_mismatch_and_missing_overlap(self) -> None:
        ref_path = self.tmp / "ref.json"
        cand_path = self.tmp / "cand.json"
        base_doc = {
            "id": "offset_500",
            "prompt_ids_sha": "abcd1234abcd1234",
            "positions": [
                {"index": 1, "token_id": 10, "logprob": -0.5, "argmax_id": 10},
                {"index": 2, "token_id": 20, "logprob": -1.0, "argmax_id": 20},
            ],
        }
        cand_doc = {
            "id": "offset_500",
            "prompt_ids_sha": "abcd1234abcd1234",
            "positions": [
                {"index": 1, "token_id": 10, "logprob": -0.5, "argmax_id": 10},
                {"index": 2, "token_id": 20, "logprob": -1.5, "argmax_id": 99},
            ],
        }
        ref_path.write_text(
            json.dumps({"name": "ref", "corpus_sha": "same_sha", "tf_short": {"docs": [base_doc]}}),
            encoding="utf-8",
        )
        cand_path.write_text(
            json.dumps({"name": "cand", "corpus_sha": "same_sha", "tf_short": {"docs": [cand_doc]}}),
            encoding="utf-8",
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = benchmark.main(["acc-score", "--reference", str(ref_path), "--candidate", str(cand_path)])
        self.assertEqual(rc, 0)
        self.assertIn("argmax-flip 1/2 = 50.0000 pp", buf.getvalue())

        cand_path.write_text(
            json.dumps({"name": "cand", "corpus_sha": "other_sha", "tf_short": {"docs": [cand_doc]}}),
            encoding="utf-8",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                benchmark.main(["acc-score", "--reference", str(ref_path), "--candidate", str(cand_path)]),
                1,
            )

        no_overlap = self.tmp / "empty.json"
        no_overlap.write_text(json.dumps({"name": "empty", "corpus_sha": "same_sha"}), encoding="utf-8")
        out_empty = io.StringIO()
        with contextlib.redirect_stdout(out_empty):
            self.assertEqual(
                benchmark.main(["acc-score", "--reference", str(ref_path), "--candidate", str(no_overlap)]),
                1,
            )
        self.assertIn("no overlapping accuracy checks", out_empty.getvalue())


if __name__ == "__main__":
    unittest.main()
