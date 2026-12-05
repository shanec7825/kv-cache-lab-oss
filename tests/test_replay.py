import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kv_cache_lab.cli import main, verify_reference, vllm_config
from kv_cache_lab.replay import compare, percentile
from kv_cache_lab.trace import Request, make_workload, prefix_keys, read_trace, write_trace


class ReplayTests(unittest.TestCase):
    def test_upstream_provenance_hashes(self):
        self.assertTrue(verify_reference()["ok"])

    def test_prefix_keys_bind_prior_tokens_namespace_and_position(self):
        original = prefix_keys((1, 2, 3, 4, 5), 2, "model:tenant-a")
        altered = prefix_keys((6, 7, 3, 4, 5), 2, "model:tenant-a")
        other_tenant = prefix_keys((1, 2, 3, 4, 5), 2, "model:tenant-b")
        self.assertNotEqual(original[1], altered[1])
        self.assertNotEqual(original, other_tenant)
        self.assertEqual(prefix_keys((1, 2), 2, "m"), [])
        self.assertEqual(prefix_keys((1, 2, 9), 2, "m"), prefix_keys((1, 2, 8), 2, "m"))

    def test_repeatability_and_all_workloads(self):
        for name in ("scan", "phase-shift", "unique"):
            requests = make_workload(name, 80, 13)
            first, second = compare(requests), compare(requests)
            self.assertEqual(first["trace_sha256"], second["trace_sha256"])
            self.assertEqual(first["results"], second["results"])
            for result in first["results"]:
                self.assertLessEqual(result["resident_chunks"], 12)
                for row in result["records"]:
                    self.assertEqual(row["prompt_tokens"], row["cached_tokens"] + row["computed_tokens"])
            if name == "unique":
                self.assertTrue(all(r["cached_tokens"] == 0 for r in first["results"]))

    def test_roundtrip_and_input_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            requests = make_workload("scan", 8)
            write_trace(path, requests)
            self.assertEqual(requests, read_trace(path))
            path.write_text('{"schema":1,"request_id":"x","tokens":[true]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                read_trace(path)
            path.write_text('', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_trace(path)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            write_trace(path, [Request("same", (1, 2)), Request("same", (1, 3))])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_trace(path)

    def test_json_shape_schema_and_tokens_are_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            for row in ("null", "[]", "7", '{"schema":true,"request_id":"x","tokens":[1]}', '{"schema":1.0,"request_id":"x","tokens":[1]}', '{"schema":1,"request_id":"x","tokens":{"1":2}}'):
                with self.subTest(row=row):
                    path.write_text(row + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "line 1"):
                        read_trace(path)

    def test_cli_and_engine_config(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            self.assertEqual(main(["replay", "--count", "12", "--output", str(report)]), 0)
            self.assertEqual(json.loads(report.read_text())["kind"], "offline-trace-simulation")
            self.assertEqual(main(["replay", "--count", "0", "--output", str(report)]), 1)
        config = vllm_config(1024)
        extra = config["kv_connector_extra_config"]
        self.assertEqual(extra["cache_policy_module_path"], "kv_cache_lab.vllm_plugin")
        self.assertEqual(extra["cpu_bytes_to_use"], 1024)

    def test_percentile_interpolation_and_empty(self):
        self.assertEqual(percentile([10, 20, 30], 0.95), 29)
        self.assertIsNone(percentile([], 0.95))

    def test_gpu_cli_rejects_unequal_memory_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gpu.json"
            for baselines_equal, expected_code in ((False, 1), (True, 0)):
                result = {"correctness_passed": True, "trial_cuda_baselines_equal": baselines_equal}
                with patch("kv_cache_lab.torch_benchmark.run_gpu", return_value=result):
                    self.assertEqual(main(["gpu", "--model", directory, "--output", str(output)]), expected_code)
                self.assertEqual(json.loads(output.read_text()), result)

    def test_invalid_request_cost_and_tokens(self):
        for request in (Request("x", (True,)), Request("x", (1,), estimated_ms_per_token=float("nan"))):
            with self.assertRaises(ValueError):
                request.validate()

