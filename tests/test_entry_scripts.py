"""Negative paths and configuration authority in the deployment entry scripts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Callable

from _repo import PORT, RECORDER, Repo, write_topology


class EntryScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo = Repo(Path(self._tmp.name))

    def test_unusable_deployment_selection_fails_fast(self) -> None:
        cases: dict[str, Callable[[Repo], object]] = {
            "selector is not readable": lambda repo: (
                repo.root / "config" / "deployments" / "active"
            ).unlink(),
            "deployment ID is empty or invalid": lambda repo: repo.write_selector(
                "../escape"
            ),
            "deployment is not readable": lambda repo: repo.write_selector("absent"),
        }
        for message, mutate in cases.items():
            with self.subTest(message=message), tempfile.TemporaryDirectory() as raw:
                repo = Repo(Path(raw))
                mutate(repo)
                result = repo.run("run-vllm")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(message, result.stderr)
                self.assertFalse(repo.argv_log.exists())

    def test_deployment_override_resolves_without_the_selector(self) -> None:
        self.repo.write_profile(name="candidate", VLLM_SERVED_MODEL_NAME="candidate-model")
        self.repo.write_deployment(deployment="candidate", VLLM_PROFILE="candidate")
        (self.repo.root / "config" / "deployments" / "active").unlink()

        result = self.repo.run("run-vllm", VLLM_DEPLOYMENT="candidate")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = self.repo.argv()
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "candidate-model")

        result = self.repo.run("run-vllm", VLLM_DEPLOYMENT="../escape")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("deployment ID is empty or invalid", result.stderr)

    def test_missing_api_key_fails_the_deployment(self) -> None:
        result = self.repo.run("run-vllm", VLLM_API_KEY="")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("VLLM_API_KEY is required", result.stderr)
        self.assertFalse(self.repo.argv_log.exists())

    def test_api_key_never_reaches_the_command_line(self) -> None:
        for args in ((), ("--profile", "test-profile", "--gpus", "0", "--port", "65100")):
            with self.subTest(args=args):
                result = self.repo.run("run-vllm", *args)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                argv = self.repo.argv()
                self.assertEqual(argv[argv.index("--served-model-name") + 1], "test-model")
                for token in argv:
                    self.assertNotIn("test-key", token, str(argv))
                self.assertEqual(self.repo.recorded_env()["VLLM_API_KEY"], "test-key")

    def test_inherited_environment_does_not_satisfy_a_requirement(self) -> None:
        """Configuration files are authoritative and inherited environment values never stand in."""
        self.repo.write_profile(VLLM_SERVED_MODEL_NAME=None)
        result = self.repo.run("run-vllm", VLLM_SERVED_MODEL_NAME="inherited")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("VLLM_SERVED_MODEL_NAME is required in", result.stderr)

        self.repo.write_profile()
        self.repo.write_deployment(VLLM_PROFILE=None)
        result = self.repo.run("run-vllm", VLLM_PROFILE="test-profile")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("VLLM_PROFILE is required in", result.stderr)
        self.assertFalse(self.repo.argv_log.exists())

    def test_gateway_shares_the_same_preamble(self) -> None:
        self.repo.python.unlink()
        result = self.repo.run("run-gateway")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("runtime interpreter is not executable", result.stderr)

        self.repo.python.write_text(RECORDER, encoding="utf-8")
        self.repo.python.chmod(0o755)
        result = self.repo.run("run-gateway")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.repo.argv()[:3], ["-m", "uvicorn", "gateway:app"])

    def test_deployment_placement_is_derived_with_its_core_budget(self) -> None:
        sysfs = write_topology(self.repo.root, [0], {0: "0-3"})
        self.repo.write_deployment(
            VLLM_CPU_AFFINITY=None, VLLM_NUMA_NODES=None, VLLM_CPU_CORES="2"
        )
        result = self.repo.run("run-vllm", VLLM_SYSFS_ROOT=str(sysfs))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("placement node=0 cpus=0-1 (gpus 0)", result.stdout)

        self.repo.write_deployment(VLLM_CPU_AFFINITY=None, VLLM_NUMA_NODES=None)
        result = self.repo.run("run-vllm", VLLM_SYSFS_ROOT=str(sysfs))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("VLLM_CPU_CORES is required in", result.stderr)

    def test_a_gpu_outside_the_host_allowlist_is_refused(self) -> None:
        self.repo.write_deployment(VLLM_GPUS="3")
        result = self.repo.run("run-vllm", VLLM_HOST_GPUS="2,6,7")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("GPU 3 is not in VLLM_HOST_GPUS (2,6,7)", result.stderr)
        self.assertFalse(self.repo.argv_log.exists())

        result = self.repo.run(
            "run-vllm",
            "--profile",
            "test-profile",
            "--gpus",
            "1",
            "--port",
            "65100",
            VLLM_HOST_GPUS="10,11",
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("GPU 1 is not in VLLM_HOST_GPUS", result.stderr)

        self.repo.write_deployment(VLLM_GPUS="2")
        result = self.repo.run("run-vllm", VLLM_HOST_GPUS="2,3,6,7")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_one_declared_port_reaches_the_engine_and_the_gateway(self) -> None:
        result = self.repo.run("run-vllm")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = self.repo.argv()
        self.assertEqual(argv[argv.index("--port") + 1], str(PORT))

        result = self.repo.run("run-gateway")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        argv = self.repo.argv()
        self.assertEqual(argv[argv.index("--port") + 1], str(PORT + 1))
        self.assertEqual(
            self.repo.recorded_env()["VLLM_GATEWAY_UPSTREAM_URL"],
            f"http://127.0.0.1:{PORT}",
        )

        redirected = "http://elsewhere.invalid:9000"
        result = self.repo.run("run-gateway", VLLM_GATEWAY_UPSTREAM_URL=redirected)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.repo.recorded_env()["VLLM_GATEWAY_UPSTREAM_URL"], redirected)

    def test_unusable_port_fails_before_the_engine_loads(self) -> None:
        for value in ("", "8010x", "65535"):
            with self.subTest(port=value):
                self.repo.write_deployment(VLLM_PORT=value or None)
                for script in ("run-vllm", "run-gateway"):
                    result = self.repo.run(script)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("VLLM_PORT must be a TCP port", result.stderr)
                self.assertFalse(self.repo.argv_log.exists())


if __name__ == "__main__":
    unittest.main()
