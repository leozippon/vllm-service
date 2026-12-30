"""Deriving CPU and NUMA placement from GPU indices under C-locale PCI order."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from _repo import REPO_ROOT, write_topology

RESOLVE = REPO_ROOT / "scripts" / "resolve-placement"

HOST_GPU_NODES = [0, 0, 0, 0, 1, 1, 1, 1]
HOST_CPULISTS = {0: "0-47,96-143", 1: "48-95,144-191"}


class ResolvePlacementTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def resolve(
        self,
        gpus: str,
        cores: str | None,
        *,
        gpu_nodes: list[int] | None = None,
        cpulists: dict[int, str] | None = None,
        device_order: str = "PCI_BUS_ID",
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        sysfs = write_topology(
            self.root,
            HOST_GPU_NODES if gpu_nodes is None else gpu_nodes,
            HOST_CPULISTS if cpulists is None else cpulists,
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "VLLM_SYSFS_ROOT": str(sysfs),
            "CUDA_DEVICE_ORDER": device_order,
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [RESOLVE, gpus] + ([] if cores is None else [cores]),
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_derivation_reproduces_the_host_placement(self) -> None:
        result = self.resolve("2,3", "16")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0 0-15")

        result = self.resolve("6,7", "16")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1 48-63")

    def test_pci_glob_order_is_locale_independent(self) -> None:
        sysfs = self.root / "locale-sysfs"
        drivers = sysfs / "bus" / "pci" / "drivers" / "nvidia"
        drivers.mkdir(parents=True)
        for bus, node in (("0000:0B:00.0", 0), ("0000:0a:00.0", 1)):
            dev = drivers / bus
            dev.mkdir()
            (dev / "numa_node").write_text(f"{node}\n", encoding="utf-8")
        for node, cpus in ((0, "0-3"), (1, "4-7")):
            ndir = sysfs / "devices" / "system" / "node" / f"node{node}"
            ndir.mkdir(parents=True)
            (ndir / "cpulist").write_text(f"{cpus}\n", encoding="utf-8")

        # Under LC_ALL=C, ASCII '0B' (0x42) sorts before '0a' (0x61), whereas
        # case-folding UTF-8 locales sort '0a' before '0B'.
        result = subprocess.run(
            [RESOLVE, "0", "2"],
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "VLLM_SYSFS_ROOT": str(sysfs),
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "LC_ALL": "en_US.UTF-8",
            },
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0 0-1")

    def test_without_a_budget_the_whole_node_is_the_pool(self) -> None:
        result = self.resolve("6,7", None)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1 48-95,144-191")

    def test_a_split_pool_comes_back_as_ranges(self) -> None:
        result = self.resolve("0", "4", gpu_nodes=[0], cpulists={0: "0-1,4-7"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0 0-1,4-5")

    def test_untrustworthy_topology_fails_instead_of_guessing(self) -> None:
        cases: dict[str, dict[str, Any]] = {
            "span NUMA nodes 0 and 1": dict(gpus="3,4", cores="16"),
            "reports no NUMA affinity": dict(gpus="0", cores="16", gpu_nodes=[-1]),
            "fewer than the 16 requested": dict(
                gpus="6,7", cores="16", cpulists={1: "48-51"}
            ),
            "no such GPU: 8": dict(gpus="8", cores="16"),
            "CUDA_DEVICE_ORDER must be PCI_BUS_ID": dict(
                gpus="6,7", cores="16", device_order=""
            ),
        }
        for message, kwargs in cases.items():
            with self.subTest(message=message):
                result = self.resolve(**kwargs)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
