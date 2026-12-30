# Repository Guidelines

## Design Principle

Optimize inference speed and concurrency while preserving each model's native long-context window and accuracy. Treat context capacity and accuracy as hard constraints on every tuning decision rather than quantities to trade against throughput.

## Repository Authority

- `config/profiles/<name>.conf` defines one model checkpoint, served name, task (`generate` or `embed`), default tensor-parallel size and context length, default engine flags, release metadata, and summary note.
- `config/deployments/active` names the single active shared deployment in `config/deployments/<id>.conf`, which layers GPU assignment, port, CPU core budget, and deployment launch overrides onto a model profile.
- `config/kernels/l20/` preserves locally tuned NVIDIA L20 `fp8_w8a8` block `[128,128]` Triton kernel configurations outside `.venv` so runtime rebuilds stay reproducible.
- `scripts/run-vllm` is the single engine launcher for both the shared deployment and foreground on-demand instances. `scripts/run-gateway`, `scripts/wait-ready`, `scripts/resolve-placement`, `scripts/health-watchdog`, and `scripts/list-profiles` share `scripts/_profile.sh`.
- `gateway.py` runs the authenticated loopback OpenAI-compatible proxy in front of the shared deployment.
- `eval/benchmark.py` runs direct-engine boot telemetry, mixed agent load, teacher-forced and retrieval accuracy checks, and OpenAI API conformance checks.
- `docs/summary.md` provides the architectural overview, `docs/measurement.md` states the engine measurement methodology, and `docs/logbook/PROJECT_LOG_YYYY-MM-DD` records dated engineering changes and evidence.

## Runtime Environment

The service executes from `.venv` in this repository, a Python 3.11 virtual environment ignored by Git and synchronization tools. Every entry script, unit test, and `pyright` check runs against `.venv/bin/python` so validation exercises the exact runtime interpreter.

Rebuilding or upgrading `.venv` discards custom files inside `site-packages`. After any `.venv` rebuild, copy all JSON files from `config/kernels/l20/` into `.venv/lib/python3.11/site-packages/vllm/model_executor/layers/quantization/utils/configs/`.

## Shared-Host Guardrails

- Store `VLLM_API_KEY`, `HF_TOKEN`, `HF_ENDPOINT`, and `VLLM_HOST_GPUS` only in `.env` with mode `0600`. Never print secrets or pass `VLLM_API_KEY` on a command line where `/proc/<pid>/cmdline` exposes it to other tenants.
- Never start an engine on GPUs outside `VLLM_HOST_GPUS`. Keep model checkpoints owned by this account under `/Data/lzp/models/` rather than world-writable shared directories.
- Keep evaluation corpora, reference traces, and benchmark outputs outside the repository under `/Data2/lzp/vllm-eval/`.
