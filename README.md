# vLLM Service

This repository serves local models with vLLM in two ways from one set of model profiles: a shared deployment behind an authenticated OpenAI-compatible gateway managed by user `systemd`, and foreground instances started on demand on caller-claimed GPUs. Both paths execute through `scripts/run-vllm`. Architectural details live in [`docs/summary.md`](docs/summary.md), and measurement rules live in [`docs/measurement.md`](docs/measurement.md).

## Architecture

```text
local client -> gateway (127.0.0.1:<VLLM_PORT + 1>) -> vLLM engine (127.0.0.1:<VLLM_PORT>)
```

`vllm.service` runs the deployment selected by `config/deployments/active`, and `vllm-gateway.service` proxies `/v1/*` on the next TCP port (`8010` and `8011` on the default deployment). Every engine and the gateway run on `.venv/bin/python` inside this repository.

The gateway verifies `VLLM_API_KEY` in constant time, strips hop-by-hop headers, injects its upstream credential, holds one admission slot for the full lifetime of each streaming response, fast-fails HTTP `429` with `Retry-After` when both active (`256` default) and queued (`32` default) slots are full, and refuses `prompt_logprobs` or `echo` requests with HTTP `400` so accidental prompt-logprob prefill allocations cannot exhaust GPU memory. Model-specific `reasoning_effort` aliases are handled natively by vLLM via `--reasoning-effort-map` in each model profile.

## Configuration Boundaries

| Source | Responsibility |
| --- | --- |
| `config/profiles/<name>.conf` | Model checkpoint path, served name, task (`generate` or `embed`), default tensor-parallel size and max context length, default `VLLM_ARGS`, release date, knowledge cutoff, and summary note |
| `config/deployments/active` | Active shared deployment ID, overridable per process via `VLLM_DEPLOYMENT` |
| `config/deployments/<id>.conf` | Shared deployment profile, engine port, GPU set, CPU core budget, and `VLLM_LAUNCH_ARGS` overrides |
| `config/kernels/l20/*.json` | Custom tuned L20 `fp8_w8a8` block `[128,128]` kernel configs preserved for `.venv` rebuilds |
| `scripts/run-vllm` | Single engine launcher enforcing GPU allowlists, argument deduplication, `CUDA_HOME` and offline flags, loopback binding, and NUMA placement |
| `.env` | Mode `0600` local secrets (`VLLM_API_KEY`, `HF_TOKEN`, `HF_ENDPOINT`), `VLLM_HOST_GPUS`, and optional gateway, readiness, or watchdog overrides |
| `systemd/` | User unit definitions, restart and start-limit policies, cgroup memory and CPU bounds, and `ExecStartPost` readiness gating |
| `docs/summary.md` | Concise architectural overview |
| `docs/measurement.md` | Direct-engine measurement methodology and statistical resolution boundaries |
| `docs/logbook/` | Dated engineering records (`PROJECT_LOG_YYYY-MM-DD`) |
| `eval/benchmark.py` | Direct-engine load, accuracy, conformance, and boot telemetry CLI (corpora and results live under `/Data2/lzp/vllm-eval/`) |

## Setup

Create `.env` from `.env.example` and restrict permissions before filling credentials and `VLLM_HOST_GPUS`:

```console
cp .env.example .env
chmod 600 .env
```

Download checkpoints through the configured mirror into `/Data/lzp/models/` so model directories sit under owner-controlled permissions rather than world-writable shared folders:

```console
set -a
source .env
set +a
.venv/bin/hf download organization/model-name --local-dir /Data/lzp/models/model-name --token "$HF_TOKEN"
```

Whenever `.venv` is recreated or upgraded, restore the preserved L20 block-FP8 kernel configs into `site-packages`:

```console
cp config/kernels/l20/*.json .venv/lib/python3.11/site-packages/vllm/model_executor/layers/quantization/utils/configs/
```

Before assigning a new port pair on this shared host, check active listeners and space deployments at least ten ports apart:

```console
ss -ltn
```

Link and enable the user `systemd` units from `/Data/lzp/vllm-service`:

```console
mkdir -p ~/.config/systemd/user
for unit in vllm.service vllm-gateway.service vllm-watchdog.service vllm-watchdog.timer
do
    ln -sfn "/Data/lzp/vllm-service/systemd/$unit" "$HOME/.config/systemd/user/$unit"
done
systemctl --user daemon-reload
systemctl --user enable vllm.service vllm-gateway.service vllm-watchdog.timer
```

## Operating the Shared Deployment

```console
systemctl --user start vllm.service vllm-gateway.service vllm-watchdog.timer
systemctl --user status vllm.service vllm-gateway.service vllm-watchdog.timer
journalctl --user -u vllm.service -u vllm-gateway.service -f
systemctl --user restart vllm.service
systemctl --user restart vllm-gateway.service
```

`systemctl --user start vllm.service` blocks inside `ExecStartPost` (`scripts/wait-ready`) until the engine answers `/health` and rejects unauthenticated `/v1/models` with HTTP `401`, bounded by `TimeoutStartSec=20min`. If five starts fail within one hour for `vllm.service` (or within five minutes for `vllm-gateway.service`), `systemd` marks the unit `failed` instead of looping forever:

```console
systemctl --user reset-failed vllm.service
systemctl --user start vllm.service
```

Read live KV token capacity and full-context concurrency directly from the active boot log whenever the profile, KV dtype, memory fraction, or speculative config changes:

```console
journalctl --user -u vllm.service --no-pager | grep -E 'GPU KV cache size|Maximum concurrency' | tail -2
```

Prune unused compiled-kernel cache entries under `~/.cache/vllm/torch_compile_cache` after tuning sweeps while keeping the hash reported by the active boot:

```console
journalctl --user -u vllm.service --no-pager | grep -o 'torch_aot_compile/[0-9a-f]*' | tail -1
du -sh ~/.cache/vllm/torch_compile_cache/torch_aot_compile/*
```

## Clients and Health Checks

Configure local OpenAI-compatible clients with base URL `http://127.0.0.1:8011/v1` (for `VLLM_PORT=8010`), Bearer token `VLLM_API_KEY`, and the `VLLM_SERVED_MODEL_NAME` of the active profile.

| Endpoint | Semantics |
| --- | --- |
| Gateway `/health/live` | Gateway process liveness (`200`), independent of backend loading |
| Gateway `/health/ready` and `/health` | `200` when backend `/health` returns `200`, otherwise `503` |
| Backend `/health` | Direct vLLM engine readiness |

```console
curl -fsS http://127.0.0.1:8011/health/live
curl -fsS http://127.0.0.1:8011/health/ready
curl -fsS http://127.0.0.1:8010/health
```

## On-Demand Instances

Start a foreground engine instance on claimed GPUs without modifying the shared deployment:

```console
bash scripts/run-vllm --profile <name> --gpus <i,j,...> --port <port> \
    [--tensor-parallel-size N] [--max-model-len N] [--gpu-memory-utilization F] \
    [--extra-arg <token>]...
```

- Pass one host GPU index per tensor-parallel rank, all within `VLLM_HOST_GPUS` and on a single NUMA node.
- Each `--extra-arg` appends an engine token after the profile's `VLLM_ARGS` and automatically deduplicates any overridden profile flag (such as `--max-num-seqs` or `--default-chat-template-kwargs`) so vLLM sees each option once. Options owned directly by `run-vllm` (`--model`, `--served-model-name`, `--host`, `--port`, `--api-key`, `--runner`, `--convert`, `--tensor-parallel-size`, `--max-model-len`, `--gpu-memory-utilization`) are refused inside `VLLM_ARGS` and `--extra-arg`.
- `bash scripts/list-profiles` outputs a validated JSON catalog of all profiles in `config/profiles/` including on-disk safetensors byte totals.

## Adding a Model or Switching the Active Deployment

1. Create `config/profiles/<name>.conf` from an existing profile with the checkpoint path, served name, task, default tensor-parallel size and context window, engine arguments (including `--reasoning-effort-map` when the chat template differs from OpenAI tier names), release metadata, and note.
2. Create or update `config/deployments/<id>.conf` with `VLLM_PROFILE`, `VLLM_PORT`, `VLLM_GPUS`, `VLLM_CPU_CORES`, and `VLLM_LAUNCH_ARGS`.
3. Run the offline validation suite below.
4. Write `<id>` into `config/deployments/active` (or test a candidate temporarily via `VLLM_DEPLOYMENT=<id>`) and restart `vllm.service` and `vllm-gateway.service` during an approved window.

## Offline Validation

These checks validate syntax, unit definitions, profile integrity, static types, and process behavior without starting an engine or touching a GPU:

```console
bash -n scripts/* config/profiles/*.conf config/deployments/*.conf
systemd-analyze --user verify systemd/*.service systemd/*.timer
bash scripts/list-profiles >/dev/null
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pyright
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```
