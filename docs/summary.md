# Architecture Summary

`vllm-service` runs local OpenAI-compatible model serving on `compute-tju-l20` through two execution modes backed by one profile catalog and one launcher.

1. Shared deployment mode runs one long-lived vLLM engine under user `systemd` (`vllm.service`) behind an authenticated FastAPI proxy (`vllm-gateway.service`) and a one-minute health timer (`vllm-watchdog.timer`).
2. On-demand instance mode runs `scripts/run-vllm` directly in the foreground on caller-claimed GPUs without a gateway or `systemd` unit.

## Request and Control Flow

```text
local client -> gateway (127.0.0.1:<VLLM_PORT + 1>) -> vLLM engine (127.0.0.1:<VLLM_PORT>)
```

`config/deployments/active` selects `config/deployments/<id>.conf` (overridable per process with `VLLM_DEPLOYMENT`). The deployment names one profile in `config/profiles/<name>.conf`, declares the engine port `VLLM_PORT`, assigns host GPUs and a CPU core budget, and supplies deployment-specific overrides in `VLLM_LAUNCH_ARGS`. The gateway listens on `VLLM_PORT + 1` and forwards `/v1/*` requests byte-for-byte to `127.0.0.1:VLLM_PORT`.

Authentication uses a single `VLLM_API_KEY` loaded from `.env` by `systemd`. The gateway verifies client Bearer tokens in constant time with `hmac.compare_digest`, normalizes raw and percent-decoded `/v1/` subpaths before admission so dot-segment or double-encoded paths cannot escape `/v1/` or bypass route guards, strips hop-by-hop headers, replaces `Authorization` with its own upstream Bearer header, and fast-fails excess traffic with HTTP `429` before reading request bodies when the admission queue is full. Its default concurrency limit (`256` active requests plus `32` queued) matches standard engine sequence capacity so vLLM's KV-aware and prefix-aware scheduler regulates throughput.

Two request semantics are handled cleanly across the boundary:

- Reasoning tier aliases are configured per model in `config/profiles/*.conf` through vLLM's native `--reasoning-effort-map`, keeping `gateway.py` free of model-specific payload rewriting.
- Requests setting `prompt_logprobs` or `echo` on `/v1/chat/completions` or `/v1/completions` are detected on the normalized route via a raw-byte JSON key regex and refused at the gateway with HTTP `400`, preventing full-prompt re-prefill logits allocations from exhausting GPU memory.

## Hardware Placement and Runtime Isolation

- Tenant GPU isolation: `.env` declares `VLLM_HOST_GPUS`, and `scripts/run-vllm` rejects any launch naming a GPU outside that allowlist before touching devices.
- Topology derivation: `scripts/resolve-placement` inspects `/sys/bus/pci/drivers/nvidia` under `LC_ALL=C` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` to bind each launch with `numactl` to its GPUs' local NUMA node (taking the first `VLLM_CPU_CORES` cores for the shared deployment or the full node for an on-demand instance).
- Validated CUDA JIT toolchain and bytecode hygiene: `scripts/_profile.sh` and the `systemd` units export `PYTHONDONTWRITEBYTECODE=1` so runtime starts never write `__pycache__` into the repository, and `scripts/run-vllm` sets `CUDA_HOME` from `${VLLM_CUDA_HOME-/usr/local/cuda}` only when both `bin/nvcc` and `lib64/libcudart.so` exist, placing `.venv/bin` and `$CUDA_HOME/bin` first on `PATH` so FlashInfer JIT compiles and links cleanly against `ninja`, `nvcc`, and `libcudart`.
- Native L20 MoE kernels: `Qwen4-35B-A3B` block-FP8 MoE layers match upstream vLLM's built-in NVIDIA L20 `fused_moe` `[128,128]` kernel configuration directly without out-of-tree `.venv` patches.

## Readiness and Supervision

`vllm.service` runs `scripts/wait-ready` in `ExecStartPost`, holding the unit in `activating` until backend `/health` returns `200` and unauthenticated `/v1/models` returns `401` (failing early if `$MAINPID` exits). `scripts/health-watchdog` probes backend `/health` and gateway `/health/live` every minute, skips units currently `activating` or `deactivating`, stores failure counters in an owner-verified mode `0700` runtime directory, restarts a unit after three consecutive failures, and exits non-zero on any unhealthy cycle.

For day-to-day operations see [`README.md`](../README.md), and for direct-engine benchmarking rules see [`docs/measurement.md`](measurement.md).
