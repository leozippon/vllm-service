# Engine Measurement Guide

Every change to engine configuration (KV cache dtype, attention or indexer settings, memory utilization, speculative decoding, or scheduler limits) is evaluated by direct measurement rather than guesswork. This guide defines the invariants, experimental controls, and statistical resolution limits for `eval/benchmark.py`.

## Benchmark Suite

`eval/benchmark.py` evaluates one running engine configuration at a time against loopback.

| Subcommand | Output |
| --- | --- |
| `bootfacts` | Per-boot telemetry parsed from `journalctl --user -u vllm.service`: attention backend, block size, available KV memory and tokens, full-context concurrency, CUDA graph memory, compile duration, and scale or JIT warnings |
| `agent-mix` | Mixed concurrent workload: 4 multi-round reasoning sessions (`30,000` initial prompt tokens growing to ~`60,000` via verbatim conversation replay, `3,000` output tokens per round) alongside 3-turn short chats launched every 15 seconds, plus Prometheus counter deltas and cgroup CPU/memory envelopes |
| `accuracy` | Deterministic accuracy checks (`--checks tf_short,tf_deep,needle,traces,trace_replay`) |
| `conformance` | Declarative OpenAI API semantics checks (`min_p`, `logit_bias`, configured `--reasoning-efforts`, tool calling, SSE streaming, `stream_interval`, and reasoning field separation) |
| `acc-score` | Paired logprob drift, argmax-flip, and retrieval comparison between a reference and candidate accuracy capture |
| `load-compare` | Throughput, latency percentile, KV peak, preemption, and cgroup resource comparison between two `agent-mix` runs |

Long prompts are sliced deterministically from `/Data2/lzp/vllm-eval/corpus/corpus.txt` (cached with token IDs in `corpus.ids.json`) and tagged with `corpus_sha` in every output file. `acc-score` refuses to compare captures produced from different corpora and skips any document whose prompt token SHA differs. All outputs write atomically and refuse to overwrite existing files. Treat the cached corpus as frozen across any comparison series because regenerating it after a `.venv` or tokenizer change invalidates prior reference captures.

## Measure the Engine Directly

Always point `eval/benchmark.py` at the engine loopback port (`http://127.0.0.1:8010` by default), never through the gateway:

1. Routing load tests through the gateway measures proxy overhead and `.env` admission policy (`256` active, `32` queued by default) rather than raw engine scheduling.
2. `tf_short` and `trace_replay` require `prompt_logprobs`, which the gateway refuses with HTTP `400` because requesting `prompt_logprobs` disables prefix-cache reads and materializes a `chunk x vocab` logits tensor during prefill. On an ~`8,000`-token prompt that tensor allocates several gigabytes and can terminate an engine near peak VRAM.

To protect the engine during direct loopback testing, `eval/benchmark.py` enforces `TF_MAX_PROMPT_TOKENS = 1200` client-side on all `prompt_logprobs` calls and probes deep contexts (`tf_deep`) one continuation position at a time via top-20 next-token `logprobs`, reusing the prefix cache across positions. Never relax the gateway refusal or raise `TF_MAX_PROMPT_TOKENS` to force long prompts through `prompt_logprobs`.

## Control the Compile Hash and Backend Floor

Options such as `--kv-cache-dtype`, attention backend selection, `--max-num-seqs`, and CUDA graph capture sizes enter vLLM's `torch.compile` cache hash. Changing the compile hash alone shifts teacher-forced logprobs on the code corpus by roughly `0.57` to `0.58` mean absolute logprob delta and ~`2.8` percentage points of argmax flips.

- Score every candidate against a control captured at a matched compile hash or explicitly compare candidate drift against the recompile floor on the same corpus. Never attribute a bare compiler offset to quantization loss, and never contaminate a control with unrelated flag changes.
- Measure the same-configuration cross-boot floor on the active attention backend before interpreting small differences. On FlashInfer, same-configuration cross-boot drift measured `0.000000` mean logprob delta and zero argmax flips across `tf_short`, `tf_deep`, and `trace_replay`, whereas FlashAttention exhibited `0.26` percentage points of cross-boot argmax variation on `tf_deep`.

## Reliable Load Statistics

A standard `agent-mix` run produces `16` long reasoning turns and roughly `100` short chat turns. Empirical variance within a fixed configuration determines which summaries are usable:

| Metric | Within-Configuration Spread | Usable |
| --- | --- | --- |
| Aggregate output `tok/s` | +/-`0.08%` same boot, `0.12%` across boots | Yes |
| Long TPOT `p50` | `0.20%` to `0.59%` same boot, up to ~`2%` cross-boot | Yes |
| Long E2E `p50` | +/-`0.78%` | Yes |
| Long TTFT `p95` | +/-`2.48%` | Yes (primary prefill indicator) |
| Long TTFT `p50` | Up to `25%` across `n=16` repeats | Direction only |
| Short TTFT `p50` and `p90` | `0.02%` to `1.2%` (`p50`), `1.5%` to `3.3%` (`p90`) | Yes |
| Short TTFT `p95` | `21%` to `58%` within one configuration | No (dominated by 2 to 3 requests landing behind chunked long prefills) |
| Short E2E `p50` and `p95` | +/-`3.12%` at `p95` | Yes (pooled across repeats) |
| Mean CPU cores (cgroup) | +/-`0.19%` | Yes |

Run each candidate at least twice on one boot with distinct `--salt` values (for example `--salt run_a` and `--salt run_b`, avoiding false prefix-cache hits from the prior run) and once on a fresh boot. Pool samples before quoting tail latencies, report `p50` and `p90` alongside end-to-end completion time, and never reject a configuration on a single-run short TTFT `p95` spike.

## Accuracy Check Resolution

| Check | Sample Size per Capture | Statistical Resolution | What It Measures |
| --- | --- | --- | --- |
| `tf_short` (short teacher-forced) | ~`40,429` token positions across `40` documents of `1,000` tokens | +/-`0.17` pp nominal flip-rate half-width (correlated within documents) | Fine-grained logprob and argmax shift relative to the recompile floor |
| `tf_deep` (deep teacher-forced) | `384` positions by default (`4` depths up to `235k` x `96` top-20 probes, overridable via `--tf-deep-depths`) | +/-`1.24` pp at default `N=384` | Gross deep-context divergence and mean logprob shift across the target window |
| `trace_replay` (reasoning-trace replay) | ~`20,296` positions across `30` per-model reference reasoning traces under `/Data2/lzp/vllm-eval/reference/` (for example `bf16-reference-traces.json`) | +/-`0.20` pp | Teacher-forced agreement on multi-step reasoning text |
| `needle` (needle retrieval grid) | `100` items by default (`4` lengths up to `250k` x `5` depths x `5` codes, overridable via `--needle-lengths`) | `100/100` bounds true failure rate below `3%` (`95%` one-sided) | Ground-truth long-context retrieval (cannot resolve a `1` to `2` pp drop) |
| `conformance` (API semantics) | `9` checks by default | Pass or fail | OpenAI parameter, tool-call, reasoning-parser, and streaming compatibility |

Pass `--tf-deep-depths` and `--needle-lengths` when benchmarking deployments whose context window is wider or narrower than the default `235k` and `250k` grids (such as `1M`-context profiles, provided the corpus covers the requested lengths) and capture per-model reference traces via `--checks traces` before scoring `trace_replay`.

Teacher-forced checks measure agreement with a reference engine rather than ground-truth task quality. When evaluating quantization or speculative decoding changes that perturb free-generation trajectories, pair `eval/benchmark.py` with external ground-truth evaluations stored under `/Data2/lzp/vllm-eval/`:

- Paired free-generation reasoning correctness (`402` items across stratified MMLU-Pro and level-3+ MATH-500, graded with exact paired McNemar tests against a same-configuration reboot null arm, resolving ~`3.4` pp regressions at `80%` power).
- Long-decode KV residency ledgers (~`10,000` generated tokens per item with self-recall of decode-written values, bounding step-error regressions to `0.38` pp across `800`+ steps).

Three boundaries remain unmeasured offline: multi-round agentic coding correctness (no local execution sandbox benchmark), free-generation quality shifts smaller than ~`2.5` to `3.0` pp, and multi-hour steady production traffic (which must be verified post-deployment via Prometheus counters and `journalctl`).

## Reproducing a Candidate Evaluation

1. Define the candidate as a dedicated profile or deployment file and launch it via `VLLM_DEPLOYMENT=<candidate>` rather than editing the active deployment in place.
2. Start `vllm.service` (or a foreground `scripts/run-vllm` instance on dedicated GPUs) and wait for readiness.
3. Capture `bootfacts` and verify that the active attention backend, block size, KV cache token count, full-context concurrency, and compile behavior match expectations before running load.
4. Capture a matched control if the compile hash changed.
5. Run two `agent-mix` passes with distinct `--salt` values on the first boot and one pass after a fresh restart.
6. Run `accuracy` (`--checks tf_short,tf_deep,needle`, overriding `--tf-deep-depths` and `--needle-lengths` when testing wider or narrower context windows, plus `--checks trace_replay --traces /Data2/lzp/vllm-eval/reference/<model-traces>.json` such as `bf16-reference-traces.json`) and `conformance`, then score with `acc-score` and `load-compare`.
