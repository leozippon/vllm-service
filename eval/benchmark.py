#!/usr/bin/env python3
"""Direct-engine benchmark, accuracy, conformance, and boot telemetry suite.

Talks directly to a loopback vLLM engine, reads VLLM_API_KEY from the process
environment or the repository .env without printing secrets, and refuses to
overwrite existing result files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / ".env"
BASE_URL = "http://127.0.0.1:8010"

EVAL_DATA_DIR = Path(os.environ.get("VLLM_EVAL_DATA_DIR", "/Data2/lzp/vllm-eval"))
CORPUS_PATH = EVAL_DATA_DIR / "corpus" / "corpus.txt"
CORPUS_IDS_PATH = EVAL_DATA_DIR / "corpus" / "corpus.ids.json"
CORPUS_SOURCE_ROOT = REPO_ROOT / ".venv" / "lib" / "python3.11" / "site-packages" / "vllm"
CORPUS_MIN_CHARS = 4_800_000

UID = os.getuid()
CGROUP_DIR = Path(
    f"/sys/fs/cgroup/user.slice/user-{UID}.slice/user@{UID}.service"
    "/app.slice/vllm.service"
)

SEED = 42
NEEDLE_MAX_TOKENS = 32
LOGPROB_MAX_TOKENS = 1
READ_TIMEOUT = 3600.0
IDLE_WAIT_S = 30.0
THINKING_OFF = {"enable_thinking": False}

DELTA_TEXT_KEYS = ("content", "reasoning", "reasoning_content")
BEARER_RE = re.compile(r"(?i)bearer\s+\S+")

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv": ("vllm:kv_cache_usage_perc",),
    "prompt_tokens": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
    "generation_tokens": ("vllm:generation_tokens_total", "vllm:generation_tokens"),
    "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "queue_sum": ("vllm:request_queue_time_seconds_sum",),
    "queue_count": ("vllm:request_queue_time_seconds_count",),
    "ttft_sum": ("vllm:time_to_first_token_seconds_sum",),
    "ttft_count": ("vllm:time_to_first_token_seconds_count",),
    "e2e_sum": ("vllm:e2e_request_latency_seconds_sum",),
    "e2e_count": ("vllm:e2e_request_latency_seconds_count",),
    "itl_sum": ("vllm:inter_token_latency_seconds_sum",),
    "itl_count": ("vllm:inter_token_latency_seconds_count",),
}

# Requesting prompt_logprobs forces vLLM to bypass prefix caching and allocate a
# chunk-by-vocabulary logits tensor during prefill. Capping teacher-forced
# prompt_logprobs requests at 1,200 prompt tokens prevents device OOM while
# deep-context checks use single-position top-k continuation logprobs instead.
TF_MAX_PROMPT_TOKENS = 1200
TF_SHORT_DOCS = 40
TF_SHORT_DOC_TOKENS = 1000
TF_DEEP_DEPTHS = (32_000, 128_000, 200_000, 235_000)
TF_DEEP_POSITIONS = 96
TF_DEEP_TOPK = 20
TF_CONT_TOKENS = 128

NEEDLE_GRID_LENGTHS = (32_000, 128_000, 200_000, 250_000)
NEEDLE_GRID_DEPTHS = (0.05, 0.25, 0.50, 0.75, 0.95)
NEEDLE_GRID_CODES = (
    "NEVA-ALPHA-7731",
    "NEVA-BRAVO-2984",
    "NEVA-CIRRUS-5106",
    "NEVA-DELTA-8452",
    "NEVA-ECHO-3617",
    "NEVA-FOXTROT-9245",
    "NEVA-GOLF-1873",
    "NEVA-HOTEL-6034",
    "NEVA-INDIA-4529",
    "NEVA-JULIET-7168",
)
NEEDLE_DEFAULT_SLOTS = 5

AGENT_SESSIONS = 4
AGENT_ROUNDS = 4
AGENT_INITIAL_PROMPT_TOKENS = 30_000
AGENT_TOOL_TOKENS = 7_000
AGENT_OUTPUT_TOKENS = 3_000
DEFAULT_REASONING_EFFORT = "xhigh"
DEFAULT_PREFIX_SALT = "baseline"
DEFAULT_CONFORMANCE_EFFORTS = "low,medium,high,xhigh"
SHORT_CHAT_START_S = 20.0
SHORT_CHAT_PERIOD_S = 15.0
SHORT_CHAT_TURN_TOKENS = (200, 400, 700)
SHORT_CHAT_OUTPUT_TOKENS = 256

VALID_ACCURACY_CHECKS = ("tf_short", "tf_deep", "needle", "traces", "trace_replay")
TRACE_MAX_TOKENS = 1200
TRACE_REPLAY_TOKENS = 900
TRACE_WORKERS = 4

REASON_TASKS: list[tuple[str, str]] = [
    ("marbles_probability", "A bag has 3 red, 5 blue and 7 green marbles. Two are drawn without replacement. What is the probability both are green? Give the reduced fraction."),
    ("merge_intervals", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns them sorted. Output only the code."),
    ("train_catchup", "A train leaves at 09:15 travelling 72 km/h and another leaves the same station at 09:45 travelling 96 km/h on the same track. When does the second catch the first?"),
    ("binary_search_invariant", "Explain why binary search requires a sorted array, then give the loop invariant that proves its correctness."),
    ("pell_equation", "Find all integer solutions of x^2 - 5y^2 = 1 with 0 < x < 100."),
    ("linked_list_cycle", "Given a singly linked list, write Python to detect a cycle and return the node where the cycle begins. Output only the code."),
    ("painted_cube", "A cube is painted on all faces then cut into 27 equal cubes. How many small cubes have exactly two painted faces?"),
    ("defensive_mean", "Debug: `def f(xs): return sum(xs)/len(xs)` fails on an empty list. Rewrite it defensively and explain the choice of behaviour."),
    ("heapify_complexity", "What is the time complexity of building a heap from n elements by repeated sift-down, and why is it O(n) rather than O(n log n)?"),
    ("log_equation", "Solve for x: log_2(x) + log_2(x - 6) = 4."),
    ("top_department_salary", "Write a SQL query returning, per department, the employee with the highest salary, breaking ties by earliest hire date."),
    ("three_bulbs_switches", "Three switches downstairs control three bulbs upstairs. You may go upstairs once. How do you determine which switch controls which bulb?"),
    ("lru_cache", "Implement a Python LRU cache with O(1) get and put using a dict and a doubly linked list. Output only the code."),
    ("odd_integers_sum", "Prove that the sum of the first n odd positive integers equals n^2."),
    ("chaining_probes", "A hash table with 1000 slots holds 700 keys under separate chaining. What is the expected number of probes for an unsuccessful search?"),
    ("interactive_rebase", "Given `git rebase -i HEAD~5`, explain what happens if you mark the second commit `squash` and the fourth `drop`."),
    ("matrix_determinant", "Compute the determinant of [[2,1,3],[0,4,1],[5,2,0]] showing the cofactor expansion."),
    ("collatz_generator", "Write a Python generator that yields the Collatz sequence from n and stops at 1. Then state the largest value reached for n=27."),
    ("binary64_addition", "Why does floating-point 0.1 + 0.2 != 0.3? Give the exact binary64 values involved."),
    ("temporal_role_schema", "Design the table schema for a many-to-many relation between users and roles with an effective date range, and state the primary key."),
    ("uneven_ropes", "A rope burns unevenly in exactly 60 minutes. With two such ropes, measure 45 minutes."),
    ("python_new_vs_init", "In Python, explain the difference between `__new__` and `__init__` and when overriding `__new__` is required."),
    ("modular_exponent", "Find the remainder when 7^100 is divided by 13."),
    ("space_efficient_lcs", "Write a function that returns the longest common subsequence of two strings using O(min(m,n)) extra space. Output only the code."),
    ("lattice_paths", "Given a 5x5 grid, how many monotone lattice paths from the bottom-left to the top-right move only right or up?"),
    ("process_vs_thread", "Explain the difference between a process and a thread with respect to address space, scheduling and failure isolation."),
    ("recurrence_bound", "Solve the recurrence T(n) = 2T(n/2) + n log n using the Akra-Bazzi or master theorem, stating which applies."),
    ("timing_context_manager", "Write a Python context manager that times its block and logs the elapsed milliseconds. Output only the code."),
    ("nim_subtraction_game", "Two players alternately remove 1, 2 or 3 stones from a pile of 21, and the player taking the last stone wins. Who wins with optimal play, and what is the strategy?"),
    ("memory_barrier_dcl", "Explain what a memory barrier is and why double-checked locking is broken without one."),
]


class BenchmarkError(Exception):
    pass


def redact(text: str) -> str:
    return BEARER_RE.sub("Bearer <redacted>", text)


def load_api_key() -> str:
    direct = os.environ.get("VLLM_API_KEY", "").strip()
    if direct:
        return direct
    if not ENV_FILE.is_file():
        raise BenchmarkError("VLLM_API_KEY is not set and .env is missing")
    found = ""
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if key == "VLLM_API_KEY":
            found = value.strip().strip("'\"")
    if found:
        return found
    raise BenchmarkError("VLLM_API_KEY is not set")


def atomic_write_json(path: Path, obj: object) -> None:
    if path.exists():
        raise BenchmarkError(f"refusing to overwrite existing result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def parse_prom(text: str) -> tuple[dict[str, float], dict[str, float]]:
    sums: dict[str, float] = {}
    maxes: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if "{" in line:
                name, rest = line.split("{", 1)
                _, rhs = rest.rsplit("}", 1)
                val_s = rhs.strip().split()[0]
            else:
                name, val_s = line.split()[:2]
        except (ValueError, IndexError):
            continue
        try:
            val = float(val_s)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        name = name.strip()
        sums[name] = sums.get(name, 0.0) + val
        maxes[name] = val if name not in maxes else max(maxes[name], val)
    return sums, maxes


def _pick(table: dict[str, float], names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in table:
            return table[name]
    return None


def metric_bundle(
    sums: dict[str, float], maxes: dict[str, float]
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, names in METRIC_ALIASES.items():
        table = maxes if key == "kv" else sums
        out[key] = _pick(table, names)
    return out


def metrics_delta(
    before: dict[str, float | None], after: dict[str, float | None]
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key in (
        "prompt_tokens",
        "generation_tokens",
        "preemptions",
        "queue_sum",
        "queue_count",
        "ttft_sum",
        "ttft_count",
        "e2e_sum",
        "e2e_count",
        "itl_sum",
        "itl_count",
    ):
        a, b = before.get(key), after.get(key)
        out[key] = None if a is None or b is None else b - a
    return out


def delta_text(delta: object) -> str:
    if not isinstance(delta, dict):
        return ""
    parts: list[str] = []
    for key in DELTA_TEXT_KEYS:
        val = delta.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    return "".join(parts)


def usage_dict(usage: object) -> dict[str, int]:
    if not isinstance(usage, dict):
        raise BenchmarkError("response missing usage object")
    try:
        prompt = int(usage["prompt_tokens"])
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchmarkError("usage missing prompt_tokens") from exc
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def client_tpot_s(e2e_s: float, ttft_s: float, completion_tokens: int) -> float:
    if completion_tokens <= 1:
        raise BenchmarkError(
            f"completion_tokens={completion_tokens} <= 1, cannot compute client TPOT"
        )
    if e2e_s < ttft_s:
        raise BenchmarkError("e2e < ttft, cannot compute client TPOT")
    return (e2e_s - ttft_s) / (completion_tokens - 1)


def _logprob_float(entry: object) -> float:
    if isinstance(entry, dict):
        if "logprob" not in entry:
            raise BenchmarkError("prompt_logprobs value missing logprob")
        return float(entry["logprob"])
    if isinstance(entry, (int, float)) and math.isfinite(float(entry)):
        return float(entry)
    raise BenchmarkError(f"unexpected prompt_logprobs value type {type(entry).__name__}")


def chosen_logprobs(
    prompt_logprobs: object, token_ids: list[int], start: int
) -> list[dict[str, Any]]:
    if not isinstance(prompt_logprobs, list):
        raise BenchmarkError("prompt_logprobs missing or not a list")
    if len(prompt_logprobs) != len(token_ids):
        raise BenchmarkError(
            f"prompt_logprobs length {len(prompt_logprobs)} != prompt_token_ids {len(token_ids)}"
        )
    if start <= 0 or start >= len(token_ids):
        raise BenchmarkError(f"continuation start {start} is not inside the prompt")
    out: list[dict[str, Any]] = []
    for offset, token_id in enumerate(token_ids[start:]):
        pos = start + offset
        slot = prompt_logprobs[pos]
        if slot is None:
            raise BenchmarkError(f"prompt_logprobs[{pos}] is null")
        if not isinstance(slot, dict) or not slot:
            raise BenchmarkError(f"prompt_logprobs[{pos}] is not a token dict")
        entry = None
        for key in (token_id, str(token_id)):
            if key in slot:
                entry = slot[key]
                break
        if entry is None:
            raise BenchmarkError(
                f"chosen token id {token_id} missing at prompt_logprobs[{pos}]"
            )
        rec: dict[str, Any] = {
            "index": pos,
            "token_id": token_id,
            "logprob": _logprob_float(entry),
        }
        if isinstance(entry, dict):
            if entry.get("rank") is not None:
                rec["rank"] = entry["rank"]
            if entry.get("decoded_token") is not None:
                rec["decoded_token"] = entry["decoded_token"]
        out.append(rec)
    if not out:
        raise BenchmarkError("no continuation logprobs extracted")
    return out


def load_tokenizer(path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        path, trust_remote_code=True, local_files_only=True
    )


def percentile(xs: list[float], p: float) -> float:
    ys = sorted(xs)
    if not ys:
        raise BenchmarkError("percentile of empty list")
    if len(ys) == 1:
        return ys[0]
    k = (len(ys) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ys[int(k)]
    return ys[lo] * (hi - k) + ys[hi] * (k - lo)


def pct_diff(base: float | int | None, cand: float | int | None) -> float | None:
    if base is None or cand is None or base == 0:
        return None
    return (float(cand) - float(base)) / abs(float(base)) * 100.0


def auth_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def http_error(resp: httpx.Response) -> BenchmarkError:
    body = redact(resp.text[:500])
    path = resp.request.url.path
    return BenchmarkError(
        f"HTTP {resp.status_code} {resp.request.method} {path}: {body}"
    )


def fetch_metrics(client: httpx.Client) -> dict[str, float | None]:
    resp = client.get("/metrics")
    if resp.status_code != 200:
        raise http_error(resp)
    return metric_bundle(*parse_prom(resp.text))


def wait_idle(
    client: httpx.Client, timeout: float = IDLE_WAIT_S
) -> dict[str, float | None]:
    deadline = time.time() + timeout
    last: dict[str, float | None] = {}
    while time.time() < deadline:
        last = fetch_metrics(client)
        running, waiting = last.get("running"), last.get("waiting")
        if running is None or waiting is None:
            raise BenchmarkError(
                "metrics missing vllm:num_requests_running or waiting"
            )
        if running == 0 and waiting == 0:
            return last
        time.sleep(0.5)
    raise BenchmarkError(
        f"server not idle after {timeout:.0f}s: running={last.get('running')} waiting={last.get('waiting')}"
    )


def confirm_ready(
    client: httpx.Client,
) -> tuple[str, list[str], dict[str, float | None]]:
    health = client.get("/health")
    if health.status_code != 200:
        raise http_error(health)
    models = client.get("/v1/models")
    if models.status_code != 200:
        raise http_error(models)
    try:
        payload = models.json()
        data = payload["data"]
        ids = [str(item["id"]) for item in data]
    except Exception as exc:
        raise BenchmarkError("/v1/models returned an unexpected body") from exc
    if not ids:
        raise BenchmarkError("/v1/models returned no models")
    idle = wait_idle(client)
    return ids[0], ids, idle


def chat_body(
    model: str, messages: list[dict[str, Any]], extra: dict[str, Any]
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "seed": SEED,
        "chat_template_kwargs": dict(THINKING_OFF),
        "n": 1,
    }
    body.update(extra)
    return body


def chat_nonstream(client: httpx.Client, body: dict[str, Any]) -> dict[str, Any]:
    resp = client.post("/v1/chat/completions", json=body)
    if resp.status_code != 200:
        raise http_error(resp)
    try:
        return resp.json()
    except Exception as exc:
        raise BenchmarkError("non-JSON chat completion response") from exc


def message_fields(
    payload: dict[str, Any],
) -> tuple[str, str | None, str | None, dict[str, int]]:
    try:
        choice = payload["choices"][0]
        msg = choice["message"]
    except Exception as exc:
        raise BenchmarkError("chat response missing choices[0].message") from exc
    content = msg.get("content") if isinstance(msg, dict) else None
    reasoning = None
    if isinstance(msg, dict):
        reasoning = msg.get("reasoning")
        if reasoning is None:
            reasoning = msg.get("reasoning_content")
    finish = choice.get("finish_reason")
    text = (
        (content or "")
        if isinstance(content, str) or content is None
        else str(content)
    )
    return (
        text,
        reasoning if isinstance(reasoning, str) else None,
        finish if isinstance(finish, str) else None,
        usage_dict(payload.get("usage")),
    )


def chat_stream(client: httpx.Client, body: dict[str, Any]) -> dict[str, Any]:
    req_body = dict(body)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}
    start = time.perf_counter()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish: str | None = None
    usage: object = None
    with client.stream("POST", "/v1/chat/completions", json=req_body) as resp:
        if resp.status_code != 200:
            resp.read()
            raise http_error(resp)
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = (
                raw_line.decode("utf-8")
                if isinstance(raw_line, bytes)
                else raw_line
            )
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError as exc:
                raise BenchmarkError("invalid SSE JSON chunk") from exc
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            text = delta_text(delta)
            if text and ttft is None:
                ttft = time.perf_counter() - start
            if isinstance(delta, dict):
                if isinstance(delta.get("content"), str) and delta["content"]:
                    content_parts.append(delta["content"])
                for key in ("reasoning", "reasoning_content"):
                    val = delta.get(key)
                    if isinstance(val, str) and val:
                        reasoning_parts.append(val)
    e2e = time.perf_counter() - start
    if ttft is None:
        raise BenchmarkError("stream had no content or reasoning delta")
    if e2e <= 0:
        raise BenchmarkError("non-positive e2e duration")
    used = usage_dict(usage)
    completion = used["completion_tokens"]
    tpot = client_tpot_s(e2e, ttft, completion)
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts) or None,
        "finish_reason": finish,
        "usage": used,
        "ttft_s": ttft,
        "e2e_s": e2e,
        "output_tok_s": completion / e2e,
        "client_tpot_s": tpot,
    }


def sample_peaks(
    client: httpx.Client, stop: threading.Event, box: dict[str, Any]
) -> None:
    while True:
        try:
            snap = fetch_metrics(client)
        except Exception as exc:
            box["error"] = str(exc)
            return
        for key in ("running", "waiting", "kv"):
            val = snap.get(key)
            if val is None:
                continue
            cur = float(val)
            prev = box.get(key)
            box[key] = cur if prev is None else max(float(prev), cur)
        if stop.wait(0.05):
            return


def build_corpus() -> str:
    """Build or load the deterministic Python-source corpus cached on disk."""

    if CORPUS_PATH.is_file():
        return CORPUS_PATH.read_text(encoding="utf-8")
    parts: list[str] = []
    total = 0
    for path in sorted(CORPUS_SOURCE_ROOT.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if len(text) < 3000:
            continue
        parts.append(f"# file: {path.relative_to(CORPUS_SOURCE_ROOT)}\n{text}\n")
        total += len(parts[-1])
        if total >= CORPUS_MIN_CHARS:
            break
    if total < CORPUS_MIN_CHARS:
        raise BenchmarkError(f"corpus source yielded only {total} chars")
    body = "".join(parts)
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CORPUS_PATH.with_suffix(".tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, CORPUS_PATH)
    return body


_CORPUS_IDS: list[int] | None = None


def corpus_ids(tok: Any) -> list[int]:
    global _CORPUS_IDS
    if _CORPUS_IDS is not None:
        return _CORPUS_IDS
    text = build_corpus()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if CORPUS_IDS_PATH.is_file():
        cached = json.loads(CORPUS_IDS_PATH.read_text(encoding="utf-8"))
        if cached.get("sha256") == digest and isinstance(cached.get("ids"), list):
            ids_cached = [int(x) for x in cached["ids"]]
            _CORPUS_IDS = ids_cached
            return ids_cached
    ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    CORPUS_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CORPUS_IDS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"sha256": digest, "ids": ids}), encoding="utf-8")
    os.replace(tmp, CORPUS_IDS_PATH)
    _CORPUS_IDS = ids
    return ids


def corpus_text(tok: Any, offset: int, count: int) -> str:
    ids = corpus_ids(tok)
    if offset + count > len(ids):
        raise BenchmarkError(
            f"corpus too small for offset {offset} + {count} (have {len(ids)})"
        )
    return str(tok.decode(ids[offset : offset + count]))


def corpus_sha() -> str:
    return hashlib.sha256(build_corpus().encode("utf-8")).hexdigest()[:16]


def _read_kv(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            bits = line.split()
            if len(bits) == 2:
                try:
                    out[bits[0]] = int(bits[1])
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def cgroup_snapshot() -> dict[str, Any]:
    stat = _read_kv(CGROUP_DIR / "cpu.stat")
    mstat = _read_kv(CGROUP_DIR / "memory.stat")
    return {
        "wall_ns": time.monotonic_ns(),
        "cpu_usage_usec": stat.get("usage_usec"),
        "nr_throttled": stat.get("nr_throttled"),
        "nr_periods": stat.get("nr_periods"),
        "throttled_usec": stat.get("throttled_usec"),
        "memory_current": _read_int(CGROUP_DIR / "memory.current"),
        "memory_peak": _read_int(CGROUP_DIR / "memory.peak"),
        "memory_events": _read_kv(CGROUP_DIR / "memory.events"),
        "memory_anon": mstat.get("anon"),
        "memory_file": mstat.get("file"),
        "memory_shmem": mstat.get("shmem"),
        "memory_slab": mstat.get("slab"),
        "memory_swap_current": _read_int(CGROUP_DIR / "memory.swap.current"),
    }


def cgroup_reset_peak() -> bool:
    path = CGROUP_DIR / "memory.peak"
    before = _read_int(path)
    try:
        path.write_text("0", encoding="utf-8")
    except OSError:
        return False
    after = _read_int(path)
    return before is not None and after is not None and after < before


def cgroup_envelope(
    before: dict[str, Any], after: dict[str, Any], mem_samples: list[int]
) -> dict[str, Any]:
    wall_s = (after["wall_ns"] - before["wall_ns"]) / 1e9
    cpu_usec: int | None = None
    if (
        before.get("cpu_usage_usec") is not None
        and after.get("cpu_usage_usec") is not None
    ):
        cpu_usec = int(after["cpu_usage_usec"]) - int(before["cpu_usage_usec"])
    cores = (cpu_usec / 1e6 / wall_s) if (cpu_usec is not None and wall_s > 0) else None
    gib = 1024.0**3
    return {
        "wall_s": wall_s,
        "cpu_core_seconds": None if cpu_usec is None else cpu_usec / 1e6,
        "mean_cores": cores,
        "nr_throttled_delta": (
            None
            if before.get("nr_throttled") is None or after.get("nr_throttled") is None
            else int(after["nr_throttled"]) - int(before["nr_throttled"])
        ),
        "nr_periods_delta": (
            None
            if before.get("nr_periods") is None or after.get("nr_periods") is None
            else int(after["nr_periods"]) - int(before["nr_periods"])
        ),
        "memory_current_start_gib": (before.get("memory_current") or 0) / gib,
        "memory_current_end_gib": (after.get("memory_current") or 0) / gib,
        "memory_peak_gib": (after.get("memory_peak") or 0) / gib,
        "memory_sampled_max_gib": (max(mem_samples) / gib) if mem_samples else None,
        "memory_anon_end_gib": (after.get("memory_anon") or 0) / gib,
        "memory_shmem_end_gib": (after.get("memory_shmem") or 0) / gib,
        "memory_events_before": before.get("memory_events"),
        "memory_events_after": after.get("memory_events"),
        "memory_swap_current": after.get("memory_swap_current"),
        "before": before,
        "after": after,
    }


BOOT_PATTERNS = (
    ("attention_backend", re.compile(r"Using (\S+) attention backend")),
    ("block_size", re.compile(r"Setting attention block size to (\d+) tokens")),
    ("kv_cache_memory_gib", re.compile(r"Available KV cache memory: ([\d.]+) GiB")),
    ("kv_cache_tokens", re.compile(r"GPU KV cache size: ([\d,]+) tokens")),
    ("max_concurrency", re.compile(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x")),
    ("graph_estimated_gib", re.compile(r"Estimated CUDA graph memory: ([\d.]+) GiB")),
    ("graph_actual_gib", re.compile(r"CUDA graph pool memory: ([\d.]+) GiB \(actual\), ([\d.]+) GiB \(estimated\)")),
    ("capture_profile", re.compile(r"Profiling CUDA graph memory: PIECEWISE=(\d+) \(largest=(\d+)\), FULL=(\d+) \(largest=(\d+)\)")),
    ("init_engine_s", re.compile(r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s(?: \(compilation: ([\d.]+) s\))?")),
    ("kv_memory_advice", re.compile(r"--kv-cache-memory=(\d+)")),
)


def collect_boot_facts(since: str) -> dict[str, Any]:
    cmd = [
        "journalctl",
        "--user",
        "-u",
        "vllm.service",
        "--since",
        since,
        "--no-pager",
        "-o",
        "cat",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    text = proc.stdout
    facts: dict[str, Any] = {"since": since}
    for key, pat in BOOT_PATTERNS:
        hits = pat.findall(text)
        if not hits:
            continue
        last_hit = hits[-1]
        if key == "graph_actual_gib":
            facts["graph_actual_gib"] = float(last_hit[0])
            facts["graph_estimated_at_capture_gib"] = float(last_hit[1])
        elif key == "capture_profile":
            facts["capture_piecewise_count"] = int(last_hit[0])
            facts["capture_piecewise_largest"] = int(last_hit[1])
            facts["capture_full_count"] = int(last_hit[2])
            facts["capture_full_largest"] = int(last_hit[3])
        elif key == "init_engine_s":
            if isinstance(last_hit, tuple):
                facts["init_engine_s"] = float(last_hit[0])
                if last_hit[1]:
                    facts["compilation_s"] = float(last_hit[1])
            else:
                facts["init_engine_s"] = float(last_hit)
        elif key == "kv_memory_advice":
            facts["kv_memory_advice_bytes"] = sorted({int(h) for h in hits})
        elif key in ("block_size", "kv_cache_tokens"):
            facts[key] = int(str(last_hit).replace(",", ""))
        elif key in ("kv_cache_memory_gib", "max_concurrency", "graph_estimated_gib"):
            facts[key] = float(last_hit)
        else:
            facts[key] = last_hit
    warn = re.findall(r"(WARNING.*(?:scale|accuracy|calibrat)[^\n]*)", text)
    facts["accuracy_warnings"] = sorted({w.strip()[:220] for w in warn})[:12]
    jit = re.findall(r"(JIT[^\n]{0,160})", text)
    facts["jit_warnings"] = sorted({j.strip()[:160] for j in jit})[:12]
    cap = re.findall(r"'cudagraph_capture_sizes': \[([^\]]*)\]", text)
    if cap:
        sizes = [int(x) for x in cap[-1].split(",") if x.strip()]
        facts["cudagraph_capture_sizes"] = sizes
        facts["cudagraph_capture_count"] = len(sizes)
    started = re.findall(r"Application startup complete", text)
    facts["startup_complete_seen"] = len(started)
    return facts


def cmd_bootfacts(args: argparse.Namespace) -> int:
    facts = collect_boot_facts(args.since)
    if args.output:
        atomic_write_json(Path(args.output), facts)
    print(json.dumps(facts, ensure_ascii=False, indent=2))
    return 0


def prompt_argmax_id(slot: object) -> int | None:
    if not isinstance(slot, dict):
        return None
    best_id: int | None = None
    best_lp: float | None = None
    for key, entry in slot.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("rank") == 1:
            return int(key)
        lp = entry.get("logprob")
        if lp is None:
            continue
        if best_lp is None or float(lp) > best_lp:
            best_lp, best_id = float(lp), int(key)
    return best_id


def tf_score_prompt(
    client: httpx.Client,
    model: str,
    messages: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    body = chat_body(model, messages, dict(extra))
    body.update(
        {
            "max_tokens": LOGPROB_MAX_TOKENS,
            "prompt_logprobs": 1,
            "return_token_ids": True,
            "stream": False,
        }
    )
    payload = chat_nonstream(client, body)
    raw_ids = payload.get("prompt_token_ids")
    pl = payload.get("prompt_logprobs")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise BenchmarkError("prompt_token_ids missing (return_token_ids)")
    ids = [int(t) for t in raw_ids]
    if len(ids) > TF_MAX_PROMPT_TOKENS:
        raise BenchmarkError(
            f"prompt {len(ids)} tokens exceeds TF_MAX_PROMPT_TOKENS={TF_MAX_PROMPT_TOKENS}"
        )
    chosen = chosen_logprobs(pl, ids, 1)
    if not isinstance(pl, list):
        raise BenchmarkError("prompt_logprobs missing")
    for rec in chosen:
        rec["argmax_id"] = prompt_argmax_id(pl[int(rec["index"])])
        rec.pop("decoded_token", None)
    return {
        "prompt_tokens": len(ids),
        "prompt_ids_sha": hashlib.sha256(
            ",".join(str(i) for i in ids).encode("utf-8")
        ).hexdigest()[:16],
        "positions": chosen,
    }


def run_tf_short(client: httpx.Client, model: str, tok: Any) -> dict[str, Any]:
    docs: list[dict[str, Any]] = []
    for index in range(TF_SHORT_DOCS):
        offset = 500 + index * 2971
        text = corpus_text(tok, offset, TF_SHORT_DOC_TOKENS)
        rec: dict[str, Any] = {"id": f"offset_{offset}", "corpus_offset": offset}
        try:
            wait_idle(client)
            scored = tf_score_prompt(
                client,
                model,
                [{"role": "user", "content": text}],
                {},
            )
            rec.update(scored)
        except Exception as exc:
            rec["error"] = str(exc)
        docs.append(rec)
    scored_n = sum(len(d.get("positions") or []) for d in docs)
    return {"docs": docs, "scored_positions": scored_n}


def run_tf_deep(
    client: httpx.Client,
    model: str,
    tok: Any,
    depths: tuple[int, ...] = TF_DEEP_DEPTHS,
    positions: int = TF_DEEP_POSITIONS,
) -> dict[str, Any]:
    """Deep-context teacher forcing via single-position top-k continuation logprobs."""

    ids = corpus_ids(tok)
    cont_off = (
        900_000
        if len(ids) > 900_000 + TF_CONT_TOKENS
        else len(ids) - TF_CONT_TOKENS - 10
    )
    cont_ids = ids[cont_off : cont_off + TF_CONT_TOKENS]
    stable: list[int] = []
    other: list[int] = []
    for k in range(1, TF_CONT_TOKENS):
        prefix = cont_ids[:k]
        reencoded = [int(x) for x in tok.encode(tok.decode(prefix), add_special_tokens=False)]
        if reencoded == prefix:
            stable.append(k)
        else:
            other.append(k)
    valid = sorted((stable + other)[:positions])
    if len(valid) < 8:
        raise BenchmarkError("not enough continuation truncation points for tf_deep")

    base_url = str(client.base_url)
    headers = dict(client.headers)
    timeout = client.timeout
    results: dict[int, dict[str, Any]] = {}
    errors: dict[int, str] = {}

    def sweep(depth: int) -> None:
        try:
            doc = corpus_text(tok, 0, depth)
            pos_rows: list[dict[str, Any]] = []
            with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as inner:
                for k in valid:
                    body = chat_body(
                        model,
                        [
                            {
                                "role": "user",
                                "content": doc + "\n\nContinue the passage verbatim.",
                            },
                            {
                                "role": "assistant",
                                "content": str(tok.decode(cont_ids[:k])),
                            },
                        ],
                        {
                            "max_tokens": 1,
                            "logprobs": True,
                            "top_logprobs": TF_DEEP_TOPK,
                            "add_generation_prompt": False,
                            "continue_final_message": True,
                            "stream": False,
                        },
                    )
                    payload = chat_nonstream(inner, body)
                    choice = payload["choices"][0]
                    entries = (choice.get("logprobs") or {}).get("content") or []
                    if not entries:
                        raise BenchmarkError("no logprobs returned for tf_deep position")
                    entry = entries[0]
                    top = [
                        {"token": t.get("token"), "logprob": float(t["logprob"])}
                        for t in (entry.get("top_logprobs") or [])
                    ]
                    pos_rows.append(
                        {
                            "k": k,
                            "argmax_token": entry.get("token"),
                            "argmax_logprob": float(entry["logprob"]),
                            "top": top,
                            "prompt_tokens": int(payload["usage"]["prompt_tokens"]),
                        }
                    )
            results[depth] = {"depth_tokens": depth, "positions": pos_rows}
        except Exception as exc:
            errors[depth] = str(exc)

    wait_idle(client, timeout=120.0)
    threads = [threading.Thread(target=sweep, args=(d,)) for d in depths]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return {
        "continuation_source_offset": cont_off,
        "positions_per_depth": len(valid),
        "depths": [
            results.get(d, {"depth_tokens": d, "error": errors.get(d, "missing")})
            for d in depths
        ],
    }


def run_needle_grid(
    client: httpx.Client,
    model: str,
    tok: Any,
    slots: int = NEEDLE_DEFAULT_SLOTS,
    lengths: tuple[int, ...] = NEEDLE_GRID_LENGTHS,
) -> dict[str, Any]:
    ids = corpus_ids(tok)
    items: list[tuple[int, float, int, str]] = []
    for length in lengths:
        for depth in NEEDLE_GRID_DEPTHS:
            for ci, code in enumerate(NEEDLE_GRID_CODES[:slots]):
                items.append((length, depth, ci, code))
    rows: list[dict[str, Any]] = []
    for length, depth, ci, code in items:
        pos = int(round(length * depth))
        needle = f"\n[SECRET] The secret code for slot {ci} is {code}.\n"
        head = str(tok.decode(ids[:pos])) if pos > 0 else ""
        tail = str(tok.decode(ids[pos:length]))
        text = (
            "Read the document below. A secret code appears exactly once.\n"
            + head
            + needle
            + tail
            + "\nWhat is the secret code? Reply with only the secret code."
        )
        rec: dict[str, Any] = {"length": length, "depth": depth, "slot": ci, "code": code}
        try:
            payload = chat_nonstream(
                client,
                chat_body(
                    model,
                    [{"role": "user", "content": text}],
                    {"max_tokens": NEEDLE_MAX_TOKENS},
                ),
            )
            content, reasoning, finish, usage = message_fields(payload)
            hay = " ".join(p for p in (content, reasoning) if p)
            rec.update(
                {
                    "prompt_tokens": usage["prompt_tokens"],
                    "answer": content[:120],
                    "finish_reason": finish,
                    "hit": code in hay,
                }
            )
        except Exception as exc:
            rec["error"] = str(exc)
            rec["hit"] = False
        rows.append(rec)
    hits = sum(1 for r in rows if r.get("hit"))
    return {
        "items": rows,
        "n": len(rows),
        "hits": hits,
        "slots": slots,
        "lengths": list(lengths),
    }


def run_traces(
    client: httpx.Client, model: str, reasoning_effort: str = DEFAULT_REASONING_EFFORT
) -> dict[str, Any]:
    """Generate reference reasoning traces across REASON_TASKS."""

    base_url = str(client.base_url)
    headers = dict(client.headers)
    timeout = client.timeout
    rows: list[dict[str, Any] | None] = [None] * len(REASON_TASKS)
    sem = threading.Semaphore(TRACE_WORKERS)

    def work(idx: int, tid: str, prompt: str) -> None:
        rec: dict[str, Any] = {"id": tid, "prompt": prompt}
        with sem:
            try:
                with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as inner:
                    payload = chat_nonstream(
                        inner,
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0,
                            "seed": SEED,
                            "n": 1,
                            "max_tokens": TRACE_MAX_TOKENS,
                            "reasoning_effort": reasoning_effort,
                        },
                    )
                content, reasoning, finish, usage = message_fields(payload)
                rec.update(
                    {
                        "content": content,
                        "reasoning": reasoning,
                        "finish_reason": finish,
                        "usage": usage,
                    }
                )
            except Exception as exc:
                rec["error"] = str(exc)
        rows[idx] = rec

    threads = [
        threading.Thread(target=work, args=(i, tid, prompt))
        for i, (tid, prompt) in enumerate(REASON_TASKS)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return {
        "tasks": [r for r in rows if r is not None],
        "reasoning_effort": reasoning_effort,
        "max_tokens": TRACE_MAX_TOKENS,
    }


def run_trace_replay(
    client: httpx.Client, model: str, tok: Any, traces: dict[str, Any]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for row in traces.get("tasks") or []:
        if not isinstance(row, dict) or row.get("error"):
            continue
        trace = ((row.get("reasoning") or "") + "\n" + (row.get("content") or "")).strip()
        if not trace:
            continue
        prompt = str(row["prompt"])
        head = len(tok.encode(prompt, add_special_tokens=False))
        budget = max(64, TRACE_REPLAY_TOKENS - head)
        tids = list(tok.encode(trace, add_special_tokens=False))[:budget]
        if len(tids) < 32:
            continue
        rec: dict[str, Any] = {"id": row["id"], "replay_tokens": len(tids)}
        try:
            wait_idle(client)
            scored = tf_score_prompt(
                client,
                model,
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": str(tok.decode(tids))},
                ],
                {"add_generation_prompt": False, "continue_final_message": True},
            )
            rec.update(scored)
        except Exception as exc:
            rec["error"] = str(exc)
        rows.append(rec)
    scored_n = sum(len(r.get("positions") or []) for r in rows)
    return {"docs": rows, "scored_positions": scored_n}


def cmd_accuracy(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    if out_path.exists():
        print(f"refusing to overwrite existing result: {out_path}", file=sys.stderr)
        return 1
    checks = {c.strip() for c in args.checks.split(",") if c.strip()}
    if not checks:
        raise BenchmarkError("--checks must name at least one accuracy check")
    unknown_checks = sorted(checks - set(VALID_ACCURACY_CHECKS))
    if unknown_checks:
        raise BenchmarkError(
            f"unknown accuracy check(s): {', '.join(unknown_checks)} "
            f"(expected subset of {', '.join(VALID_ACCURACY_CHECKS)})"
        )
    if "trace_replay" in checks and not args.traces:
        raise BenchmarkError("--traces is required when trace_replay is selected")
    try:
        tf_deep_depths = (
            tuple(int(x) for x in args.tf_deep_depths.split(",") if x.strip())
            if getattr(args, "tf_deep_depths", None)
            else TF_DEEP_DEPTHS
        )
        needle_lengths = (
            tuple(int(x) for x in args.needle_lengths.split(",") if x.strip())
            if getattr(args, "needle_lengths", None)
            else NEEDLE_GRID_LENGTHS
        )
    except ValueError as exc:
        raise BenchmarkError(f"depth and length grids must be integers: {exc}") from exc
    if not tf_deep_depths or any(d <= 0 for d in tf_deep_depths):
        raise BenchmarkError("--tf-deep-depths must contain positive integers")
    if not needle_lengths or any(length <= 0 for length in needle_lengths):
        raise BenchmarkError("--needle-lengths must contain positive integers")
    if not 1 <= args.needle_slots <= len(NEEDLE_GRID_CODES):
        raise BenchmarkError(
            f"--needle-slots must be in 1..{len(NEEDLE_GRID_CODES)}, got {args.needle_slots}"
        )
    if not 1 <= args.tf_deep_positions <= TF_CONT_TOKENS - 1:
        raise BenchmarkError(
            f"--tf-deep-positions must be in 1..{TF_CONT_TOKENS - 1}, got {args.tf_deep_positions}"
        )
    errors: list[str] = []
    result: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "name": args.name,
        "kind": "accuracy",
        "checks": sorted(checks),
        "corpus_sha": corpus_sha(),
        "params": {
            "tf_short_docs": TF_SHORT_DOCS,
            "tf_short_doc_tokens": TF_SHORT_DOC_TOKENS,
            "tf_deep_depths": list(tf_deep_depths),
            "tf_deep_positions": args.tf_deep_positions,
            "tf_deep_topk": TF_DEEP_TOPK,
            "needle_lengths": list(needle_lengths),
            "needle_depths": list(NEEDLE_GRID_DEPTHS),
            "needle_codes": args.needle_slots,
            "tf_max_prompt_tokens": TF_MAX_PROMPT_TOKENS,
            "reasoning_effort": args.reasoning_effort,
        },
        "errors": errors,
        "ok": False,
    }
    key = load_api_key()
    tok = load_tokenizer(args.tokenizer_path)
    timeout = httpx.Timeout(connect=10.0, read=READ_TIMEOUT, write=300.0, pool=60.0)
    traces: dict[str, Any] | None = None
    if args.traces:
        raw = json.loads(Path(args.traces).read_text(encoding="utf-8"))
        candidate_traces = raw.get("traces") if isinstance(raw.get("traces"), dict) else raw
        if not isinstance(candidate_traces, dict) or not candidate_traces.get("tasks"):
            raise BenchmarkError(f"{args.traces} holds no reasoning traces")
        traces = candidate_traces
    with httpx.Client(base_url=args.base_url, headers=auth_headers(key), timeout=timeout) as client:
        served, _model_ids, _ = confirm_ready(client)
        result["served_model"] = served
        runners = (
            ("tf_short", lambda: run_tf_short(client, served, tok)),
            (
                "tf_deep",
                lambda: run_tf_deep(
                    client, served, tok, tf_deep_depths, args.tf_deep_positions
                ),
            ),
            (
                "needle",
                lambda: run_needle_grid(
                    client, served, tok, args.needle_slots, needle_lengths
                ),
            ),
            ("traces", lambda: run_traces(client, served, args.reasoning_effort)),
            ("trace_replay", lambda: run_trace_replay(client, served, tok, traces or {})),
        )
        for check_name, fn in runners:
            if check_name not in checks:
                continue
            print(f"check {check_name}", file=sys.stderr, flush=True)
            started = time.perf_counter()
            try:
                check_res = fn()
                check_res["wall_s"] = time.perf_counter() - started
                result[check_name] = check_res
            except Exception as exc:
                errors.append(f"{check_name}: {exc}")
                result[check_name] = {"error": str(exc), "wall_s": time.perf_counter() - started}
    result["ok"] = not errors
    atomic_write_json(out_path, result)
    print(f"wrote {out_path} ok={result['ok']}")
    return 0 if result["ok"] else 1


def _tf_pairs(
    ref: dict[str, Any], cand: dict[str, Any], check_name: str
) -> tuple[list[float], int, int, list[str]]:
    diffs: list[float] = []
    flips = 0
    notes: list[str] = []
    rdocs = {d.get("id"): d for d in (ref.get(check_name) or {}).get("docs") or []}
    cdocs = {d.get("id"): d for d in (cand.get(check_name) or {}).get("docs") or []}
    for did, rd in rdocs.items():
        cd = cdocs.get(did)
        if cd is None or rd.get("error") or cd.get("error"):
            notes.append(f"{did}: incomparable")
            continue
        if rd.get("prompt_ids_sha") != cd.get("prompt_ids_sha"):
            notes.append(f"{did}: prompt token ids differ, skipped")
            continue
        rp, cp = rd.get("positions") or [], cd.get("positions") or []
        if len(rp) != len(cp):
            notes.append(f"{did}: position count {len(rp)} vs {len(cp)}")
            continue
        for a, b in zip(rp, cp):
            if a["token_id"] != b["token_id"]:
                notes.append(f"{did}: token id mismatch at {a['index']}")
                break
            diffs.append(abs(float(a["logprob"]) - float(b["logprob"])))
            if a.get("argmax_id") != b.get("argmax_id"):
                flips += 1
    return diffs, flips, len(diffs), notes


def _fmt_dist(diffs: list[float]) -> str:
    if not diffs:
        return "n=0"
    return (
        f"n={len(diffs)} mean={sum(diffs)/len(diffs):.6f} "
        f"p50={percentile(diffs,50):.6f} p95={percentile(diffs,95):.6f} "
        f"p99={percentile(diffs,99):.6f} max={max(diffs):.6f} "
        f"exact0={sum(1 for d in diffs if d==0.0)/len(diffs)*100:.2f}%"
    )


def _wilson_hw(p: float, n: int) -> float:
    if n <= 0:
        return float("nan")
    z = 1.96
    return z * math.sqrt(max(p * (1 - p), 1e-12) / n) * 100.0


def cmd_acc_score(args: argparse.Namespace) -> int:
    ref: dict[str, Any] = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    cand: dict[str, Any] = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    lines = [
        f"reference: {ref.get('name')}  candidate: {cand.get('name')}",
        f"corpus: ref={ref.get('corpus_sha')} cand={cand.get('corpus_sha')}",
        "",
    ]
    code = 0
    compared = 0
    if ref.get("corpus_sha") != cand.get("corpus_sha"):
        lines.append("FATAL: corpus differs, scores are not comparable")
        code = 1

    for check_name, label in (
        ("tf_short", "short teacher-forced"),
        ("trace_replay", "reasoning-trace replay"),
    ):
        if check_name not in ref or check_name not in cand:
            continue
        compared += 1
        diffs, flips, n, notes = _tf_pairs(ref, cand, check_name)
        if n:
            fr = flips / n
            lines.append(f"{label}: |d logprob| {_fmt_dist(diffs)}")
            lines.append(
                f"{label}: argmax-flip {flips}/{n} = {fr*100:.4f} pp "
                f"(95% CI half-width +/-{_wilson_hw(fr, n):.4f} pp)"
            )
        else:
            lines.append(f"{label}: no comparable positions")
            code = 1
        for note in notes[:5]:
            lines.append(f"  note: {note}")

    if "tf_deep" in ref and "tf_deep" in cand:
        compared += 1
        lines.append("deep teacher-forced (per depth):")
        rd = {int(d["depth_tokens"]): d for d in (ref["tf_deep"].get("depths") or []) if "depth_tokens" in d}
        cd = {int(d["depth_tokens"]): d for d in (cand["tf_deep"].get("depths") or []) if "depth_tokens" in d}
        all_diffs: list[float] = []
        all_flip = all_n = 0
        for depth in sorted(rd):
            r, c = rd[depth], cd.get(depth)
            if not c or r.get("error") or c.get("error"):
                err_msg = r.get("error") or (c or {}).get("error")
                lines.append(f"  {depth}: incomparable ({err_msg})")
                code = 1
                continue
            rp = {p["k"]: p for p in r.get("positions") or []}
            cp = {p["k"]: p for p in c.get("positions") or []}
            diffs: list[float] = []
            flips = n = oob = 0
            for k in sorted(set(rp) & set(cp)):
                a, b = rp[k], cp[k]
                if a.get("prompt_tokens") != b.get("prompt_tokens"):
                    continue
                n += 1
                if a.get("argmax_token") != b.get("argmax_token"):
                    flips += 1
                tok_s = a.get("argmax_token")
                bl = {t["token"]: t["logprob"] for t in b.get("top") or []}
                if tok_s in bl:
                    diffs.append(abs(float(a["argmax_logprob"]) - float(bl[tok_s])))
                else:
                    oob += 1
            all_diffs.extend(diffs)
            all_flip += flips
            all_n += n
            fr = flips / n if n else float("nan")
            lines.append(
                f"  {depth:>7}: n={n} argmax-flip={flips} ({fr*100:.2f} pp) "
                f"out-of-top{TF_DEEP_TOPK}={oob} |d logprob| {_fmt_dist(diffs)}"
            )
        if all_n:
            fr = all_flip / all_n
            lines.append(
                f"  ALL DEPTHS: argmax-flip {all_flip}/{all_n} = {fr*100:.2f} pp "
                f"(95% CI +/-{_wilson_hw(fr, all_n):.2f} pp), |d logprob| {_fmt_dist(all_diffs)}"
            )

    if "needle" in ref and "needle" in cand:
        compared += 1
        rn = ref["needle"]
        cn = cand["needle"]
        lines.append(
            f"needle retrieval grid: reference {rn.get('hits')}/{rn.get('n')}  "
            f"candidate {cn.get('hits')}/{cn.get('n')}"
        )
        rmap = {
            (i["length"], i["depth"], i["slot"]): i
            for i in rn.get("items") or []
        }
        regressions: list[str] = []
        for item in cn.get("items") or []:
            k_tuple = (item["length"], item["depth"], item["slot"])
            r_item = rmap.get(k_tuple)
            if r_item is not None and r_item.get("hit") and not item.get("hit"):
                regressions.append(
                    f"{k_tuple[0]}@{k_tuple[1]:.2f}#{k_tuple[2]}"
                )
        lines.append(
            f"  regressions vs reference: {len(regressions)}"
            + ((" -> " + ", ".join(regressions[:12])) if regressions else "")
        )
        lines.append(
            "  power: at N=100 a drop to <=96% is detectable at alpha=0.05, "
            "while a 1-2 pp drop is below resolution."
        )

    if compared == 0:
        lines.append("FATAL: no overlapping accuracy checks between reference and candidate")
        code = 1
    lines.append("")
    lines.append(
        "Power note: short teacher-forced and reasoning-trace replay carry tens "
        "of thousands of paired positions. Deep teacher-forced has hundreds of "
        "positions and detects gross divergence and mean logprob shifts."
    )
    print("\n".join(lines))
    return code


def _percentiles(xs: list[float]) -> dict[str, float | int]:
    if not xs:
        return {}
    return {
        "p50": percentile(xs, 50),
        "p90": percentile(xs, 90),
        "p95": percentile(xs, 95),
        "max": max(xs),
        "min": min(xs),
        "mean": sum(xs) / len(xs),
        "n": len(xs),
    }


def run_agent_mix(
    client: httpx.Client,
    model: str,
    tok: Any,
    *,
    sessions: int,
    initial_prompt_tokens: int,
    rounds: int,
    out_tokens: int,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    salt: str = DEFAULT_PREFIX_SALT,
) -> dict[str, Any]:
    base_url = str(client.base_url)
    headers = dict(client.headers)
    timeout = client.timeout
    corpus_ids(tok)
    long_rows: list[dict[str, Any]] = []
    short_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    lock = threading.Lock()
    done = threading.Event()
    peaks: dict[str, Any] = {"running": None, "waiting": None, "kv": None}
    mem_samples: list[int] = []
    stop = threading.Event()

    def mem_poller() -> None:
        while not stop.wait(0.5):
            v = _read_int(CGROUP_DIR / "memory.current")
            if v is not None:
                mem_samples.append(v)

    def long_session(sid: int) -> None:
        head = f"[session-{salt}-{sid}-{sid*7919:07d}]\n"
        doc = corpus_text(tok, 300_000 + sid * 70_000, initial_prompt_tokens)
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": head + doc + "\n\nAnalyse this code base and plan the next change.",
            }
        ]
        try:
            with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as inner:
                for rnd in range(1, rounds + 1):
                    body = chat_body(
                        model,
                        list(messages),
                        {
                            "min_tokens": out_tokens,
                            "max_tokens": out_tokens,
                            "reasoning_effort": reasoning_effort,
                        },
                    )
                    body.pop("chat_template_kwargs", None)
                    rec = chat_stream(inner, body)
                    with lock:
                        long_rows.append(
                            {
                                "session": sid,
                                "round": rnd,
                                "ttft_s": rec["ttft_s"],
                                "e2e_s": rec["e2e_s"],
                                "client_tpot_s": rec["client_tpot_s"],
                                "usage": rec["usage"],
                                "finish_reason": rec["finish_reason"],
                            }
                        )
                    assistant = (rec.get("content") or "").strip() or (
                        rec.get("reasoning") or ""
                    ).strip()
                    messages.append(
                        {"role": "assistant", "content": assistant or "(continuing)"}
                    )
                    if rnd < rounds:
                        tool = corpus_text(
                            tok, 550_000 + sid * 20_000 + rnd * 8_000, AGENT_TOOL_TOKENS
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": f"[tool result round {rnd}]\n" + tool + "\nContinue.",
                            }
                        )
        except Exception as exc:
            with lock:
                errors.append(f"long session {sid}: {exc}")

    def short_chat(cid: int) -> None:
        try:
            with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as inner:
                messages: list[dict[str, Any]] = []
                for ti, ntok in enumerate(SHORT_CHAT_TURN_TOKENS):
                    text = corpus_text(tok, 700_000 + cid * 3_000 + ti * 800, ntok)
                    messages.append(
                        {
                            "role": "user",
                            "content": f"[chat {salt} {cid} turn {ti}]\n"
                            + text
                            + "\nSummarise in one sentence.",
                        }
                    )
                    body = chat_body(
                        model,
                        list(messages),
                        {
                            "min_tokens": SHORT_CHAT_OUTPUT_TOKENS,
                            "max_tokens": SHORT_CHAT_OUTPUT_TOKENS,
                        },
                    )
                    body.pop("chat_template_kwargs", None)
                    rec = chat_stream(inner, body)
                    with lock:
                        short_rows.append(
                            {
                                "chat": cid,
                                "turn": ti,
                                "ttft_s": rec["ttft_s"],
                                "e2e_s": rec["e2e_s"],
                                "client_tpot_s": rec["client_tpot_s"],
                                "usage": rec["usage"],
                            }
                        )
                    reply = (rec.get("content") or "").strip() or (
                        rec.get("reasoning") or "ok"
                    ).strip()
                    messages.append({"role": "assistant", "content": reply[-1500:]})
        except Exception as exc:
            with lock:
                errors.append(f"short chat {cid}: {exc}")

    def short_driver() -> None:
        cid = 0
        if done.wait(SHORT_CHAT_START_S):
            return
        threads: list[threading.Thread] = []
        while not done.is_set():
            th = threading.Thread(target=short_chat, args=(cid,))
            th.start()
            threads.append(th)
            cid += 1
            if done.wait(SHORT_CHAT_PERIOD_S):
                break
        for th in threads:
            th.join()

    wait_idle(client, timeout=120.0)
    peak_reset = cgroup_reset_peak()
    with httpx.Client(base_url=base_url, headers=headers, timeout=timeout) as mclient:
        before_metrics = fetch_metrics(mclient)
        before_cg = cgroup_snapshot()
        poller = threading.Thread(
            target=sample_peaks, args=(mclient, stop, peaks), daemon=True
        )
        mempoll = threading.Thread(target=mem_poller, daemon=True)
        poller.start()
        mempoll.start()
        wall_started = time.perf_counter()
        sess_threads = [
            threading.Thread(target=long_session, args=(i,)) for i in range(sessions)
        ]
        driver = threading.Thread(target=short_driver)
        for th in sess_threads:
            th.start()
        driver.start()
        for th in sess_threads:
            th.join()
        done.set()
        driver.join()
        wall = time.perf_counter() - wall_started
        stop.set()
        poller.join()
        mempoll.join(timeout=2.0)
        after_cg = cgroup_snapshot()
        after_metrics = fetch_metrics(mclient)

    dlt = metrics_delta(before_metrics, after_metrics)
    gen = sum(int(r["usage"]["completion_tokens"]) for r in long_rows) + sum(
        int(r["usage"]["completion_tokens"]) for r in short_rows
    )
    prm = sum(int(r["usage"]["prompt_tokens"]) for r in long_rows) + sum(
        int(r["usage"]["prompt_tokens"]) for r in short_rows
    )
    return {
        "scenario": {
            "sessions": sessions,
            "rounds": rounds,
            "initial_prompt_tokens": initial_prompt_tokens,
            "output_tokens": out_tokens,
            "reasoning_effort": reasoning_effort,
            "salt": salt,
            "short_chat_period_s": SHORT_CHAT_PERIOD_S,
            "short_chat_turn_tokens": list(SHORT_CHAT_TURN_TOKENS),
            "short_chat_output_tokens": SHORT_CHAT_OUTPUT_TOKENS,
        },
        "wall_s": wall,
        "errors": errors,
        "long_requests": long_rows,
        "short_requests": short_rows,
        "summary": {
            "long_e2e_s": _percentiles([float(r["e2e_s"]) for r in long_rows]),
            "long_ttft_s": _percentiles([float(r["ttft_s"]) for r in long_rows]),
            "long_tpot_s": _percentiles([float(r["client_tpot_s"]) for r in long_rows]),
            "short_e2e_s": _percentiles([float(r["e2e_s"]) for r in short_rows]),
            "short_ttft_s": _percentiles([float(r["ttft_s"]) for r in short_rows]),
            "short_tpot_s": _percentiles([float(r["client_tpot_s"]) for r in short_rows]),
            "generated_tokens": gen,
            "prompt_tokens": prm,
            "aggregate_output_tok_s": gen / wall if wall > 0 else None,
            "aggregate_total_tok_s": (gen + prm) / wall if wall > 0 else None,
            "long_requests_n": len(long_rows),
            "short_requests_n": len(short_rows),
        },
        "peaks": {
            "running": peaks.get("running"),
            "waiting": peaks.get("waiting"),
            "kv_cache_usage_perc": peaks.get("kv"),
            "sampler_error": peaks.get("error"),
        },
        "metrics_delta": dlt,
        "resource": dict(
            cgroup_envelope(before_cg, after_cg, mem_samples),
            peak_reset_supported=peak_reset,
        ),
    }


EXTRA_COUNTERS = (
    "vllm:num_preemptions_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)


def scrape_extras(client: httpx.Client) -> dict[str, float | None]:
    resp = client.get("/metrics")
    if resp.status_code != 200:
        raise http_error(resp)
    sums, _maxes = parse_prom(resp.text)
    out: dict[str, float | None] = {k: sums.get(k) for k in EXTRA_COUNTERS}
    for line in resp.text.splitlines():
        if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
            try:
                labels = line.split("{", 1)[1].rsplit("}", 1)[0]
                match = re.search(r'position="(\d+)"', labels)
                if match is None:
                    continue
                key = f"spec_accepted_pos_{int(match.group(1))}"
                prev = out.get(key) or 0.0
                out[key] = prev + float(line.split()[-1])
            except (IndexError, ValueError):
                continue
    return out


def extras_delta(
    before: dict[str, float | None], after: dict[str, float | None]
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key in set(before) | set(after):
        a, b = before.get(key), after.get(key)
        out[key] = None if a is None or b is None else b - a
    q = out.get("vllm:prefix_cache_queries_total")
    h = out.get("vllm:prefix_cache_hits_total")
    out["prefix_cache_hit_rate_pct"] = (
        (100.0 * h / q) if (q and h is not None) else None
    )
    eq = out.get("vllm:external_prefix_cache_queries_total")
    eh = out.get("vllm:external_prefix_cache_hits_total")
    out["external_prefix_cache_hit_rate_pct"] = (
        (100.0 * eh / eq) if (eq and eh is not None) else None
    )
    drafts = out.get("vllm:spec_decode_num_drafts_total")
    draft_toks = out.get("vllm:spec_decode_num_draft_tokens_total")
    accepted = out.get("vllm:spec_decode_num_accepted_tokens_total")
    out["spec_acceptance_rate_pct"] = (
        (100.0 * accepted / draft_toks)
        if (draft_toks and accepted is not None)
        else None
    )
    out["spec_accepted_per_draft"] = (
        (accepted / drafts) if (drafts and accepted is not None) else None
    )
    for key in sorted(k for k in out if k.startswith("spec_accepted_pos_")):
        pos_accepted = out.get(key)
        out[f"{key}_rate_pct"] = (
            (100.0 * pos_accepted / drafts)
            if (drafts and pos_accepted is not None)
            else None
        )
    return out


def cmd_agent_mix(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    if out_path.exists():
        print(f"refusing to overwrite existing result: {out_path}", file=sys.stderr)
        return 1
    key = load_api_key()
    tok = load_tokenizer(args.tokenizer_path)
    timeout = httpx.Timeout(connect=10.0, read=READ_TIMEOUT, write=300.0, pool=60.0)
    result: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "name": args.name,
        "kind": "agent_mix",
        "corpus_sha": corpus_sha(),
    }
    with httpx.Client(base_url=args.base_url, headers=auth_headers(key), timeout=timeout) as client:
        served, _ids, _idle = confirm_ready(client)
        result["served_model"] = served
        if not args.no_warmup:
            print("warmup", file=sys.stderr, flush=True)
            for tgt in (256, 4096):
                text = corpus_text(tok, 950_000 + tgt, tgt)
                chat_nonstream(
                    client,
                    chat_body(
                        served,
                        [{"role": "user", "content": f"[warmup {uuid.uuid4().hex}]\n" + text}],
                        {"min_tokens": 64, "max_tokens": 64},
                    ),
                )
        wait_idle(client, timeout=120.0)
        print("agent_mix", file=sys.stderr, flush=True)
        extras_before = scrape_extras(client)
        run_data = run_agent_mix(
            client,
            served,
            tok,
            sessions=args.sessions,
            initial_prompt_tokens=args.initial_prompt_tokens,
            rounds=args.rounds,
            out_tokens=args.output_tokens,
            reasoning_effort=args.reasoning_effort,
            salt=args.salt,
        )
        try:
            extras_after = scrape_extras(client)
            run_data["counters_before"] = extras_before
            run_data["counters_after"] = extras_after
            run_data["counters_delta"] = extras_delta(extras_before, extras_after)
        except Exception as exc:
            run_data["counters_error"] = str(exc)
        result["run"] = run_data
    result["ok"] = not result["run"].get("errors")
    atomic_write_json(out_path, result)
    summary = result["run"]["summary"]
    agg_out = summary.get("aggregate_output_tok_s") or 0.0
    print(
        f"wrote {out_path} ok={result['ok']} wall={result['run']['wall_s']:.1f}s "
        f"agg_out={agg_out:.1f} tok/s "
        f"long_tpot_p50={summary['long_tpot_s'].get('p50')} "
        f"short_ttft_p90={summary['short_ttft_s'].get('p90')}"
    )
    return 0 if result["ok"] else 1


def cmd_conformance(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    if out_path.exists():
        print(f"refusing to overwrite existing result: {out_path}", file=sys.stderr)
        return 1
    key = load_api_key()
    timeout = httpx.Timeout(connect=10.0, read=600.0, write=120.0, pool=30.0)
    checks: list[dict[str, Any]] = []
    efforts = [e.strip() for e in args.reasoning_efforts.split(",") if e.strip()]
    rejected_efforts = [
        e.strip() for e in args.rejected_reasoning_efforts.split(",") if e.strip()
    ]

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail[:300]})

    with httpx.Client(base_url=args.base_url, headers=auth_headers(key), timeout=timeout) as client:
        served, _ids, _ = confirm_ready(client)
        prompt = "List three prime numbers greater than 100."
        base: dict[str, Any] = {
            "model": served,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": SEED,
            "max_tokens": 40,
            "n": 1,
        }
        try:
            a = chat_nonstream(client, dict(base, min_p=0.0))
            b = chat_nonstream(client, dict(base, min_p=0.95))
            ta = a["choices"][0]["message"].get("content")
            tb = b["choices"][0]["message"].get("content")
            add("min_p accepted", True, f"min_p=0 and min_p=0.95 both 200, differ={ta != tb}")
        except Exception as exc:
            add("min_p accepted", False, str(exc))
        try:
            chat_nonstream(client, dict(base, logit_bias={"9707": -100}))
            add("logit_bias accepted", True, "200")
        except Exception as exc:
            add("logit_bias accepted", False, str(exc))
        for eff in efforts:
            try:
                r = chat_nonstream(
                    client,
                    {
                        "model": served,
                        "messages": [{"role": "user", "content": "What is 2+2?"}],
                        "max_tokens": 64,
                        "temperature": 0,
                        "seed": SEED,
                        "reasoning_effort": eff,
                    },
                )
                _content, reasoning, _f, usage = message_fields(r)
                add(
                    f"reasoning_effort {eff}",
                    True,
                    f"completion={usage['completion_tokens']} reasoning_len={len(reasoning or '')}",
                )
            except Exception as exc:
                add(f"reasoning_effort {eff}", False, str(exc))
        for eff in rejected_efforts:
            try:
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": served,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "reasoning_effort": eff,
                    },
                )
                add(
                    f"reasoning_effort {eff} rejected",
                    resp.status_code == 400,
                    f"status={resp.status_code}",
                )
            except Exception as exc:
                add(f"reasoning_effort {eff} rejected", False, str(exc))
        try:
            r = chat_nonstream(
                client,
                {
                    "model": served,
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is the weather in Paris? Use the tool.",
                        }
                    ],
                    "max_tokens": 200,
                    "temperature": 0,
                    "seed": SEED,
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get the weather for a city",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                },
                            },
                        }
                    ],
                    "tool_choice": "auto",
                },
            )
            msg = r["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            add(
                "tool calling",
                bool(calls),
                f"tool_calls={len(calls)} name={calls[0]['function']['name'] if calls else None}",
            )
        except Exception as exc:
            add("tool calling", False, str(exc))
        try:
            rec = chat_stream(
                client,
                {
                    "model": served,
                    "messages": [{"role": "user", "content": "Count to five."}],
                    "max_tokens": 64,
                    "temperature": 0,
                    "seed": SEED,
                    "reasoning_effort": "low",
                },
            )
            add(
                "streaming",
                rec["usage"]["completion_tokens"] > 0,
                f"ttft={rec['ttft_s']:.3f}s tokens={rec['usage']['completion_tokens']}",
            )
        except Exception as exc:
            add("streaming", False, str(exc))
        try:
            rec = chat_stream(
                client,
                {
                    "model": served,
                    "messages": [{"role": "user", "content": "Count to five."}],
                    "max_tokens": 64,
                    "temperature": 0,
                    "seed": SEED,
                    "stream_interval": 4,
                },
            )
            add("stream_interval", True, f"tokens={rec['usage']['completion_tokens']}")
        except Exception as exc:
            add("stream_interval", False, str(exc))
        try:
            r = chat_nonstream(
                client,
                {
                    "model": served,
                    "messages": [
                        {"role": "user", "content": "Think briefly then say DONE."}
                    ],
                    "max_tokens": 300,
                    "temperature": 0,
                    "seed": SEED,
                    "reasoning_effort": "low",
                },
            )
            _c, reasoning, _f, _u = message_fields(r)
            add(
                "reasoning parser splits reasoning field",
                reasoning is not None,
                f"reasoning_present={reasoning is not None}",
            )
        except Exception as exc:
            add("reasoning parser splits reasoning field", False, str(exc))

    result: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "name": args.name,
        "kind": "conformance",
        "served_model": served,
        "checks": checks,
        "ok": all(bool(c["ok"]) for c in checks),
    }
    atomic_write_json(out_path, result)
    for c in checks:
        print(f"  [{'ok ' if c['ok'] else 'FAIL'}] {c['check']}: {c['detail']}")
    return 0 if result["ok"] else 1


def cmd_load_compare(args: argparse.Namespace) -> int:
    base: dict[str, Any] = json.loads(Path(args.base).read_text(encoding="utf-8"))
    cand: dict[str, Any] = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    b, c = base["run"], cand["run"]
    bs, cs = b["summary"], c["summary"]
    lines = [f"base: {base.get('name')}   cand: {cand.get('name')}", ""]
    rows: list[tuple[str, Any, Any, str]] = [
        ("wall_s", b["wall_s"], c["wall_s"], "lower"),
        ("aggregate_output_tok_s", bs["aggregate_output_tok_s"], cs["aggregate_output_tok_s"], "higher"),
        ("aggregate_total_tok_s", bs["aggregate_total_tok_s"], cs["aggregate_total_tok_s"], "higher"),
        ("long_e2e_p50", bs["long_e2e_s"].get("p50"), cs["long_e2e_s"].get("p50"), "lower"),
        ("long_e2e_p95", bs["long_e2e_s"].get("p95"), cs["long_e2e_s"].get("p95"), "lower"),
        ("long_ttft_p50", bs["long_ttft_s"].get("p50"), cs["long_ttft_s"].get("p50"), "lower"),
        ("long_ttft_p95", bs["long_ttft_s"].get("p95"), cs["long_ttft_s"].get("p95"), "lower"),
        ("long_tpot_p50", bs["long_tpot_s"].get("p50"), cs["long_tpot_s"].get("p50"), "lower"),
        ("long_tpot_p95", bs["long_tpot_s"].get("p95"), cs["long_tpot_s"].get("p95"), "lower"),
        ("short_ttft_p50", bs["short_ttft_s"].get("p50"), cs["short_ttft_s"].get("p50"), "lower"),
        ("short_ttft_p90", bs["short_ttft_s"].get("p90"), cs["short_ttft_s"].get("p90"), "lower"),
        ("short_ttft_p95", bs["short_ttft_s"].get("p95"), cs["short_ttft_s"].get("p95"), "lower"),
        ("short_e2e_p50", bs["short_e2e_s"].get("p50"), cs["short_e2e_s"].get("p50"), "lower"),
        ("short_e2e_p95", bs["short_e2e_s"].get("p95"), cs["short_e2e_s"].get("p95"), "lower"),
        ("short_tpot_p50", bs["short_tpot_s"].get("p50"), cs["short_tpot_s"].get("p50"), "lower"),
        ("max_running", b["peaks"].get("running"), c["peaks"].get("running"), "info"),
        ("max_waiting", b["peaks"].get("waiting"), c["peaks"].get("waiting"), "info"),
        ("max_kv_usage_perc", b["peaks"].get("kv_cache_usage_perc"), c["peaks"].get("kv_cache_usage_perc"), "info"),
        ("preemptions", (b["metrics_delta"] or {}).get("preemptions"), (c["metrics_delta"] or {}).get("preemptions"), "info"),
        ("mean_cores", b["resource"].get("mean_cores"), c["resource"].get("mean_cores"), "info"),
        ("memory_peak_gib", b["resource"].get("memory_peak_gib"), c["resource"].get("memory_peak_gib"), "info"),
        ("short_requests_n", bs.get("short_requests_n"), cs.get("short_requests_n"), "info"),
    ]
    lines.append(f"{'metric':<26} {'base':>14} {'cand':>14} {'delta':>10}  dir")
    for name, bv, cv, direction in rows:
        d = pct_diff(bv, cv)
        ds = "n/a" if d is None else f"{d:+.2f}%"
        bstr = f"{bv:.4f}" if isinstance(bv, float) else str(bv)
        cstr = f"{cv:.4f}" if isinstance(cv, float) else str(cv)
        lines.append(f"{name:<26} {bstr:>14} {cstr:>14} {ds:>10}  {direction}")
    print("\n".join(lines))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Direct-engine vLLM benchmark, accuracy, conformance, and boot "
            "telemetry suite. Refuses to overwrite results and never prints secrets."
        )
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    acc = sub.add_parser(
        "accuracy",
        help="run accuracy checks: tf_short, tf_deep, needle, traces, trace_replay",
    )
    acc.add_argument("--name", required=True)
    acc.add_argument("--output", required=True)
    acc.add_argument("--tokenizer-path", required=True)
    acc.add_argument(
        "--checks",
        default="tf_short,tf_deep,needle",
        help="comma-separated checks: tf_short,tf_deep,needle,traces,trace_replay",
    )
    acc.add_argument("--traces", default=None, help="reference capture holding reasoning traces")
    acc.add_argument(
        "--reasoning-effort",
        default=DEFAULT_REASONING_EFFORT,
        help=f"reasoning effort used when generating traces (default {DEFAULT_REASONING_EFFORT})",
    )
    acc.add_argument(
        "--needle-slots",
        type=int,
        default=NEEDLE_DEFAULT_SLOTS,
        help="needle codes per (length, depth) cell",
    )
    acc.add_argument(
        "--tf-deep-depths",
        default=None,
        help="comma-separated context depths for deep teacher-forced scoring",
    )
    acc.add_argument(
        "--tf-deep-positions",
        type=int,
        default=TF_DEEP_POSITIONS,
        help=f"continuation positions scored per depth (max {TF_CONT_TOKENS - 1})",
    )
    acc.add_argument(
        "--needle-lengths",
        default=None,
        help="comma-separated context lengths for the needle retrieval grid",
    )
    acc.add_argument("--base-url", default=BASE_URL)
    acc.set_defaults(func=cmd_accuracy)

    sco = sub.add_parser("acc-score", help="score an accuracy capture against a reference")
    sco.add_argument("--reference", required=True)
    sco.add_argument("--candidate", required=True)
    sco.set_defaults(func=cmd_acc_score)

    am = sub.add_parser("agent-mix", help="concurrent multi-round agent sessions plus short chats")
    am.add_argument("--name", required=True)
    am.add_argument("--output", required=True)
    am.add_argument("--tokenizer-path", required=True)
    am.add_argument("--sessions", type=int, default=AGENT_SESSIONS)
    am.add_argument("--rounds", type=int, default=AGENT_ROUNDS)
    am.add_argument("--initial-prompt-tokens", type=int, default=AGENT_INITIAL_PROMPT_TOKENS)
    am.add_argument("--output-tokens", type=int, default=AGENT_OUTPUT_TOKENS)
    am.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    am.add_argument("--no-warmup", action="store_true")
    am.add_argument(
        "--salt",
        default=DEFAULT_PREFIX_SALT,
        help="prefix salt, change it for repeat runs on the same boot",
    )
    am.add_argument("--base-url", default=BASE_URL)
    am.set_defaults(func=cmd_agent_mix)

    lc = sub.add_parser("load-compare", help="compare two agent-mix runs")
    lc.add_argument("--base", required=True)
    lc.add_argument("--candidate", required=True)
    lc.set_defaults(func=cmd_load_compare)

    cf = sub.add_parser("conformance", help="OpenAI API semantics conformance checks")
    cf.add_argument("--name", required=True)
    cf.add_argument("--output", required=True)
    cf.add_argument(
        "--reasoning-efforts",
        default=DEFAULT_CONFORMANCE_EFFORTS,
        help="comma-separated reasoning_effort values expected to succeed",
    )
    cf.add_argument(
        "--rejected-reasoning-efforts",
        default="",
        help="optional comma-separated reasoning_effort values expected to return 400",
    )
    cf.add_argument("--base-url", default=BASE_URL)
    cf.set_defaults(func=cmd_conformance)

    bf = sub.add_parser("bootfacts", help="extract per-boot engine facts from the journal")
    bf.add_argument("--since", required=True, help="journalctl --since value")
    bf.add_argument("--output", default=None)
    bf.set_defaults(func=cmd_bootfacts)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BenchmarkError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
