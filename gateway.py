"""Authenticated OpenAI-compatible proxy for one configured vLLM upstream.

The gateway is a shared local proxy with no model routing: every /v1 request
forwards to the active upstream deployment.

- Requests under /v1/ are normalized to prevent dot-segment traversal and
  forwarded byte-for-byte except that the client Authorization header is
  replaced with the gateway upstream credential and hop-by-hop transport
  headers are stripped. Requests asking for prompt logprobs (directly or via
  echo) are refused with HTTP 400 so long prompts cannot materialize
  chunk-by-vocabulary logits tensors on GPU memory.
- Single Bearer key: VLLM_API_KEY from the process environment. systemd loads
  .env through EnvironmentFile=.
- Bounded in-flight admission acts as a runaway-client guard rail while the
  vLLM scheduler regulates prefix-aware and KV-aware concurrency. A streaming
  response holds its slot until completion, client disconnect, or error.

Run: scripts/run-gateway
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import hmac
import json
import logging
import math
import os
import posixpath
import re
from urllib.parse import unquote

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def _env(name: str) -> str:
    """Read one configuration value from the process environment."""

    return os.environ.get(name, "").strip()


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    if not re.fullmatch(r"[+-]?\d+", raw):
        raise SystemExit(f"{name} must be an integer >= {minimum}, got {raw!r}")
    value = int(raw)
    if value < minimum:
        raise SystemExit(f"{name} must be an integer >= {minimum}, got {value}")
    return value


def _env_positive_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"{name} must be a number > 0, got {raw!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise SystemExit(f"{name} must be a number > 0, got {raw!r}")
    return value


DEFAULT_UPSTREAM_BASE = "http://127.0.0.1:8010"
UPSTREAM_BASE = _env("VLLM_GATEWAY_UPSTREAM_URL") or DEFAULT_UPSTREAM_BASE

MAX_CONCURRENCY = _env_int("VLLM_GATEWAY_MAX_CONCURRENCY", 256, minimum=1)
MAX_QUEUE = _env_int("VLLM_GATEWAY_MAX_QUEUE", 32, minimum=0)
QUEUE_TIMEOUT_SECONDS = _env_positive_float(
    "VLLM_GATEWAY_QUEUE_TIMEOUT_SECONDS", 300.0
)
READ_TIMEOUT_SECONDS = _env_positive_float(
    "VLLM_GATEWAY_READ_TIMEOUT_SECONDS", 3600.0
)
REQUEST_TIMEOUT = httpx.Timeout(
    connect=5.0, read=READ_TIMEOUT_SECONDS, write=120.0, pool=10.0
)
HEALTH_TIMEOUT = httpx.Timeout(connect=2.0, read=5.0, write=5.0, pool=5.0)
CLIENT_LIMITS = httpx.Limits(
    max_connections=MAX_CONCURRENCY + 64,
    max_keepalive_connections=MAX_CONCURRENCY + 16,
)
_RETRY_AFTER = str(max(1, int(QUEUE_TIMEOUT_SECONDS)))

SKIP_HEADERS = frozenset(
    (
        b"host",
        b"authorization",
        b"content-length",
        b"connection",
        b"keep-alive",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
        b"accept-encoding",
    )
)
PASSTHROUGH_HEADERS = frozenset(
    ("content-type", "cache-control", "x-request-id", "retry-after")
)

_FORBIDDEN_PATH_CHARS = ("?", "#", "\\", "\x00")
_PROMPT_LOGPROBS_KEY_RE = re.compile(rb'"(?:prompt_logprobs|echo)"\s*:')
_PROMPT_LOGPROBS_ROUTES = ("chat/completions", "completions")

API_KEY = _env("VLLM_API_KEY")
if not API_KEY:
    raise SystemExit("VLLM_API_KEY is required in the environment")
_API_KEY_BYTES = API_KEY.encode("utf-8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vllm-gateway")


def _build_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=UPSTREAM_BASE,
        timeout=REQUEST_TIMEOUT,
        limits=CLIENT_LIMITS,
    )


client = _build_client()


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global client
    if client.is_closed:
        client = _build_client()
    try:
        yield
    finally:
        await client.aclose()


app = FastAPI(
    title="vLLM Gateway",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=_lifespan,
)

_sem = asyncio.Semaphore(MAX_CONCURRENCY)
_admitted = 0
_admit_limit = MAX_CONCURRENCY + MAX_QUEUE


class _QueueFull(Exception):
    pass


class _QueueTimeout(Exception):
    pass


async def _acquire_slot() -> None:
    global _admitted
    if _admitted >= _admit_limit:
        raise _QueueFull
    _admitted += 1
    try:
        await asyncio.wait_for(_sem.acquire(), timeout=QUEUE_TIMEOUT_SECONDS)
    except TimeoutError:
        _admitted -= 1
        raise _QueueTimeout from None
    except BaseException:
        _admitted -= 1
        raise


def _release_slot() -> None:
    global _admitted
    _sem.release()
    _admitted -= 1


def authorized(request: Request) -> bool:
    auth = request.headers.get("authorization", "")
    if auth[:7].lower() != "bearer ":
        return False
    token = auth[7:].strip().encode("utf-8")
    return hmac.compare_digest(token, _API_KEY_BYTES)


def _error(
    message: str, err_type: str, status_code: int, **kwargs
) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": status_code,
            }
        },
        status_code=status_code,
        **kwargs,
    )


def _normalize_api_subpath(raw_path: str) -> tuple[str, str] | None:
    """Validate and normalize a /v1 subpath against encoded traversal."""

    if not raw_path or any(c in raw_path for c in _FORBIDDEN_PATH_CHARS):
        return None
    norm_raw = posixpath.normpath(f"/v1/{raw_path}")
    if not norm_raw.startswith("/v1/"):
        return None

    decoded = raw_path
    for _ in range(4):
        nxt = unquote(decoded)
        if any(c in nxt for c in _FORBIDDEN_PATH_CHARS):
            return None
        if not posixpath.normpath(f"/v1/{nxt}").startswith("/v1/"):
            return None
        if nxt == decoded:
            break
        decoded = nxt
    else:
        if unquote(decoded) != decoded:
            return None

    norm_decoded = posixpath.normpath(f"/v1/{decoded}")
    if not norm_decoded.startswith("/v1/"):
        return None
    return (norm_raw.removeprefix("/v1/"), norm_decoded.removeprefix("/v1/"))


def _prompt_logprobs_refused(path: str, body: bytes) -> JSONResponse | None:
    """Refuse requests that would force vLLM to compute prompt logprobs."""

    if path not in _PROMPT_LOGPROBS_ROUTES:
        return None
    if _PROMPT_LOGPROBS_KEY_RE.search(body) is None:
        return None
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("prompt_logprobs") is None:
        if not payload.get("echo"):
            return None
        if path == "completions" and payload.get("logprobs") is None:
            return None
    log.warning("rejected: prompt logprobs requested on /v1/%s", path)
    return _error(
        "prompt logprobs are not available on this deployment: the engine "
        "re-prefills the whole prompt and materialises a chunk-by-vocabulary "
        "logits tensor for it, which exhausts device memory. Remove "
        '"prompt_logprobs", and "echo", which requests it implicitly.',
        "invalid_request_error",
        400,
    )


async def _upstream_ready() -> bool:
    try:
        r = await client.get("/health", timeout=HEALTH_TIMEOUT)
    except Exception as exc:
        log.warning("upstream health check failed: %s", exc)
        return False
    if r.status_code == 200:
        return True
    log.warning("upstream health check failed: status %s", r.status_code)
    return False


@app.get("/health/live")
async def health_live() -> Response:
    return JSONResponse({"status": "ok"})


@app.get("/health")
@app.get("/health/ready")
async def health_ready() -> Response:
    if await _upstream_ready():
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "unavailable"}, status_code=503)


class _HeldStreamingResponse(StreamingResponse):
    def __init__(self, content, *, upstream: httpx.Response, **kwargs):
        super().__init__(content, **kwargs)
        self._upstream = upstream

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._upstream.aclose()
            finally:
                _release_slot()


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])
async def proxy_openai(path: str, request: Request) -> Response:
    if not authorized(request):
        return _error(
            "Invalid or missing API key",
            "auth_error",
            401,
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_target = request.scope.get("raw_path")
    if isinstance(raw_target, (bytes, bytearray)) and raw_target:
        raw_without_query = bytes(raw_target).split(b"?", 1)[0].decode("latin-1")
        if not raw_without_query.startswith("/v1/"):
            return _error("Invalid request path", "invalid_request_error", 400)
        candidate_path = raw_without_query.removeprefix("/v1/")
    else:
        candidate_path = path

    normalized = _normalize_api_subpath(candidate_path)
    if normalized is None:
        log.warning("rejected invalid request path /v1/%r", candidate_path)
        return _error("Invalid request path", "invalid_request_error", 400)
    forward_subpath, route_subpath = normalized

    if _admitted >= _admit_limit:
        log.warning("rejected: gateway queue is full (%d)", _admit_limit)
        return _error(
            "Too many concurrent requests",
            "rate_limit_error",
            429,
            headers={"Retry-After": _RETRY_AFTER},
        )

    body = await request.body()
    refusal = _prompt_logprobs_refused(route_subpath, body)
    if refusal is not None:
        return refusal

    headers = [
        (k, v) for k, v in request.headers.raw if k.lower() not in SKIP_HEADERS
    ]
    headers.append((b"authorization", f"Bearer {API_KEY}".encode()))
    headers.append((b"accept-encoding", b"identity"))

    log.info("%s /v1/%s bytes=%d", request.method, forward_subpath, len(body))

    try:
        upstream_req = client.build_request(
            request.method,
            f"/v1/{forward_subpath}",
            params=request.query_params,
            headers=headers,
            content=body,
        )
    except httpx.InvalidURL as exc:
        log.warning("invalid request path /v1/%r: %s", forward_subpath, exc)
        return _error(f"invalid request path: {exc}", "invalid_request_error", 400)
    if not upstream_req.url.path.startswith("/v1/"):
        log.warning("rejected escaped upstream path %r", upstream_req.url.path)
        return _error("Invalid request path", "invalid_request_error", 400)

    try:
        await _acquire_slot()
    except _QueueFull:
        log.warning("rejected: gateway queue is full (%d)", _admit_limit)
        return _error(
            "Too many concurrent requests",
            "rate_limit_error",
            429,
            headers={"Retry-After": _RETRY_AFTER},
        )
    except _QueueTimeout:
        log.warning("rejected: timed out waiting for a gateway slot")
        return _error(
            "Timed out waiting for a slot",
            "rate_limit_error",
            429,
            headers={"Retry-After": _RETRY_AFTER},
        )

    hold = True
    upstream_resp = None
    try:
        try:
            streamed = await client.send(upstream_req, stream=True)
        except httpx.TimeoutException as exc:
            log.warning("upstream timed out after %.0fs: %s", READ_TIMEOUT_SECONDS, exc)
            return _error(
                f"upstream did not respond within {READ_TIMEOUT_SECONDS:.0f}s",
                "timeout_error",
                504,
            )
        except httpx.RequestError as exc:
            log.warning("upstream unreachable: %s", exc)
            return _error(f"upstream unreachable: {exc}", "upstream_error", 502)

        upstream_resp = streamed
        passthrough_headers = {
            k: v
            for k, v in streamed.headers.items()
            if k.lower() in PASSTHROUGH_HEADERS
        }
        if streamed.status_code >= 400:
            content = await streamed.aread()
            return Response(
                content=content,
                status_code=streamed.status_code,
                headers=passthrough_headers,
            )

        is_sse = streamed.headers.get("content-type", "").startswith(
            "text/event-stream"
        )

        async def passthrough():
            try:
                async for chunk in streamed.aiter_raw():
                    yield chunk
            except Exception as exc:
                log.warning("upstream stream failed after start: %s", exc)
                if not is_sse:
                    raise
                error = json.dumps(
                    {
                        "error": {
                            "message": f"upstream stream failed: {exc}",
                            "type": "upstream_error",
                            "param": None,
                            "code": 502,
                        }
                    }
                )
                yield f"data: {error}\n\ndata: [DONE]\n\n".encode()

        response = _HeldStreamingResponse(
            passthrough(),
            upstream=streamed,
            status_code=streamed.status_code,
            headers=passthrough_headers,
        )
        hold = False
        return response
    finally:
        if hold:
            try:
                if upstream_resp is not None:
                    await upstream_resp.aclose()
            finally:
                _release_slot()
