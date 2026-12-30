"""Gateway authentication, header handling, admission control, lifespan, and streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, MutableMapping
import json
import os
import subprocess
import sys
import unittest
from unittest import mock
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGURED_UPSTREAM = "http://configured-upstream.invalid:9000"

os.environ["VLLM_API_KEY"] = "test-key"
os.environ["VLLM_GATEWAY_UPSTREAM_URL"] = CONFIGURED_UPSTREAM
os.environ["VLLM_GATEWAY_MAX_CONCURRENCY"] = "1"
os.environ["VLLM_GATEWAY_MAX_QUEUE"] = "1"
os.environ["VLLM_GATEWAY_QUEUE_TIMEOUT_SECONDS"] = "0.3"

import httpx

import gateway

AUTH = {"Authorization": "Bearer test-key"}


class _Blocked(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected upstream call: {request.url}")


gateway.client = httpx.AsyncClient(
    transport=_Blocked(),
    base_url="http://upstream.invalid",
)


class _Upstream(httpx.AsyncBaseTransport):
    def __init__(self, *, health_status: int = 200, fail_connect: bool = False) -> None:
        self.health_status = health_status
        self.fail_connect = fail_connect
        self.block = asyncio.Event()
        self.entered = asyncio.Event()
        self.in_flight = 0
        self.max_seen = 0
        self.closed = False
        self.health_timeout: Any = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.fail_connect:
            raise httpx.ConnectError("upstream down", request=request)
        if request.url.path == "/health":
            self.health_timeout = request.extensions.get("timeout")
            return httpx.Response(self.health_status, request=request)

        transport = self

        class _Body(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                transport.in_flight += 1
                transport.max_seen = max(transport.max_seen, transport.in_flight)
                transport.entered.set()
                try:
                    yield b"A"
                    await transport.block.wait()
                    yield b"B"
                finally:
                    transport.in_flight -= 1

            async def aclose(self) -> None:
                transport.closed = True

        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            stream=_Body(),
            request=request,
        )


class _Bytes(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._data

    async def aclose(self) -> None:
        return None


class _Recorder(httpx.AsyncBaseTransport):
    def __init__(
        self,
        *,
        status: int = 200,
        content: bytes = b'{"ok": true}',
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.content = content
        self.headers = {"content-type": content_type}
        if extra_headers:
            self.headers.update(extra_headers)
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        return httpx.Response(
            self.status,
            headers=self.headers,
            stream=_Bytes(self.content),
            request=request,
        )

    @property
    def last(self) -> httpx.Request:
        if len(self.requests) != 1:
            raise AssertionError(f"expected exactly one upstream call: {self.requests}")
        return self.requests[0]


class _Raiser(httpx.AsyncBaseTransport):
    def __init__(self, exc_factory: Any) -> None:
        self.exc_factory = exc_factory

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise self.exc_factory(request)


class _MidStreamFailure(httpx.AsyncBaseTransport):
    def __init__(self, content_type: str) -> None:
        self.content_type = content_type
        self.closed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        transport = self

        class _Body(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield b"A"
                raise RuntimeError("upstream died")

            async def aclose(self) -> None:
                transport.closed = True

        return httpx.Response(
            200,
            headers={"content-type": self.content_type},
            stream=_Body(),
            request=request,
        )


def _install(upstream: httpx.AsyncBaseTransport) -> None:
    gateway.client = httpx.AsyncClient(
        transport=upstream,
        base_url="http://upstream.invalid",
        timeout=httpx.Timeout(5.0),
    )


def _scope(
    path: str, headers: list[tuple[bytes, bytes]], method: str = "POST"
) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "headers": [(b"host", b"gateway.invalid")] + headers,
        "client": ("127.0.0.1", 123),
        "server": ("gateway.invalid", 80),
        "root_path": "",
    }


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        gateway._admitted = 0
        gateway._sem = asyncio.Semaphore(gateway.MAX_CONCURRENCY)

    async def asyncTearDown(self) -> None:
        await gateway.client.aclose()
        gateway.client = httpx.AsyncClient(
            transport=_Blocked(),
            base_url="http://upstream.invalid",
        )

    def _gw(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway.app),
            base_url="http://gateway.invalid",
        )

    async def test_lifespan_closes_and_rebuilds_client(self) -> None:
        test_client = httpx.AsyncClient(
            transport=_Blocked(),
            base_url="http://upstream.invalid",
        )
        gateway.client = test_client
        async with gateway._lifespan(gateway.app):
            self.assertFalse(gateway.client.is_closed)
        self.assertTrue(test_client.is_closed)

        async with gateway._lifespan(gateway.app):
            self.assertFalse(gateway.client.is_closed)
            rebuilt = gateway.client
        self.assertTrue(rebuilt.is_closed)

    async def test_stream_holds_slot_until_done(self) -> None:
        up = _Upstream()
        _install(up)
        async with self._gw() as client:
            async def once() -> None:
                response = await client.post(
                    "/v1/chat/completions", headers=AUTH, content=b"{}"
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, b"AB")

            first = asyncio.create_task(once())
            await asyncio.wait_for(up.entered.wait(), timeout=1)
            second = asyncio.create_task(once())
            await asyncio.sleep(0.05)
            self.assertEqual(up.max_seen, 1)
            self.assertEqual(up.in_flight, 1)
            self.assertFalse(second.done())
            up.block.set()
            await asyncio.gather(first, second)
            self.assertEqual(up.max_seen, 1)
            self.assertEqual(gateway._admitted, 0)

        await gateway.client.aclose()
        up = _Upstream()
        _install(up)
        request_sent = False

        async def receive() -> MutableMapping[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": b"{}", "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                await asyncio.Event().wait()

        scope = _scope(
            "/v1/chat/completions", [(b"authorization", b"Bearer test-key")]
        )
        await asyncio.wait_for(gateway.app(scope, receive, send), timeout=1)
        self.assertEqual(gateway._admitted, 0)
        self.assertTrue(up.closed)

    async def test_queue_full_fast_fails_before_reading_body_and_timeout_returns_429(
        self,
    ) -> None:
        gateway._admitted = gateway._admit_limit
        messages: list[MutableMapping[str, Any]] = []

        async def forbidden_receive() -> MutableMapping[str, Any]:
            raise AssertionError("request body must not be read when queue is full")

        async def send(message: MutableMapping[str, Any]) -> None:
            messages.append(message)

        scope = _scope(
            "/v1/chat/completions", [(b"authorization", b"Bearer test-key")]
        )
        await gateway.app(scope, forbidden_receive, send)
        start = next(m for m in messages if m["type"] == "http.response.start")
        self.assertEqual(start["status"], 429)
        gateway._admitted = 0

        up = _Upstream()
        _install(up)
        async with self._gw() as client:
            async def hold() -> None:
                async with client.stream(
                    "POST", "/v1/chat/completions", headers=AUTH, content=b"{}"
                ) as response:
                    async for _ in response.aiter_bytes():
                        pass

            holder = asyncio.create_task(hold())
            try:
                await asyncio.wait_for(up.entered.wait(), timeout=1)
                queued = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions", headers=AUTH, content=b"{}"
                    )
                )
                for _ in range(100):
                    if gateway._admitted >= 2:
                        break
                    await asyncio.sleep(0.01)
                else:
                    self.fail(f"queued request was not admitted: {gateway._admitted}")

                full = await client.post(
                    "/v1/chat/completions", headers=AUTH, content=b"{}"
                )
                self.assertEqual(full.status_code, 429)
                self.assertIn("retry-after", full.headers)
                self.assertEqual(full.json()["error"]["type"], "rate_limit_error")

                timed_out = await asyncio.wait_for(queued, timeout=1)
                self.assertEqual(timed_out.status_code, 429)
                self.assertIn("retry-after", timed_out.headers)
            finally:
                up.block.set()
                await asyncio.wait_for(holder, timeout=1)

    async def test_liveness_and_readiness(self) -> None:
        self.assertEqual(gateway.DEFAULT_UPSTREAM_BASE, "http://127.0.0.1:8010")
        self.assertEqual(gateway.UPSTREAM_BASE, CONFIGURED_UPSTREAM)
        async with self._gw() as client:
            healthy = _Upstream(health_status=200)
            _install(healthy)
            self.assertEqual((await client.get("/health/live")).status_code, 200)
            self.assertEqual((await client.get("/health/ready")).status_code, 200)
            self.assertEqual((await client.get("/health")).status_code, 200)
            self.assertEqual(healthy.health_timeout, gateway.HEALTH_TIMEOUT.as_dict())
            self.assertNotEqual(
                gateway.HEALTH_TIMEOUT.as_dict(), gateway.REQUEST_TIMEOUT.as_dict()
            )

            _install(_Upstream(health_status=500))
            self.assertEqual((await client.get("/health/ready")).status_code, 503)
            self.assertEqual((await client.get("/health")).status_code, 503)
            self.assertEqual((await client.get("/health/live")).status_code, 200)

            _install(_Upstream(fail_connect=True))
            down = await client.get("/health/ready")
            self.assertEqual(down.status_code, 503)
            self.assertEqual(down.json(), {"status": "unavailable"})
            self.assertEqual((await client.get("/health")).status_code, 503)
            self.assertEqual((await client.get("/health/live")).status_code, 200)

    async def test_authentication_rejects_bad_credentials(self) -> None:
        async with self._gw() as client:
            for headers in (
                [],
                [(b"authorization", b"Bearer wrong")],
                [(b"authorization", "Bearer café".encode("utf-8"))],
                [(b"authorization", b"Basic test-key")],
                [(b"authorization", b"Bearer ")],
                [(b"authorization", b"test-key")],
            ):
                with self.subTest(headers=headers):
                    r = await client.post(
                        "/v1/chat/completions", headers=headers, content=b"{}"
                    )
                    self.assertEqual(r.status_code, 401)
                    self.assertEqual(r.headers["www-authenticate"], "Bearer")
                    self.assertEqual(
                        r.json()["error"],
                        {
                            "message": "Invalid or missing API key",
                            "type": "auth_error",
                            "param": None,
                            "code": 401,
                        },
                    )
                    self.assertEqual(gateway._admitted, 0)

        recorder = _Recorder()
        _install(recorder)
        async with self._gw() as client:
            accepted = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "bearer test-key"},
                content=b"{}",
            )
            self.assertEqual(accepted.status_code, 200)
        self.assertEqual(len(recorder.requests), 1)

    async def test_client_authorization_and_hop_headers_are_stripped(self) -> None:
        recorder = _Recorder()
        _install(recorder)
        async with self._gw() as client:
            r = await client.post(
                "/v1/chat/completions",
                headers=[
                    (b"authorization", b"bearer test-key"),
                    (b"authorization", b"Bearer leaked-secret"),
                    (b"x-custom", b"keep"),
                    (b"accept-encoding", b"gzip"),
                    (b"keep-alive", b"timeout=5"),
                    (b"te", b"trailers"),
                    (b"trailer", b"x-checksum"),
                    (b"upgrade", b"websocket"),
                ],
                content=b'{"model": "m", "reasoning_effort": "high"}',
            )
            self.assertEqual(r.status_code, 200)

        raw = [(k.lower(), v) for k, v in recorder.last.headers.raw]
        names = {k for k, _ in raw}
        auth = [v for k, v in raw if k == b"authorization"]
        self.assertEqual(auth, [f"Bearer {gateway.API_KEY}".encode()])
        self.assertNotIn(b"leaked-secret", b"|".join(v for _, v in raw))
        self.assertEqual([v for k, v in raw if k == b"accept-encoding"], [b"identity"])
        self.assertIn((b"x-custom", b"keep"), raw)
        for stripped in (b"keep-alive", b"te", b"trailer", b"upgrade"):
            self.assertNotIn(stripped, names)
        # Reasoning effort forwards untouched to vLLM's native --reasoning-effort-map.
        self.assertEqual(
            recorder.last.content, b'{"model": "m", "reasoning_effort": "high"}'
        )
        self.assertEqual(gateway._admitted, 0)

    async def test_non_ascii_header_is_forwarded(self) -> None:
        recorder = _Recorder()
        _install(recorder)
        async with self._gw() as client:
            r = await client.post(
                "/v1/chat/completions",
                headers=[
                    (b"authorization", b"Bearer test-key"),
                    (b"x-title", "café".encode("utf-8")),
                ],
                content=b"{}",
            )
            self.assertEqual(r.status_code, 200)
        self.assertIn(
            (b"x-title", "café".encode("utf-8")),
            [(k.lower(), v) for k, v in recorder.last.headers.raw],
        )
        self.assertEqual(gateway._admitted, 0)

    async def test_invalid_and_escaped_paths_return_400_and_encoded_ids_preserve(
        self,
    ) -> None:
        # Escapes sent through httpx (percent-encoded so client URL parser does
        # not collapse them before transmission).
        escaped_urls = (
            "/v1/%00",
            "/v1/%2e%2e/metrics",
            "/v1/%252e%252e/metrics",
            "/v1/%2e%2e",
            "/v1/%2e%2e/v10/models",
            "/v1/chat/completions%23frag",
            "/v1/chat/completions%3fx=1",
        )
        async with self._gw() as client:
            for url in escaped_urls:
                with self.subTest(url=url):
                    r = await client.get(url, headers=AUTH)
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(r.json()["error"]["type"], "invalid_request_error")
                    self.assertEqual(r.json()["error"]["code"], 400)
                    self.assertEqual(gateway._admitted, 0)

        # Raw uncollapsed dot-segment escapes delivered directly over ASGI scope
        # (matching non-normalizing raw socket clients).
        for raw_escape in ("/v1/../metrics", "/v1/..", "/v1/../v10/models"):
            with self.subTest(raw_escape=raw_escape):
                messages: list[MutableMapping[str, Any]] = []

                async def forbidden_receive() -> MutableMapping[str, Any]:
                    raise AssertionError("body must not be read on invalid path")

                async def collect(msg: MutableMapping[str, Any]) -> None:
                    messages.append(msg)

                await gateway.app(
                    _scope(
                        raw_escape,
                        [(b"authorization", b"Bearer test-key")],
                        method="GET",
                    ),
                    forbidden_receive,
                    collect,
                )
                start = next(m for m in messages if m["type"] == "http.response.start")
                self.assertEqual(start["status"], 400)
                self.assertEqual(gateway._admitted, 0)

        # Dot-segment, trailing-slash, and double-encoded routes must still hit
        # the prompt_logprobs / echo refusal guard.
        bypass_attempts = (
            "/v1/%2e/chat/completions",
            "/v1/chat/completions/",
            "/v1/models/%2e%2e/chat/completions",
            "/v1/%252e/chat/completions",
        )
        bad_body = b'{"model": "m", "prompt_logprobs": 1}'
        async with self._gw() as client:
            for url in bypass_attempts:
                with self.subTest(bypass=url):
                    r = await client.post(url, headers=AUTH, content=bad_body)
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertIn("prompt logprobs", r.json()["error"]["message"])
                    self.assertEqual(gateway._admitted, 0)

        for raw_route in ("/v1/./chat/completions", "/v1/models/../chat/completions"):
            with self.subTest(raw_route=raw_route):
                messages = []
                sent_once = False

                async def send_bad_body() -> MutableMapping[str, Any]:
                    nonlocal sent_once
                    if not sent_once:
                        sent_once = True
                        return {
                            "type": "http.request",
                            "body": bad_body,
                            "more_body": False,
                        }
                    return {"type": "http.disconnect"}

                async def collect_route(msg: MutableMapping[str, Any]) -> None:
                    messages.append(msg)

                await gateway.app(
                    _scope(raw_route, [(b"authorization", b"Bearer test-key")]),
                    send_bad_body,
                    collect_route,
                )
                start = next(m for m in messages if m["type"] == "http.response.start")
                self.assertEqual(start["status"], 400)
                body_bytes = b"".join(
                    m.get("body", b"")
                    for m in messages
                    if m["type"] == "http.response.body"
                )
                self.assertIn(b"prompt logprobs", body_bytes)
                self.assertEqual(gateway._admitted, 0)

        # Valid percent-encoded model IDs preserve %2F upstream alongside query params.
        recorder = _Recorder()
        _install(recorder)
        async with self._gw() as client:
            r = await client.get("/v1/models/org%2Fmodel?detail=1", headers=AUTH)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(recorder.last.url.raw_path, b"/v1/models/org%2Fmodel?detail=1")
        self.assertEqual(gateway._admitted, 0)

    async def test_upstream_timeout_returns_504(self) -> None:
        _install(_Raiser(lambda req: httpx.ReadTimeout("slow", request=req)))
        async with self._gw() as client:
            r = await client.post(
                "/v1/chat/completions", headers=AUTH, content=b"{}"
            )
        self.assertEqual(r.status_code, 504)
        self.assertEqual(r.json()["error"]["type"], "timeout_error")
        self.assertIsNone(r.json()["error"]["param"])
        self.assertEqual(gateway._admitted, 0)

    async def test_upstream_unreachable_returns_502(self) -> None:
        _install(_Raiser(lambda req: httpx.ConnectError("refused", request=req)))
        async with self._gw() as client:
            r = await client.post(
                "/v1/chat/completions", headers=AUTH, content=b"{}"
            )
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["error"]["type"], "upstream_error")
        self.assertEqual(gateway._admitted, 0)

    async def test_upstream_error_status_and_safe_headers_are_passed_through(
        self,
    ) -> None:
        body = b'{"error": {"message": "busy", "type": "RateLimitError"}}'
        _install(
            _Recorder(
                status=429,
                content=body,
                extra_headers={
                    "x-request-id": "req-42",
                    "retry-after": "7",
                    "cache-control": "no-store",
                    "x-internal-node": "secret-host",
                },
            )
        )
        async with self._gw() as client:
            r = await client.post(
                "/v1/chat/completions", headers=AUTH, content=b"{}"
            )
        self.assertEqual(r.status_code, 429)
        self.assertEqual(r.content, body)
        self.assertEqual(r.headers["content-type"], "application/json")
        self.assertEqual(r.headers["x-request-id"], "req-42")
        self.assertEqual(r.headers["retry-after"], "7")
        self.assertEqual(r.headers["cache-control"], "no-store")
        self.assertNotIn("x-internal-node", r.headers)
        self.assertEqual(gateway._admitted, 0)

    async def test_mid_stream_sse_failure_emits_error_and_done(self) -> None:
        up = _MidStreamFailure("text/event-stream")
        _install(up)
        async with self._gw() as client:
            r = await client.post(
                "/v1/chat/completions", headers=AUTH, content=b"{}"
            )
        self.assertEqual(r.status_code, 200)
        text = r.text
        self.assertTrue(text.startswith("A"))
        self.assertTrue(text.endswith("data: [DONE]\n\n"), text)
        frame = text[1:].split("\n\n")[0]
        self.assertTrue(frame.startswith("data: "), frame)
        error = json.loads(frame[len("data: ") :])["error"]
        self.assertEqual(error["type"], "upstream_error")
        self.assertEqual(error["code"], 502)
        self.assertIsNone(error["param"])
        self.assertIn("upstream died", error["message"])
        self.assertEqual(gateway._admitted, 0)
        self.assertTrue(up.closed)

    async def test_mid_stream_non_sse_failure_truncates(self) -> None:
        up = _MidStreamFailure("application/json")
        _install(up)
        messages: list[MutableMapping[str, Any]] = []
        request_sent = False

        async def receive() -> MutableMapping[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": b"{}", "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, Any]) -> None:
            messages.append(message)

        scope = _scope(
            "/v1/chat/completions", [(b"authorization", b"Bearer test-key")]
        )
        with self.assertRaises(Exception):
            await gateway.app(scope, receive, send)

        start = [m for m in messages if m["type"] == "http.response.start"]
        self.assertEqual([m["status"] for m in start], [200])
        chunks = [m for m in messages if m["type"] == "http.response.body"]
        self.assertEqual(b"".join(m.get("body", b"") for m in chunks), b"A")
        self.assertTrue(all(m.get("more_body") for m in chunks), str(messages))
        self.assertEqual(gateway._admitted, 0)
        self.assertTrue(up.closed)

    async def test_prompt_logprobs_requests_are_refused_and_echo_values_skip_json_parse(
        self,
    ) -> None:
        refused = [
            ("chat/completions", b'{"model": "m", "prompt_logprobs": 0}'),
            ("chat/completions", b'{"model": "m", "prompt_logprobs" : 5}'),
            ("chat/completions", b'{"model": "m", "echo": true}'),
            ("completions", b'{"model": "m", "prompt_logprobs": 1}'),
            ("completions", b'{"model": "m", "echo": true, "logprobs": 1}'),
        ]
        for path, body in refused:
            with self.subTest(path=path, body=body):
                async with self._gw() as client:
                    r = await client.post(f"/v1/{path}", headers=AUTH, content=body)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertEqual(
                    r.json()["error"]["type"], "invalid_request_error", r.text
                )
                self.assertEqual(gateway._admitted, 0)

        allowed = [
            ("completions", b'{"model": "m", "echo": true}'),
            ("chat/completions", b'{"model": "m", "prompt_logprobs": null}'),
            ("chat/completions", b'{"model": "m", "logprobs": true}'),
            ("chat/completions", b'not json at all "prompt_logprobs": "echo"'),
            ("models", b""),
        ]
        for path, body in allowed:
            with self.subTest(path=path, body=body):
                recorder = _Recorder()
                _install(recorder)
                async with self._gw() as client:
                    r = await client.post(f"/v1/{path}", headers=AUTH, content=body)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(recorder.last.content, body)

        # Coding-agent shell payloads containing "echo" values must skip json.loads.
        shell_payload = (
            b'{"model": "m", "messages": [{"role": "user", '
            b'"content": "run \\"echo\\" && echo done"}]}'
        )
        recorder = _Recorder()
        _install(recorder)
        with mock.patch.object(
            gateway.json,
            "loads",
            side_effect=AssertionError("json.loads must not run on non-key echo strings"),
        ):
            async with self._gw() as client:
                r = await client.post(
                    "/v1/chat/completions", headers=AUTH, content=shell_payload
                )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(recorder.last.content, shell_payload)


DEFAULTS_EXPR = (
    "print(gateway.MAX_CONCURRENCY, gateway.MAX_QUEUE,"
    " gateway.QUEUE_TIMEOUT_SECONDS, gateway.READ_TIMEOUT_SECONDS,"
    " gateway.CLIENT_LIMITS.max_connections,"
    " gateway.CLIENT_LIMITS.max_keepalive_connections,"
    " gateway.UPSTREAM_BASE == gateway.DEFAULT_UPSTREAM_BASE)"
)


def _run_gateway_import(
    env_overrides: dict[str, str], expr: str = DEFAULTS_EXPR
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-B", "-c", f"import gateway; {expr}"],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


class ConfigurationTests(unittest.TestCase):
    def test_production_defaults(self) -> None:
        done = _run_gateway_import({"VLLM_API_KEY": "test-key"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(
            done.stdout.split(),
            ["256", "32", "300.0", "3600.0", "320", "272", "True"],
        )

    def test_invalid_configuration_fails_fast(self) -> None:
        cases = [
            ({"VLLM_GATEWAY_MAX_CONCURRENCY": "0"}, "MAX_CONCURRENCY must be"),
            ({"VLLM_GATEWAY_MAX_CONCURRENCY": "abc"}, "MAX_CONCURRENCY must be"),
            ({"VLLM_GATEWAY_MAX_QUEUE": "-1"}, "MAX_QUEUE must be"),
            ({"VLLM_GATEWAY_QUEUE_TIMEOUT_SECONDS": "0"}, "QUEUE_TIMEOUT"),
            ({"VLLM_GATEWAY_QUEUE_TIMEOUT_SECONDS": "nan"}, "QUEUE_TIMEOUT"),
            ({"VLLM_GATEWAY_READ_TIMEOUT_SECONDS": "-1"}, "READ_TIMEOUT"),
        ]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                env = {"VLLM_API_KEY": "test-key"}
                env.update(overrides)
                done = _run_gateway_import(env)
                self.assertNotEqual(done.returncode, 0, done.stdout)
                self.assertIn(expected, done.stderr)

    def test_missing_api_key_fails_fast(self) -> None:
        done = _run_gateway_import({})
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn("VLLM_API_KEY is required in the environment", done.stderr)


if __name__ == "__main__":
    unittest.main()
