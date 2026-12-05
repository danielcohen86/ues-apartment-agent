"""Dedicated, stdlib-only threaded HTTP health-check server for Render Free Web Tier.

Runs in an isolated background daemon thread so `/healthz` binds immediately at process
startup (before heavy third-party imports) and responds in <2ms even if the main asyncio
event loop is busy with scraping, HTML parsing, or Telegram/Supabase I/O.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logger = logging.getLogger(__name__)

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
    ("Cache-Control", "no-store"),
    ("Connection", "close"),
)

HEALTH_PATHS = frozenset({"/", "/health", "/healthz"})


@dataclass
class HealthSnapshot:
    """Thread-safe health telemetry exposed on GET/HEAD /healthz."""

    startup_stage: str = "booting"
    last_scan_at: str | None = None
    last_scan_scraped: int = 0
    consecutive_failed_scans: int = 0
    last_provider_trace: str = ""
    last_error_code: str = ""


class _ThreadedHealthHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        state_provider: HealthCheckServer,
    ) -> None:
        self.health_owner = state_provider
        super().__init__(server_address, handler_cls)


class _HealthRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(5.0)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("healthz: " + format, *args)

    def _send_json(
        self,
        status: int,
        body: bytes,
        *,
        head_only: bool = False,
        extra_headers: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.send_response(status)
        for name, value in extra_headers:
            self.send_header(name, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _handle_read_method(self, *, head_only: bool) -> None:
        path = (self.path or "/").split("?", 1)[0]
        if path in HEALTH_PATHS:
            server: _ThreadedHealthHTTPServer = self.server  # type: ignore[assignment]
            payload = server.health_owner.get_payload()
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._send_json(200, body, head_only=head_only)
        else:
            self._send_json(404, b'{"error":"Not Found"}', head_only=head_only)

    def _handle_method_not_allowed(self) -> None:
        self._send_json(
            405,
            b'{"error":"Method Not Allowed"}',
            extra_headers=(("Allow", "GET, HEAD"),),
        )

    def do_GET(self) -> None:  # noqa: N802
        self._handle_read_method(head_only=False)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_read_method(head_only=True)

    def do_POST(self) -> None:  # noqa: N802
        self._handle_method_not_allowed()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle_method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle_method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle_method_not_allowed()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._handle_method_not_allowed()


class HealthCheckServer:
    """Thread-isolated HTTP server for Render health checks and external keep-alive pings."""

    def __init__(self, host: str, port: int) -> None:
        self._lock = threading.Lock()
        self._started_mono = time.monotonic()
        self._snapshot = HealthSnapshot()
        self._server = _ThreadedHealthHTTPServer((host, port), _HealthRequestHandler, self)
        self.host, self.port = self._server.server_address[:2]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="healthz-http-server",
            daemon=True,
        )
        self._closed = False

    def start(self) -> None:
        self._thread.start()

    def update(
        self,
        *,
        startup_stage: str | None = None,
        last_scan_at: str | None = ...,  # type: ignore[assignment]
        last_scan_scraped: int | None = None,
        consecutive_failed_scans: int | None = None,
        last_provider_trace: str | None = None,
        last_error_code: str | None = None,
    ) -> None:
        with self._lock:
            if startup_stage is not None:
                self._snapshot.startup_stage = startup_stage
            if last_scan_at is not ...:
                self._snapshot.last_scan_at = last_scan_at
            if last_scan_scraped is not None:
                self._snapshot.last_scan_scraped = last_scan_scraped
            if consecutive_failed_scans is not None:
                self._snapshot.consecutive_failed_scans = consecutive_failed_scans
            if last_provider_trace is not None:
                self._snapshot.last_provider_trace = last_provider_trace
            if last_error_code is not None:
                self._snapshot.last_error_code = last_error_code

    def get_payload(self) -> dict[str, Any]:
        with self._lock:
            snap = HealthSnapshot(
                startup_stage=self._snapshot.startup_stage,
                last_scan_at=self._snapshot.last_scan_at,
                last_scan_scraped=self._snapshot.last_scan_scraped,
                consecutive_failed_scans=self._snapshot.consecutive_failed_scans,
                last_provider_trace=self._snapshot.last_provider_trace,
                last_error_code=self._snapshot.last_error_code,
            )
        return {
            "status": "ok",
            "agent": "ues-family-rental-agent",
            "source": "StreetEasy",
            "startup_stage": snap.startup_stage,
            "uptime_seconds": max(0, int(time.monotonic() - self._started_mono)),
            "last_scan_at": snap.last_scan_at,
            "last_scan_scraped": snap.last_scan_scraped,
            "consecutive_failed_scans": snap.consecutive_failed_scans,
            "last_provider_trace": snap.last_provider_trace,
            "last_error_code": snap.last_error_code,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def start_health_server_from_env() -> HealthCheckServer | None:
    """Bind and start the threaded /healthz server immediately if PORT is configured."""
    port_str = os.getenv("PORT", "").strip()
    if not port_str.isdigit():
        return None
    default_host = "0.0.0.0" if os.getenv("RENDER") else "127.0.0.1"
    bind_host = os.getenv("HEALTH_BIND_HOST", "").strip() or default_host
    port = int(port_str)
    server = HealthCheckServer(host=bind_host, port=port)
    server.start()
    logger.info(
        "Started thread-isolated health-check HTTP server on %s:%d/healthz",
        server.host,
        server.port,
    )
    return server
