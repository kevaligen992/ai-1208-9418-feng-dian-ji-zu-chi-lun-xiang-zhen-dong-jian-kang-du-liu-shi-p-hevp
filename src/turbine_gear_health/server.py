"""HTTP API server built exclusively on Python 3.11 http.server.ThreadingHTTPServer."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from turbine_gear_health.accel_feed import FeedError, RawAccelFrame
from turbine_gear_health.band_scaler import ScalerError
from turbine_gear_health.health_calibrator import CalibratorError
from turbine_gear_health.impulse_trimmer import TrimmerError
from turbine_gear_health.maint_decider import DecisionError
from turbine_gear_health.regime_shift import ShiftError
from turbine_gear_health.runtime import GearboxMonitoringRuntime
from turbine_gear_health.turbine_vault import GearboxBaseline, VaultError, VaultErrorCode

ROUTE_INVENTORY = [
    {"method": "GET", "path": "/healthz", "description": "Service and SQLite WAL readiness probe"},
    {"method": "GET", "path": "/routes", "description": "List available API routes"},
    {
        "method": "POST",
        "path": "/api/v1/turbines/<id>/vibrations",
        "description": "Ingest accelerometer frame batch and compute maintenance tier",
    },
    {
        "method": "GET",
        "path": "/api/v1/turbines/<id>/health",
        "description": "Retrieve latest active-baseline gearbox health and snapshot history",
    },
    {
        "method": "GET",
        "path": "/api/v1/turbines/<id>/shifts",
        "description": "Query sliding-window vibration distribution shift alerts",
    },
    {
        "method": "POST",
        "path": "/api/v1/baselines",
        "description": "Publish or roll back a versioned turbine gearbox baseline",
    },
]

_VIBRATIONS_RE = re.compile(r"^/api/v1/turbines/([^/]+)/vibrations$")
_HEALTH_RE = re.compile(r"^/api/v1/turbines/([^/]+)/health$")
_SHIFTS_RE = re.compile(r"^/api/v1/turbines/([^/]+)/shifts$")


class GearboxHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared GearboxMonitoringRuntime instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: GearboxMonitoringRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, GearboxRequestHandler)


class GearboxRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for gearbox vibration monitoring APIs."""

    server: GearboxHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 5 * 1024 * 1024:
            raise ValueError("Request body size out of allowed bounds")
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _handle_domain_error(self, exc: Exception) -> None:
        if isinstance(exc, VaultError):
            if exc.code in (
                VaultErrorCode.BASELINE_NOT_FOUND,
                VaultErrorCode.ROLLBACK_TARGET_NOT_FOUND,
            ):
                status = HTTPStatus.NOT_FOUND
            elif exc.code == VaultErrorCode.REVISION_CONFLICT:
                status = HTTPStatus.CONFLICT
            else:
                status = HTTPStatus.BAD_REQUEST
            self._send_json(int(status), {"error_code": exc.code.value, "message": exc.message})
            return
        if isinstance(exc, DecisionError):
            self._send_json(int(HTTPStatus.CONFLICT), {"error_code": exc.code.value, "message": exc.message})
            return
        if isinstance(exc, (FeedError, ScalerError, TrimmerError, CalibratorError, ShiftError)):
            self._send_json(int(HTTPStatus.BAD_REQUEST), {"error_code": exc.code.value, "message": exc.message})
            return
        if isinstance(exc, ValueError):
            self._send_json(int(HTTPStatus.BAD_REQUEST), {"error_code": "INVALID_REQUEST", "message": str(exc)})
            return
        self._send_json(
            int(HTTPStatus.INTERNAL_SERVER_ERROR),
            {"error_code": "INTERNAL_ERROR", "message": str(exc)},
        )

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path == "/healthz":
                vault_health = self.server.runtime.vault.health_check()
                self._send_json(
                    int(HTTPStatus.OK),
                    {"status": "ok", "service": "turbine_gear_health", "vault": vault_health},
                )
                return

            if path == "/routes":
                self._send_json(int(HTTPStatus.OK), {"routes": ROUTE_INVENTORY})
                return

            m_health = _HEALTH_RE.match(path)
            if m_health:
                turbine_id = m_health.group(1)
                limit = int(query.get("limit", ["20"])[0])
                payload = self.server.runtime.get_turbine_health(turbine_id, history_limit=limit)
                self._send_json(int(HTTPStatus.OK), payload)
                return

            m_shifts = _SHIFTS_RE.match(path)
            if m_shifts:
                turbine_id = m_shifts.group(1)
                payload = self.server.runtime.get_turbine_shifts(turbine_id)
                self._send_json(int(HTTPStatus.OK), payload)
                return

            self._send_json(
                int(HTTPStatus.NOT_FOUND),
                {"error_code": "ROUTE_NOT_FOUND", "message": f"Unknown route: {path}"},
            )
        except Exception as exc:
            self._handle_domain_error(exc)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()

            m_vib = _VIBRATIONS_RE.match(path)
            if m_vib:
                turbine_id = m_vib.group(1)
                raw_list = body.get("frames")
                if not isinstance(raw_list, list) or not raw_list:
                    raise ValueError("'frames' must be a non-empty list")
                frames = [RawAccelFrame.from_dict(item, default_turbine_id=turbine_id) for item in raw_list]
                flush = bool(body.get("flush", True))
                persist = bool(body.get("persist", True))
                idem_prefix = body.get("idempotency_key")
                result = self.server.runtime.ingest_vibrations(
                    turbine_id=turbine_id,
                    raw_frames=frames,
                    flush=flush,
                    persist=persist,
                    idempotency_prefix=None if idem_prefix is None else str(idem_prefix),
                )
                self._send_json(int(HTTPStatus.OK), result)
                return

            if path == "/api/v1/baselines":
                action = str(body.get("action", "publish")).strip().lower()
                actor = str(body.get("actor", "api-client"))
                reason = str(body.get("reason", action))
                if action == "rollback":
                    turbine_id = str(body.get("turbine_id", "")).strip()
                    if not turbine_id:
                        raise ValueError("Missing turbine_id for rollback")
                    target_version = int(body["target_version"])
                    expected_revision = int(body["expected_revision"])
                    restored = self.server.runtime.rollback_baseline(
                        turbine_id=turbine_id,
                        target_version=target_version,
                        expected_revision=expected_revision,
                        actor=actor,
                        reason=reason,
                    )
                    self._send_json(
                        int(HTTPStatus.OK),
                        {"action": "rollback", "baseline": restored.to_dict()},
                    )
                    return

                if action != "publish":
                    raise ValueError(f"Unsupported baseline action: {action!r}")
                baseline_payload = body.get("baseline", body)
                baseline = GearboxBaseline.from_dict(baseline_payload)
                exp_rev = body.get("expected_revision")
                expected_revision = None if exp_rev is None else int(exp_rev)
                saved = self.server.runtime.publish_baseline(
                    baseline=baseline,
                    expected_revision=expected_revision,
                    actor=actor,
                    reason=reason,
                )
                self._send_json(
                    int(HTTPStatus.CREATED),
                    {"action": "publish", "baseline": saved.to_dict()},
                )
                return

            self._send_json(
                int(HTTPStatus.NOT_FOUND),
                {"error_code": "ROUTE_NOT_FOUND", "message": f"Unknown route: {path}"},
            )
        except Exception as exc:
            self._handle_domain_error(exc)


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    data_dir: str | None = None,
) -> GearboxHTTPServer:
    """Instantiate a configured GearboxHTTPServer ready to serve requests."""
    runtime = GearboxMonitoringRuntime(data_dir=data_dir)
    return GearboxHTTPServer((host, port), runtime)
