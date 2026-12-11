"""Pure-stdlib ThreadingHTTPServer API and testable router for lyo_sublim_accum."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .condenser_shard_sum.models import VersionMismatchError
from .engine import LyoSublimAccumEngine
from .lyo_version_store.models import (
    OptimisticLockConflictError,
    ProgramVersionNotFoundError,
)
from .shelf_ramp_step.models import StaleGenerationError
from .shadow_release.models import ShadowPromotionNotReadyError, ShadowTrialStateError
from .vial_shelf_intake.models import VialShelfSample


class LyoHttpRouter:
    """Stateless HTTP route dispatcher backed by LyoSublimAccumEngine."""

    ROUTES: tuple[dict[str, str], ...] = (
        {"method": "GET", "path": "/healthz", "summary": "Liveness and active version check"},
        {"method": "GET", "path": "/routes", "summary": "List available HTTP routes"},
        {
            "method": "POST",
            "path": "/api/v1/lyo/shelves",
            "summary": "Submit shelf sublimation telemetry batch",
        },
        {
            "method": "GET",
            "path": "/api/v1/lyo/state",
            "summary": "Inspect active program, accumulator, and checkpoint state",
        },
        {
            "method": "GET",
            "path": "/api/v1/lyo/audit",
            "summary": "Inspect recent commits and isolation/retraction audit counts",
        },
        {
            "method": "POST",
            "path": "/api/v1/lyo/rollback",
            "summary": "Switch or atomically roll back lyophilization program version",
        },
        {
            "method": "POST",
            "path": "/api/v1/lyo/shadow/start",
            "summary": "Start an isolated online shadow trial of another program version",
        },
        {
            "method": "GET",
            "path": "/api/v1/lyo/shadow",
            "summary": "Inspect the live shadow trial, evidence, and last promotion verdict",
        },
        {
            "method": "GET",
            "path": "/api/v1/lyo/shadow/decision",
            "summary": "Compute the system collapse/deviation promotion verdict without acting",
        },
        {
            "method": "POST",
            "path": "/api/v1/lyo/shadow/promote",
            "summary": "Promote the trial to production only when the system verdict allows",
        },
        {
            "method": "POST",
            "path": "/api/v1/lyo/shadow/abort",
            "summary": "Abort the shadow trial while leaving production untouched",
        },
    )

    def __init__(self, engine: LyoSublimAccumEngine) -> None:
        self._engine = engine

    def _parse_json_body(self, raw_body: bytes) -> dict[str, Any]:
        if not raw_body:
            return {}
        try:
            decoded = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON request body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        raw_body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                state = self._engine.get_state_snapshot()
                return (
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "active_program": state["active_program"]["program_version"],
                        "generation_id": state["generation_id"],
                        "digest_hex": state["reduction"]["digest_hex"],
                    },
                )

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(self.ROUTES)}

            if verb == "GET" and path == "/api/v1/lyo/state":
                return int(HTTPStatus.OK), self._engine.get_state_snapshot()

            if verb == "GET" and path == "/api/v1/lyo/audit":
                limit_raw = query.get("limit", ["20"])[0]
                limit = max(1, min(200, int(limit_raw)))
                return int(HTTPStatus.OK), self._engine.get_audit_report(limit=limit)

            if verb == "POST" and path == "/api/v1/lyo/shelves":
                body = self._parse_json_body(raw_body)
                raw_samples = body.get("samples")
                if not isinstance(raw_samples, list):
                    raise ValueError("field 'samples' must be a list of shelf telemetry objects")
                watermark_ms = int(body["watermark_ms"])
                commit_key = str(body["commit_key"])
                expected_epoch = (
                    int(body["expected_epoch"]) if body.get("expected_epoch") is not None else None
                )
                program_version = (
                    str(body["program_version"]) if body.get("program_version") is not None else None
                )
                samples = [VialShelfSample.from_dict(item) for item in raw_samples]
                result = self._engine.submit_shelf_batch(
                    samples=samples,
                    watermark_ms=watermark_ms,
                    commit_key=commit_key,
                    expected_epoch=expected_epoch,
                    program_version=program_version,
                )
                status = int(HTTPStatus.OK if result["deduplicated"] else HTTPStatus.CREATED)
                return status, result

            if verb == "POST" and path == "/api/v1/lyo/rollback":
                body = self._parse_json_body(raw_body)
                if "target_version" not in body:
                    raise ValueError("field 'target_version' is required")
                target_version = str(body["target_version"])
                expected_epoch = (
                    int(body["expected_epoch"]) if body.get("expected_epoch") is not None else None
                )
                reason = str(body.get("reason", "api_rollback"))
                result = self._engine.rollback_program(
                    target_version=target_version,
                    expected_epoch=expected_epoch,
                    reason=reason,
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/lyo/shadow/start":
                body = self._parse_json_body(raw_body)
                if "trial_program_version" not in body:
                    raise ValueError("field 'trial_program_version' is required")
                trial_program_version = str(body["trial_program_version"])
                trial_key = str(body["trial_key"])
                expected_epoch = (
                    int(body["expected_epoch"]) if body.get("expected_epoch") is not None else None
                )
                policy_raw = body.get("policy")
                if policy_raw is not None and not isinstance(policy_raw, dict):
                    raise ValueError("field 'policy' must be an object when provided")
                result = self._engine.start_shadow_trial(
                    trial_program_version=trial_program_version,
                    trial_key=trial_key,
                    expected_epoch=expected_epoch,
                    policy=policy_raw,
                )
                return int(HTTPStatus.CREATED), result

            if verb == "GET" and path == "/api/v1/lyo/shadow":
                return int(HTTPStatus.OK), self._engine.get_shadow_status()

            if verb == "GET" and path == "/api/v1/lyo/shadow/decision":
                return int(HTTPStatus.OK), self._engine.evaluate_shadow_decision()

            if verb == "POST" and path == "/api/v1/lyo/shadow/promote":
                body = self._parse_json_body(raw_body)
                expected_epoch_raw = body.get("expected_epoch")
                expected_epoch = int(expected_epoch_raw) if expected_epoch_raw is not None else None
                return int(HTTPStatus.OK), self._engine.promote_shadow_trial(expected_epoch=expected_epoch)

            if verb == "POST" and path == "/api/v1/lyo/shadow/abort":
                body = self._parse_json_body(raw_body)
                expected_epoch_raw = body.get("expected_epoch")
                expected_epoch = int(expected_epoch_raw) if expected_epoch_raw is not None else None
                reason = str(body.get("reason", "api_abort"))
                return int(HTTPStatus.OK), self._engine.abort_shadow_trial(
                    reason=reason, expected_epoch=expected_epoch
                )

            return (
                int(HTTPStatus.NOT_FOUND),
                {"error": "route_not_found", "method": verb, "path": path},
            )

        except (ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, ProgramVersionNotFoundError):
                return int(HTTPStatus.NOT_FOUND), {"error": "program_not_found", "detail": str(exc)}
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "detail": str(exc)}
        except ShadowPromotionNotReadyError as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": "promotion_not_ready",
                "detail": str(exc),
                "decision": self._engine.evaluate_shadow_decision().get("decision"),
            }
        except ShadowTrialStateError as exc:
            return int(HTTPStatus.CONFLICT), {"error": "shadow_state_conflict", "detail": str(exc)}
        except (OptimisticLockConflictError, StaleGenerationError, VersionMismatchError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "state_conflict", "detail": str(exc)}


def create_http_server(
    host: str,
    port: int,
    engine: LyoSublimAccumEngine,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer wired to LyoHttpRouter."""
    router = LyoHttpRouter(engine)

    class _Handler(BaseHTTPRequestHandler):
        def _handle_all(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle_all("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle_all("POST")

        def log_message(self, fmt: str, *args: Any) -> None:
            return None

    return ThreadingHTTPServer((host, port), _Handler)
