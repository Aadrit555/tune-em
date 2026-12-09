"""FastAPI HTTP service: public decision API + protected admin calibration API."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from anydecision.core.decision import Decision
from anydecision.core.engine import DecisionEngine
from anydecision.core.question import Question
from anydecision.core.types import DecisionLevel
from anydecision.serving.metrics import GLOBAL_METRICS

logger = logging.getLogger("anydecision.serving")


class ServiceLimits(BaseModel):
    """Bounds enforced on every request to keep the service safe and predictable."""

    max_question_chars: int = 4000
    max_options: int = 20
    max_batch_size: int = 16
    max_permutations: int = 8
    request_timeout_s: float = 30.0
    max_concurrency: int = 32
    rate_limit_per_minute: int = 300
    max_decide_body_bytes: int = 262_144
    max_batch_body_bytes: int = 1_048_576
    max_calibrate_body_bytes: int = 10_485_760
    trust_proxy: bool = False
    cors_origins: list[str] = [
        "https://tune.aadrit.space",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


class DecideRequest(BaseModel):
    question: Question
    level: str | None = "L0"
    min_confidence: float | None = None
    target_error: float | None = None
    allow_abstain: bool | None = True
    trace: bool = False


class BatchDecideRequest(BaseModel):
    questions: list[Question]
    level: str | None = "L0"
    min_confidence: float | None = None
    target_error: float | None = None
    allow_abstain: bool | None = True


class CalibrateRequest(BaseModel):
    dataset: list[dict[str, Any]]
    method: str = "temperature"


def _error_envelope(code: str, message: str, request_id: str, status: int) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )


class _RateLimiter:
    """Simple in-memory sliding-window rate limiter (per process)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        window = self._hits[key]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.per_minute:
            return False
        window.append(now)
        return True


def create_app(
    engine: DecisionEngine | None = None,
    admin_api_key: str | None = None,
    limits: ServiceLimits | None = None,
    allow_mock: bool = False,
) -> FastAPI:
    """FastAPI application factory.

    PUBLIC endpoints (no auth): /health, /model, /decide, /batch, /metrics.
    ADMIN endpoints (require X-API-Key == admin_api_key): /calibrate.
    If admin_api_key is None, /calibrate is disabled and returns 403.

    Fail-closed by default: when no engine or ANYDECISION_MODEL is configured and
    allow_mock is False, endpoints return 503 model_not_ready rather than
    silently serving mock decisions.
    """
    cfg = limits or ServiceLimits()
    resolved_admin_key = (
        admin_api_key if admin_api_key is not None else os.environ.get("ANYDECISION_ADMIN_KEY")
    )
    env_mode = os.environ.get("ANYDECISION_ENV", "production").lower()
    env_model = os.environ.get("ANYDECISION_MODEL")

    active_engine: DecisionEngine | None = engine
    if active_engine is None:
        if env_model:
            if env_model == "mock" and (not allow_mock or env_mode == "production"):
                raise ValueError(
                    "Mock backend is disabled in production; pass allow_mock=True in non-production."
                )
            active_engine = DecisionEngine(model=env_model)
        elif allow_mock:
            active_engine = DecisionEngine(model="mock")
    else:
        if str(getattr(active_engine.metadata, "backend_name", "")) == "mock" and not allow_mock:
            raise ValueError(
                "Mock engine rejected when allow_mock=False; pass allow_mock=True for dev/test."
            )
    semaphore = asyncio.Semaphore(cfg.max_concurrency)
    rate_limiter = _RateLimiter(cfg.rate_limit_per_minute)

    app = FastAPI(
        title="anydecision Runtime Service",
        description="Typed probabilistic decision runtime over open-weight causal LMs.",
        version="0.2.1",
    )

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Request-ID", "X-API-Key"],
        )

    def _max_body_for_path(path: str) -> int:
        if path.startswith("/batch"):
            return cfg.max_batch_body_bytes
        if path.startswith("/calibrate"):
            return cfg.max_calibrate_body_bytes
        return cfg.max_decide_body_bytes

    def _apply_security_headers(response: Response, request_id: str) -> Response:
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id

        if request.method in ("POST", "PUT", "PATCH"):
            limit_bytes = _max_body_for_path(request.url.path)
            content_length = request.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > limit_bytes:
                        return _apply_security_headers(
                            _error_envelope(
                                "payload_too_large",
                                f"Request body exceeds {limit_bytes} bytes.",
                                request_id,
                                413,
                            ),
                            request_id,
                        )
                except ValueError:
                    pass
            body = await request.body()
            if len(body) > limit_bytes:
                return _apply_security_headers(
                    _error_envelope(
                        "payload_too_large",
                        f"Request body exceeds {limit_bytes} bytes.",
                        request_id,
                        413,
                    ),
                    request_id,
                )

        response = await call_next(request)
        return _apply_security_headers(response, request_id)

    def _client_key(request: Request) -> str:
        if cfg.trust_proxy:
            fwd = request.headers.get("X-Forwarded-For")
            if fwd:
                return fwd.split(",")[0].strip()
        if request.client and request.client.host:
            return request.client.host
        return "local"

    def _check_rate(request: Request) -> JSONResponse | None:
        rid = getattr(request.state, "request_id", None) or "unknown"
        if not rate_limiter.check(_client_key(request)):
            return _error_envelope("rate_limited", "Rate limit exceeded. Retry later.", rid, 429)
        return None

    def _validate_question(q: Question) -> str | None:
        if len(q.text or "") > cfg.max_question_chars:
            return f"question.text exceeds {cfg.max_question_chars} characters"
        if len(q.options or []) > cfg.max_options:
            return f"question has more than {cfg.max_options} options"
        if len(q.options or []) == 0:
            return "question must define at least one option"
        return None

    def _is_mock() -> bool:
        if active_engine is None:
            return False
        try:
            return str(getattr(active_engine.metadata, "backend_name", "")) == "mock"
        except Exception:
            return False

    @app.get("/health")
    def health_check(request: Request) -> Any:
        rid = getattr(request.state, "request_id", None) or "unknown"
        if active_engine is None:
            return _error_envelope(
                "model_not_ready",
                "No inference model is configured or loaded.",
                rid,
                503,
            )
        return {
            "status": "ok",
            "service": "anydecision",
            "execution_kind": "mock" if _is_mock() else "live",
        }

    @app.get("/model")
    def get_model_info(request: Request) -> Any:
        rid = getattr(request.state, "request_id", None) or "unknown"
        if active_engine is None:
            return _error_envelope(
                "model_not_ready",
                "No inference model is configured or loaded.",
                rid,
                503,
            )
        info = active_engine.metadata.model_dump()
        info["backend"] = info.get("backend_name", "unknown")
        info["is_mock"] = _is_mock()
        info["execution_kind"] = "mock" if info["is_mock"] else "live"
        if info["is_mock"]:
            info["warning"] = (
                "Mock backend active: outputs are deterministic test fixtures, "
                "NOT genuine model evaluation. Configure a real model for evaluation."
            )
        return info

    @app.post("/decide", response_model=Decision)
    async def decide_endpoint(req: DecideRequest, request: Request) -> Any:
        limited = _check_rate(request)
        if limited is not None:
            return limited
        request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
        if active_engine is None:
            return _error_envelope(
                "model_not_ready",
                "No inference model is configured or loaded.",
                request_id,
                503,
            )
        problem = _validate_question(req.question)
        if problem is not None:
            return _error_envelope("invalid_request", problem, request_id, 422)
        try:
            level = DecisionLevel(req.level) if req.level else None
        except Exception:
            return _error_envelope(
                "invalid_request", f"Unknown level {req.level!r}.", request_id, 422
            )
        try:
            t0 = time.perf_counter()
            async with semaphore:
                dec = await asyncio.wait_for(
                    active_engine.async_decide(
                        question=req.question,
                        level=level,
                        min_confidence=req.min_confidence,
                        target_error=req.target_error,
                        allow_abstain=req.allow_abstain,
                        trace=req.trace,
                    ),
                    timeout=cfg.request_timeout_s,
                )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            calls = dec.diagnostics.number_of_backend_calls if dec.diagnostics else 1
            GLOBAL_METRICS.record_decision(lat_ms, abstained=dec.abstained, calls=calls)
            return Response(
                content=dec.model_dump_json(),
                media_type="application/json",
                headers={"X-Backend-Mock": "true" if _is_mock() else "false"},
            )
        except asyncio.TimeoutError:
            GLOBAL_METRICS.record_error()
            return _error_envelope("timeout", "Decision request timed out.", request_id, 504)
        except HTTPException:
            raise
        except Exception:
            logger.exception("decide failed request_id=%s", request_id)
            GLOBAL_METRICS.record_error()
            return _error_envelope(
                "internal_error", "Decision failed due to an internal error.", request_id, 500
            )

    @app.post("/batch", response_model=list[Decision])
    async def batch_decide_endpoint(req: BatchDecideRequest, request: Request) -> Any:
        limited = _check_rate(request)
        if limited is not None:
            return limited
        request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
        if active_engine is None:
            return _error_envelope(
                "model_not_ready",
                "No inference model is configured or loaded.",
                request_id,
                503,
            )
        if len(req.questions) == 0:
            return _error_envelope(
                "invalid_request", "questions must not be empty.", request_id, 422
            )
        if len(req.questions) > cfg.max_batch_size:
            return _error_envelope(
                "invalid_request",
                f"batch size {len(req.questions)} exceeds maximum {cfg.max_batch_size}.",
                request_id,
                422,
            )
        for q in req.questions:
            problem = _validate_question(q)
            if problem is not None:
                return _error_envelope("invalid_request", problem, request_id, 422)
        try:
            level = DecisionLevel(req.level) if req.level else None
        except Exception:
            return _error_envelope(
                "invalid_request", f"Unknown level {req.level!r}.", request_id, 422
            )
        try:
            t0 = time.perf_counter()
            async with semaphore:
                results = await asyncio.wait_for(
                    active_engine.async_batch_decide(
                        questions=req.questions,
                        level=level,
                        min_confidence=req.min_confidence,
                        target_error=req.target_error,
                        allow_abstain=req.allow_abstain,
                    ),
                    timeout=cfg.request_timeout_s * max(1, len(req.questions)),
                )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            for dec in results:
                calls = dec.diagnostics.number_of_backend_calls if dec.diagnostics else 1
                GLOBAL_METRICS.record_decision(
                    lat_ms / max(1, len(results)), abstained=dec.abstained, calls=calls
                )
            return Response(
                content="[" + ",".join(d.model_dump_json() for d in results) + "]",
                media_type="application/json",
                headers={"X-Backend-Mock": "true" if _is_mock() else "false"},
            )
        except asyncio.TimeoutError:
            GLOBAL_METRICS.record_error()
            return _error_envelope("timeout", "Batch decision request timed out.", request_id, 504)
        except Exception:
            logger.exception("batch decide failed request_id=%s", request_id)
            GLOBAL_METRICS.record_error()
            return _error_envelope(
                "internal_error", "Batch decision failed due to an internal error.", request_id, 500
            )

    @app.post("/calibrate")
    def calibrate_endpoint(
        req: CalibrateRequest,
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> Any:
        request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
        if not resolved_admin_key:
            return _error_envelope(
                "admin_disabled",
                "Calibration endpoint is disabled: set ANYDECISION_ADMIN_KEY to enable admin access.",
                request_id,
                403,
            )
        if not hmac.compare_digest(x_api_key or "", resolved_admin_key):
            return _error_envelope(
                "forbidden", "Invalid or missing admin API key.", request_id, 403
            )
        if active_engine is None:
            return _error_envelope(
                "model_not_ready",
                "No inference model is configured or loaded.",
                request_id,
                503,
            )
        # Bound calibration payloads: dataset size + method allowlist.
        if len(req.dataset) == 0 or len(req.dataset) > 5000:
            return _error_envelope(
                "invalid_request", "dataset must contain 1..5000 records.", request_id, 422
            )
        if req.method not in ("temperature", "platt", "vector", "isotonic"):
            return _error_envelope(
                "invalid_request", f"Unknown calibration method {req.method!r}.", request_id, 422
            )
        try:
            calibrator = active_engine.calibrate(
                calibration_dataset=req.dataset,
                method=req.method,
            )
            GLOBAL_METRICS.record_calibration()
            return {"status": "calibrated", "calibrator": calibrator.to_dict()}
        except ValueError as e:
            GLOBAL_METRICS.record_error()
            # Client data errors: safe message, no traceback.
            return _error_envelope("calibration_failed", str(e)[:500], request_id, 400)
        except Exception:
            logger.exception("calibrate failed request_id=%s", request_id)
            GLOBAL_METRICS.record_error()
            return _error_envelope(
                "internal_error", "Calibration failed due to an internal error.", request_id, 500
            )

    @app.get("/metrics")
    def metrics_endpoint() -> dict[str, Any]:
        return GLOBAL_METRICS.to_dict()

    @app.get("/metrics/prometheus")
    def prometheus_metrics() -> Response:
        return Response(content=GLOBAL_METRICS.prometheus_format(), media_type="text/plain")

    return app


app = create_app()
