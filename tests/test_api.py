"""Unit tests for FastAPI HTTP API endpoints."""

from fastapi.testclient import TestClient

from anydecision.core.engine import DecisionEngine
from anydecision.serving.app import create_app

client = TestClient(create_app(DecisionEngine(model="mock")))


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_model_info():
    res = client.get("/model")
    assert res.status_code == 200
    assert "model_name" in res.json()


def test_decide_endpoint():
    payload = {
        "question": {
            "text": "Is this action allowed?",
            "options": [{"key": "allow", "label": "allow"}, {"key": "deny", "label": "deny"}],
        },
        "level": "L0",
    }
    res = client.post("/decide", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["answer"] in ("allow", "deny")
    assert "probabilities" in data
    assert data["confidence"] > 0.0


def test_metrics_endpoint():
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "decision_count" in res.json()


def test_model_flags_mock_backend_explicitly():
    res = client.get("/model")
    body = res.json()
    assert body["backend"] == "mock"
    assert body["is_mock"] is True
    assert "warning" in body


def test_decide_rejects_oversized_question():
    from anydecision.serving.app import ServiceLimits

    assert ServiceLimits().max_question_chars > 0
    payload = {
        "question": {
            "text": "x" * (ServiceLimits().max_question_chars + 1),
            "options": [
                {"key": "allow", "label": "allow"},
                {"key": "deny", "label": "deny"},
            ],
        },
        "level": "L0",
    }
    res = client.post("/decide", json=payload)
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "invalid_request"


def test_batch_rejects_oversized_batch():
    from anydecision.serving.app import ServiceLimits

    n = ServiceLimits().max_batch_size + 1
    payload = {
        "questions": [
            {"text": "ok?", "options": [{"key": "a", "label": "a"}, {"key": "b", "label": "b"}]}
            for _ in range(n)
        ],
        "level": "L0",
    }
    res = client.post("/batch", json=payload)
    assert res.status_code == 422


def test_calibrate_requires_admin_key():
    from fastapi.testclient import TestClient as TC

    from anydecision.serving.app import create_app

    admin_app = TC(create_app(DecisionEngine(model="mock"), admin_api_key="secret"))
    payload = {"dataset": [], "method": "temperature"}
    # No key -> 403
    res = admin_app.post("/calibrate", json=payload)
    assert res.status_code == 403
    # Wrong key -> 403
    res = admin_app.post("/calibrate", json=payload, headers={"X-API-Key": "wrong"})
    assert res.status_code == 403
    # Disabled when no key configured -> 403 admin_disabled
    res = client.post("/calibrate", json=payload)
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "admin_disabled"


def test_internal_errors_do_not_leak():
    # Unknown level is a client error with safe envelope, not a raw traceback.
    payload = {
        "question": {
            "text": "Is this allowed?",
            "options": [{"key": "allow", "label": "allow"}, {"key": "deny", "label": "deny"}],
        },
        "level": "L99",
    }
    res = client.post("/decide", json=payload)
    assert res.status_code == 422
    assert "error" in res.json()
    assert "request_id" in res.json()["error"]


def test_security_headers_and_no_admin_leak():
    for path in ("/health", "/model", "/metrics"):
        res = client.get(path)
        assert res.status_code == 200
        assert res.headers.get("X-Content-Type-Options") == "nosniff"
        assert res.headers.get("X-Frame-Options") == "DENY"
        assert res.headers.get("Referrer-Policy") == "no-referrer"
        assert res.headers.get("Cache-Control") == "no-store"
        text = res.text.lower()
        assert "admin_key" not in text
        assert "secret" not in text


def test_request_id_header_matches_error_body():
    """Generated X-Request-ID header must equal error.request_id when caller omits it."""
    payload = {
        "question": {
            "text": "Is this allowed?",
            "options": [{"key": "allow", "label": "allow"}, {"key": "deny", "label": "deny"}],
        },
        "level": "L99",
    }
    res = client.post("/decide", json=payload)
    assert res.status_code == 422
    header_rid = res.headers.get("X-Request-ID")
    body_rid = res.json()["error"]["request_id"]
    assert header_rid is not None and header_rid != "unknown"
    assert header_rid == body_rid


def test_body_size_cap_returns_413_before_parsing():
    from fastapi.testclient import TestClient as TC

    from anydecision.serving.app import ServiceLimits, create_app

    capped = TC(
        create_app(DecisionEngine(model="mock"), limits=ServiceLimits(max_decide_body_bytes=128))
    )
    oversized = {
        "question": {
            "text": "x" * 512,
            "options": [{"key": "a", "label": "a"}, {"key": "b", "label": "b"}],
        }
    }
    res = capped.post("/decide", json=oversized)
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "payload_too_large"
    assert res.headers.get("X-Request-ID") == res.json()["error"]["request_id"]


def test_per_client_rate_limit_isolation():
    from fastapi.testclient import TestClient as TC

    from anydecision.serving.app import ServiceLimits, create_app

    limited = TC(
        create_app(
            DecisionEngine(model="mock"),
            limits=ServiceLimits(rate_limit_per_minute=2, trust_proxy=True),
        )
    )
    payload = {
        "question": {
            "text": "ok?",
            "options": [{"key": "a", "label": "a"}, {"key": "b", "label": "b"}],
        },
        "level": "L0",
    }
    assert (
        limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code
        == 200
    )
    assert (
        limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code
        == 200
    )
    r3 = limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.1"})
    assert r3.status_code == 429
    assert r3.headers.get("X-Request-ID") == r3.json()["error"]["request_id"]
    # Unrelated client is not throttled
    assert (
        limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.2"}).status_code
        == 200
    )


def test_request_id_header_matches_error_body():
    """Generated X-Request-ID header must equal error.request_id when caller omits it."""
    payload = {
        "question": {
            "text": "Is this allowed?",
            "options": [{"key": "allow", "label": "allow"}, {"key": "deny", "label": "deny"}],
        },
        "level": "L99",
    }
    res = client.post("/decide", json=payload)
    assert res.status_code == 422
    header_rid = res.headers.get("X-Request-ID")
    body_rid = res.json()["error"]["request_id"]
    assert header_rid is not None and header_rid != "unknown"
    assert header_rid == body_rid


def test_body_size_cap_returns_413_before_parsing():
    from fastapi.testclient import TestClient as TC

    from anydecision.serving.app import ServiceLimits, create_app

    capped = TC(create_app(DecisionEngine(model="mock"), limits=ServiceLimits(max_decide_body_bytes=128)))
    oversized = {"question": {"text": "x" * 512, "options": [{"key": "a", "label": "a"}, {"key": "b", "label": "b"}]}}
    res = capped.post("/decide", json=oversized)
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "payload_too_large"
    assert res.headers.get("X-Request-ID") == res.json()["error"]["request_id"]


def test_per_client_rate_limit_isolation():
    from fastapi.testclient import TestClient as TC

    from anydecision.serving.app import ServiceLimits, create_app

    limited = TC(
        create_app(
            DecisionEngine(model="mock"),
            limits=ServiceLimits(rate_limit_per_minute=2, trust_proxy=True),
        )
    )
    payload = {
        "question": {"text": "ok?", "options": [{"key": "a", "label": "a"}, {"key": "b", "label": "b"}]},
        "level": "L0",
    }
    assert limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 200
    assert limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 200
    r3 = limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.1"})
    assert r3.status_code == 429
    assert r3.headers.get("X-Request-ID") == r3.json()["error"]["request_id"]
    # Unrelated client is not throttled
    assert limited.post("/decide", json=payload, headers={"X-Forwarded-For": "10.0.0.2"}).status_code == 200

