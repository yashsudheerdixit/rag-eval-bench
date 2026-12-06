"""FastAPI endpoint integration tests using TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_query_endpoints() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "fixed_256" in body["indexed_profiles"]
        assert "markdown_512" in body["indexed_profiles"]

        # Valid answerable query
        q_resp = client.post(
            "/query",
            json={
                "question": "What triggers ERR_POOL_EXHAUSTED_53300 in PgBouncer?",
                "mode": "hybrid_rrf_rerank",
                "top_k": 3,
            },
        )
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        assert q_data["abstained"] is False
        assert len(q_data["citations"]) >= 1
        assert len(q_data["retrieved_chunks"]) == 3
        assert q_data["latency_ms"] >= 0.0

        # Unanswerable query abstains cleanly
        u_resp = client.post(
            "/query",
            json={
                "question": "What GraphQL federation Tier-0 financial SLA credit applies?",
                "mode": "hybrid_rrf_rerank",
                "top_k": 3,
            },
        )
        assert u_resp.status_code == 200
        u_data = u_resp.json()
        assert u_data["abstained"] is True
        assert u_data["citations"] == []
        assert u_data["answer"].lower().startswith("insufficient context")


def test_query_validation_rejects_invalid_mode() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={"question": "How does vacuum work?", "mode": "invalid_mode", "top_k": 3},
        )
        assert resp.status_code == 422


def test_benchmarks_endpoint_returns_404_or_valid_payload() -> None:
    with TestClient(app) as client:
        resp = client.get("/benchmarks")
        assert resp.status_code in (200, 404)
        if resp.status_code == 200:
            data = resp.json()
            assert len(data["experiments"]) == 4
