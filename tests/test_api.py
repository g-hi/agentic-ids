"""
Integration tests for the Agentic IDS API.

Run
---
    pytest tests/ -v

Design
------
All tests mock `run_inference` directly so no .pkl model files are required.
The registry is pre-configured as a loaded mock at module level so the
FastAPI lifespan does not raise FileNotFoundError during the test session.

Test coverage
-------------
- GET  /health          — status and schema
- POST /predict Benign  — Allow action, no SHAP, no attack fields
- POST /predict DDoS    — block_ip mitigation, agent decision label
- POST /predict low-confidence — escalate_to_analyst mitigation
- POST /predict missing features field — 422 validation error
- Response includes latency_ms field
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ── Bootstrap mock registry BEFORE importing the FastAPI app ──────────────────
# This prevents FileNotFoundError during the lifespan startup in test mode.
# We set _loaded=True and replace all model objects with MagicMock so the
# registry.is_loaded property returns True without any real .pkl files.
import app.inference as _inference_module

_mock_label_encoder = MagicMock()
_mock_label_encoder.classes_ = ["Benign", "BruteForce", "DDoS"]
_mock_label_encoder.inverse_transform.return_value = ["DDoS"]

_inference_module.registry._loaded = True
_inference_module.registry.optimal_threshold = 0.5
_inference_module.registry.binary_model = MagicMock()
_inference_module.registry.binary_imputer = MagicMock()
_inference_module.registry.binary_scaler = MagicMock()
_inference_module.registry.multiclass_model = MagicMock()
_inference_module.registry.multiclass_imputer = MagicMock()
_inference_module.registry.multiclass_scaler = MagicMock()
_inference_module.registry.label_encoder = _mock_label_encoder

# Import after registry is configured
from app.main import app  # noqa: E402
from app.inference import InferenceResult  # noqa: E402

# ── Sample request payloads ────────────────────────────────────────────────────

BENIGN_PAYLOAD = {
    "source_ip": "10.0.0.1",
    "features": {
        "Flow Duration": 50000.0,
        "Total Fwd Packets": 5.0,
        "Flow Bytes/s": 1000.0,
    },
}

DDOS_PAYLOAD = {
    "source_ip": "192.168.1.100",
    "features": {
        "Flow Duration": 500.0,
        "Total Fwd Packets": 9000.0,
        "Flow Bytes/s": 9_000_000.0,
    },
}

BRUTEFORCE_PAYLOAD = {
    "source_ip": "172.16.0.50",
    "features": {
        "Flow Duration": 3_000_000.0,
        "Total Fwd Packets": 200.0,
        "Flow Bytes/s": 500.0,
    },
}

LOW_CONFIDENCE_PAYLOAD = {
    "source_ip": "172.16.0.1",
    "features": {
        "Flow Duration": 10000.0,
        "Total Fwd Packets": 50.0,
        "Flow Bytes/s": 5000.0,
    },
}

# ── Shared InferenceResult stubs ───────────────────────────────────────────────

_BENIGN = InferenceResult(
    binary_result="Benign",
    binary_probability=0.08,
    attack_type=None,
    confidence=None,
    class_probabilities=None,
    latency_ms=3.0,
)

_DDOS = InferenceResult(
    binary_result="Attack",
    binary_probability=0.97,
    attack_type="DDoS",
    confidence=0.95,
    class_probabilities={"DDoS": 0.95, "BruteForce": 0.05},
    latency_ms=8.0,
)

_BRUTEFORCE = InferenceResult(
    binary_result="Attack",
    binary_probability=0.91,
    attack_type="BruteForce",
    confidence=0.88,
    class_probabilities={"DDoS": 0.08, "BruteForce": 0.88, "Benign": 0.04},
    latency_ms=7.0,
)

_LOW_CONFIDENCE = InferenceResult(
    binary_result="Attack",
    binary_probability=0.62,
    attack_type="DDoS",
    confidence=0.45,  # Below LOW_CONFIDENCE_THRESHOLD (0.50)
    class_probabilities={"DDoS": 0.45, "BruteForce": 0.55},
    latency_ms=6.0,
)

# ── Shared client fixture ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """Module-scoped TestClient — shared across all tests for speed."""
    with TestClient(app) as c:
        yield c


# ── Tests: /health ─────────────────────────────────────────────────────────────

class TestHealth:
    def test_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_status_is_ok(self, client):
        assert client.get("/health").json()["status"] == "ok"

    def test_models_loaded_true(self, client):
        assert client.get("/health").json()["models_loaded"] is True


# ── Tests: Benign flow ─────────────────────────────────────────────────────────

class TestBenignFlow:
    def test_binary_result_is_benign(self, client):
        with patch("app.main.run_inference", return_value=_BENIGN):
            data = client.post("/predict", json=BENIGN_PAYLOAD).json()
        assert data["binary_result"] == "Benign"

    def test_attack_type_is_null(self, client):
        with patch("app.main.run_inference", return_value=_BENIGN):
            data = client.post("/predict", json=BENIGN_PAYLOAD).json()
        assert data["attack_type"] is None

    def test_shap_is_null(self, client):
        with patch("app.main.run_inference", return_value=_BENIGN):
            data = client.post("/predict", json=BENIGN_PAYLOAD).json()
        assert data["top_features"] is None

    def test_mitigation_is_allow(self, client):
        with patch("app.main.run_inference", return_value=_BENIGN):
            data = client.post("/predict", json=BENIGN_PAYLOAD).json()
        assert data["mitigation"]["action"] == "allow"
        assert data["mitigation"]["status"] == "simulated"


# ── Tests: DDoS attack ────────────────────────────────────────────────────────

class TestDDoSFlow:
    def test_binary_result_is_attack(self, client):
        with (
            patch("app.main.run_inference", return_value=_DDOS),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=2),
        ):
            data = client.post("/predict", json=DDOS_PAYLOAD).json()
        assert data["binary_result"] == "Attack"

    def test_attack_type_is_ddos(self, client):
        with (
            patch("app.main.run_inference", return_value=_DDOS),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=2),
        ):
            data = client.post("/predict", json=DDOS_PAYLOAD).json()
        assert data["attack_type"] == "DDoS"

    def test_mitigation_is_block_ip(self, client):
        with (
            patch("app.main.run_inference", return_value=_DDOS),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=2),
        ):
            data = client.post("/predict", json=DDOS_PAYLOAD).json()
        assert data["mitigation"]["action"] == "block_ip"
        assert data["mitigation"]["status"] == "simulated"
        assert data["mitigation"]["target"] == "192.168.1.100"

    def test_agent_decision_contains_block(self, client):
        with (
            patch("app.main.run_inference", return_value=_DDOS),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=2),
        ):
            data = client.post("/predict", json=DDOS_PAYLOAD).json()
        assert "Block" in data["agent_decision"]


# ── Tests: BruteForce attack ──────────────────────────────────────────────────

class TestBruteForceFlow:
    def test_mitigation_is_temporary_blacklist(self, client):
        with (
            patch("app.main.run_inference", return_value=_BRUTEFORCE),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=1),
        ):
            data = client.post("/predict", json=BRUTEFORCE_PAYLOAD).json()
        assert data["mitigation"]["action"] == "blacklist_ip_temporary"


# ── Tests: Low confidence escalation ─────────────────────────────────────────

class TestLowConfidenceFlow:
    def test_escalates_to_analyst(self, client):
        with (
            patch("app.main.run_inference", return_value=_LOW_CONFIDENCE),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=2),
        ):
            data = client.post("/predict", json=LOW_CONFIDENCE_PAYLOAD).json()
        assert data["mitigation"]["action"] == "escalate_to_analyst"

    def test_agent_decision_contains_escalate(self, client):
        with (
            patch("app.main.run_inference", return_value=_LOW_CONFIDENCE),
            patch("app.explainability.explain_prediction", return_value=[]),
            patch("app.explainability.get_predicted_class_index", return_value=2),
        ):
            data = client.post("/predict", json=LOW_CONFIDENCE_PAYLOAD).json()
        assert "Escalate" in data["agent_decision"]


# ── Tests: Validation ─────────────────────────────────────────────────────────

class TestValidation:
    def test_missing_features_returns_422(self, client):
        resp = client.post("/predict", json={"source_ip": "1.2.3.4"})
        assert resp.status_code == 422

    def test_response_has_latency_field(self, client):
        with patch("app.main.run_inference", return_value=_BENIGN):
            data = client.post("/predict", json=BENIGN_PAYLOAD).json()
        assert "latency_ms" in data
        assert data["latency_ms"] >= 0

    def test_response_has_source_ip(self, client):
        with patch("app.main.run_inference", return_value=_BENIGN):
            data = client.post("/predict", json=BENIGN_PAYLOAD).json()
        assert data["source_ip"] == "10.0.0.1"
