# Agentic AI Intrusion Detection and Mitigation System

A production-oriented agentic Intrusion Detection System (IDS) demonstrating
IDS model creation (feature engineering, training, and deployment),
reinforcement learning for mitigation policy optimization and simulation-driven
evaluation, governance and safety controls, explainable ML (SHAP) for
transparent decisions, and operational security best practices. All mitigation
actions are **simulated** — no real system commands are executed.

---

## Project Structure

```
agentic-ids/
├── app/
│   ├── main.py           # FastAPI application and route handlers
│   ├── inference.py      # Two-stage XGBoost inference pipeline
│   ├── agent.py          # Agentic decision layer (rule-based)
│   ├── mitigation.py     # Simulated mitigation actions
│   ├── explainability.py # SHAP explainability (TreeExplainer)
│   ├── schemas.py        # Pydantic v2 request / response models
│   └── logger.py         # Structured JSON audit logger
├── models/               # Drop .pkl artifacts here (gitignored)
├── logs/                 # JSON audit log written here at runtime
├── tests/
│   └── test_api.py       # pytest integration tests (no .pkl files needed)
├── requirements.txt
└── .gitignore
```

---

## Prerequisites

- Python 3.10+
- Virtual environment (recommended)

---

## Setup

```bash
# 1. Clone / open the project
cd agentic-ids

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place your trained .pkl files in models/
#    - optimized_binary_xgboost.pkl
#    - multiclass_xgboost.pkl
#    - binary_imputer.pkl
#    - binary_scaler.pkl
#    - multiclass_imputer.pkl
#    - multiclass_scaler.pkl
#    - label_encoder.pkl
#    - optimal_threshold.pkl
```

---

## Running the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Swagger UI: http://localhost:8000/docs
- ReDoc:       http://localhost:8000/redoc
- Health:      http://localhost:8000/health

---

## API Endpoints

### `GET /health`

Returns model load status.

```json
{
  "status": "ok",
  "models_loaded": true,
  "binary_model_ready": true,
  "multiclass_model_ready": true
}
```

### `POST /predict`

Accepts a network flow feature vector and returns a full agentic prediction.

**Request body:**

```json
{
  "source_ip": "192.168.1.100",
  "destination_ip": "10.0.0.5",
  "features": {
    "Flow Duration": 500.0,
    "Total Fwd Packets": 9000.0,
    "Flow Bytes/s": 9000000.0
  }
}
```

> Feature keys must exactly match the column names used during model training
> (e.g., the CIC-IDS-2017/2018 feature set).

**Response:**

```json
{
  "source_ip": "192.168.1.100",
  "binary_result": "Attack",
  "binary_probability": 0.972,
  "attack_type": "DDoS",
  "confidence": 0.951,
  "top_features": [
    {"feature": "Flow Bytes/s", "shap_value": 1.83, "direction": "increases_risk"},
    {"feature": "Total Fwd Packets", "shap_value": 0.94, "direction": "increases_risk"}
  ],
  "agent_decision": "Block source IP — DDoS detected",
  "mitigation": {
    "action": "block_ip",
    "target": "192.168.1.100",
    "status": "simulated",
    "timestamp": "2026-05-14T10:00:00+00:00",
    "details": "SIMULATED: iptables -I INPUT -s 192.168.1.100 -j DROP ..."
  },
  "latency_ms": 12.4
}
```

---

## Agentic Decision Rules

| Attack Type       | Confidence       | Action                      |
|-------------------|------------------|-----------------------------|
| DDoS / DoS        | ≥ 85 %           | Block source IP             |
| BruteForce / SSH  | ≥ 85 %           | Temporarily blacklist IP    |
| Reconnaissance    | ≥ 85 %           | Increase monitoring         |
| Botnet / Malware  | ≥ 85 %           | Isolate host                |
| Any type          | < 50 %           | Escalate to human analyst   |
| Any type          | 50 – 84 %        | Escalate to human analyst   |
| Unknown type      | any              | Escalate to human analyst   |

---

## Running Tests

```bash
pytest tests/ -v
```

Tests use mocked inference results — no `.pkl` files are required.

---

## Audit Logs

Each prediction is appended as a JSON line to `logs/predictions.log`:

```json
{
  "timestamp": "2026-05-14T10:00:00+00:00",
  "source_ip": "192.168.1.100",
  "binary_result": "Attack",
  "binary_probability": 0.972,
  "attack_type": "DDoS",
  "confidence": 0.951,
  "top_features": [...],
  "agent_decision": "Block source IP — DDoS detected",
  "mitigation_action": "block_ip",
  "mitigation_target": "192.168.1.100",
  "latency_ms": 12.4,
  "input_features": { ... }
}
```

---

## Future Extensions (Phase 9)

| Extension             | Integration point                    |
|-----------------------|--------------------------------------|
| LangGraph agent       | Replace `agent.py: decide()`         |
| RL mitigation policy  | Replace rule table in `agent.py`     |
| LLM reasoning         | Wrap `decide()` with prompt template |
| Real firewall actions | Replace bodies in `mitigation.py`    |
| ONNX / TensorRT       | Replace `joblib.load()` in inference |
