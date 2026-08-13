"""
Agentic AI Intrusion Detection and Mitigation System — FastAPI entry point.

Startup lifecycle (FastAPI lifespan)
--------------------------------------
1. Load all model artifacts via ModelRegistry.load()
2. Register routes: GET /health, POST /predict
3. On each /predict request, execute the full pipeline:
      inference → explainability → agentic decision → mitigation → audit log

Run the server
--------------
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Interactive API docs
--------------------
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)
"""
from __future__ import annotations

import time
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app import agent, explainability
from app.inference import registry, run_inference
from app.logger import get_structured_logger, log_prediction_event
from app.schemas import HealthResponse, NetworkFlowInput, PredictionResponse

_logger = get_structured_logger()


# ── Application lifespan ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts on startup; log on shutdown."""
    _logger.info("Starting Agentic IDS — loading model artifacts from models/ ...")
    try:
        registry.load()
        _logger.info(
            f"All 8 artifacts loaded successfully. "
            f"Binary decision threshold: {registry.optimal_threshold:.4f}"
        )
    except FileNotFoundError as exc:
        _logger.error(
            f"Model loading failed: {exc}. "
            f"The /predict endpoint will return 503 until artifacts are placed in models/."
        )
    yield
    _logger.info("Agentic IDS shutting down.")


# ── FastAPI application ────────────────────────────────────────────────────────

app = FastAPI(
    title="Agentic AI Intrusion Detection and Mitigation System (PPO)",
    description=(
        "PhD prototype combining XGBoost-based network intrusion detection "
        "with a PPO reinforcement-learning mitigation policy (Stable-Baselines3) "
        "and SHAP explainability. "
        "All mitigation actions are **simulated** — no real system commands are executed."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """
    System health check.

    Returns model load status so orchestration tools (Docker HEALTHCHECK,
    Kubernetes liveness probe) can determine whether the service is ready.
    """
    return HealthResponse(
        status="ok" if registry.is_loaded else "degraded — models not loaded",
        models_loaded=registry.is_loaded,
        binary_model_ready=registry.binary_model is not None,
        multiclass_model_ready=registry.multiclass_model is not None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(payload: NetworkFlowInput) -> PredictionResponse:
    """
    Full agentic inference pipeline for a single network flow.

    Pipeline stages
    ---------------
    1. Binary classification      — Benign or Attack (with PR-AUC optimal threshold)
    2. Multiclass classification  — Attack type + confidence  [Attack only]
    3. SHAP explainability        — Top-10 feature contributions  [Attack only]
    4. PPO agentic decision       — RL policy action selection
    5. Simulated mitigation       — Action logged and returned (never executed)
    6. Structured audit log       — JSON entry written to logs/predictions.log
    """
    if not registry.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Models are not loaded. Ensure all .pkl files are present in models/ "
                "and restart the server."
            ),
        )

    _logger.debug(
        f"[REQUEST] source_ip={payload.source_ip} | "
        f"num_features={len(payload.features)}"
    )

    t_start = time.perf_counter()

    try:
        # ── Stage 1 & 2: Two-stage XGBoost inference ──────────────────────────
        try:
            result = run_inference(payload.features)
        except ValueError as exc:
            _logger.warning(f"[INFERENCE] ValueError: {exc}")
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception as exc:
            _logger.error(
                f"[INFERENCE] Unexpected error: {exc}\n{traceback.format_exc()}"
            )
            raise HTTPException(
                status_code=500, detail=f"Inference error: {exc}"
            )

        _logger.debug(
            f"[INFERENCE] binary={result.binary_result} | "
            f"attack_type={result.attack_type} | confidence={result.confidence}"
        )

        # ── Stage 3: SHAP explainability (Attack flows only) ──────────────────
        top_features = None
        if result.binary_result == "Attack" and result.attack_type is not None:
            try:
                class_index = explainability.get_predicted_class_index(
                    result.attack_type
                )
                top_features = explainability.explain_prediction(
                    features=payload.features,
                    predicted_class_index=class_index,
                    top_n=10,
                )
            except Exception as exc:
                _logger.warning(
                    f"[SHAP] Skipped (non-fatal): {exc}\n{traceback.format_exc()}"
                )

        # ── Stage 4 & 5: PPO decision + simulated mitigation ──────────────────
        decision = agent.decide(
            binary_result=result.binary_result,
            attack_type=result.attack_type,
            confidence=result.confidence,
            source_ip=payload.source_ip,
            top_features=top_features,
        )

        _logger.debug(
            f"[AGENT] policy={decision.policy_type} | action_id={decision.action_id} | "
            f"action={decision.action_key}"
        )

        total_latency_ms = (time.perf_counter() - t_start) * 1000

        # ── Stage 6: Structured audit log ─────────────────────────────────────
        try:
            log_prediction_event(
                _logger,
                source_ip=payload.source_ip,
                input_features=payload.features,
                binary_result=result.binary_result,
                binary_probability=result.binary_probability,
                attack_type=result.attack_type,
                confidence=result.confidence,
                top_features=(
                    [f.model_dump() for f in top_features] if top_features else None
                ),
                agent_decision=decision.decision,
                mitigation_action=decision.action_key,
                mitigation_target=payload.source_ip,
                latency_ms=total_latency_ms,
            )
        except Exception as exc:
            # Logging failure must never kill a prediction response
            _logger.error(
                f"[LOGGER] Audit log failed (non-fatal): {exc}\n{traceback.format_exc()}"
            )

        return PredictionResponse(
            source_ip=payload.source_ip,
            binary_result=result.binary_result,
            binary_probability=round(result.binary_probability, 6),
            attack_type=result.attack_type,
            confidence=(
                round(result.confidence, 6) if result.confidence is not None else None
            ),
            top_features=top_features,
            agent_decision=decision.decision,
            policy_type=decision.policy_type,
            action_id=decision.action_id,
            state_vector_length=decision.state_vector_length,
            # Raw PPO action preserved for research comparison
            ppo_action=decision.ppo_action_key,
            # Governed action that was actually executed
            final_action=decision.final_action_key,
            governance_applied=decision.governance_result.get("governance_applied"),
            governance_reason=decision.governance_result.get("reason"),
            safety_governance=decision.governance_result,
            # Mitigation executes the governed (final) action
            mitigation=decision.mitigation_result,
            latency_ms=round(total_latency_ms, 3),
        )

    except HTTPException:
        raise  # pass FastAPI exceptions through unchanged
    except Exception as exc:
        _logger.error(
            f"[PREDICT] Unhandled error: {exc}\n{traceback.format_exc()}"
        )
        raise HTTPException(
            status_code=500,
            detail=f"Unhandled server error: {exc}",
        )
