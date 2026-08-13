"""
Pydantic v2 schemas for the Agentic IDS API.

All request and response models are defined here so that the API contract
is decoupled from the inference and decision logic.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class NetworkFlowInput(BaseModel):
    """
    Input schema for a single /predict request.

    'features' must be a flat dict of {feature_name: float} whose keys exactly
    match the feature names used during model training (e.g. the CIC-IDS-2017/2018
    feature set).  No feature values are hardcoded here — the model artifacts
    define the expected schema implicitly.
    """

    source_ip: Optional[str] = Field(
        default=None,
        description="Source IP address. Passed to the mitigation layer as the action target.",
        examples=["192.168.1.100"],
    )
    destination_ip: Optional[str] = Field(
        default=None,
        description="Destination IP address (informational).",
        examples=["10.0.0.5"],
    )
    features: Dict[str, float] = Field(
        ...,
        description=(
            "Network flow feature vector as a flat key→value mapping. "
            "Keys must exactly match the column names the model was trained on. "
            "All values must be numeric (float)."
        ),
        examples=[
            {
                "Flow Duration": 1234567.0,
                "Total Fwd Packets": 10.0,
                "Total Backward Packets": 8.0,
                "Flow Bytes/s": 50000.0,
                "Flow Packets/s": 150.0,
            }
        ],
    )


class FeatureExplanation(BaseModel):
    """SHAP contribution for a single feature in the predicted attack class."""

    feature: str
    shap_value: float
    direction: str = Field(
        description="'increases_risk' if SHAP > 0, else 'decreases_risk'."
    )


class MitigationResult(BaseModel):
    """Result of a simulated mitigation action."""

    action: str
    target: Optional[str] = None
    status: str = "simulated"
    timestamp: str
    details: str


class PredictionResponse(BaseModel):
    """
    Full structured response from POST /predict.

    Fields are populated progressively through the pipeline:
        Stage 1  → binary_result, binary_probability
        Stage 2  → attack_type, confidence          (Attack only)
        Stage 3  → top_features                     (Attack only)
        Stage 4  → agent_decision                   (Attack only)
        Stage 5  → mitigation                       (always)
    """

    source_ip: Optional[str] = None

    # Stage 1 — Binary classification
    binary_result: str = Field(description="'Benign' or 'Attack'.")
    binary_probability: float = Field(description="P(Attack) from binary classifier.")

    # Stage 2 — Multiclass classification
    attack_type: Optional[str] = Field(
        default=None, description="Predicted attack category. None when Benign."
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Softmax max-probability for predicted attack class. None when Benign.",
    )

    # Stage 3 — SHAP explainability
    top_features: Optional[List[FeatureExplanation]] = Field(
        default=None, description="Top-10 SHAP feature contributions. None when Benign."
    )

    # Stage 4 — PPO agentic decision
    agent_decision: Optional[str] = Field(
        default=None, description="Human-readable decision label from the PPO agent layer."
    )
    policy_type: Optional[str] = Field(
        default=None, description="'ppo' for successful PPO inference; 'ppo_fallback' on error."
    )
    action_id: Optional[int] = Field(
        default=None, description="Raw action integer output by the PPO policy (0–5)."
    )
    state_vector_length: Optional[int] = Field(
        default=None, description="Dimension of the observation vector fed to PPO (21 for attacks)."
    )
    # Raw PPO action preserved for research comparison (before governance)
    ppo_action: Optional[str] = Field(
        default=None,
        description="Raw mitigation action selected by the PPO policy before safety governance.",
    )

    # Stage 4b — Safety Governance Layer
    final_action: Optional[str] = Field(
        default=None,
        description="Governed mitigation action after the safety governance layer.",
    )
    governance_applied: Optional[bool] = Field(
        default=None,
        description="True if the safety governance layer changed the PPO action.",
    )
    governance_reason: Optional[str] = Field(
        default=None,
        description="Human-readable explanation of the governance decision.",
    )
    safety_governance: Optional[Dict] = Field(
        default=None,
        description=(
            "Full structured output of the safety governance layer, including "
            "original_action, governed_action, severity_level, "
            "requires_human_approval, and rollback_available."
        ),
    )

    # Stage 5 — Simulated mitigation (executes the governed action)
    mitigation: Optional[MitigationResult] = None

    # Metadata
    latency_ms: float = Field(
        description="End-to-end request latency in milliseconds."
    )


class HealthResponse(BaseModel):
    """System health check response."""

    status: str
    models_loaded: bool
    binary_model_ready: bool
    multiclass_model_ready: bool
