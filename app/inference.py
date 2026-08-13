"""
Two-stage XGBoost inference pipeline.

Stage 1 — Binary classification  (Benign vs Attack)
    Pipeline: binary_imputer → binary_scaler → optimized_binary_xgboost
    Decision threshold: loaded from optimal_threshold.pkl (PR-AUC optimised)

Stage 2 — Multiclass classification  (attack type)
    Only executed when Stage 1 predicts Attack.
    Pipeline: multiclass_imputer → multiclass_scaler → multiclass_xgboost
    Class names: decoded via label_encoder

Design note
-----------
Feature names are never hardcoded here. The caller supplies a Dict[str, float]
whose keys must match the training schema. pandas.DataFrame is used so that
sklearn transformers that rely on feature names work correctly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# ── Artifact paths ─────────────────────────────────────────────────────────────
_ARTIFACTS: Dict[str, Path] = {
    "binary_imputer":     MODELS_DIR / "binary_imputer.pkl",
    "binary_scaler":      MODELS_DIR / "binary_scaler.pkl",
    "binary_model":       MODELS_DIR / "binary_xgboost_model.pkl",
    "optimal_threshold":  MODELS_DIR / "optimal_threshold.pkl",
    "multiclass_imputer": MODELS_DIR / "multiclass_imputer.pkl",
    "multiclass_scaler":  MODELS_DIR / "multiclass_scaler.pkl",
    "multiclass_model":   MODELS_DIR / "multiclass_xgboost_model.pkl",
    "label_encoder":      MODELS_DIR / "multiclass_label_encoder.pkl",
}


@dataclass
class InferenceResult:
    """All outputs produced by the two-stage inference pipeline."""

    binary_result: str                        # "Benign" or "Attack"
    binary_probability: float                 # P(Attack) from Stage 1
    attack_type: Optional[str]                # None when Benign
    confidence: Optional[float]               # Softmax max-prob for predicted class
    class_probabilities: Optional[Dict[str, float]]  # Full class distribution
    latency_ms: float                         # Stage 1 + Stage 2 combined


class ModelRegistry:
    """
    Loads and holds all model artifacts.

    Usage
    -----
    Call registry.load() once at application startup (FastAPI lifespan).
    The module-level `registry` instance is shared across the entire app.

    Extension point
    ---------------
    To swap the XGBoost models for a different backend (e.g. ONNX, TensorRT),
    replace the joblib.load() calls and update the predict_proba interface below.
    """

    def __init__(self) -> None:
        self._loaded: bool = False
        self.binary_imputer = None
        self.binary_scaler = None
        self.binary_model = None
        self.optimal_threshold: float = 0.5
        self.multiclass_imputer = None
        self.multiclass_scaler = None
        self.multiclass_model = None
        self.label_encoder = None

    def load(self) -> None:
        """
        Load all .pkl artifacts from the models/ directory.

        Raises
        ------
        FileNotFoundError
            If any artifact is missing. Message names the missing file so the
            user knows exactly which artifact to place in models/.
        """
        for name, path in _ARTIFACTS.items():
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing model artifact '{name}' at '{path}'. "
                    f"Copy all .pkl files exported from Colab into the models/ directory."
                )

        self.binary_imputer = joblib.load(_ARTIFACTS["binary_imputer"])
        self.binary_scaler = joblib.load(_ARTIFACTS["binary_scaler"])
        self.binary_model = joblib.load(_ARTIFACTS["binary_model"])

        # Threshold may be stored as a Python scalar, numpy scalar, or 0-d array
        raw_threshold = joblib.load(_ARTIFACTS["optimal_threshold"])
        self.optimal_threshold = float(
            raw_threshold.item() if hasattr(raw_threshold, "item") else raw_threshold
        )

        self.multiclass_imputer = joblib.load(_ARTIFACTS["multiclass_imputer"])
        self.multiclass_scaler = joblib.load(_ARTIFACTS["multiclass_scaler"])
        self.multiclass_model = joblib.load(_ARTIFACTS["multiclass_model"])
        self.label_encoder = joblib.load(_ARTIFACTS["label_encoder"])

        # ── sklearn compatibility patch ────────────────────────────────────────
        # The imputers were pickled with scikit-learn 1.6.1 which did not have
        # the _fill_dtype attribute.  sklearn 1.7+ accesses it in transform().
        # Patch it onto the loaded objects so inference works without retraining.
        for imputer in (self.binary_imputer, self.multiclass_imputer):
            if not hasattr(imputer, "_fill_dtype"):
                # Use the dtype of the fitted statistics array when available,
                # otherwise default to float64 (safe for all numeric imputers).
                if (
                    hasattr(imputer, "statistics_")
                    and imputer.statistics_ is not None
                ):
                    imputer._fill_dtype = imputer.statistics_.dtype
                else:
                    imputer._fill_dtype = np.float64

        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# Module-level singleton — imported by main.py, explainability.py, and tests
registry = ModelRegistry()


# ── Helper ─────────────────────────────────────────────────────────────────────

def _to_dataframe(features: Dict[str, float]) -> pd.DataFrame:
    """Wrap a flat feature dict in a single-row DataFrame (preserves column names)."""
    return pd.DataFrame([features])


# ── Public API ─────────────────────────────────────────────────────────────────

def run_inference(features: Dict[str, float]) -> InferenceResult:
    """
    Execute the full two-stage inference cascade.

    Parameters
    ----------
    features : Dict[str, float]
        Flat mapping of feature_name → value.  Keys must match the training schema.

    Returns
    -------
    InferenceResult
        Populated with binary and (when Attack) multiclass outputs.

    Raises
    ------
    RuntimeError
        If called before registry.load().
    ValueError
        If the feature dict is empty.
    """
    if not registry.is_loaded:
        raise RuntimeError(
            "Models are not loaded. Ensure registry.load() is called at startup."
        )
    if not features:
        raise ValueError("Feature dict must not be empty.")

    t_start = time.perf_counter()
    X = _to_dataframe(features)

    # ── Stage 1: Binary classification ───────────────────────────────────────
    X_bin = registry.binary_imputer.transform(X)
    X_bin = registry.binary_scaler.transform(X_bin)

    # Binary model outputs [P(Benign), P(Attack)] — column 1 is Attack
    binary_proba = registry.binary_model.predict_proba(X_bin)[0]
    attack_proba = float(binary_proba[1])
    is_attack = attack_proba >= registry.optimal_threshold

    if not is_attack:
        return InferenceResult(
            binary_result="Benign",
            binary_probability=attack_proba,
            attack_type=None,
            confidence=None,
            class_probabilities=None,
            latency_ms=(time.perf_counter() - t_start) * 1000,
        )

    # ── Stage 2: Multiclass classification ────────────────────────────────────
    X_multi = registry.multiclass_imputer.transform(X)
    X_multi = registry.multiclass_scaler.transform(X_multi)

    multi_proba = registry.multiclass_model.predict_proba(X_multi)[0]
    predicted_idx = int(np.argmax(multi_proba))
    confidence = float(multi_proba[predicted_idx])
    attack_type = str(registry.label_encoder.inverse_transform([predicted_idx])[0])

    class_names = list(registry.label_encoder.classes_)
    class_probabilities = {
        cls: round(float(p), 6) for cls, p in zip(class_names, multi_proba)
    }

    return InferenceResult(
        binary_result="Attack",
        binary_probability=attack_proba,
        attack_type=attack_type,
        confidence=confidence,
        class_probabilities=class_probabilities,
        latency_ms=(time.perf_counter() - t_start) * 1000,
    )
