"""
SHAP-based explainability for the multiclass XGBoost model.

Uses shap.TreeExplainer (exact, tree-native algorithm — optimal for XGBoost).
SHAP values are computed only for Attack flows to keep Benign-path latency minimal.

The TreeExplainer instance is cached after first construction.

Extension points
----------------
- Replace TreeExplainer with shap.Explainer for model-agnostic explanations.
- Pass shap_values into a LangGraph node to generate natural-language summaries.
- Use SHAP values as part of the RL state vector for a future mitigation agent.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import shap

from app.inference import registry
from app.schemas import FeatureExplanation

# Cached explainer — built once on first call to avoid repeated initialisation
_explainer: Optional[shap.TreeExplainer] = None


def _get_explainer() -> shap.TreeExplainer:
    global _explainer
    if _explainer is None:
        if not registry.is_loaded:
            raise RuntimeError(
                "Models must be loaded before building the SHAP explainer. "
                "Call registry.load() at startup."
            )
        _explainer = shap.TreeExplainer(registry.multiclass_model)
    return _explainer


def get_predicted_class_index(attack_type: str) -> int:
    """
    Resolve an attack type string back to its label-encoder integer index.

    Parameters
    ----------
    attack_type : str
        The class name returned by the multiclass model (e.g. "DDoS").

    Returns
    -------
    int
        Index into label_encoder.classes_.
    """
    classes = list(registry.label_encoder.classes_)
    if attack_type not in classes:
        raise ValueError(
            f"Attack type '{attack_type}' not found in label encoder. "
            f"Known classes: {classes}"
        )
    return classes.index(attack_type)


def explain_prediction(
    features: Dict[str, float],
    predicted_class_index: int,
    top_n: int = 10,
) -> List[FeatureExplanation]:
    """
    Compute SHAP values for the predicted attack class and return the top-N
    features ranked by absolute contribution.

    Parameters
    ----------
    features : Dict[str, float]
        Raw feature dict (before any preprocessing).
    predicted_class_index : int
        Index of the predicted class (from get_predicted_class_index).
    top_n : int
        Number of top features to return (default: 10).

    Returns
    -------
    List[FeatureExplanation]
        Sorted by |SHAP value| descending.
    """
    explainer = _get_explainer()

    # Apply the same preprocessing the multiclass pipeline uses
    X = pd.DataFrame([features])
    X_processed = registry.multiclass_scaler.transform(
        registry.multiclass_imputer.transform(X)
    )

    # shap_values shape depends on the SHAP version:
    #   - Older (< 0.41): list of (n_samples, n_features) arrays, one per class
    #   - Newer (≥ 0.41): (n_samples, n_features, n_classes) ndarray
    shap_values = explainer.shap_values(X_processed)

    if isinstance(shap_values, list):
        # Legacy format: list[n_classes] of (n_samples, n_features)
        class_shap = np.array(shap_values[predicted_class_index])[0]
    else:
        # Modern format: (n_samples, n_features, n_classes)
        class_shap = shap_values[0, :, predicted_class_index]

    feature_names = list(features.keys())
    ranked = sorted(
        zip(feature_names, class_shap.tolist()),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )

    return [
        FeatureExplanation(
            feature=name,
            shap_value=round(value, 6),
            direction="increases_risk" if value > 0 else "decreases_risk",
        )
        for name, value in ranked[:top_n]
    ]
