"""
PPO-based agentic decision layer.

Replaces the rule-based decision table with a trained Stable-Baselines3 PPO
policy that selects a mitigation action given a 21-dimensional state vector.

State vector layout (21 values)
---------------------------------
  [0:10]  One-hot encoding of attack_type using label_encoder_rl (10 classes)
  [10]    Confidence score from the multiclass XGBoost stage (float)
  [11:21] Top-10 SHAP values from the explainability module (10 floats)

Action mapping
--------------
  0  →  allow_traffic
  1  →  increase_monitoring
  2  →  blacklist_ip_temporary
  3  →  block_ip
  4  →  isolate_host
  5  →  escalate_to_analyst

Fallback
--------
If the PPO prediction raises any exception (e.g. model file absent, shape
mismatch), the agent returns escalate_to_analyst with policy_type set to
"ppo_fallback" so the API continues to serve safe responses.

Extension notes
---------------
- The PPO model is loaded once at module import time (shared across all
  requests).  This avoids repeated disk I/O per request.
- To swap the policy, replace the .zip path and retrain with the same
  observation-space dimensionality.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np

from app import mitigation
from app.safety_governance import apply_safety_governance
from app.schemas import FeatureExplanation, MitigationResult

_logger = logging.getLogger("agentic_ids.agent")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# ── PPO action → mitigation function / label ───────────────────────────────────
ACTION_MAP = {
    0: ("allow_traffic",            mitigation.allow_traffic),
    1: ("increase_monitoring",      mitigation.increase_monitoring),
    2: ("blacklist_ip_temporary",   mitigation.blacklist_ip_temporary),
    3: ("block_ip",                 mitigation.block_ip),
    4: ("isolate_host",             mitigation.isolate_host),
    5: ("escalate_to_analyst",      mitigation.escalate_to_analyst),
}

STATE_DIM = 21          # 10 one-hot + 1 confidence + 10 SHAP
NUM_ATTACK_CLASSES = 10 # must match training observation space


# ── Model loading ──────────────────────────────────────────────────────────────

def _load_ppo():
    """
    Load the PPO policy from the Stable-Baselines3 zip file.

    Returns None (with a logged warning) if the file is missing so the API
    can still start and serve safe fallback responses.
    """
    try:
        from stable_baselines3 import PPO  # imported here to keep startup fast
        zip_path = MODELS_DIR / "ppo_mitigation_policy_balanced_v2.zip"
        if not zip_path.exists():
            _logger.warning(
                f"PPO model not found at '{zip_path}'. "
                "Agent will use safe fallback (escalate_to_analyst) for every request."
            )
            return None
        model = PPO.load(str(zip_path))
        _logger.info(f"PPO policy loaded from '{zip_path}'.")
        return model
    except Exception as exc:
        _logger.error(f"Failed to load PPO model: {exc}. Fallback will be used.")
        return None


def _load_label_encoder_rl():
    """Load the RL label encoder for attack-type one-hot construction."""
    try:
        enc_path = MODELS_DIR / "label_encoder_rl.pkl"
        if not enc_path.exists():
            _logger.warning(
                f"label_encoder_rl.pkl not found at '{enc_path}'. "
                "One-hot encoding will fall back to a zero vector."
            )
            return None
        enc = joblib.load(enc_path)
        _logger.info(f"RL label encoder loaded. Classes: {list(enc.classes_)}")
        return enc
    except Exception as exc:
        _logger.error(f"Failed to load label_encoder_rl: {exc}.")
        return None


# Module-level singletons — loaded once when the module is first imported
_ppo_model = _load_ppo()
_label_encoder_rl = _load_label_encoder_rl()


# ── State vector construction ──────────────────────────────────────────────────

def _build_state(
    attack_type: Optional[str],
    confidence: Optional[float],
    top_features: Optional[List[FeatureExplanation]],
) -> np.ndarray:
    """
    Build the 21-dimensional observation vector for the PPO policy.

    Parameters
    ----------
    attack_type : str | None
        Predicted attack class name (e.g. "DDoS").  None → zero vector.
    confidence : float | None
        Softmax max-probability from the multiclass stage.  None → 0.0.
    top_features : list[FeatureExplanation] | None
        Up to 10 SHAP feature contributions.  None / short list → zero-padded.

    Returns
    -------
    np.ndarray, shape (21,), dtype float32
    """
    # ── One-hot attack type (10 values) ───────────────────────────────────────
    one_hot = np.zeros(NUM_ATTACK_CLASSES, dtype=np.float32)
    if attack_type is not None and _label_encoder_rl is not None:
        try:
            classes = list(_label_encoder_rl.classes_)
            if attack_type in classes:
                one_hot[classes.index(attack_type)] = 1.0
            else:
                _logger.debug(
                    f"Attack type '{attack_type}' not in RL label encoder classes {classes}. "
                    "Using zero vector for one-hot."
                )
        except Exception as exc:
            _logger.debug(f"One-hot encoding error: {exc}. Using zero vector.")

    # ── Confidence (1 value) ──────────────────────────────────────────────────
    conf_val = np.float32(confidence if confidence is not None else 0.0)

    # ── SHAP values (10 values, zero-padded) ──────────────────────────────────
    shap_vals = np.zeros(10, dtype=np.float32)
    if top_features:
        for i, feat in enumerate(top_features[:10]):
            shap_vals[i] = np.float32(feat.shap_value)

    # Layout: one_hot (10) | confidence (1) | shap (10) = 21
    state = np.concatenate([one_hot, [conf_val], shap_vals]).astype(np.float32)
    assert state.shape == (STATE_DIM,), f"State dimension mismatch: {state.shape}"
    return state


# ── Agent decision dataclass ───────────────────────────────────────────────────

@dataclass
class AgentDecision:
    """Output of the PPO agentic decision layer (includes governance)."""

    decision: str               # Human-readable label for the API response
    action_key: str             # Raw PPO action name BEFORE governance
    action_id: int              # Raw PPO action integer (0–5)
    policy_type: str            # "ppo" or "ppo_fallback"
    reasoning: str              # Explanation string
    state_vector_length: int    # Always 21 when PPO runs; 0 on fallback
    mitigation_result: MitigationResult
    # ── Safety governance fields ───────────────────────────────────────────────
    ppo_action_key: str         # Raw PPO action (same as action_key; kept for clarity)
    final_action_key: str       # Governed action that was actually executed
    governance_result: dict     # Full governance dict returned by apply_safety_governance()


# ── Core decision function ─────────────────────────────────────────────────────

def decide(
    *,
    binary_result: str,
    attack_type: Optional[str],
    confidence: Optional[float],
    source_ip: Optional[str],
    top_features: Optional[List[FeatureExplanation]],
) -> AgentDecision:
    """
    Select a mitigation action using the trained PPO policy.

    For Benign traffic the function returns allow_traffic immediately without
    querying the PPO model (benign flows have no meaningful attack_type state).

    If the PPO call fails for any reason, escalate_to_analyst is returned
    with policy_type="ppo_fallback".

    Parameters
    ----------
    binary_result : str
        "Benign" or "Attack" from Stage 1.
    attack_type : str | None
        Predicted attack class from Stage 2; None when Benign.
    confidence : float | None
        Softmax max-probability; None when Benign.
    source_ip : str | None
        Source IP from the request — used as the mitigation target.
    top_features : list[FeatureExplanation] | None
        Top-10 SHAP contributions; None when Benign or SHAP failed.

    Returns
    -------
    AgentDecision
    """
    # Fast path: Benign — skip PPO and allow immediately.
    # Governance Rule A still runs to catch any edge case where a prior stage
    # returns an unexpected action for benign traffic (defensive programming).
    if binary_result == "Benign" or attack_type is None:
        benign_gov = apply_safety_governance(
            attack_type="Benign",
            ppo_action="allow_traffic",
            confidence=0.0,
            binary_result="Benign",
            source_ip=source_ip,
        )
        return AgentDecision(
            decision="Allow traffic — Benign",
            action_key="allow_traffic",
            action_id=0,
            policy_type="ppo",
            reasoning="Binary classifier predicted Benign. No attack indicators detected.",
            state_vector_length=0,
            mitigation_result=mitigation.allow_traffic(source_ip),
            ppo_action_key="allow_traffic",
            final_action_key="allow_traffic",
            governance_result=benign_gov,
        )

    # ── Build state vector ────────────────────────────────────────────────────
    state = _build_state(attack_type, confidence, top_features)

    # ── PPO prediction ────────────────────────────────────────────────────────
    if _ppo_model is not None:
        try:
            action_array, _ = _ppo_model.predict(
                state.reshape(1, -1), deterministic=True
            )
            action_id = int(action_array[0])

            if action_id not in ACTION_MAP:
                raise ValueError(f"PPO returned unknown action id {action_id}")

            action_name, _ = ACTION_MAP[action_id]

            # ── Safety Governance Layer ────────────────────────────────────
            # Evaluate the raw PPO action and apply proportionality rules.
            # The governed action (not the raw PPO action) is what gets executed.
            gov_result = apply_safety_governance(
                attack_type=attack_type,
                ppo_action=action_name,
                confidence=confidence if confidence is not None else 0.0,
                binary_result=binary_result,
                source_ip=source_ip,
            )
            final_action_name = gov_result["governed_action"]

            # Look up the mitigation function for the GOVERNED action.
            # Fallback to escalate_to_analyst if the name is not in ACTION_MAP
            # (should never happen given canonical names, but defensive).
            final_action_fn = None
            for _, (aname, afn) in ACTION_MAP.items():
                if aname == final_action_name:
                    final_action_fn = afn
                    break
            if final_action_fn is None:
                _logger.error(
                    f"Governance returned unknown action '{final_action_name}'. "
                    "Falling back to escalate_to_analyst."
                )
                final_action_fn = mitigation.escalate_to_analyst
                final_action_name = "escalate_to_analyst"

            mitigation_result = final_action_fn(source_ip)

            reasoning = (
                f"PPO policy selected action {action_id} ({action_name}) "
                f"for attack_type='{attack_type}', confidence={confidence:.4f}. "
                f"State vector length: {STATE_DIM}. "
                f"Governance: governed_action='{final_action_name}', "
                f"applied={gov_result['governance_applied']}."
            )
            _logger.info(
                f"[PPO] attack={attack_type} | conf={confidence:.4f} | "
                f"action_id={action_id} | ppo_action={action_name} | "
                f"final_action={final_action_name} | "
                f"governance_applied={gov_result['governance_applied']}"
            )
            return AgentDecision(
                decision=f"{final_action_name} — {attack_type} detected",
                action_key=action_name,
                action_id=action_id,
                policy_type="ppo",
                reasoning=reasoning,
                state_vector_length=STATE_DIM,
                mitigation_result=mitigation_result,
                ppo_action_key=action_name,
                final_action_key=final_action_name,
                governance_result=gov_result,
            )

        except Exception as exc:
            _logger.error(
                f"PPO prediction failed for attack_type='{attack_type}': {exc}. "
                "Falling back to escalate_to_analyst."
            )

    # ── Safe fallback ─────────────────────────────────────────────────────────
    fallback_reason = (
        f"PPO model unavailable or prediction failed for attack_type='{attack_type}'. "
        "Defaulting to escalate_to_analyst for human review."
    )
    fallback_gov = {
        "original_action":         "escalate_to_analyst",
        "governed_action":         "escalate_to_analyst",
        "governance_applied":      False,
        "reason":                  fallback_reason,
        "severity_level":          "review",
        "requires_human_approval": True,
        "rollback_available":      False,
    }
    return AgentDecision(
        decision="Escalate to analyst — PPO fallback",
        action_key="escalate_to_analyst",
        action_id=5,
        policy_type="ppo_fallback",
        reasoning=fallback_reason,
        state_vector_length=0,
        mitigation_result=mitigation.escalate_to_analyst(
            source_ip, reason=fallback_reason
        ),
        ppo_action_key="escalate_to_analyst",
        final_action_key="escalate_to_analyst",
        governance_result=fallback_gov,
    )
