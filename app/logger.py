"""
Structured JSON audit logger.

Every prediction event is written as a single JSON line to logs/predictions.log,
providing a full reproducible audit trail for PhD analysis.

Log entry fields
----------------
timestamp          ISO-8601 UTC timestamp
source_ip          Source IP from the request
binary_result      "Benign" or "Attack"
binary_probability P(Attack) from Stage 1
attack_type        Predicted class (None if Benign)
confidence         Softmax max-probability (None if Benign)
top_features       List of {feature, shap_value, direction} dicts (None if Benign)
agent_decision     Decision label from the agentic layer
mitigation_action  Action key (e.g. "block_ip", "escalate_to_analyst")
mitigation_target  IP address the mitigation targets
latency_ms         End-to-end inference latency
input_features     Full feature vector (for reproducibility and offline analysis)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "predictions.log"


def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_structured_logger(name: str = "agentic_ids") -> logging.Logger:
    """
    Return a logger that writes:
      - Human-readable lines to stdout  (INFO level)
      - Raw JSON lines to predictions.log  (DEBUG level, one JSON object per line)

    Handlers are registered only once to prevent duplicate output on hot-reloads.
    """
    _ensure_log_dir()

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger  # Already configured — avoid duplicate handlers

    # ── Console handler ────────────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)-8s — %(message)s", datefmt="%H:%M:%S"
        )
    )

    # ── File handler (raw JSON lines) ─────────────────────────────────────────
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def log_prediction_event(
    logger: logging.Logger,
    *,
    source_ip: Optional[str],
    input_features: Dict[str, float],
    binary_result: str,
    binary_probability: float,
    attack_type: Optional[str],
    confidence: Optional[float],
    top_features: Optional[List[Dict[str, Any]]],
    agent_decision: Optional[str],
    mitigation_action: Optional[str],
    mitigation_target: Optional[str],
    latency_ms: float,
) -> None:
    """Write one structured JSON audit entry to the log file."""
    entry: Dict[str, Any] = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "source_ip": source_ip,
        "binary_result": binary_result,
        "binary_probability": round(binary_probability, 6),
        "attack_type": attack_type,
        "confidence": round(confidence, 6) if confidence is not None else None,
        "top_features": top_features,
        "agent_decision": agent_decision,
        "mitigation_action": mitigation_action,
        "mitigation_target": mitigation_target,
        "latency_ms": round(latency_ms, 3),
        "input_features": input_features,
    }

    # Write JSON to file
    logger.debug(json.dumps(entry, ensure_ascii=False))

    # Write human-readable summary to console
    conf_str = f"{confidence:.4f}" if confidence is not None else "N/A"
    logger.info(
        f"[PREDICTION] binary={binary_result} | attack={attack_type} | "
        f"confidence={conf_str} | decision={agent_decision} | latency={latency_ms:.1f}ms"
    )
