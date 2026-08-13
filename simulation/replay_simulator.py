"""
PPO replay simulator.

Loads Data.csv and Label.csv from the project root, replays each traffic sample
through the running PPO FastAPI /predict endpoint, records per-sample results,
and saves them to simulation/results/ppo_simulation_results.csv.

Usage
-----
1. Start the FastAPI server:
       C:\\Python312\\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000

2. Place Data.csv and Label.csv in the project root, then run:
       C:\\Python312\\python.exe -m simulation.replay_simulator

   Configuration via environment variables:
       DATA_CSV     — path to feature CSV  (default: Data.csv)
       LABEL_CSV    — path to label CSV    (default: Label.csv)
       API_URL      — FastAPI base URL     (default: http://localhost:8000)
       MAX_SAMPLES  — rows to replay; 0 = all rows (default: 1 for debug)
       SOURCE_IP    — synthetic source IP  (default: 192.168.1.100)

Output
------
simulation/results/ppo_simulation_results.csv
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests

from simulation.metrics import compute_metrics, print_metrics
from simulation.scenarios import DISRUPTIVE_ACTIONS, IDEAL_ACTION, LABEL_TO_ATTACK

# ── Action name normalisation ──────────────────────────────────────────────────
# The API's mitigation.action field may return short names (e.g. "allow") that
# differ from the canonical names used in IDEAL_ACTION ("allow_traffic").
# This mapping converts every known variant to its canonical form.
_ACTION_NORM: dict[str, str] = {
    # short  → canonical
    "allow":     "allow_traffic",
    "block":     "block_ip",
    "blacklist": "blacklist_ip_temporary",
    "isolate":   "isolate_host",
    "monitor":   "increase_monitoring",
    "escalate":  "escalate_to_analyst",
    # canonical names pass through unchanged
    "allow_traffic":          "allow_traffic",
    "block_ip":               "block_ip",
    "blacklist_ip_temporary": "blacklist_ip_temporary",
    "isolate_host":           "isolate_host",
    "increase_monitoring":    "increase_monitoring",
    "escalate_to_analyst":    "escalate_to_analyst",
}


def _normalize_action(raw: str) -> str:
    """Return the canonical action name for *raw*, or *raw* unchanged if unknown."""
    return _ACTION_NORM.get(raw.strip().lower(), raw.strip().lower())

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_CSV    = os.environ.get("DATA_CSV",    str(PROJECT_ROOT / "Data.csv"))
LABEL_CSV   = os.environ.get("LABEL_CSV",   str(PROJECT_ROOT / "Label.csv"))
API_URL     = os.environ.get("API_URL",     "http://localhost:8000")
# Default 1 so the first run is a single-sample debug probe.
# Once the single sample succeeds, set MAX_SAMPLES=100 (or 0 for all).
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "1"))
SOURCE_IP   = os.environ.get("SOURCE_IP",   "192.168.1.100")

PREDICT_URL = f"{API_URL}/predict"
RESULTS_DIR = PROJECT_ROOT / "simulation" / "results"
RESULTS_CSV = RESULTS_DIR / "ppo_simulation_results.csv"

RESULT_COLUMNS = [
    "sample_index",
    "true_label",
    "binary_predicted",
    "predicted_attack_type",
    "confidence",
    "ppo_action",          # raw PPO action BEFORE governance (for research comparison)
    "final_action",        # governed action AFTER safety layer (what was executed)
    "action_id",
    "policy_type",
    "ideal_action",
    "ppo_action_match",    # 1 if ppo_action == ideal_action
    "final_action_match",  # 1 if final_action == ideal_action
    "governance_applied",  # 1 if governance changed the PPO action
    "governance_reason",   # textual reason from the governance layer
    "latency_ms",
    "false_positive",
    "false_negative",
    "false_blocking",      # computed using final_action (what was actually executed)
    "false_allow",         # computed using final_action
    "service_disruption_score",  # 1 if final_action is disruptive when ideal is allow
]


def _load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate Data.csv and Label.csv."""
    if not Path(DATA_CSV).exists():
        raise FileNotFoundError(
            f"Data.csv not found at '{DATA_CSV}'. "
            "Place the feature CSV in the project root and re-run."
        )
    if not Path(LABEL_CSV).exists():
        raise FileNotFoundError(
            f"Label.csv not found at '{LABEL_CSV}'. "
            "Place the label CSV in the project root and re-run."
        )

    data = pd.read_csv(DATA_CSV)
    labels_raw = pd.read_csv(LABEL_CSV)

    if "Label" in labels_raw.columns:
        labels = labels_raw["Label"]
    else:
        labels = labels_raw.iloc[:, 0]

    if len(data) != len(labels):
        raise ValueError(
            f"Row count mismatch: Data.csv has {len(data)} rows, "
            f"Label.csv has {len(labels)} rows."
        )

    return data, labels


def _sanitize_features(raw: dict) -> dict[str, float]:
    """
    Convert a raw pandas row dict to a JSON-safe feature dict.

    Rules applied in order:
      1. NaN  → 0.0
      2. +inf → 0.0  (Python json cannot serialise inf)
      3. -inf → 0.0
      4. All values cast to Python float
    """
    result = {}
    for k, v in raw.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 0.0
        if math.isnan(f) or math.isinf(f):
            f = 0.0
        result[k] = f
    return result


def _send_sample(
    features: dict[str, float],
    *,
    debug: bool = False,
) -> dict:
    """
    POST a single sample to /predict.

    Parameters
    ----------
    features : dict
        Sanitised feature dict.
    debug : bool
        When True, print the full JSON payload before sending and print
        the full response body on any error.

    Returns
    -------
    Parsed JSON response dict.

    Raises
    ------
    requests.exceptions.HTTPError
        Always includes the full server response body in the printed output
        before re-raising so callers can decide whether to continue or abort.
    """
    payload = {"source_ip": SOURCE_IP, "features": features}

    if debug:
        print("\n[DEBUG] Payload being sent to /predict:")
        print(json.dumps(payload, indent=2)[:3000])  # cap at 3000 chars for readability
        print(f"[DEBUG] Feature count: {len(features)}")
        print(f"[DEBUG] Sample feature names (first 10): {list(features.keys())[:10]}")

    try:
        response = requests.post(PREDICT_URL, json=payload, timeout=60)
    except requests.exceptions.ConnectionError:
        print(
            f"\n[Simulator] FATAL: Cannot connect to {PREDICT_URL}. "
            "Ensure the FastAPI server is running."
        )
        sys.exit(1)
    except requests.exceptions.Timeout:
        raise RuntimeError(f"Request timed out after 60 s for {PREDICT_URL}")

    if not response.ok:
        print(
            f"\n[DEBUG] HTTP {response.status_code} error from server.\n"
            f"[DEBUG] Response body:\n{response.text}\n"
        )
        response.raise_for_status()  # re-raise as HTTPError

    if debug:
        print(f"\n[DEBUG] Response ({response.status_code}):")
        print(json.dumps(response.json(), indent=2))

    return response.json()


def _classify_result(
    true_label: str,
    binary_predicted: str,
    ppo_action: str,
    final_action: str,
    ideal_action: str,
) -> dict[str, bool]:
    """
    Compute per-sample binary outcome flags.

    Binary classification errors use binary_predicted.
    Action-level errors use final_action (the governed action that was executed),
    so the metrics reflect real-world impact after governance.
    ppo_action_match and final_action_match are separate so PPO-only vs
    governed performance can be compared in simulation.
    """
    # Binary classification errors
    is_fp = true_label == "Benign" and binary_predicted == "Attack"
    is_fn = true_label != "Benign" and binary_predicted == "Benign"
    # Action-level flags — evaluated against the GOVERNED (final) action
    is_false_blocking = (
        true_label == "Benign" and final_action in DISRUPTIVE_ACTIONS
    )
    is_false_allow = true_label != "Benign" and final_action == "allow_traffic"
    is_disruption = (
        ideal_action == "allow_traffic" and final_action in DISRUPTIVE_ACTIONS
    )
    return {
        "is_false_positive":  is_fp,
        "is_false_negative":  is_fn,
        "is_false_blocking":  is_false_blocking,
        "is_false_allow":     is_false_allow,
        "is_disruption":      is_disruption,
    }


def run_simulation() -> None:
    """Main simulation loop."""
    print(f"[Simulator] Loading data from '{DATA_CSV}' and '{LABEL_CSV}' ...")
    data, labels = _load_data()

    total_rows = len(data)
    limit = MAX_SAMPLES if MAX_SAMPLES > 0 else total_rows
    limit = min(limit, total_rows)

    print(f"[Simulator] {total_rows} samples available. Replaying {limit} sample(s).")
    print(f"[Simulator] Endpoint: {PREDICT_URL}")
    print(f"[Simulator] Results:  {RESULTS_CSV}")
    if limit == 1:
        print("[Simulator] Running in SINGLE-SAMPLE DEBUG mode.")
        print(
            "[Simulator] To run more samples set environment variable "
            "MAX_SAMPLES=100 (or 0 for all)."
        )

    # Print column names from Data.csv for quick schema check
    print(f"\n[DEBUG] Data.csv columns ({len(data.columns)}):")
    print(f"  {list(data.columns)[:15]} {'...' if len(data.columns) > 15 else ''}")
    print(f"[DEBUG] Data.csv shape: {data.shape}")
    print(f"[DEBUG] Label distribution (first {min(limit,20)} rows):")
    sample_labels = [
        LABEL_TO_ATTACK.get(int(labels.iloc[i]), f"Unknown({int(labels.iloc[i])})")
        for i in range(min(limit, 20))
    ]
    print(f"  {sample_labels}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    errors = 0

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()

        for idx in range(limit):
            raw_label = int(labels.iloc[idx])
            true_label = LABEL_TO_ATTACK.get(raw_label, f"Unknown({raw_label})")
            ideal_action = IDEAL_ACTION.get(true_label, "escalate_to_analyst")

            raw_features = data.iloc[idx].to_dict()
            features = _sanitize_features(raw_features)

            # Debug mode: show full payload and response for the first sample,
            # and for every sample when limit == 1.
            is_debug_sample = (idx == 0) or (limit == 1)

            t0 = time.perf_counter()
            try:
                resp = _send_sample(features, debug=is_debug_sample)
                latency_ms = (time.perf_counter() - t0) * 1000

                binary_predicted      = resp.get("binary_result", "Unknown")
                predicted_attack_type = resp.get("attack_type") or "Benign"
                confidence            = resp.get("confidence") or 0.0

                # Raw PPO action (before governance) — for research comparison
                raw_ppo_action = resp.get("ppo_action") or ""
                if raw_ppo_action:
                    ppo_action = _normalize_action(raw_ppo_action)
                else:
                    # Fallback: derive from mitigation.action (pre-governance API)
                    mitigation_obj = resp.get("mitigation") or {}
                    ppo_action = _normalize_action(
                        mitigation_obj.get("action", "unknown")
                    )

                # Governed (final) action — what was actually executed
                raw_final_action = resp.get("final_action") or ""
                if raw_final_action:
                    final_action = _normalize_action(raw_final_action)
                else:
                    final_action = ppo_action  # no governance in response; treat as same

                # Governance metadata from the safety_governance dict
                gov_dict         = resp.get("safety_governance") or {}
                governance_applied = int(bool(gov_dict.get("governance_applied", False)))
                governance_reason  = gov_dict.get("reason", "")

                action_id   = resp.get("action_id")
                policy_type = resp.get("policy_type", "unknown")

            except requests.exceptions.HTTPError as exc:
                # Server returned a non-2xx status — body already printed above
                errors += 1
                latency_ms            = (time.perf_counter() - t0) * 1000
                binary_predicted      = "Error"
                predicted_attack_type = "Error"
                confidence            = 0.0
                ppo_action            = "escalate_to_analyst"
                final_action          = "escalate_to_analyst"
                governance_applied    = 0
                governance_reason     = "Request error"
                action_id             = 5
                policy_type           = "ppo_fallback"
                print(
                    f"[Simulator] Sample {idx}: HTTP error — {exc}. "
                    "See [DEBUG] response body above for details."
                )
                if limit == 1:
                    # Abort on the debug probe so the user can fix the root cause
                    print("\n[Simulator] Aborting — fix the server error and retry.")
                    sys.exit(1)

            except Exception as exc:
                errors += 1
                latency_ms            = (time.perf_counter() - t0) * 1000
                binary_predicted      = "Error"
                predicted_attack_type = "Error"
                confidence            = 0.0
                ppo_action            = "escalate_to_analyst"
                final_action          = "escalate_to_analyst"
                governance_applied    = 0
                governance_reason     = "Client-side error"
                action_id             = 5
                policy_type           = "ppo_fallback"
                print(f"[Simulator] Sample {idx}: client-side error — {exc}")
                if limit == 1:
                    import traceback
                    traceback.print_exc()
                    print("\n[Simulator] Aborting — fix the error above and retry.")
                    sys.exit(1)

            flags = _classify_result(
                true_label, binary_predicted, ppo_action, final_action, ideal_action
            )

            ppo_match   = int(ppo_action   == ideal_action)
            final_match = int(final_action == ideal_action)

            row = {
                "sample_index":          idx,
                "true_label":            true_label,
                "binary_predicted":      binary_predicted,
                "predicted_attack_type": predicted_attack_type,
                "confidence":            round(confidence, 6),
                "ppo_action":            ppo_action,
                "final_action":          final_action,
                "action_id":             action_id,
                "policy_type":           policy_type,
                "ideal_action":          ideal_action,
                "ppo_action_match":      ppo_match,
                "final_action_match":    final_match,
                "governance_applied":    governance_applied,
                "governance_reason":     governance_reason,
                "latency_ms":            round(latency_ms, 3),
                "false_positive":        int(flags["is_false_positive"]),
                "false_negative":        int(flags["is_false_negative"]),
                "false_blocking":        int(flags["is_false_blocking"]),
                "false_allow":           int(flags["is_false_allow"]),
                "service_disruption_score": int(flags["is_disruption"]),
            }
            writer.writerow(row)
            all_results.append({**row, **flags})

            if (idx + 1) % 100 == 0 or (idx + 1) == limit:
                gov_marker = "[GOV]" if governance_applied else "     "
                print(
                    f"  [{idx + 1:>6}/{limit}] true={true_label:<15} "
                    f"pred={binary_predicted:<7} "
                    f"ppo={ppo_action:<25} final={final_action:<25} "
                    f"{gov_marker} latency={latency_ms:.1f}ms"
                )

    print(f"\n[Simulator] Done. {limit} sample(s) replayed. {errors} error(s).")
    print(f"[Simulator] Results saved to '{RESULTS_CSV}'")

    if errors == 0:
        print("[Simulator] All samples succeeded.")
        if limit == 1:
            print(
                "\n[Simulator] Single-sample probe PASSED. "
                "To run the full simulation set MAX_SAMPLES=100 and re-run:\n"
                "    $env:MAX_SAMPLES=100\n"
                "    C:\\Python312\\python.exe -m simulation.replay_simulator"
            )
    else:
        print(f"[Simulator] {errors}/{limit} sample(s) failed.")

    # ── First-20 sample comparison table (PPO vs Governed vs Ideal) ──────────
    table_rows = all_results[:20]
    if table_rows:
        # Column widths: Idx | true_label | predicted_attack_type | confidence | ppo_action | final_action | ideal_action | GOV | MATCH | governance_reason
        col_w = [4, 16, 20, 10, 22, 22, 22, 4, 5, 40]
        header = (
            f"{'Idx':<{col_w[0]}}  "
            f"{'true_label':<{col_w[1]}}  "
            f"{'predicted_attack_type':<{col_w[2]}}  "
            f"{'confidence':<{col_w[3]}}  "
            f"{'ppo_action':<{col_w[4]}}  "
            f"{'final_action':<{col_w[5]}}  "
            f"{'ideal_action':<{col_w[6]}}  "
            f"{'GOV':<{col_w[7]}}  "
            f"{'MATCH':<{col_w[8]}}  "
            f"{'governance_reason':<{col_w[9]}}"
        )
        sep = "-" * len(header)
        print(f"\n{'=' * len(header)}")
        print("  FIRST-20 SAMPLE: PPO vs GOVERNED vs IDEAL ACTION COMPARISON")
        print(f"{'=' * len(header)}")
        print(header)
        print(sep)
        for r in table_rows:
            gov_flag    = "YES" if r["governance_applied"] else "NO"
            final_match = "YES" if r["final_action"] == r["ideal_action"] else "NO"
            reason_text = (r.get("governance_reason") or "")[: col_w[9] - 1]
            print(
                f"{r['sample_index']:<{col_w[0]}}  "
                f"{r['true_label']:<{col_w[1]}}  "
                f"{r['predicted_attack_type']:<{col_w[2]}}  "
                f"{r['confidence']:<{col_w[3]}}  "
                f"{r['ppo_action']:<{col_w[4]}}  "
                f"{r['final_action']:<{col_w[5]}}  "
                f"{r['ideal_action']:<{col_w[6]}}  "
                f"{gov_flag:<{col_w[7]}}  "
                f"{final_match:<{col_w[8]}}  "
                f"{reason_text:<{col_w[9]}}"
            )
        print(sep)
        ppo_matched   = sum(1 for r in table_rows if r["ppo_action"]   == r["ideal_action"])
        final_matched = sum(1 for r in table_rows if r["final_action"] == r["ideal_action"])
        gov_count     = sum(1 for r in table_rows if r["governance_applied"])
        print(f"  PPO action match  : {ppo_matched}/{len(table_rows)} of first-20 samples")
        print(f"  Governed match    : {final_matched}/{len(table_rows)} of first-20 samples")
        print(f"  Governance applied: {gov_count}/{len(table_rows)} of first-20 samples")
        print(f"{'=' * len(header)}\n")

    metrics = compute_metrics(all_results)
    if metrics:
        print_metrics(metrics)


if __name__ == "__main__":
    run_simulation()

