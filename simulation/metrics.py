"""
Evaluation metrics for the PPO replay simulation.

All functions operate on a list of result dicts produced by replay_simulator.py.
Each dict must contain at minimum:
    true_label, ppo_action, ideal_action, binary_predicted

Metrics computed
----------------
- false_positive_rate      : Benign flows incorrectly predicted as Attack
- false_negative_rate      : Attack flows incorrectly predicted as Benign
- false_blocking_rate      : Benign flows that received a disruptive action
- false_allow_rate         : Attack flows that received allow_traffic
- service_disruption_score : Proportion of ALL flows that received a disruptive
                              action when the ideal action was allow_traffic
"""
from __future__ import annotations

from typing import Any

from simulation.scenarios import DISRUPTIVE_ACTIONS


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """
    Compute evaluation metrics from the simulation result records.

    Parameters
    ----------
    results : list[dict]
        List of per-sample result dicts from replay_simulator.py.

    Returns
    -------
    dict mapping metric name → float value (proportions in [0, 1]).
    """
    if not results:
        return {}

    total = len(results)
    benign_total = sum(1 for r in results if r["true_label"] == "Benign")
    attack_total = total - benign_total

    # ── Binary classification errors ──────────────────────────────────────────
    false_positives = sum(
        1 for r in results
        if r["true_label"] == "Benign" and r["binary_predicted"] == "Attack"
    )
    false_negatives = sum(
        1 for r in results
        if r["true_label"] != "Benign" and r["binary_predicted"] == "Benign"
    )

    fpr = false_positives / benign_total if benign_total > 0 else 0.0
    fnr = false_negatives / attack_total if attack_total > 0 else 0.0

    # ── Action-level errors ───────────────────────────────────────────────────
    # False blocking: benign flow that received a disruptive action.
    # Evaluated against final_action (governed action) — what was actually executed.
    false_blocking = sum(
        1 for r in results
        if r["true_label"] == "Benign" and r.get("final_action", r["ppo_action"]) in DISRUPTIVE_ACTIONS
    )
    # False allow: attack flow that received allow_traffic.
    # Evaluated against final_action — what was actually executed.
    false_allow = sum(
        1 for r in results
        if r["true_label"] != "Benign" and r.get("final_action", r["ppo_action"]) == "allow_traffic"
    )

    false_blocking_rate = false_blocking / benign_total if benign_total > 0 else 0.0
    false_allow_rate = false_allow / attack_total if attack_total > 0 else 0.0

    # ── Service disruption score ──────────────────────────────────────────────
    # Disruptive action applied when ideal was allow_traffic (unnecessary disruption).
    # Evaluated against final_action — what was actually executed.
    unnecessary_disruptions = sum(
        1 for r in results
        if r["ideal_action"] == "allow_traffic"
        and r.get("final_action", r["ppo_action"]) in DISRUPTIVE_ACTIONS
    )
    service_disruption_score = unnecessary_disruptions / total

    # ── Action accuracy: PPO-only vs Governed ─────────────────────────────────
    # PPO-only accuracy: raw PPO action vs ideal (no governance applied)
    ppo_action_correct = sum(
        1 for r in results if r["ppo_action"] == r["ideal_action"]
    )
    ppo_action_accuracy = ppo_action_correct / total

    # Governed accuracy: final governed action vs ideal
    # This is the primary metric after the safety governance layer is applied.
    final_action_correct = sum(
        1 for r in results if r["final_action"] == r["ideal_action"]
    )
    final_action_accuracy = final_action_correct / total

    # ── Governance application statistics ─────────────────────────────────────
    governance_applied_count = sum(
        1 for r in results if r.get("governance_applied", 0)
    )
    governance_applied_rate = governance_applied_count / total

    return {
        "total_samples":             total,
        "benign_samples":            benign_total,
        "attack_samples":            attack_total,
        "false_positives":           false_positives,
        "false_negatives":           false_negatives,
        "false_positive_rate":       round(fpr, 6),
        "false_negative_rate":       round(fnr, 6),
        "false_blocking_rate":       round(false_blocking_rate, 6),
        "false_allow_rate":          round(false_allow_rate, 6),
        "service_disruption_score":  round(service_disruption_score, 6),
        # Dual accuracy metrics for research comparison
        "ppo_action_accuracy":       round(ppo_action_accuracy, 6),
        "governed_action_accuracy":  round(final_action_accuracy, 6),
        # Governance statistics
        "governance_applied_count":  governance_applied_count,
        "governance_applied_rate":   round(governance_applied_rate, 6),
    }


def print_metrics(metrics: dict[str, float]) -> None:
    """
    Pretty-print the simulation metrics to stdout.

    Shows both PPO-only and Governed action accuracy so the research
    contribution of the safety governance layer is clearly quantified.
    """
    print("\n" + "=" * 60)
    print("  PPO + SAFETY GOVERNANCE — SIMULATION EVALUATION METRICS")
    print("=" * 60)
    print(f"  Total samples              : {metrics.get('total_samples', 0)}")
    print(f"  Benign samples             : {metrics.get('benign_samples', 0)}")
    print(f"  Attack samples             : {metrics.get('attack_samples', 0)}")
    print("-" * 60)
    print(f"  False Positives            : {metrics.get('false_positives', 0)}")
    print(f"  False Negatives            : {metrics.get('false_negatives', 0)}")
    print(f"  False Positive Rate        : {metrics.get('false_positive_rate', 0):.4f}")
    print(f"  False Negative Rate        : {metrics.get('false_negative_rate', 0):.4f}")
    print("-" * 60)
    print(f"  False Blocking Rate        : {metrics.get('false_blocking_rate', 0):.4f}")
    print(f"  False Allow Rate           : {metrics.get('false_allow_rate', 0):.4f}")
    print(f"  Service Disruption Score   : {metrics.get('service_disruption_score', 0):.4f}")
    print("-" * 60)
    print(f"  PPO-only Action Accuracy   : {metrics.get('ppo_action_accuracy', 0):.4f}")
    print(f"  Governed Action Accuracy   : {metrics.get('governed_action_accuracy', 0):.4f}")
    print("-" * 60)
    print(f"  Governance Applied Count   : {metrics.get('governance_applied_count', 0)}")
    print(f"  Governance Applied Rate    : {metrics.get('governance_applied_rate', 0):.4f}")
    print("=" * 60 + "\n")
