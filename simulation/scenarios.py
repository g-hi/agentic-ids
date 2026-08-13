"""
Scenario definitions for the PPO replay simulator.

Contains:
- Numeric label → attack name mapping (matches training label encoding)
- Ideal action mapping per attack type (ground-truth reference for evaluation)
"""
from __future__ import annotations

# ── Label mapping ──────────────────────────────────────────────────────────────
# Maps integer class labels from Label.csv to human-readable attack names.
LABEL_TO_ATTACK: dict[int, str] = {
    0: "Benign",
    1: "DDoS",
    2: "DoS",
    3: "Reconnaissance",
    4: "Mirai",
    5: "Spoofing",
    6: "BruteForce",
    7: "WebAttack",
    8: "Botnet",
    9: "Injection",
}

# ── Ideal action mapping ───────────────────────────────────────────────────────
# Ground-truth reference action for each attack type used to measure
# false blocking rate, false allow rate, and service disruption score.
# "allow_traffic" for Benign is the only non-disruptive action.
IDEAL_ACTION: dict[str, str] = {
    "Benign":          "allow_traffic",
    "DDoS":            "block_ip",
    "DoS":             "block_ip",
    "Reconnaissance":  "increase_monitoring",
    "Mirai":           "isolate_host",
    "Spoofing":        "blacklist_ip_temporary",
    "BruteForce":      "blacklist_ip_temporary",
    "WebAttack":       "blacklist_ip_temporary",
    "Botnet":          "isolate_host",
    "Injection":       "blacklist_ip_temporary",
}

# Actions that block or disrupt legitimate service (used for disruption score)
DISRUPTIVE_ACTIONS: set[str] = {
    "block_ip",
    "blacklist_ip_temporary",
    "isolate_host",
}
