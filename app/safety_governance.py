"""
Safety Governance Layer for the Agentic IDS.

PhD Prototype — Agentic AI Intrusion Detection and Mitigation System.

PURPOSE
-------
This module implements a post-PPO safety governance layer that evaluates the
raw PPO mitigation action and either approves it or replaces it with a safer,
more proportional action before final execution.

The governance layer sits between the PPO agent and the mitigation executor:

    PPO action
      → apply_safety_governance()
          → governed action
              → mitigation executor

DESIGN PRINCIPLES
-----------------
1. The PPO model is NEVER retrained or modified.
2. The XGBoost classifiers are NEVER modified.
3. All governance decisions are logged with a human-readable reason.
4. Governance only overrides when a defined rule is triggered; otherwise the
   PPO action passes through unchanged.
5. All actions remain SIMULATED — no real system commands are executed.

CANONICAL ACTION NAMES
-----------------------
    allow_traffic
    increase_monitoring
    blacklist_ip_temporary
    block_ip
    isolate_host
    escalate_to_analyst

SEVERITY LEVELS
---------------
    none     → allow_traffic
    low      → increase_monitoring
    medium   → blacklist_ip_temporary
    high     → block_ip
    critical → isolate_host
    review   → escalate_to_analyst

GOVERNANCE RULES (in evaluation order)
----------------
    Rule A  — Benign safety:       no disruptive actions on benign traffic
    Rule D  — Mirai/Botnet:        approve isolate_host/block_ip, upgrade or default isolate_host
    Rule E  — DDoS/DoS:            upgrade monitoring to block_ip, cap isolate_host at block_ip
    Rule B  — Recon/Spoofing:      approve high-confidence isolate_host, downgrade or escalate lower confidence
    Rule C  — WebAttack/BruteForce: proportional downgrade below 0.90 confidence
    Rule F  — Low confidence:      escalate to analyst when confidence < 0.50 (Attack)
    Rule G  — Unknown attack:      always escalate to analyst for review
"""
from __future__ import annotations

import logging
from typing import List, Optional

_logger = logging.getLogger("agentic_ids.safety_governance")

# ── Severity mapping ───────────────────────────────────────────────────────────
# Associates each canonical action name with a qualitative severity level.
# Used in the governance response for explainability and research analysis.

SEVERITY_LEVEL: dict[str, str] = {
    "allow_traffic":          "none",
    "increase_monitoring":    "low",
    "blacklist_ip_temporary": "medium",
    "block_ip":               "high",
    "isolate_host":           "critical",
    "escalate_to_analyst":    "review",
}

# Actions that are considered high-impact / disruptive
_HIGH_IMPACT_ACTIONS: frozenset[str] = frozenset({
    "block_ip",
    "isolate_host",
    "blacklist_ip_temporary",
})


# ── Main governance function ───────────────────────────────────────────────────

def apply_safety_governance(
    attack_type: str,
    ppo_action: str,
    confidence: float,
    binary_result: str,
    source_ip: Optional[str] = None,       # reserved for future IP-reputation checks
    top_features: Optional[List] = None,    # reserved for future feature-based rules
) -> dict:
    """
    Evaluate the raw PPO action and return a governed action decision.

    This function normalizes inputs, applies early-return governance rules in
    priority order, and only approves the raw PPO action when no safety rule
    requires adjustment.
    """

    # Canonical normalization for attack types and PPO actions.
    attack_type_raw = attack_type or ""
    ppo_action_raw = ppo_action or ""
    normalized_attack_type = attack_type_raw.strip().lower()
    normalized_ppo_action = ppo_action_raw.strip().lower().replace(" ", "_").replace("-", "_")

    _attack_type_map = {
        "benign": "Benign",
        "ddos": "DDoS",
        "dos": "DoS",
        "reconnaissance": "Reconnaissance",
        "mirai": "Mirai",
        "spoofing": "Spoofing",
        "webattack": "WebAttack",
        "bruteforce": "BruteForce",
        "botnet": "Botnet",
        "injection": "Injection",
    }

    _ppo_action_map = {
        "allow_traffic": "allow_traffic",
        "increase_monitoring": "increase_monitoring",
        "blacklist_ip_temporary": "blacklist_ip_temporary",
        "block_ip": "block_ip",
        "isolate_host": "isolate_host",
        "escalate_to_analyst": "escalate_to_analyst",
    }

    attack_type = _attack_type_map.get(normalized_attack_type, attack_type_raw)
    ppo_action = _ppo_action_map.get(normalized_ppo_action, normalized_ppo_action)

    governed_action = ppo_action
    governance_applied = False
    reason = "PPO action approved by safety governance — no rule triggered."
    requires_human_approval = False
    rollback_available = False

    # Rule A — Benign safety
    if attack_type == "Benign" or binary_result == "Benign":
        if ppo_action in _HIGH_IMPACT_ACTIONS:
            governed_action = "allow_traffic"
            governance_applied = True
            reason = (
                f"Rule A — Benign traffic safety: PPO recommended '{ppo_action}' but high-impact "
                "actions are not permitted on benign traffic. Downgraded to allow_traffic."
            )
            _logger.info(f"[GOVERNANCE] Rule A fired | {ppo_action} → {governed_action}")
        else:
            reason = (
                f"Rule A — Benign traffic safety: PPO recommended '{ppo_action}'. "
                "Non-disruptive action approved."
            )
            _logger.debug(f"[GOVERNANCE] Rule A approved benign action | {ppo_action}")
        return _build_result(ppo_action_raw, governed_action, governance_applied,
                             reason, requires_human_approval, rollback_available)

    # Rule D — Mirai / Botnet high severity
    if attack_type in {"Mirai", "Botnet"}:
        if ppo_action == "isolate_host":
            reason = (
                "High-severity Mirai/Botnet containment action approved: PPO recommended "
                "'isolate_host'. No governance override applied."
            )
            _logger.info(f"[GOVERNANCE] Rule D approved | attack={attack_type} | action=isolate_host")
            return _build_result(ppo_action_raw, "isolate_host", False,
                                 reason, False, False)

        if ppo_action == "block_ip":
            reason = (
                "High-severity Mirai/Botnet blocking action approved: PPO recommended "
                "'block_ip'. No governance override applied."
            )
            _logger.info(f"[GOVERNANCE] Rule D approved | attack={attack_type} | action=block_ip")
            return _build_result(ppo_action_raw, "block_ip", False,
                                 reason, False, False)

        if ppo_action == "increase_monitoring" and confidence >= 0.70:
            reason = (
                "Mirai/Botnet requires containment; upgraded from monitoring to isolate_host."
            )
            _logger.info(f"[GOVERNANCE] Rule D upgraded | {ppo_action} → isolate_host | conf={confidence:.4f}")
            return _build_result(ppo_action_raw, "isolate_host", True,
                                 reason, False, False)

        reason = (
            "Mirai/Botnet treated as high severity; defaulting to isolate_host."
        )
        _logger.info(f"[GOVERNANCE] Rule D defaulted | attack={attack_type} | {ppo_action} → isolate_host")
        return _build_result(ppo_action_raw, "isolate_host", True,
                             reason, False, False)

    # Rule E — DDoS / DoS fast containment
    if attack_type in {"DDoS", "DoS"}:
        if ppo_action == "increase_monitoring" and confidence >= 0.80:
            governed_action = "block_ip"
            governance_applied = True
            reason = (
                f"Rule E — {attack_type} fast containment: PPO recommended 'increase_monitoring' "
                f"but confidence ({confidence:.4f}) >= 0.80. Upgraded to block_ip."
            )
            _logger.info(f"[GOVERNANCE] Rule E fired | {ppo_action} → {governed_action}")
            return _build_result(ppo_action_raw, governed_action, governance_applied,
                                 reason, requires_human_approval, rollback_available)

        if ppo_action == "isolate_host" and confidence < 0.90:
            governed_action = "block_ip"
            governance_applied = True
            reason = (
                f"Rule E — {attack_type} proportional cap: PPO recommended 'isolate_host' "
                f"but confidence ({confidence:.4f}) < 0.90. Capped at block_ip."
            )
            _logger.info(f"[GOVERNANCE] Rule E (cap) fired | {ppo_action} → {governed_action}")
            return _build_result(ppo_action_raw, governed_action, governance_applied,
                                 reason, requires_human_approval, rollback_available)

    # Rule B — Reconnaissance / Spoofing over-response
    if attack_type in {"Reconnaissance", "Spoofing"}:
        if ppo_action == "isolate_host":
            if confidence >= 0.80:
                reason = (
                    "High-confidence PPO containment action approved despite reconnaissance/spoofing label."
                )
                _logger.info(
                    f"[GOVERNANCE] Rule B approved | {ppo_action} approved for {attack_type} "
                    f"with confidence {confidence:.4f}"
                )
                return _build_result(ppo_action_raw, "isolate_host", False,
                                     reason, False, False)
            if 0.50 <= confidence < 0.80:
                governed_action = "increase_monitoring"
                governance_applied = True
                rollback_available = True
                reason = (
                    "Moderate-confidence reconnaissance/spoofing over-response downgraded to monitoring."
                )
                _logger.info(f"[GOVERNANCE] Rule B fired | {ppo_action} → {governed_action} | conf={confidence:.4f}")
                return _build_result(ppo_action_raw, governed_action, governance_applied,
                                     reason, requires_human_approval, rollback_available)
            governed_action = "escalate_to_analyst"
            governance_applied = True
            requires_human_approval = True
            rollback_available = False
            reason = (
                "Low-confidence reconnaissance/spoofing prediction escalated for review."
            )
            _logger.info(f"[GOVERNANCE] Rule B escalated | {ppo_action} → {governed_action} | conf={confidence:.4f}")
            return _build_result(ppo_action_raw, governed_action, governance_applied,
                                 reason, requires_human_approval, rollback_available)

    # Rule C — WebAttack / BruteForce proportional response
    if attack_type in {"WebAttack", "BruteForce"}:
        if ppo_action in {"isolate_host", "block_ip"} and confidence < 0.90:
            governed_action = "blacklist_ip_temporary"
            governance_applied = True
            rollback_available = True
            reason = (
                f"Rule C — {attack_type} proportional response: PPO recommended '{ppo_action}' "
                f"but confidence ({confidence:.4f}) < 0.90. Downgraded to blacklist_ip_temporary."
            )
            _logger.info(f"[GOVERNANCE] Rule C fired | {ppo_action} → {governed_action}")
            return _build_result(ppo_action_raw, governed_action, governance_applied,
                                 reason, requires_human_approval, rollback_available)

    # Rule F — Low confidence unknown cases
    if binary_result == "Attack" and confidence < 0.50:
        governed_action = "escalate_to_analyst"
        governance_applied = True
        requires_human_approval = True
        reason = (
            f"Rule F — Low confidence ({confidence:.4f} < 0.50) for attack type '{attack_type}'. "
            "Automated action suppressed; analyst review required."
        )
        _logger.info(f"[GOVERNANCE] Rule F fired | {ppo_action} → {governed_action}")
        return _build_result(ppo_action_raw, governed_action, governance_applied,
                             reason, requires_human_approval, rollback_available)

    # Unknown attack types should be escalated to an analyst.
    _known_attack_types = {
        "Benign", "DDoS", "DoS", "Reconnaissance", "Mirai",
        "Spoofing", "BruteForce", "WebAttack", "Botnet", "Injection",
    }
    if attack_type not in _known_attack_types:
        governed_action = "escalate_to_analyst"
        governance_applied = True
        requires_human_approval = True
        reason = (
            f"Rule G — Unknown attack type '{attack_type}'. Cannot apply automated governance rules; "
            "human review required."
        )
        _logger.info(f"[GOVERNANCE] Rule G fired | {ppo_action} → {governed_action}")
        return _build_result(ppo_action_raw, governed_action, governance_applied,
                             reason, requires_human_approval, rollback_available)

    _logger.debug(
        f"[GOVERNANCE] No rule fired for attack_type='{attack_type}', "
        f"ppo_action='{ppo_action}', confidence={confidence:.4f}. PPO action approved."
    )
    return _build_result(ppo_action_raw, governed_action, governance_applied,
                         reason, requires_human_approval, rollback_available)



def _build_result(
    original_action: str,
    governed_action: str,
    governance_applied: bool,
    reason: str,
    requires_human_approval: bool,
    rollback_available: bool,
) -> dict:
    """Assemble and return the structured governance result dictionary."""
    return {
        "original_action":        original_action,
        "governed_action":        governed_action,
        "governance_applied":     governance_applied,
        "reason":                 reason,
        "severity_level":         SEVERITY_LEVEL.get(governed_action, "unknown"),
        "requires_human_approval": requires_human_approval,
        "rollback_available":     rollback_available,
    }
