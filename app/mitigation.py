"""
Simulated mitigation action executor.

ALL ACTIONS ARE SIMULATED — no real system commands are executed.
Each function returns a MitigationResult that documents what would happen
in a production deployment.

How to add real mitigations
----------------------------
1. Replace the body of the relevant function with actual system calls.
2. Use subprocess.run() for iptables/nftables, or call a REST API
   (firewall, SDN controller, SIEM ticketing system).
3. Wrap with try/except and set status = "success" | "failed" accordingly.

LangGraph / RL extension note
------------------------------
Each function here maps to one action in the RL action space.
In a future RL setup, the environment step() function would call one of
these functions and observe the resulting network state as the next observation.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from app.schemas import MitigationResult

_logger = logging.getLogger("agentic_ids.mitigation")


# ── Internal helper ────────────────────────────────────────────────────────────

def _result(action: str, target: Optional[str], details: str) -> MitigationResult:
    return MitigationResult(
        action=action,
        target=target,
        status="simulated",
        timestamp=datetime.now(tz=timezone.utc).isoformat(),
        details=details,
    )


# ── Mitigation actions ─────────────────────────────────────────────────────────

def block_ip(source_ip: Optional[str]) -> MitigationResult:
    """
    Block all traffic from source_ip (both inbound and outbound).

    Production equivalent
    ---------------------
    iptables -I INPUT  -s {source_ip} -j DROP
    iptables -I OUTPUT -d {source_ip} -j DROP
    """
    details = (
        f"SIMULATED: iptables -I INPUT -s {source_ip} -j DROP && "
        f"iptables -I OUTPUT -d {source_ip} -j DROP"
        if source_ip
        else "SIMULATED: Block IP — no source IP provided in request."
    )
    _logger.warning(f"[MITIGATION] BLOCK_IP → target={source_ip}")
    return _result("block_ip", source_ip, details)


def blacklist_ip_temporary(
    source_ip: Optional[str], duration_minutes: int = 30
) -> MitigationResult:
    """
    Temporarily blacklist source_ip for `duration_minutes`.

    Production equivalent
    ---------------------
    fail2ban-client set sshd banip {source_ip}
    — or —
    Timed iptables rule removed by a cron/at job after duration_minutes.
    """
    details = (
        f"SIMULATED: Temporary blacklist of {source_ip} for {duration_minutes} min. "
        f"Production: fail2ban or timed iptables rule."
        if source_ip
        else "SIMULATED: Temp blacklist — no source IP provided."
    )
    _logger.warning(
        f"[MITIGATION] TEMP_BLACKLIST → target={source_ip} | duration={duration_minutes}min"
    )
    return _result("blacklist_ip_temporary", source_ip, details)


def increase_monitoring(source_ip: Optional[str]) -> MitigationResult:
    """
    Flag source_ip for enhanced packet capture and SIEM alerting.

    Production equivalent
    ---------------------
    tcpdump -i eth0 src {source_ip} -w /captures/{source_ip}.pcap &
    — or —
    POST alert rule to SIEM API.
    """
    details = (
        f"SIMULATED: Escalated monitoring for {source_ip}. "
        f"Production: tcpdump -i eth0 src {source_ip} -w /captures/{source_ip}.pcap"
        if source_ip
        else "SIMULATED: Monitoring escalation — no source IP provided."
    )
    _logger.info(f"[MITIGATION] INCREASE_MONITORING → target={source_ip}")
    return _result("increase_monitoring", source_ip, details)


def isolate_host(source_ip: Optional[str]) -> MitigationResult:
    """
    Isolate a compromised host by moving it to a quarantine VLAN / null-routing it.

    Production equivalent
    ---------------------
    SDN controller flow rule, switch-port VLAN reassignment, or:
    ip route add blackhole {source_ip}
    """
    details = (
        f"SIMULATED: Isolating host {source_ip} — reassign to quarantine VLAN. "
        f"Production: SDN flow rule or switch-port VLAN change."
        if source_ip
        else "SIMULATED: Host isolation — no source IP provided."
    )
    _logger.critical(f"[MITIGATION] ISOLATE_HOST → target={source_ip}")
    return _result("isolate_host", source_ip, details)


def escalate_to_analyst(
    source_ip: Optional[str],
    reason: str = "Automated action threshold not met.",
) -> MitigationResult:
    """
    Create a SOC / analyst ticket for manual review.

    Production equivalent
    ---------------------
    POST to TheHive, ServiceNow, PagerDuty, or similar ticketing API.
    """
    details = (
        f"SIMULATED: SOC ticket created for source={source_ip}. "
        f"Reason: {reason}. "
        f"Production: POST /api/v1/alert to TheHive or ticketing system."
    )
    _logger.info(f"[MITIGATION] ESCALATE → target={source_ip} | reason={reason}")
    return _result("escalate_to_analyst", source_ip, details)


def allow_traffic(source_ip: Optional[str]) -> MitigationResult:
    """No mitigation required — flow classified as Benign."""
    _logger.debug(f"[MITIGATION] ALLOW → target={source_ip}")
    return _result(
        "allow",
        source_ip,
        f"Traffic from {source_ip} classified as Benign. No action taken.",
    )
