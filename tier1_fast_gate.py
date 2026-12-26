from dataclasses import dataclass
from typing import Literal, Dict, Any

Decision = Literal["FAST_PASS_BENIGN", "FAST_CAP_FLOOD", "ESCALATE_ONNX"]

@dataclass
class GateConfig:
    benign_pps_max: float = 15.0        # low-rate traffic fast-pass
    flood_pps_hard: float = 150.0       # obvious volumetric spike guardrail
    conf_low: float = 0.20              # below -> confident benign
    conf_high: float = 0.85             # above -> confident attack
    mixed_protocols = {("TCP", "UDP"), ("TCP", "ICMP")}

class Tier1FastGate:
    def __init__(self, cfg: GateConfig = GateConfig()):
        self.cfg = cfg
        self.counts = {"FAST_PASS_BENIGN": 0, "FAST_CAP_FLOOD": 0, "ESCALATE_ONNX": 0}

    def evaluate(self, window: Dict[str, Any]) -> Dict[str, Any]:
        pps = float(window.get("pps", 0.0))
        protos = tuple(sorted(window.get("protocols", [])))
        syn_ack_ratio = float(window.get("syn_ack_ratio", 1.0))
        prior_score = window.get("heuristic_score")  # optional pre-check

        is_mixed = any(pair[0] in protos and pair[1] in protos for pair in self.cfg.mixed_protocols)
        is_handshake_skew = syn_ack_ratio > 3.0 or syn_ack_ratio < 0.2

        if is_mixed or is_handshake_skew:
            decision: Decision = "ESCALATE_ONNX"
            reason = "mixed_or_handshake_skew"
        elif pps >= self.cfg.flood_pps_hard:
            decision = "FAST_CAP_FLOOD"
            reason = "volumetric_guardrail"
        elif pps <= self.cfg.benign_pps_max and (prior_score is None or prior_score < self.cfg.conf_low):
            decision = "FAST_PASS_BENIGN"
            reason = "low_rate_benign"
        elif prior_score is not None and prior_score > self.cfg.conf_high:
            decision = "FAST_CAP_FLOOD"
            reason = "high_conf_heuristic"
        else:
            decision = "ESCALATE_ONNX"
            reason = "uncertain_band"

        self.counts[decision] += 1
        return {
            "decision": decision,
            "reason": reason,
            "window_id": window.get("window_id"),
            "gate_counts": dict(self.counts),
        }
