import time
from dataclasses import dataclass
from typing import Dict, Any, Optional

@dataclass
class TeConfig:
    cooldown_s: float = 10.0
    idle_timeout_s: int = 20
    hard_timeout_s: int = 60
    escalate_score_thresh: float = 0.55
    high_risk_score_thresh: float = 0.85

class SlaTePolicy:
    """Stateful TE/mitigation selector with cooldown and hysteresis."""
    def __init__(self, cfg: TeConfig = TeConfig()):
        self.cfg = cfg
        self.flow_state: Dict[str, Dict[str, Any]] = {}

    def decide(self, flow_key: str, gate_decision: str, score: Optional[float] = None) -> Dict[str, Any]:
        now = time.time()
        entry = self.flow_state.get(flow_key, {"state": "MONITOR", "until": 0.0, "action": "NONE"})

        if now < entry["until"]:
            return {
                "flow_key": flow_key,
                "state": entry["state"],
                "action": "HOLD_COOLDOWN",
                "active_action": entry["action"],
                "cooldown_s": round(entry["until"] - now, 2),
                "idle_timeout": self.cfg.idle_timeout_s,
                "hard_timeout": self.cfg.hard_timeout_s,
            }

        if gate_decision == "FAST_PASS_BENIGN":
            action, state = "ALLOW_FAST_PATH", "MONITOR"
        elif gate_decision == "FAST_CAP_FLOOD":
            action, state = "METER_AND_THROTTLE", "MITIGATED"
        else:
            if score is None:
                # Conservative fallback when Tier-2 ONNX is bypassed/unavailable
                action, state = "RATE_LIMIT_VERIFY", "VERIFYING"
            else:
                s = float(score)
                if s >= self.cfg.high_risk_score_thresh:
                    action, state = "REROUTE_OR_DROP_HIGH_RISK", "MITIGATED"
                elif s >= self.cfg.escalate_score_thresh:
                    action, state = "RATE_LIMIT_VERIFY", "VERIFYING"
                else:
                    action, state = "RELEASE_TO_NORMAL", "RELEASED"

        until = now + self.cfg.cooldown_s if state in ("MITIGATED", "VERIFYING") else 0.0
        self.flow_state[flow_key] = {"state": state, "until": until, "action": action}
        return {
            "flow_key": flow_key,
            "state": state,
            "action": action,
            "cooldown_s": self.cfg.cooldown_s if until else 0.0,
            "idle_timeout": self.cfg.idle_timeout_s,
            "hard_timeout": self.cfg.hard_timeout_s,
        }
