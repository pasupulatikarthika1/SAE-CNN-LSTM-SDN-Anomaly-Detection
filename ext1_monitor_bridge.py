import os
from typing import Dict, Any, Optional, List
from control_loop_daemon import ControlLoopDaemon


class MonitorBridge:
    """Non-invasive wrapper to feed traffic_monitor windows into Extension-1."""

    def __init__(self, run_name: str = "ext1_mininet_live", enable_onnx: Optional[bool] = None):
        if enable_onnx is None:
            env_val = os.getenv("EXT1_ENABLE_ONNX", "0").strip().lower()
            enable_onnx = env_val in ("1", "true", "yes")
        self.daemon = ControlLoopDaemon(run_name=run_name, enable_onnx=enable_onnx)
        self.daemon.start()
        self._seq = 0

    def push_flow_window(
        self,
        flow_key: str,
        pps: float,
        protocols: List[str],
        syn_ack_ratio: float = 1.0,
        features: Any = None,
    ) -> None:
        self._seq += 1
        payload: Dict[str, Any] = {
            "window_id": self._seq,
            "flow_key": flow_key,
            "pps": float(pps),
            "protocols": protocols,
            "syn_ack_ratio": float(syn_ack_ratio),
        }
        if features is not None:
            payload["features"] = features
        self.daemon.submit(payload)

    def close(self) -> None:
        self.daemon.stop()
