import json
import queue
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional

from tier1_fast_gate import Tier1FastGate
from sla_te_policy import SlaTePolicy
from ext1_metrics_logger import Ext1MetricsLogger

try:
    import numpy as np
    import onnxruntime as ort
    import joblib
    _ONNX_DEPS_AVAILABLE = True
except ImportError:
    np = None
    ort = None
    joblib = None
    _ONNX_DEPS_AVAILABLE = False


class OnnxScorer:
    """Reusable ONNX wrapper aligned with ai_models/ artifacts."""
    def __init__(self, model_dir: str = "ai_models"):
        if not _ONNX_DEPS_AVAILABLE:
            raise RuntimeError("numpy, onnxruntime, and joblib are required for OnnxScorer")
        p = Path(model_dir)
        self.features = json.loads((p / "feature_columns.json").read_text())
        self.scaler = joblib.load(p / "scaler.pkl")
        self.session = ort.InferenceSession(
            str(p / "sae_cnn_lstm.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    def score_window(self, window: Dict[str, Any]) -> tuple[float, float]:
        t0 = time.perf_counter()
        raw = window.get("features")
        if raw is None:
            vec = np.zeros((1, len(self.features)), dtype=np.float32)
        else:
            arr = np.asarray(raw, dtype=np.float32).reshape(1, -1)
            if arr.shape[1] != len(self.features):
                padded = np.zeros((1, len(self.features)), dtype=np.float32)
                n = min(arr.shape[1], len(self.features))
                padded[:, :n] = arr[:, :n]
                arr = padded
            vec = self.scaler.transform(arr).astype(np.float32)

        x = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if len(self.input_shape) == 3:
            seq = self.input_shape[1] if isinstance(self.input_shape[1], int) and self.input_shape[1] > 0 else 32
            ch = self.input_shape[2] if isinstance(self.input_shape[2], int) and self.input_shape[2] > 0 else 1
            flat = x.reshape(-1)[: seq * ch]
            if flat.size < seq * ch:
                flat = np.pad(flat, (0, seq * ch - flat.size))
            x = flat.reshape(1, seq, ch).astype(np.float32)

        out = self.session.run(None, {self.input_name: x})[0]
        score = float(np.clip(np.asarray(out).reshape(-1)[0], 0.0, 1.0))
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return score, infer_ms


class ControlLoopDaemon:
    def __init__(self, run_name: str = "ext1_demo", enable_onnx: bool = True):
        self.gate = Tier1FastGate()
        self.policy = SlaTePolicy()
        self.logger = Ext1MetricsLogger(run_name=run_name)
        self.scorer: Optional[OnnxScorer] = OnnxScorer() if enable_onnx else None

        self.in_queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)

    def start(self) -> None:
        self._worker.start()

    def submit(self, window: Dict[str, Any]) -> None:
        try:
            self.in_queue.put_nowait(window)
        except queue.Full:
            try:
                self.in_queue.get_nowait()
            except queue.Empty:
                pass
            self.in_queue.put_nowait(window)

    def stop(self, timeout: float = 2.0) -> None:
        self.in_queue.join()
        self._stop.set()
        self._worker.join(timeout=timeout)

    def _run_worker(self) -> None:
        while not self._stop.is_set() or not self.in_queue.empty():
            try:
                win = self.in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                wid = win.get("window_id", "")
                flow_key = win.get("flow_key", f"flow_{wid}")
                gate_res = self.gate.evaluate(win)
                decision = gate_res["decision"]

                score = ""
                infer_ms = 0.0
                path = "TIER1_FAST"

                if decision == "ESCALATE_ONNX" and self.scorer is not None:
                    path = "TIER2_ONNX"
                    score, infer_ms = self.scorer.score_window(win)
                elif decision == "ESCALATE_ONNX":
                    path = "TIER2_BYPASS"

                te_res = self.policy.decide(
                    flow_key=flow_key,
                    gate_decision=decision,
                    score=None if score == "" else float(score),
                )

                self.logger.log({
                    "window_id": wid,
                    "path": path,
                    "gate_decision": decision,
                    "gate_reason": gate_res["reason"],
                    "score": score,
                    "infer_ms": infer_ms,
                    "action": te_res["action"],
                    "state": te_res["state"],
                    "cooldown_s": te_res["cooldown_s"],
                    "notes": f"flow={flow_key}",
                })
            finally:
                self.in_queue.task_done()


if __name__ == "__main__":
    daemon = ControlLoopDaemon(run_name="ext1_demo_live", enable_onnx=False)
    daemon.start()
    samples = [
        {"window_id": 1, "flow_key": "10.0.0.1->10.0.0.2", "pps": 8, "protocols": ["TCP"], "syn_ack_ratio": 1.0},
        {"window_id": 2, "flow_key": "10.0.0.3->10.0.0.2", "pps": 240, "protocols": ["UDP"], "syn_ack_ratio": 1.0},
        {"window_id": 3, "flow_key": "10.0.0.4->10.0.0.2", "pps": 50, "protocols": ["TCP", "ICMP"], "syn_ack_ratio": 4.5},
        {"window_id": 4, "flow_key": "10.0.0.4->10.0.0.2", "pps": 50, "protocols": ["TCP", "ICMP"], "syn_ack_ratio": 4.5},
    ]
    for w in samples:
        daemon.submit(w)
    daemon.stop()
    print("Done.")
