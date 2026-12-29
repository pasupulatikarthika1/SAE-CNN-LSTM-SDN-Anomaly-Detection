# Extension-1 Implementation & Reproducibility Notes

- Reference freeze: `baseline_freeze/` (do not modify).
- Freeze branch/commit: `ext1-finish-dec28` (`ab68f0f`).
- Current working branch: `ext1-live-telemetry-fix` (includes `f30edf5` bridge init/hook logging in `traffic_monitor.py` and `be161cf` notes).
- Environment: Ubuntu + Python 3.10 `.venv`; `os-ken==3.1.1` runs on `eventlet==0.41.3` (expect deprecation warnings).

## Verified Artifacts
- Offline ONNX check (`(1, 32, 1)` input shape) and saved logs under `ext1_logs/`.
- `linear,3` OpenFlow 1.3 Mininet reachability (`0%` packet loss) and live multi-row telemetry in `ext1_logs/ext1_mininet_live.csv` (97 data rows, zero bridge/hook errors) via:
  `PYTHONPATH=/home/karthika/sdn-project osken-manager --observe-links learning_switch.py traffic_monitor.py`
- Regenerated plots in `plots/`: `offline_onnx_metrics.png`, `stage5_latency_comparison.png`, and `live_mininet_summary.png`.

## Open Verification Items (Pending Paired Benchmark)
1. Run a controlled, paired `baseline_freeze/` vs. Extension-1 workload comparison on identical traffic.
2. Regenerate any comparison charts once paired delta metrics are recorded.
