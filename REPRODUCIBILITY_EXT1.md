# Extension-1 Implementation & Reproducibility Notes

- Reference freeze: `baseline_freeze/` (do not modify).
- Freeze branch/commit: `ext1-finish-dec28` (`ab68f0f`).
- Current working branch: `ext1-live-telemetry-fix` (includes `f30edf5` bridge init/hook logging in `traffic_monitor.py`).
- Environment: Ubuntu + Python 3.10 `.venv`; `os-ken` runs on `eventlet` (expect deprecation warnings).

## Verified Artifacts
- Offline ONNX check (`(1, 32, 1)` input shape) and saved logs under `ext1_logs/`.
- Initial plots in `plots/`: `offline_onnx_metrics.png`, `stage5_latency_comparison.png`, `live_mininet_summary.png`.
- `linear,3` OpenFlow 1.3 Mininet reachability (`pingall`, `h1-h2`, `h2-h3` at 0% loss).

## Open Verification Items (Pending Live Run)
1. Confirm `EXT1_BRIDGE_READY` and zero `EXT1_BRIDGE_INIT_ERR` / `EXT1_HOOK_ERR` during `osken-manager`.
2. Confirm `ext1_logs/ext1_mininet_live.csv` grows beyond the initial `flow=s1:test` row.
3. Run paired `baseline_freeze/` vs. Extension-1 traffic and regenerate `plots/` from multi-row logs.
