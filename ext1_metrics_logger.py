import csv
import json
import time
from pathlib import Path
from typing import Dict, Any

FIELDS = [
    "ts", "window_id", "path", "gate_decision", "gate_reason",
    "score", "infer_ms", "action", "state", "cooldown_s", "notes"
]

class Ext1MetricsLogger:
    def __init__(self, out_dir: str = "ext1_logs", run_name: str = "ext1_run"):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        self.csv_path = Path(out_dir) / f"{run_name}.csv"
        self.jsonl_path = Path(out_dir) / f"{run_name}.jsonl"
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def log(self, row: Dict[str, Any]) -> None:
        record = {k: row.get(k, "") for k in FIELDS}
        record["ts"] = record["ts"] or round(time.time(), 3)
        with self.csv_path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(record)
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
