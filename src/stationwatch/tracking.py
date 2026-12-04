"""Experiment tracking by hand: one JSON line per run in runs/runs.jsonl."""

import json
import subprocess
import time
import uuid
from pathlib import Path


def git_commit():
    """The current commit, or 'unknown' outside a Git repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class RunLog:
    """Append one JSON line per run to runs.jsonl. No libraries, easy to read."""

    def __init__(self, folder="runs"):
        self.path = Path(folder) / "runs.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, params, metrics, data_id="", note=""):
        entry = {
            "run_id": uuid.uuid4().hex[:8],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git_commit(),
            "data_id": data_id,
            "params": params,
            "metrics": metrics,
            "note": note,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry["run_id"]

    def runs(self):
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def best(self, metric="val_recall"):
        runs = self.runs()
        return max(runs, key=lambda r: r["metrics"][metric]) if runs else None
