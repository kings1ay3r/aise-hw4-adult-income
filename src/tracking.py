"""Minimal, dependency-free experiment tracker.

Each run appends one JSON line to results/experiments.jsonl with: experiment ID, timestamp, model config,
data version, code version, metrics, observations and next steps. MLflow would do the same with a UI;
a plain JSONL file is enough for 7 runs, diff-able in git, and easy to explain at the defence.
"""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import sklearn

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "experiments.jsonl"


def code_version():
    """Hash of every .py file in src/: changes whenever the pipeline code changes."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "src").glob("*.py")):
        h.update(p.read_bytes())
    return "src@" + h.hexdigest()[:12]


def log_run(exp_id, model, config, data_version, metrics, observations="", next_steps=""):
    rec = {
        "experiment_id": exp_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "config": config,
        "data_version": data_version,
        "code_version": code_version(),
        "env": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "metrics": metrics,
        "observations": observations,
        "next_steps": next_steps,
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def reset():
    if LOG.exists():
        LOG.unlink()
