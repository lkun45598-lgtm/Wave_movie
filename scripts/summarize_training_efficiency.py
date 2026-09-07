#!/usr/bin/env python3
"""Extract comparable training-time and convergence statistics from logs."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


EVENT_RE = re.compile(r"__event__(\{.*?\})__event__")


def read_events(path):
    events = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        for match in EVENT_RE.finditer(line):
            try:
                events.append(json.loads(match.group(1)))
            except json.JSONDecodeError:
                continue
    return events


def parse_run(label, path, thresholds):
    events = read_events(path)
    train = [e for e in events if e.get("event") == "epoch_train"]
    valid = [e for e in events if e.get("event") == "epoch_valid"]
    ended = [e for e in events if e.get("event") == "training_end"]
    if not train:
        raise ValueError(f"no epoch_train events in {path}")
    first = train[0]
    last = train[-1]
    durations = []
    for a, b in zip(train, train[1:]):
        try:
            durations.append((datetime.fromisoformat(b["timestamp"]) - datetime.fromisoformat(a["timestamp"])).total_seconds())
        except (KeyError, ValueError):
            pass
    rmse_by_epoch = {int(e["epoch"]): float(e["metrics"]["rmse"]) for e in valid if "rmse" in e.get("metrics", {})}
    reached = {}
    for threshold in thresholds:
        candidates = [epoch for epoch, rmse in rmse_by_epoch.items() if rmse <= threshold]
        reached[str(threshold)] = min(candidates) + 1 if candidates else None
    payload = {
        "label": label,
        "log": str(Path(path).resolve()),
        "epochs_logged": len(train),
        "first_epoch": int(first["epoch"]),
        "last_epoch": int(last["epoch"]),
        "mean_epoch_interval_seconds": sum(durations) / len(durations) if durations else None,
        "median_epoch_interval_seconds": sorted(durations)[len(durations) // 2] if durations else None,
        "training_end": ended[-1] if ended else None,
        "rmse_at_logged_epochs": {str(e): rmse_by_epoch[e] for e in sorted(rmse_by_epoch)},
        "epochs_to_rmse_threshold": reached,
    }
    if ended:
        payload["training_duration_seconds"] = ended[-1].get("training_duration_seconds")
        payload["actual_epochs"] = ended[-1].get("actual_epochs")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--wavelet", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/training_efficiency_summary.json"))
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.70, 0.60, 0.50, 0.45, 0.43])
    cli = parser.parse_args()
    summary = {
        "protocol": {
            "comparison": "existing single-frame runs; spatial and wavelet representations",
            "thresholds_are_validation_rmse": True,
            "caution": "legacy runs include configuration differences beyond Haar representation; use strict paired retraining for causal wavelet claim",
        },
        "runs": {
            "spatial_resshift": parse_run("spatial_resshift", cli.spatial, cli.thresholds),
            "wavelet_resshift": parse_run("wavelet_resshift", cli.wavelet, cli.thresholds),
        },
    }
    output = cli.output.resolve() if cli.output.is_absolute() else Path.cwd() / cli.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
