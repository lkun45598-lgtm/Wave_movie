#!/usr/bin/env python3
"""Compute physical ground-motion diagnostics for HAT and DRCT only."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "wavelet_resshift"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.plot_geophysics_analysis as P  # noqa: E402
import scripts.geophys_figures as G  # noqa: E402


RUNS = {
    "HAT": ROOT / "outputs/baselines/hat_20260904_162325",
    "DRCT": ROOT / "outputs/baselines/drct_20260904_162325",
}
MODELS = ["HAT", "DRCT"]


def aggregate(cache_dir: Path, events: list[str]) -> dict[str, dict[str, float]]:
    agg_x: list[np.ndarray] = []
    agg_y = {m: [] for m in MODELS}
    agg_mis = {m: ([], []) for m in MODELS}
    agg_ncc = {m: [] for m in MODELS}
    agg_acc = {m: [] for m in MODELS}
    agg_rfne = {m: [] for m in MODELS}
    agg_tmae = {m: [] for m in MODELS}

    for ev in events:
        vols, hr, time, lon, lat, src = G.load(cache_dir, ev)
        dt = time[1] - time[0] if len(time) > 1 else 4.0
        src_rc = G.source_rc(lon, lat, src, case=ev)
        stations = G.pick_stations(hr, src_rc, lon, lat, n=6)

        x, ys = G.pgv_pairs(vols, hr)
        agg_x.append(x)
        for m in MODELS:
            agg_y[m].append(ys[m])

        tx, tys = G.tpgv_pairs(vols, hr, dt)
        for m in MODELS:
            em, pm = G.misfit_values(vols, hr, stations)[m]
            agg_mis[m][0].extend(em)
            agg_mis[m][1].extend(pm)
            _, ncc = G.ncc_values(vols, hr, src_rc, lon, lat)[m]
            agg_ncc[m].append(ncc)
            acc, rfne = G.acc_rfne(vols[m], hr)
            agg_acc[m].append(acc)
            agg_rfne[m].append(rfne)

            strong = (G.pgv_map(hr) >= np.percentile(G.pgv_map(hr), 70)).ravel()
            agg_tmae[m].append(float(np.mean(np.abs(tys[m] - tx)[strong])))

    x_all = np.concatenate(agg_x)
    rows: dict[str, dict[str, float]] = {}
    for m in MODELS:
        y_all = np.concatenate(agg_y[m])
        rows[m] = {
            "EM": float(np.mean(agg_mis[m][0])),
            "PM": float(np.mean(agg_mis[m][1])),
            "PGV_r": float(np.corrcoef(x_all, y_all)[0, 1]),
            "TPGV_MAE": float(np.mean(agg_tmae[m])),
            "NCC": float(np.nanmean(np.concatenate(agg_ncc[m]))),
            "ACC": float(np.mean(agg_acc[m])),
            "RFNE": float(np.mean(agg_rfne[m])),
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/metrics/geophysics_modern_20260905",
    )
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Reuse the established reconstruction code, but restrict it to the two
    # newly trained models and a separate cache directory.
    P.CACHE_DIR = args.output_dir
    P.RUNS.update(RUNS)
    P.LEARNED_ORDER[:] = MODELS
    P.MODES.update({m: "full" for m in MODELS})
    print("[reconstruct] HAT + DRCT over all held-out events", flush=True)
    P.reconstruct_and_cache("S1.HNCZ", args.gpu, all_events=True)

    events = sorted(p.stem.replace("volume_", "") for p in args.output_dir.glob("volume_*.npz"))
    if len(events) != 23:
        raise RuntimeError(f"expected 23 event caches, found {len(events)}")
    # G.load filters by G.MODELS, so temporarily set it to the two new models.
    old_models = list(G.MODELS)
    G.MODELS[:] = MODELS
    try:
        rows = aggregate(args.output_dir, events)
    finally:
        G.MODELS[:] = old_models

    payload = {"events": len(events), "models": rows}
    (args.output_dir / "geophysics_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    cols = ["EM", "PM", "PGV_r", "TPGV_MAE", "NCC", "ACC", "RFNE"]
    with (args.output_dir / "geophysics_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *cols])
        for model in MODELS:
            writer.writerow([model, *(rows[model][key] for key in cols)])

    print("\nPhysical wavefield diagnostics (mean over 23 events):")
    print("Method | " + " | ".join(f"{c}" for c in cols))
    for model in MODELS:
        print(model + " | " + " | ".join(f"{rows[model][c]:.4f}" for c in cols))
    print(f"saved: {args.output_dir}", flush=True)
    del rows
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
