#!/usr/bin/env python3
"""Physical ground-motion diagnostics for the ablation models.

For each ablation run (full + 7 variants), reconstruct the full space-time
volume [T,H,W,3] for every held-out earthquake source, then compute the same
physical diagnostics as the main geophysics table:
  EM, PM (Hilbert envelope/phase misfit), PGV correlation r, TPGV MAE,
  waveform NCC, ACC, RFNE.

These are the metrics that the wavefront attention and phase/coherence/
polarization losses are designed to improve, so they discriminate components
that whole-field PSNR/SSIM cannot.

Reuses reconstruction from plot_geophysics_analysis and metric functions from
geophys_figures. Every model is reconstructed once (loaded, iterate all
sources), matching the main pipeline.

Usage:
  python3 scripts/evaluate_ablation_physical.py --gpu 0
  python3 scripts/evaluate_ablation_physical.py --gpu 0 --events 4   # quick
  python3 scripts/evaluate_ablation_physical.py --gpu 7 \
    --ablation-dir outputs/final_clean_ablation_6gpu_bs96_20260906 \
    --out-dir results/metrics/final_clean_ablation_6gpu_bs96_20260906/physical \
    --variants final_full final_spatial
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[0]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "wavelet_resshift"))
os.chdir(PROJECT_ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.evaluate_wdm_paper_metrics import build  # noqa: E402
import scripts.plot_geophysics_analysis as P  # noqa: E402
import scripts.geophys_figures as G  # noqa: E402

ABLATION_DIR = PROJECT_ROOT / "outputs" / "ablation"
OUT_DIR = PROJECT_ROOT / "results" / "metrics" / "ablation"
DT = 4.0

# variant -> (trainer model name determines reconstruction mode). Wavelet
# variants use patch reconstruction; the spatial-domain ResShift (a1) also
# reconstructs by patch stitching. All are patch-mode here.
VARIANTS = [
    "full", "a1_spatial_resshift", "b1_no_aux", "b2_no_source_geometry",
    "c1_no_joint_mixers", "c2_no_wavefront", "d1_no_structure_losses",
    "d2_no_wavelet_loss",
    "g1_no_wavefront_stack", "g2_no_all_losses", "g3_no_4components",
    "g4_minimal",
]


def latest_run(variant, ablation_dir=ABLATION_DIR):
    runs = sorted(glob.glob(str(Path(ablation_dir) / f"{variant}_*")))
    runs = [r for r in runs if (Path(r) / "best_model.pth").is_file()]
    return runs[-1] if runs else None


def reconstruct_all_sources(trainer, mode, events, max_events):
    """Yield (case, sr_vol[T,H,W,3], hr_vol, lon, lat, src_rc)."""
    ds = trainer.test_loader.dataset
    lon = np.asarray(getattr(ds, "lon_hr", np.arange(148)), dtype=np.float64)
    lat = np.asarray(getattr(ds, "lat_hr", np.arange(200)), dtype=np.float64)
    for ei, ev in enumerate(events):
        if max_events and ei >= max_events:
            break
        frames, indices = P.resolve_indices(ds, ev)
        sr, hr, _lr = P.reconstruct_volume(trainer, indices, mode)
        src = P.source_grid_xy(ds, ev)
        src_rc = G.source_rc(lon, lat, np.array(src) if src else None, case=ev)
        yield ev, sr.astype(np.float32), hr.astype(np.float32), lon, lat, src_rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ablation-dir", type=Path, default=ABLATION_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--events", type=int, default=0, help="cap sources (0=all)")
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    args = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for variant in args.variants:
        run = latest_run(variant, args.ablation_dir)
        if run is None:
            print(f"[skip] {variant}: no finished run")
            continue
        print(f"\n[eval-phys] {variant} <- {run}", flush=True)
        t = build(run)
        # patch stitching for all ablation models
        ds = t.test_loader.dataset
        events = P.list_test_events(ds)
        # per-model accumulators
        em, pm, tmae = [], [], []
        acc_l, rfne_l = [], []
        pgv_x, pgv_y = [], []          # true / pred PGV over all nodes
        ncc_all = []
        n_used = 0
        for ev, sr, hr, lon, lat, src_rc in reconstruct_all_sources(
                t, "patch", events, args.events):
            n_used += 1
            vols = {"m": sr}
            # --- PGV correlation (all nodes) ---
            px = G.pgv_map(hr).ravel()
            py = G.pgv_map(sr).ravel()
            pgv_x.append(px); pgv_y.append(py)
            # --- TPGV MAE (strong-signal nodes only) ---
            tx = G.tpgv_map(hr, DT).ravel()
            ty = G.tpgv_map(sr, DT).ravel()
            strong = px > np.percentile(px, 75)
            tmae.append(float(np.mean(np.abs(tx[strong] - ty[strong]))))
            # --- ACC / RFNE (full volume) ---
            a, rf = G.acc_rfne(sr, hr)
            acc_l.append(a); rfne_l.append(rf)
            # --- EM / PM over strong stations (top PGV nodes) ---
            H, W = hr.shape[1:3]
            order = np.argsort(px)[::-1][:40]  # 40 strongest nodes
            for idx in order:
                r, c = idx // W, idx % W
                for j in range(3):
                    ref = hr[:, r, c, j]
                    if np.max(np.abs(ref)) < 1e-9:
                        continue
                    e, p = G._em_pm(sr[:, r, c, j], ref)
                    em.append(e); pm.append(p)
            # --- NCC vs distance (strong nodes) ---
            nv = _ncc_single(sr, hr, src_rc, lon, lat)
            ncc_all.append(nv)
            print(f"    {ev}: done ({n_used})", flush=True)

        px_all = np.concatenate(pgv_x); py_all = np.concatenate(pgv_y)
        keep = px_all > np.percentile(px_all, 50)
        results[variant] = {
            "EM": float(np.mean(em)),
            "PM": float(np.mean(pm)),
            "PGV_r": float(np.corrcoef(px_all[keep], py_all[keep])[0, 1]),
            "TPGV_MAE": float(np.mean(tmae)),
            "NCC": float(np.nanmean(np.concatenate(ncc_all))),
            "ACC": float(np.mean(acc_l)),
            "RFNE": float(np.mean(rfne_l)),
            "n_sources": n_used,
            "run": run,
        }
        r = results[variant]
        print(f"  -> EM={r['EM']:.3f} PM={r['PM']:.3f} PGV_r={r['PGV_r']:.3f} "
              f"TPGV_MAE={r['TPGV_MAE']:.1f} NCC={r['NCC']:.3f} "
              f"ACC={r['ACC']:.3f} RFNE={r['RFNE']:.3f}", flush=True)
        del t
        torch.cuda.empty_cache()
        # checkpoint after each model
        (args.out_dir / "physical_ablation_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")

    # final table
    print("\n" + "=" * 104)
    print("Ablation — physical ground-motion diagnostics (decoded space, all sources)")
    print("=" * 104)
    print(f"{'variant':<24}{'EM↓':>8}{'PM↓':>8}{'PGV_r↑':>9}{'TPGV_MAE↓':>11}"
          f"{'NCC↑':>8}{'ACC↑':>8}{'RFNE↓':>8}")
    print("-" * 104)
    for v in results:
        m = results[v]
        print(f"{v:<24}{m['EM']:>8.3f}{m['PM']:>8.3f}{m['PGV_r']:>9.3f}"
              f"{m['TPGV_MAE']:>11.1f}{m['NCC']:>8.3f}{m['ACC']:>8.3f}{m['RFNE']:>8.3f}")
    print(f"\nsaved: {args.out_dir/'physical_ablation_results.json'}")


def _ncc_single(sr, hr, src_rc, lon, lat):
    """Waveform NCC of vector-velocity magnitude at strong nodes -> 1D array."""
    H, W = hr.shape[1:3]
    if src_rc is None:
        src_rc = (H // 2, W // 2)
    pgv = G.pgv_map(hr)
    mask = (pgv >= np.percentile(pgv, 70)).ravel()
    hr_mag = np.sqrt((hr ** 2).sum(-1)).reshape(hr.shape[0], -1)[:, mask]
    mg = np.sqrt((sr ** 2).sum(-1)).reshape(hr.shape[0], -1)[:, mask]
    a = hr_mag - hr_mag.mean(0, keepdims=True)
    b = mg - mg.mean(0, keepdims=True)
    na = np.linalg.norm(a, axis=0); nb = np.linalg.norm(b, axis=0)
    good = (na > 1e-12) & (nb > 1e-12)
    ncc = np.full(hr_mag.shape[1], np.nan)
    ncc[good] = np.sum(a[:, good] * b[:, good], 0) / (na[good] * nb[good])
    return ncc


if __name__ == "__main__":
    main()
