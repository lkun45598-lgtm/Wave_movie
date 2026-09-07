#!/usr/bin/env python3
"""Geophysics analysis figures for the NZ wavefield 5-model comparison.

Stage 1 (reconstruct): for one event, reconstruct the full space-time volume
[T, H, W, 3] of decoded physical velocity fields for every model (Bicubic, EDM,
FNO, U-Net, Wavelet-ResShift) plus the HR reference, and cache to npz.

Stage 2 (plot): produce geophysics-standard diagnostics from the cached volume:
  - multi-station 3-component seismograms (HR vs models)
  - envelope-misfit (EM) / phase-misfit (PM) bar chart + TF panel
  - PGV shakemap + error maps + PGV pred-vs-true scatter

Usage:
  python scripts/plot_geophysics_analysis.py --case S1.HNCZ --stage all
  python scripts/plot_geophysics_analysis.py --case S1.HNCZ --stage plot   # from cache
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import zoom
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[0]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
os.chdir(PROJECT_ROOT)

from scripts.evaluate_wdm_paper_metrics import build  # noqa: E402

BACKUP = PROJECT_ROOT / "outputs"
RUNS = {
    "Wavelet-ResShift": BACKUP / "wavelet_resshift",
    "EDM": BACKUP / "baselines" / "edm",
    "U-Net": BACKUP / "baselines" / "unet",
    "FNO": BACKUP / "baselines" / "fno",
}
LEARNED_ORDER = ["Wavelet-ResShift", "EDM", "FNO", "U-Net"]
MODES = {"Wavelet-ResShift": "patch", "EDM": "full", "FNO": "full", "U-Net": "full"}
COMPONENTS = ["Vx", "Vy", "Vz"]
DT = 4.0  # seconds per frame (from dataset metadata)
CACHE_DIR = PROJECT_ROOT / "results" / "metrics" / "geophysics"
FIG_DIR = PROJECT_ROOT / "results" / "figures" / "geophysics"

# Model plotting styles (consistent with the error-energy-spectrum figure).
STYLE = {
    "HR": dict(color="#000000", lw=1.6, ls="-"),
    "Bicubic": dict(color="#1f6f8b", lw=1.0, ls="--"),
    "EDM": dict(color="#2ca25f", lw=1.0, ls="-"),
    "FNO": dict(color="#7b2d8b", lw=1.0, ls="-"),
    "U-Net": dict(color="#4b0082", lw=1.0, ls="-"),
    "Wavelet-ResShift": dict(color="#e8000b", lw=1.7, ls="-"),
}


def resolve_indices(dataset, case, start=5, end=59):
    filenames = [str(n) for n in dataset.filenames]
    name_to_idx = {n: i for i, n in enumerate(filenames)}
    frames = list(range(start, end + 1))
    names = [f"{case}_{f:06d}" for f in frames]
    missing = [n for n in names if n not in name_to_idx]
    if missing:
        raise ValueError(f"missing frames for {case}: {missing[:3]}...")
    return frames, [name_to_idx[n] for n in names]


def reconstruct_volume(trainer, indices, mode):
    """Return sr, hr, lr as [T,H,W,C] physical arrays.

    Patch models use the overlapping full-field reconstruction; full-image
    models are forwarded directly on the complete LR frame.
    """
    sr, hr, lr = [], [], []
    ds = trainer.test_loader.dataset
    _norm = trainer.normalizer["hr"] if isinstance(trainer.normalizer, dict) else trainer.normalizer
    _norm_lr = trainer.normalizer["lr"] if isinstance(trainer.normalizer, dict) else trainer.normalizer
    for idx in tqdm(indices, desc="frames", leave=False):
        with torch.no_grad():
            if mode == "patch":
                res = trainer._reconstruct_full_image(idx)
                sr.append(np.asarray(res["sr"]))
                hr.append(np.asarray(res["hr"]))
                lr.append(np.asarray(res["lr"]))
            else:
                x = torch.as_tensor(ds.x[idx])[None].to(trainer.device)
                y = torch.as_tensor(ds.y[idx])[None].to(trainer.device)
                with torch.amp.autocast("cuda", enabled=trainer.use_amp):
                    yp = trainer.inference(x, y, output_shape=trainer._temporal_output_shape(y))
                    yp = trainer._select_center_temporal_output(yp, trainer.temporal_output_window)
                yp = _norm.decode(yp)[0].float().cpu().numpy()
                yd = _norm.decode(y)[0].float().cpu().numpy()
                sr.append(yp)
                hr.append(yd)
    return np.stack(sr), np.stack(hr), (np.stack(lr) if lr else None)


def bicubic_volume(lr_vol, hr_shape):
    """Upsample an LR [T,h,w,C] volume to HR [T,H,W,C] per frame/component."""
    T, _, _, C = lr_vol.shape
    H, W = hr_shape
    out = np.empty((T, H, W, C), dtype=np.float32)
    for t in range(T):
        for c in range(C):
            f = (H / lr_vol.shape[1], W / lr_vol.shape[2])
            up = zoom(lr_vol[t, :, :, c], f, order=3, mode="nearest")
            out[t, :H, :W, c] = up[:H, :W]
    return out


def source_grid_xy(dataset, case):
    """Project the event source lon/lat to UTM metres (matches dataset)."""
    station = case.split(".")[-1]  # e.g. S1.HNCZ -> HNCZ
    info_path = dataset.data_args.get("source_info_path") if hasattr(dataset, "data_args") else None
    src = None
    try:
        locs = dataset._load_source_locations(info_path)
        src = locs.get(station)
    except Exception:
        src = None
    if src is None:
        return None
    lon, lat = src
    zone = int(getattr(dataset, "data_args", {}).get("source_utm_zone", 60))
    x, y = dataset._project_lonlat_to_avs_xy_m(lon, lat, utm_zone=zone)
    return float(x), float(y)


def list_test_events(dataset):
    """Unique event prefixes (e.g. S1.HNCZ) in dataset order."""
    seen = []
    for n in dataset.filenames:
        ev = str(n).rsplit("_", 1)[0]
        if ev not in seen:
            seen.append(ev)
    return seen


def reconstruct_and_cache(case, gpu, all_events=False):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # per-event accumulation across models: by_event[case][model] = [T,H,W,C]
    by_event, hr_event, meta_event = {}, {}, {}
    events = None
    for mi, name in enumerate(LEARNED_ORDER):
        print(f"[reconstruct] {name}")
        t = build(str(RUNS[name]))
        ds = t.test_loader.dataset
        if events is None:
            events = list_test_events(ds) if all_events else [case]
            print(f"  events: {len(events)}")
        for ev in events:
            frames, indices = resolve_indices(ds, ev)
            sr, hr, lr = reconstruct_volume(t, indices, MODES[name])
            by_event.setdefault(ev, {})[name] = sr.astype(np.float32)
            if mi == 0:
                hr_event[ev] = hr.astype(np.float32)
                if lr is not None:
                    by_event[ev]["Bicubic"] = bicubic_volume(lr, hr.shape[1:3])
                meta_event[ev] = dict(
                    frames=np.array(frames),
                    lon_hr=np.asarray(getattr(ds, "lon_hr", np.arange(hr.shape[2])), dtype=np.float64),
                    lat_hr=np.asarray(getattr(ds, "lat_hr", np.arange(hr.shape[1])), dtype=np.float64),
                    source_xy=np.array(source_grid_xy(ds, ev) or [np.nan, np.nan]),
                )
        del t
        torch.cuda.empty_cache()
    outs = []
    for ev in events:
        out = CACHE_DIR / f"volume_{ev}.npz"
        np.savez_compressed(
            out, HR=hr_event[ev], dt=DT, components=np.array(COMPONENTS),
            **meta_event[ev],
            **{f"model_{k}": v for k, v in by_event[ev].items()},
        )
        outs.append(out)
    print(f"cached {len(outs)} event volume(s) -> {CACHE_DIR}")
    return outs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="S1.HNCZ")
    ap.add_argument("--stage", choices=["reconstruct", "plot", "all"], default="all")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--all-events", action="store_true",
                    help="reconstruct & aggregate statistics over all 23 test events")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    if args.stage in ("reconstruct", "all"):
        if args.smoke:
            global resolve_indices
            _orig = resolve_indices
            resolve_indices = lambda ds, case, start=5, end=7: _orig(ds, case, 5, 7)
        reconstruct_and_cache(args.case, args.gpu, all_events=args.all_events)

    if args.stage in ("plot", "all") and not args.smoke:
        from scripts import geophys_figures as G
        G.render_all(args.case, CACHE_DIR, FIG_DIR, all_events=args.all_events)


if __name__ == "__main__":
    main()
