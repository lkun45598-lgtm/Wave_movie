#!/usr/bin/env python3
"""Geophysics analysis figures rendered from a cached space-time volume.

Consumes results/metrics/geophysics/volume_<case>.npz (produced by
plot_geophysics_analysis.py --stage reconstruct) and renders:

  A. Multi-station 3-component seismograms (HR vs 5 models), ordered by distance
  B. PGV "shakemap" maps: HR + each model + log-residual
  C. PGV pred-vs-true scatter over all nodes, per component
  D. Envelope-misfit (EM) / phase-misfit (PM) bar chart across models
  E. Waveform NCC (+ time shift) vs epicentral distance

Misfits use the analytic-signal (Hilbert) envelope/instantaneous-phase
definition, envelope-weighted and normalized (Kristekova/Bozdag style), which
is robust for the short 55-frame (dt=4 s) traces here.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert

# Topography / coastline reuse from the project's map-rendering module.
import importlib.util as _ilu
from pathlib import Path as _Path
_direct_path = _Path(__file__).resolve().parent / "02_plot_wavefield_snapshots_direct.py"
_spec = _ilu.spec_from_file_location("_wave_direct", _direct_path)
_direct = _ilu.module_from_spec(_spec)
try:
    _spec.loader.exec_module(_direct)
    _direct.BASEMAP_STYLE = "white"  # light, publication basemap (matches reference)
except Exception:
    _direct = None
_TOPO_PATH = _Path(__file__).resolve().parents[1] / "assets" / "topo_coordintaes_NZL_utm.dat"
_TOPO = None


def _load_topo():
    global _TOPO
    if _TOPO is None and _direct is not None and _TOPO_PATH.exists():
        _TOPO = _direct.read_topography(_TOPO_PATH)  # (xs, ys, elev[ny,nx])
    return _TOPO


def _topo_grid(lon, lat, W, H):
    """Resample topography onto the field grid (origin='lower' orientation)."""
    topo = _load_topo()
    if topo is None:
        return None
    xs, ys, elev = topo
    ext = (float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max()))
    panel = _direct.resample_regular_grid(elev, xs, ys, ext, W, H)  # row0 = ymax
    return np.flipud(panel)  # -> row0 = ymin, matches imshow origin='lower'


def add_basemap(ax, lon, lat, extent_km, terrain=True, coast=True):
    """Draw light terrain background + black coastline on a map axis."""
    if _direct is None:
        return
    H = W = 320
    grid = _topo_grid(lon, lat, W, H)
    if grid is None:
        return
    if terrain:
        rgb = _direct.terrain_rgb(np.flipud(grid))  # terrain_rgb expects row0=ymax
        ax.imshow(np.flipud(rgb), origin="lower", extent=extent_km, aspect="auto",
                  zorder=0, interpolation="bilinear")
    if coast:
        ax.contour(grid, levels=[0.0], colors="#333333", linewidths=0.5,
                   extent=extent_km, origin="lower", zorder=8, alpha=0.85)


def add_scalebar(ax, extent_km, length_km=200, loc=(0.07, 0.09)):
    """Draw a horizontal scale bar (km) in the lower-left of a map axis."""
    x0 = extent_km[0] + (extent_km[1] - extent_km[0]) * loc[0]
    y0 = extent_km[2] + (extent_km[3] - extent_km[2]) * loc[1]
    ax.plot([x0, x0 + length_km], [y0, y0], color="k", lw=2.6, zorder=12,
            solid_capstyle="butt")
    ax.text(x0 + length_km / 2, y0 + (extent_km[3] - extent_km[2]) * 0.025,
            f"{length_km} km", ha="center", va="bottom", fontsize=7.5,
            zorder=12, fontweight="medium")


def _km_ticks(ax, extent_km, axis="both", n=4):
    """Light km ticks on the requested axis/axes."""
    xs = np.linspace(extent_km[0], extent_km[1], n + 2)[1:-1]
    ys = np.linspace(extent_km[2], extent_km[3], n + 2)[1:-1]
    if axis in ("x", "both"):
        ax.set_xticks(xs); ax.set_xticklabels([f"{v:.0f}" for v in xs], fontsize=7.5)
    else:
        ax.set_xticks([])
    if axis in ("y", "both"):
        ax.set_yticks(ys); ax.set_yticklabels([f"{v:.0f}" for v in ys], fontsize=7.5)
    else:
        ax.set_yticks([])


MODELS = ["Bicubic", "EDM", "FNO", "U-Net", "Wavelet-ResShift"]
COMPS = ["Vx", "Vy", "Vz"]
STYLE = {
    "HR": dict(color="#000000", lw=1.7, ls="-"),
    "Bicubic": dict(color="#1f6f8b", lw=1.0, ls="--"),
    "EDM": dict(color="#2ca25f", lw=1.1, ls="-"),
    "FNO": dict(color="#7b2d8b", lw=1.1, ls="-"),
    "U-Net": dict(color="#4b0082", lw=1.1, ls="-"),
    "Wavelet-ResShift": dict(color="#e8000b", lw=1.8, ls="-"),
}
SCALE = 1000.0  # m/s -> mm/s for display

RC = {
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
    "axes.titleweight": "bold",
    "mathtext.fontset": "dejavuserif",
}


# Unified colormaps (reference palette: blue-white-red fields, red errors).
CMAP_WAVE = "RdBu_r"     # signed velocity wavefield
CMAP_PGV = "Reds"        # non-negative peak intensity
CMAP_TPGV = "Spectral_r"  # arrival time (blue early -> red late)
CMAP_ERR = "RdBu_r"      # signed log/residual error


def _alpha(data, vmax, gamma=0.6, amin=0.0):
    """Amplitude-proportional opacity so quiet regions reveal the basemap."""
    a = np.clip(np.abs(data) / (vmax + 1e-12), 0, 1) ** gamma
    return np.clip(a, amin, 1.0)


def apply_style():
    plt.rcParams.update(RC)


def _caption(fig, text, y=-0.06):
    """Small explanatory caption below a figure (paper-style figure note)."""
    fig.text(0.5, y, text, ha="center", va="top", fontsize=8.5, color="#444444",
             wrap=True)


def _n_src(n):
    return f"{n} held-out earthquake source" + ("s" if n != 1 else "")


def load(cache_dir, case):
    d = np.load(cache_dir / f"volume_{case}.npz", allow_pickle=True)
    vols = {m: d[f"model_{m}"] for m in MODELS if f"model_{m}" in d.files}
    hr = d["HR"]
    dt = float(d["dt"])
    T = hr.shape[0]
    time = np.arange(T) * dt
    lon = d["lon_hr"]; lat = d["lat_hr"]
    src = d["source_xy"]
    return vols, hr, time, lon, lat, src


def pgv_map(vol):
    """Peak vector velocity over time at each node -> [H,W]."""
    mag = np.sqrt((vol ** 2).sum(axis=-1))  # [T,H,W]
    return mag.max(axis=0)


def tpgv_map(vol, dt):
    """Arrival time of peak vector velocity at each node -> [H,W] in seconds."""
    mag = np.sqrt((vol ** 2).sum(axis=-1))  # [T,H,W]
    return mag.argmax(axis=0).astype(np.float64) * dt


def acc_rfne(pred, ref):
    """Anomaly correlation (ACC) and relative Frobenius-norm error (RFNE).

    WaveCastNet's two headline scalar scores, computed over the full
    space-time-component volume.
    """
    p, r = pred.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    pa, ra = p - p.mean(), r - r.mean()
    acc = float(np.dot(pa, ra) / (np.linalg.norm(pa) * np.linalg.norm(ra) + 1e-12))
    rfne = float(np.linalg.norm(p - r) / (np.linalg.norm(r) + 1e-12))
    return acc, rfne


def source_rc(lon, lat, src, case=None):
    if src is None or not np.all(np.isfinite(src)):
        src = _recompute_source(case)
    if src is None or not np.all(np.isfinite(src)):
        return None
    c = int(np.argmin(np.abs(lon - src[0])))
    r = int(np.argmin(np.abs(lat - src[1])))
    return r, c


def _recompute_source(case, info_path="data/source_information.txt"):
    """Project the event source lon/lat to UTM metres from the case name."""
    if case is None:
        return None
    try:
        import sys
        sys.path.insert(0, "wavelet_resshift")
        from datasets.OceanNPY import OceanNPYDataset as O
        station = case.split(".")[-1]
        locs = O._load_source_locations(info_path)
        if station not in locs:
            return None
        return np.array(O._project_lonlat_to_avs_xy_m(*locs[station], utm_zone=60))
    except Exception:
        return None


def pick_stations(hr, src_rc, lon, lat, n=6):
    """Choose high-energy nodes spanning near->far epicentral distance.

    Returns (row, col, distance_km) tuples; distance is the true projected
    epicentral distance in kilometres (grid spacing differs by axis)."""
    H, W = hr.shape[1:3]
    pgv = pgv_map(hr)
    if src_rc is None:
        src_rc = (H // 2, W // 2)
    rr, cc = np.mgrid[0:H, 0:W]
    dist = np.sqrt((rr - src_rc[0]) ** 2 + (cc - src_rc[1]) ** 2)  # pixel ring for sel
    sx, sy = lon[src_rc[1]], lat[src_rc[0]]
    thr = np.percentile(pgv, 75)
    mask = pgv >= thr
    dmax = dist[mask].max()
    stations = []
    for frac in np.linspace(0.12, 0.95, n):
        target = frac * dmax
        cand = np.where(mask & (np.abs(dist - target) <= max(3.0, 0.05 * dmax)))
        if len(cand[0]) == 0:
            continue
        k = np.argmax(pgv[cand])
        rr0, cc0 = int(cand[0][k]), int(cand[1][k])
        dkm = float(np.hypot(lon[cc0] - sx, lat[rr0] - sy) / 1000.0)
        stations.append((rr0, cc0, dkm))
    uniq = sorted(set(stations), key=lambda s: s[2])
    return uniq[:n]


# ---------------------------------------------------------------- A. seismograms
def fig_seismograms(vols, hr, time, stations, out, seis_models=None):
    """HR vs a small chosen model set (default: ours only, for legibility)."""
    apply_style()
    if seis_models is None:
        seis_models = ["Wavelet-ResShift"]
    seis_models = [m for m in seis_models if m in vols]
    ns = len(stations)
    fig, axes = plt.subplots(ns, 3, figsize=(12, 1.85 * ns + 0.8),
                             sharex=True, squeeze=False)
    for i, (r, c, dist) in enumerate(stations):
        for j, comp in enumerate(COMPS):
            ax = axes[i][j]
            ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
            ax.plot(time, hr[:, r, c, j] * SCALE, label="HR", color="#000000",
                    lw=1.9, zorder=6)
            for m in seis_models:
                st = dict(STYLE[m]); st["lw"] = max(st.get("lw", 1.5), 1.9)
                ax.plot(time, vols[m][:, r, c, j] * SCALE, label=m, **st,
                        alpha=0.92, zorder=5)
            ax.margins(x=0.01)
            ax.tick_params(labelsize=8.5)
            for s in ax.spines.values():
                s.set_linewidth(0.8)
            if i == 0:
                ax.set_title(f"$V_{comp[-1].lower()}$", fontsize=13, fontweight="bold",
                             pad=6)
            if j == 0:
                ax.set_ylabel(f"Station {i+1}\n$d$ = {dist:.0f} km\nvelocity (mm/s)",
                              fontsize=9, linespacing=1.4)
            if i == ns - 1:
                ax.set_xlabel("Time (s)", fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=10.5,
               bbox_to_anchor=(0.5, 0.995), frameon=True, edgecolor="#bbbbbb",
               columnspacing=2.0, handlelength=2.6, borderpad=0.6)
    fig.suptitle("Multi-station three-component seismograms  (ordered by epicentral distance)",
                 fontsize=13, y=1.012)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.subplots_adjust(hspace=0.16, wspace=0.2)
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- B. PGV maps
def fig_pgv_maps(vols, hr, lon, lat, src_rc, out):
    apply_style()
    hr_pgv = pgv_map(hr) * SCALE
    extent = [lon.min() / 1000, lon.max() / 1000, lat.min() / 1000, lat.max() / 1000]
    ncol = len(MODELS) + 1
    fig, axes = plt.subplots(2, ncol, figsize=(2.55 * ncol, 6.8),
                             gridspec_kw=dict(hspace=0.18, wspace=0.08))
    vmax = np.percentile(hr_pgv, 99.5)
    ek = extent

    # Row 0: HR + each model PGV over coastline/terrain
    add_basemap(axes[0][0], lon, lat, ek, terrain=True, coast=True)
    im = _imshow(axes[0][0], hr_pgv, ek, CMAP_PGV, 0, vmax,
                 alpha=_alpha(hr_pgv, vmax, gamma=0.4, amin=0.15))
    axes[0][0].set_title("HR (truth)", fontsize=11, fontweight="bold")
    axes[0][0].set_ylabel("Northing (km)", fontsize=9)
    _km_ticks(axes[0][0], ek, axis="y")
    add_scalebar(axes[0][0], ek)
    for k, m in enumerate(MODELS, start=1):
        ax = axes[0][k]
        add_basemap(ax, lon, lat, ek, terrain=True, coast=True)
        pm = pgv_map(vols[m]) * SCALE
        im = _imshow(ax, pm, ek, CMAP_PGV, 0, vmax,
                     alpha=_alpha(pm, vmax, gamma=0.4, amin=0.15))
        ax.set_title(m, fontsize=11,
                     fontweight="bold" if m == "Wavelet-ResShift" else "normal",
                     color="#e8000b" if m == "Wavelet-ResShift" else "black")
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.012, pad=0.01)
    cb.set_label("PGV (mm/s)", fontsize=9)

    # Row 1: log-residual maps (HR cell empty)
    axes[1][0].axis("off")
    axes[1][0].text(0.5, 0.5, "log-residual\n$\\ln(\\mathrm{PGV_{pred}/PGV_{HR}})$",
                    ha="center", va="center", fontsize=10, transform=axes[1][0].transAxes)
    for k, m in enumerate(MODELS, start=1):
        axr = axes[1][k]
        mp = pgv_map(vols[m]) * SCALE
        resid = np.log(np.clip(mp, 1e-9, None)) - np.log(np.clip(hr_pgv, 1e-9, None))
        add_basemap(axr, lon, lat, ek, terrain=True, coast=True)
        imr = _imshow(axr, resid, ek, CMAP_ERR, -1.5, 1.5,
                      alpha=_alpha(resid, 1.5, amin=0.1))
        rms = np.sqrt(np.mean(resid ** 2))
        axr.set_title(f"RMS = {rms:.2f}", fontsize=9.5,
                      fontweight="bold" if m == "Wavelet-ResShift" else "normal")
        axr.set_xticks([]); axr.set_yticks([])
    cbr = fig.colorbar(imr, ax=axes[1].tolist(), fraction=0.012, pad=0.01)
    cbr.set_label("$\\ln(\\mathrm{pred/HR})$", fontsize=9)
    fig.suptitle("Peak Ground Velocity (PGV) shakemaps and log-residuals",
                 fontsize=13, y=0.965)
    fig.savefig(out, dpi=175, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- C. PGV scatter
def pgv_pairs(vols, hr):
    """Per-event (HR_pgv, model_pgv) node arrays in mm/s."""
    x = (pgv_map(hr) * SCALE).ravel()
    return x, {m: (pgv_map(vols[m]) * SCALE).ravel() for m in MODELS if m in vols}


def fig_pgv_scatter(agg_x, agg_y, out, n_events):
    apply_style()
    x = np.concatenate(agg_x)
    keep = x > np.percentile(x, 50)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(2.9 * len(MODELS), 3.4),
                             sharex=True, sharey=True)
    lim = [x[keep].min() * 0.8, x.max() * 1.1]
    for ax, m in zip(axes, MODELS):
        y = np.concatenate(agg_y[m])
        xk, yk = x[keep], y[keep]
        ax.scatter(xk, yk, s=2, alpha=0.12, color=STYLE[m]["color"], edgecolors="none")
        ax.plot(lim, lim, "k--", lw=1.1, alpha=0.7, zorder=5)
        xl, yl = np.log10(xk), np.log10(np.clip(yk, 1e-9, None))
        bias = np.mean(yl - xl)
        corr = np.corrcoef(xk, yk)[0, 1]
        best = m == "Wavelet-ResShift"
        ax.set_title(f"{m}\n$r$ = {corr:.3f},  bias = {bias:+.2f} dex", fontsize=9.5,
                     fontweight="bold" if best else "normal",
                     color="#e8000b" if best else "black")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("HR PGV (mm/s)", fontsize=9.5)
        ax.grid(True, alpha=0.25, which="both", lw=0.4)
    axes[0].set_ylabel("Predicted PGV (mm/s)", fontsize=9.5)
    fig.suptitle("Peak ground velocity (PGV): predicted vs. true", fontsize=12.5, y=1.03)
    _caption(fig, f"All grid nodes from {_n_src(n_events)}. "
                  r"$r$: Pearson correlation;  bias: mean $\log_{10}$(pred/HR) [dex]. "
                  "Dashed line is 1:1.")
    fig.tight_layout()
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- D. EM/PM misfit
def _em_pm(pred, ref):
    """Envelope & phase misfit (analytic-signal, envelope-weighted, normalized)."""
    ap, ar = hilbert(pred), hilbert(ref)
    ep, er = np.abs(ap), np.abs(ar)
    denom = np.sqrt(np.sum(er ** 2)) + 1e-12
    em = np.sqrt(np.sum((ep - er) ** 2)) / denom
    dphase = np.angle(ap * np.conj(ar))
    pm = np.sqrt(np.sum((er * dphase / np.pi) ** 2)) / denom
    return em, pm


def misfit_values(vols, hr, stations):
    """Per-event EM/PM lists per model over stations x components."""
    out = {m: ([], []) for m in MODELS if m in vols}
    for (r, c, _d) in stations:
        for j in range(3):
            ref = hr[:, r, c, j]
            if np.max(np.abs(ref)) < 1e-9:
                continue
            for m in out:
                em, pm = _em_pm(vols[m][:, r, c, j], ref)
                out[m][0].append(em); out[m][1].append(pm)
    return out


def fig_misfit(agg, out, n_events):
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    xs = np.arange(len(MODELS))
    stats = {m: (np.mean(agg[m][0]), np.std(agg[m][0]),
                 np.mean(agg[m][1]), np.std(agg[m][1])) for m in MODELS}
    for ax, mi, si, title in [(a1, 0, 1, "Envelope misfit  EM  (lower = better)"),
                              (a2, 2, 3, "Phase misfit  PM  (lower = better)")]:
        vals = [stats[m][mi] for m in MODELS]
        errs = [stats[m][si] for m in MODELS]
        bars = ax.bar(xs, vals, yerr=errs, color=[STYLE[m]["color"] for m in MODELS],
                      alpha=0.88, capsize=4, edgecolor="k", linewidth=0.6,
                      error_kw=dict(lw=1.0))
        best = int(np.argmin(vals))
        bars[best].set_edgecolor("#e8000b"); bars[best].set_linewidth(1.8)
        for i, v in enumerate(vals):
            ax.text(i, v + errs[i] + 0.01 * max(vals), f"{v:.2f}", ha="center",
                    va="bottom", fontsize=8.5)
        ax.set_xticks(xs); ax.set_xticklabels(MODELS, rotation=22, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.margins(y=0.18)
        ax.grid(True, axis="y", alpha=0.3, lw=0.5)
    fig.suptitle("Waveform envelope / phase misfit", fontsize=12, y=1.03)
    _caption(fig, "Hilbert analytic-signal envelope (EM) and phase (PM) misfit, "
                  f"averaged over stations, components and {_n_src(n_events)}. "
                  "Error bars: 1 s.d. Lower is better.")
    fig.tight_layout()
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- E. NCC vs distance
def ncc_values(vols, hr, src_rc, lon, lat):
    """Per-event (distance_km, ncc) node arrays per model."""
    H, W = hr.shape[1:3]
    if src_rc is None:
        src_rc = (H // 2, W // 2)
    rr, cc = np.mgrid[0:H, 0:W]
    sx, sy = lon[src_rc[1]], lat[src_rc[0]]
    dist = np.sqrt((lon[cc] - sx) ** 2 + (lat[rr] - sy) ** 2) / 1000.0  # km
    pgv = pgv_map(hr)
    mask = (pgv >= np.percentile(pgv, 70)).ravel()
    dist_f = dist.ravel()[mask]
    hr_mag = np.sqrt((hr ** 2).sum(-1)).reshape(hr.shape[0], -1)[:, mask]
    out = {}
    for m in MODELS:
        if m not in vols:
            continue
        mg = np.sqrt((vols[m] ** 2).sum(-1)).reshape(hr.shape[0], -1)[:, mask]
        a = hr_mag - hr_mag.mean(0, keepdims=True)
        b = mg - mg.mean(0, keepdims=True)
        na = np.linalg.norm(a, axis=0); nb = np.linalg.norm(b, axis=0)
        good = (na > 1e-12) & (nb > 1e-12)
        ncc = np.full(hr_mag.shape[1], np.nan)
        ncc[good] = np.sum(a[:, good] * b[:, good], 0) / (na[good] * nb[good])
        out[m] = (dist_f, ncc)
    return out


def fig_ncc_distance(agg_dist, agg_ncc, out, n_events, nbins=12):
    apply_style()
    all_d = np.concatenate(agg_dist)
    bins = np.linspace(all_d.min(), np.percentile(all_d, 99), nbins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    d = np.concatenate(agg_dist)
    for m in MODELS:
        nc = np.concatenate(agg_ncc[m])
        binned = [np.nanmean(nc[(d >= bins[k]) & (d < bins[k + 1])]) for k in range(nbins)]
        z = 6 if m == "Wavelet-ResShift" else 3
        ax.plot(centers, binned, marker="o", ms=5, label=m, **STYLE[m], alpha=0.95,
                zorder=z)
    ax.set_xlabel("Epicentral distance (km)", fontsize=11)
    ax.set_ylabel("Waveform NCC (vector magnitude)", fontsize=11)
    ax.set_title("Waveform cross-correlation vs. epicentral distance",
                 fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3, lw=0.5)
    ax.set_ylim(top=1.02)
    ax.legend(fontsize=9.5, ncol=2, framealpha=0.9, edgecolor="#bbb", loc="lower left")
    _caption(fig, "Normalized cross-correlation (NCC) of the vector-velocity "
                  f"magnitude, binned by epicentral distance over {_n_src(n_events)}. "
                  "Higher is better.", y=-0.03)
    fig.tight_layout()
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)


# ============================================================ WaveCastNet-style
def _imshow(ax, data, extent, cmap, vmin, vmax, log=False, alpha=None):
    from matplotlib.colors import LogNorm
    kw = dict(origin="lower", extent=extent, aspect="auto", cmap=cmap,
              zorder=2, interpolation="bilinear")
    if alpha is not None:
        kw["alpha"] = alpha
    if log:
        return ax.imshow(np.clip(data, vmin, None), norm=LogNorm(vmin=vmin, vmax=vmax), **kw)
    return ax.imshow(data, vmin=vmin, vmax=vmax, **kw)


def fig_wcn_flagship(vols, hr, time, lon, lat, src_rc, dt, out,
                     best="Wavelet-ResShift"):
    """WaveCastNet Figure-7 style: GT (top) vs best model (bottom) for
    velocity snapshot | PGV | PGV error | TPGV | TPGV error."""
    apply_style()
    ext = [lon.min() / 1000, lon.max() / 1000, lat.min() / 1000, lat.max() / 1000]
    pred = vols[best]
    ft = int(np.argmax(np.sqrt((hr ** 2).sum(-1)).mean((1, 2))))  # most energetic frame
    snap_gt = hr[ft, :, :, 1] * SCALE          # Vy snapshot
    snap_pr = pred[ft, :, :, 1] * SCALE
    pgv_gt, pgv_pr = pgv_map(hr) * SCALE, pgv_map(pred) * SCALE
    tp_gt, tp_pr = tpgv_map(hr, dt), tpgv_map(pred, dt)
    svmax = np.percentile(np.abs(snap_gt), 99)
    pvmax = np.percentile(pgv_gt, 99.5)
    tvmax = time.max()

    fig, ax = plt.subplots(2, 5, figsize=(15, 6.4),
                           gridspec_kw=dict(hspace=0.12, wspace=0.10))
    col_titles = [f"(a) Snapshot  $V_y$  (t={time[ft]:.0f}s)", "(b) PGV",
                  "(c) PGV error", "(d) $T_{PGV}$", "(e) $T_{PGV}$ error"]
    for j, t in enumerate(col_titles):
        ax[0][j].set_title(t, fontsize=10.5, fontweight="bold")
    ax[0][0].set_ylabel("Ground truth", fontsize=11, fontweight="bold")
    ax[1][0].set_ylabel(best, fontsize=11, fontweight="bold", color="#e8000b")

    def _star(a):
        return
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    ek = [ext[0], ext[1], ext[2], ext[3]]
    _km_ticks(ax[0][0], ek, axis="y")   # y ticks (km) on the top-left panel
    _km_ticks(ax[1][0], ek, axis="y")

    # col a: velocity snapshot (RdBu_r) over terrain, alpha by amplitude
    for row, snap in [(0, snap_gt), (1, snap_pr)]:
        add_basemap(ax[row][0], lon, lat, ek, terrain=True, coast=True)
        _imshow(ax[row][0], snap, ek, CMAP_WAVE, -svmax, svmax,
                alpha=_alpha(snap, svmax))
    add_scalebar(ax[1][0], ek)
    im_s = ax[1][0].images[-1]
    fig.colorbar(im_s, ax=[ax[0][0], ax[1][0]], fraction=0.04, pad=0.02,
                 location="bottom", label="velocity (mm/s)")
    # col b: PGV (log, Reds) + coastline
    for row, p in [(0, pgv_gt), (1, pgv_pr)]:
        add_basemap(ax[row][1], lon, lat, ek, terrain=True, coast=True)
        _imshow(ax[row][1], p, ek, CMAP_PGV, 0.05 * pvmax, pvmax, log=True,
                alpha=_alpha(p, pvmax, gamma=0.4, amin=0.15))
    im_p = ax[1][1].images[-1]
    fig.colorbar(im_p, ax=[ax[0][1], ax[1][1]], fraction=0.04, pad=0.02,
                 location="bottom", label="PGV (mm/s)")
    # col c: PGV error (only pred row)
    ax[0][2].axis("off")
    perr = np.log(np.clip(pgv_pr, 1e-9, None)) - np.log(np.clip(pgv_gt, 1e-9, None))
    add_basemap(ax[1][2], lon, lat, ek, terrain=True, coast=True)
    im_pe = _imshow(ax[1][2], perr, ek, CMAP_ERR, -1.5, 1.5, alpha=_alpha(perr, 1.5, amin=0.1))
    ax[1][2].set_title(f"RMS={np.sqrt(np.mean(perr**2)):.2f}", fontsize=9)
    fig.colorbar(im_pe, ax=[ax[0][2], ax[1][2]], fraction=0.04, pad=0.02,
                 location="bottom", label="ln(pred/HR)")
    # col d: TPGV (Spectral_r) + coastline
    for row, tp in [(0, tp_gt), (1, tp_pr)]:
        add_basemap(ax[row][3], lon, lat, ek, terrain=False, coast=True)
        _imshow(ax[row][3], tp, ek, CMAP_TPGV, 0, tvmax, alpha=0.92)
    im_t = ax[1][3].images[-1]
    fig.colorbar(im_t, ax=[ax[0][3], ax[1][3]], fraction=0.04, pad=0.02,
                 location="bottom", label="$T_{PGV}$ (s)")
    # col e: TPGV error
    ax[0][4].axis("off")
    terr = tp_pr - tp_gt
    add_basemap(ax[1][4], lon, lat, ek, terrain=True, coast=True)
    im_te = _imshow(ax[1][4], terr, ek, CMAP_ERR, -tvmax / 3, tvmax / 3,
                    alpha=_alpha(terr, tvmax / 3, amin=0.1))
    ax[1][4].set_title(f"MAE={np.mean(np.abs(terr)):.0f}s", fontsize=9)
    fig.colorbar(im_te, ax=[ax[0][4], ax[1][4]], fraction=0.04, pad=0.02,
                 location="bottom", label="$\\Delta T_{PGV}$ (s)")

    acc, rfne = acc_rfne(pred, hr)
    fig.suptitle(f"WaveCastNet-style ground-motion diagnostics — {best} vs. ground truth "
                 f"(ACC={acc:.3f}, RFNE={rfne:.3f})", fontsize=12.5, y=0.98)
    fig.savefig(out, dpi=175, bbox_inches="tight")
    plt.close(fig)


def fig_tpgv_maps(vols, hr, lon, lat, src_rc, dt, out):
    """TPGV (peak arrival time) map for HR + each model, plus error row."""
    apply_style()
    ext = [lon.min() / 1000, lon.max() / 1000, lat.min() / 1000, lat.max() / 1000]
    tp_hr = tpgv_map(hr, dt)
    tvmax = hr.shape[0] * dt
    ncol = len(MODELS) + 1
    fig, ax = plt.subplots(2, ncol, figsize=(2.55 * ncol, 6.8),
                           gridspec_kw=dict(hspace=0.18, wspace=0.08))

    def _star(a):
        return
    ek = [ext[0], ext[1], ext[2], ext[3]]
    add_basemap(ax[0][0], lon, lat, ek, terrain=False, coast=True)
    im = _imshow(ax[0][0], tp_hr, ek, CMAP_TPGV, 0, tvmax, alpha=0.92)
    ax[0][0].set_title("HR (truth)", fontsize=11, fontweight="bold")
    ax[0][0].set_ylabel("Northing (km)", fontsize=9)
    _km_ticks(ax[0][0], ek, axis="y")
    add_scalebar(ax[0][0], ek)
    for k, m in enumerate(MODELS, 1):
        add_basemap(ax[0][k], lon, lat, ek, terrain=False, coast=True)
        im = _imshow(ax[0][k], tpgv_map(vols[m], dt), ek, CMAP_TPGV, 0, tvmax, alpha=0.92)
        ax[0][k].set_title(m, fontsize=11,
                           fontweight="bold" if m == "Wavelet-ResShift" else "normal",
                           color="#e8000b" if m == "Wavelet-ResShift" else "black")
        ax[0][k].set_xticks([]); ax[0][k].set_yticks([])
    ax[0][0].set_xticks([])
    cb = fig.colorbar(im, ax=ax[0].tolist(), fraction=0.012, pad=0.01)
    cb.set_label("$T_{PGV}$ (s)", fontsize=9)

    ax[1][0].axis("off")
    ax[1][0].text(0.5, 0.5, "arrival-time error\n$T_{PGV}^{pred}-T_{PGV}^{HR}$",
                  ha="center", va="center", fontsize=10, transform=ax[1][0].transAxes)
    for k, m in enumerate(MODELS, 1):
        err = tpgv_map(vols[m], dt) - tp_hr
        add_basemap(ax[1][k], lon, lat, ek, terrain=True, coast=True)
        imr = _imshow(ax[1][k], err, ek, CMAP_ERR, -tvmax / 3, tvmax / 3,
                      alpha=_alpha(err, tvmax / 3, amin=0.12))
        ax[1][k].set_title(f"MAE = {np.mean(np.abs(err)):.0f} s", fontsize=9.5,
                           fontweight="bold" if m == "Wavelet-ResShift" else "normal")
        ax[1][k].set_xticks([]); ax[1][k].set_yticks([])
    cbr = fig.colorbar(imr, ax=ax[1].tolist(), fraction=0.012, pad=0.01)
    cbr.set_label("$\\Delta T_{PGV}$ (s)", fontsize=9)
    fig.suptitle("Peak-motion arrival time ($T_{PGV}$) maps and errors",
                 fontsize=13, y=0.965)
    fig.savefig(out, dpi=175, bbox_inches="tight")
    plt.close(fig)


def tpgv_pairs(vols, hr, dt):
    x = tpgv_map(hr, dt).ravel()
    return x, {m: tpgv_map(vols[m], dt).ravel() for m in MODELS if m in vols}


def fig_pgv_tpgv_scatter(agg_px, agg_py, agg_tx, agg_ty, out, n_events):
    """WaveCastNet Fig-8c style: PGV (top) and TPGV (bottom) pred-vs-true."""
    apply_style()
    fig, axes = plt.subplots(2, len(MODELS), figsize=(2.9 * len(MODELS), 6.0),
                             sharex="row", sharey="row")
    px = np.concatenate(agg_px)
    keep = px > np.percentile(px, 50)
    plim = [px[keep].min() * 0.8, px.max() * 1.1]
    tx = np.concatenate(agg_tx)
    tlim = [tx.min() - 5, tx.max() + 5]
    for j, m in enumerate(MODELS):
        # PGV row
        a = axes[0][j]
        py = np.concatenate(agg_py[m])
        a.scatter(px[keep], py[keep], s=2, alpha=0.12, color=STYLE[m]["color"], edgecolors="none")
        a.plot(plim, plim, "k--", lw=1.1, alpha=0.7)
        r = np.corrcoef(px[keep], py[keep])[0, 1]
        best = m == "Wavelet-ResShift"
        a.set_title(f"{m}\n$r$={r:.3f}", fontsize=9.5,
                    fontweight="bold" if best else "normal",
                    color="#e8000b" if best else "black")
        a.set_xscale("log"); a.set_yscale("log"); a.set_aspect("equal")
        a.set_xlim(plim); a.set_ylim(plim); a.grid(True, alpha=0.25, which="both", lw=0.4)
        # TPGV row
        b = axes[1][j]
        ty = np.concatenate(agg_ty[m])
        mask = px > np.percentile(px, 75)  # only trust arrival time where signal is strong
        b.scatter(tx[mask], ty[mask], s=2, alpha=0.12, color=STYLE[m]["color"], edgecolors="none")
        b.plot(tlim, tlim, "k--", lw=1.1, alpha=0.7)
        rt = np.corrcoef(tx[mask], ty[mask])[0, 1]
        b.set_title(f"$r$={rt:.3f}", fontsize=9.5,
                    fontweight="bold" if best else "normal")
        b.set_aspect("equal"); b.set_xlim(tlim); b.set_ylim(tlim)
        b.grid(True, alpha=0.25, lw=0.4)
        b.set_xlabel("True $T_{PGV}$ (s)", fontsize=9)
    axes[0][0].set_ylabel("Predicted PGV (mm/s)", fontsize=9.5)
    axes[1][0].set_ylabel("Predicted $T_{PGV}$ (s)", fontsize=9.5)
    for j in range(len(MODELS)):
        axes[0][j].set_xlabel("True PGV (mm/s)", fontsize=9)
    fig.suptitle("Peak amplitude (PGV) and arrival time ($T_{PGV}$) accuracy",
                 fontsize=12.5, y=1.0)
    _caption(fig, f"All grid nodes from {_n_src(n_events)}. Top: peak velocity; "
                  r"bottom: peak arrival time. $r$: Pearson correlation; dashed line 1:1. "
                  "$T_{PGV}$ evaluated where signal is strong.", y=-0.01)
    fig.tight_layout()
    fig.savefig(out, dpi=185, bbox_inches="tight")
    plt.close(fig)


def write_geophys_table(agg_x, agg_y, agg_mis, agg_ncc, agg_acc, agg_rfne, agg_tmae,
                        out_dir, n_events):
    """Aggregate scalar geophysics metrics into a LaTeX + CSV table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.concatenate(agg_x)
    rows = {}
    for m in MODELS:
        y = np.concatenate(agg_y[m])
        rows[m] = {
            "EM": float(np.mean(agg_mis[m][0])),
            "PM": float(np.mean(agg_mis[m][1])),
            "PGV_r": float(np.corrcoef(x, y)[0, 1]),
            "TPGV_MAE": float(np.mean(agg_tmae[m])),
            "NCC": float(np.nanmean(np.concatenate(agg_ncc[m]))),
            "ACC": float(np.mean(agg_acc[m])),
            "RFNE": float(np.mean(agg_rfne[m])),
        }
    # column spec: key, header, unit, higher_is_better, fmt
    cols = [
        ("EM", "EM", "", False, "{:.3f}"),
        ("PM", "PM", "", False, "{:.3f}"),
        ("PGV_r", "PGV $r$", "", True, "{:.3f}"),
        ("TPGV_MAE", "$T_{PGV}$ MAE", "s", False, "{:.1f}"),
        ("NCC", "NCC", "", True, "{:.3f}"),
        ("ACC", "ACC", "", True, "{:.3f}"),
        ("RFNE", "RFNE", "", False, "{:.3f}"),
    ]
    best = {}
    for key, *_ in cols:
        hib = dict((c[0], c[3]) for c in cols)[key]
        vals = {m: rows[m][key] for m in MODELS}
        best[key] = (max if hib else min)(vals, key=vals.get)

    # CSV
    import csv
    with (out_dir / "geophysics_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + [c[0] for c in cols])
        for m in MODELS:
            w.writerow([m] + [rows[m][c[0]] for c in cols])

    # LaTeX
    arrows = {True: r"$\uparrow$", False: r"$\downarrow$"}
    head = " & ".join(["Method"] + [f"{h}{(' ('+u+')') if u else ''} {arrows[hib]}"
                                     for _, h, u, hib, _ in cols])
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Physical wavefield diagnostics on the held-out test set "
             f"({n_events} earthquake sources, decoded physical space). "
             r"EM/PM: Hilbert envelope/phase misfit; PGV $r$: peak-velocity "
             r"correlation; $T_{PGV}$ MAE: peak-arrival-time error; NCC: waveform "
             r"cross-correlation; ACC: anomaly correlation; RFNE: relative "
             r"Frobenius-norm error.}",
             r"\label{tab:geophysics}",
             r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             head + r" \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for key, _h, _u, _hib, fmt in cols:
            s = fmt.format(rows[m][key])
            if best[key] == m:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        name = r"\textbf{" + m + "}" if m == "Wavelet-ResShift" else m
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "geophysics_metrics.tex").write_text("\n".join(lines) + "\n")

    # console markdown
    print("\nPhysical wavefield diagnostics (mean over "
          f"{n_events} events):")
    hdr = ["Method"] + [f"{h}{arrows2}" for _, h, _u, hib, _ in cols
                        for arrows2 in ["↑" if hib else "↓"]]
    print(" | ".join(hdr))
    for m in MODELS:
        cells = [(fmt.format(rows[m][k])) for k, _h, _u, _hib, fmt in cols]
        print(" | ".join([m] + cells))
    return rows


def render_all(case, cache_dir, fig_dir, all_events=False):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # A & B: single representative event (qualitative figures).
    vols, hr, time, lon, lat, src = load(cache_dir, case)
    src_rc = source_rc(lon, lat, src, case=case)
    stations = pick_stations(hr, src_rc, lon, lat, n=5)
    print(f"[{case}] stations (r,c,dist): {stations}")
    fig_seismograms(vols, hr, time, stations, fig_dir / f"{case}_A_seismograms.png")
    fig_pgv_maps(vols, hr, lon, lat, src_rc, fig_dir / f"{case}_B_pgv_maps.png")
    # WaveCastNet-style flagship + TPGV maps (single representative event).
    dt = time[1] - time[0] if len(time) > 1 else 4.0
    fig_wcn_flagship(vols, hr, time, lon, lat, src_rc, dt,
                     fig_dir / f"{case}_F_wcn_flagship.png")
    fig_tpgv_maps(vols, hr, lon, lat, src_rc, dt, fig_dir / f"{case}_G_tpgv_maps.png")

    # C, D, E: aggregate over all cached events (statistical figures).
    if all_events:
        events = sorted(p.stem.replace("volume_", "")
                        for p in cache_dir.glob("volume_*.npz"))
    else:
        events = [case]
    print(f"aggregating C/D/E over {len(events)} event(s)")

    agg_x, agg_y = [], {m: [] for m in MODELS}
    agg_tx, agg_ty = [], {m: [] for m in MODELS}
    agg_mis = {m: ([], []) for m in MODELS}
    agg_dist, agg_ncc = [], {m: [] for m in MODELS}
    agg_acc, agg_rfne, agg_tmae = ({m: [] for m in MODELS} for _ in range(3))
    for ev in events:
        v, h, tt, lo, la, sr = load(cache_dir, ev)
        dtv = tt[1] - tt[0] if len(tt) > 1 else 4.0
        srrc = source_rc(lo, la, sr, case=ev)
        sts = pick_stations(h, srrc, lo, la, n=6)
        x, ys = pgv_pairs(v, h)
        agg_x.append(x)
        for m in ys:
            agg_y[m].append(ys[m])
        tx, tys = tpgv_pairs(v, h, dtv)
        agg_tx.append(tx)
        for m in tys:
            agg_ty[m].append(tys[m])
        mv = misfit_values(v, h, sts)
        for m in mv:
            agg_mis[m][0].extend(mv[m][0]); agg_mis[m][1].extend(mv[m][1])
        nv = ncc_values(v, h, srrc, lo, la)
        for m in nv:
            agg_dist.append(nv[m][0]) if m == MODELS[-1] else None
            agg_ncc[m].append(nv[m][1])
        # per-event scalar geophysics scores (ACC, RFNE, TPGV MAE over strong nodes)
        strong = (pgv_map(h) >= np.percentile(pgv_map(h), 70)).ravel()
        for m in MODELS:
            if m not in v:
                continue
            a, rf = acc_rfne(v[m], h)
            agg_acc[m].append(a); agg_rfne[m].append(rf)
            agg_tmae[m].append(float(np.mean(np.abs(tys[m] - tx)[strong])))

    n = len(events)
    fig_pgv_scatter(agg_x, {m: agg_y[m] for m in MODELS}, fig_dir / f"stats_C_pgv_scatter.png", n)
    fig_misfit(agg_mis, fig_dir / f"stats_D_misfit.png", n)
    fig_ncc_distance(agg_dist, agg_ncc, fig_dir / f"stats_E_ncc_distance.png", n)
    fig_pgv_tpgv_scatter(agg_x, {m: agg_y[m] for m in MODELS}, agg_tx,
                         {m: agg_ty[m] for m in MODELS},
                         fig_dir / f"stats_H_pgv_tpgv_scatter.png", n)
    write_geophys_table(agg_x, agg_y, agg_mis, agg_ncc, agg_acc, agg_rfne, agg_tmae,
                        cache_dir.parent / "geophysics", n)
    print(f"figures -> {fig_dir}")
