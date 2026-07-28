#!/usr/bin/env python3
"""Reverse-engineer the LR forward operator from HR.

Hypothesis (from filter_metadata.txt + grid analysis):
    LR = temporal_bandpass( spatial_resample(HR onto 41x51 grid) )
We test several spatial operators S, with/without the temporal bandpass, and
measure how well the reconstruction matches the ACTUAL LR (per-frame corr,
best integer time offset). High corr => operator identified.
"""
from __future__ import annotations
import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect"
d = np.load(os.path.join(ROOT, "hatz_stacks.npz"))
hr, lr = d["hr"], d["lr"]                       # (100,201,151),(100,51,41)
hx, hy, lx, ly = d["hx"], d["hy"], d["lx"], d["ly"]
N = hr.shape[0]
LXX, LYY = np.meshgrid(lx, ly)                  # target LR grid (51,41)
pts = np.stack([LYY.ravel(), LXX.ravel()], axis=1)


def resample(method):
    """Resample every HR frame onto the LR grid with given interpolation."""
    out = np.empty((N, len(ly), len(lx)), np.float32)
    for i in range(N):
        f = RegularGridInterpolator((hy, hx), hr[i], method=method,
                                    bounds_error=False, fill_value=None)
        out[i] = f(pts).reshape(len(ly), len(lx))
    return out


def temporal_bandpass(stack, dt=4.0, f_lo=0.02, f_hi=0.075):
    freqs = np.fft.rfftfreq(stack.shape[0], d=dt)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    F_ = np.fft.rfft(stack, axis=0); F_[~mask] = 0
    return np.fft.irfft(F_, n=stack.shape[0], axis=0).astype(np.float32)


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-20 or b.std() < 1e-20:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def best_offset_corr(recon, lo=0, hi=60):
    """Per-frame corr of recon_i vs lr_(i-off), scanning small offsets."""
    best = (-99, -2.0)
    for off in range(-4, 5):
        cs = []
        for i in range(N):
            j = i - off
            if 0 <= j < N and lo <= i < hi:
                cs.append(corr(recon[i], lr[j]))
        if cs and np.mean(cs) > best[1]:
            best = (off, float(np.mean(cs)))
    return best


def amp_ratio(recon):
    r = [lr[i].std() / (recon[i].std() + 1e-20) for i in range(5, 40)]
    return float(np.median(r))


print("Reconstruct LR from HR. Metric = mean per-frame corr on frames [0,60),")
print("scanning best integer time offset. (temporal bandpass = the metadata filter)\n")
print(f"{'spatial op':14s} {'+temporal?':11s} {'best_off':>8s} {'corr':>7s} {'amp(LR/recon)':>14s}")
for method in ("linear", "nearest", "cubic"):
    S = resample(method)
    for use_bp, tag in [(False, "no"), (True, "yes")]:
        R = temporal_bandpass(S) if use_bp else S
        off, c = best_offset_corr(R)
        print(f"{method:14s} {tag:11s} {off:>8d} {c:>7.3f} {amp_ratio(R):>14.2f}")

# also: how much does the temporal filter alone explain the frame de-sync?
print("\nInterpretation notes:")
S = resample("linear")
off_raw, c_raw = best_offset_corr(S)
off_bp, c_bp = best_offset_corr(temporal_bandpass(S))
print(f"  linear-resample, NO temporal filter : best_off={off_raw}, corr={c_raw:.3f}")
print(f"  linear-resample, WITH temporal filter: best_off={off_bp}, corr={c_bp:.3f}")
