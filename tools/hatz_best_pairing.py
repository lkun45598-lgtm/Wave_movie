#!/usr/bin/env python3
"""Best-case pairing analysis for the REAL coarse LR.

Progressively apply proper processing and measure the ceiling correlation
between HR (resampled to the LR grid) and the real LR:
  A. raw            : resample(HR) vs LR, best global time offset
  B. + band-match   : temporal 13-50s bandpass applied to HR too (same band)
  C. + registration : additionally search integer spatial shift (dy,dx)
Report per time-regime. This separates "processing not done well" (fixable,
corr should jump) from "independent-sim divergence" (fundamental, stays low).
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

d = np.load("/data1/user/lz/wave_movie_new/outputs/hatz_inspect/hatz_stacks.npz")
hr, lr = d["hr"], d["lr"]                       # (100,201,151),(100,51,41)
hx, hy, lx, ly = d["hx"], d["hy"], d["lx"], d["ly"]
N = hr.shape[0]
LXX, LYY = np.meshgrid(lx, ly); pts = np.stack([LYY.ravel(), LXX.ravel()], 1)

# resample HR onto the LR native grid (51x41)
HRr = np.empty((N, len(ly), len(lx)), np.float32)
for i in range(N):
    f = RegularGridInterpolator((hy, hx), hr[i], method="linear",
                                bounds_error=False, fill_value=None)
    HRr[i] = f(pts).reshape(len(ly), len(lx))


def bandpass_t(stack, dt=4.0, f_lo=0.02, f_hi=0.075):
    freqs = np.fft.rfftfreq(stack.shape[0], d=dt)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    F = np.fft.rfft(stack, axis=0); F[~mask] = 0
    return np.fft.irfft(F, n=stack.shape[0], axis=0).astype(np.float32)


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])


def regime_means(percorr):
    idx = np.array([i for i, _ in percorr]); c = np.array([v for _, v in percorr])
    out = {}
    for tag, lo, hi in [("early(3-30)", 3, 30), ("mid(30-60)", 30, 60),
                        ("late(60-100)", 60, 100), ("ALL(3-100)", 3, 100)]:
        m = (idx >= lo) & (idx < hi)
        out[tag] = float(c[m].mean()) if m.any() else float("nan")
    return out


def eval_config(HRstack, search_shift=False, off_range=range(-4, 5),
                shift_range=range(-3, 4)):
    # best global time offset
    best_off, best_mean = 0, -2
    for off in off_range:
        cs = [corr(HRstack[i], lr[i - off]) for i in range(N) if 0 <= i - off < N]
        if np.mean(cs) > best_mean:
            best_mean, best_off = np.mean(cs), off
    # per-frame corr at best offset (+ optional per-frame spatial shift search)
    per = []
    for i in range(N):
        j = i - best_off
        if not (0 <= j < N):
            continue
        if search_shift:
            best = -2
            for dy in shift_range:
                for dx in shift_range:
                    best = max(best, corr(np.roll(HRstack[i], (dy, dx), (0, 1)), lr[j]))
            per.append((i, best))
        else:
            per.append((i, corr(HRstack[i], lr[j])))
    return best_off, regime_means(per)


print("Best-case pairing ceiling for the REAL coarse LR (correlation):\n")
print(f"{'config':28s} {'off':>4s} {'early':>8s} {'mid':>8s} {'late':>8s} {'ALL':>8s}")
for name, HRstack, shift in [
    ("A raw", HRr, False),
    ("B +band-match(HR)", bandpass_t(HRr), False),
    ("C +band+registration", bandpass_t(HRr), True),
]:
    off, r = eval_config(HRstack, search_shift=shift)
    print(f"{name:28s} {off:>+4d} {r['early(3-30)']:>8.3f} {r['mid(30-60)']:>8.3f} "
          f"{r['late(60-100)']:>8.3f} {r['ALL(3-100)']:>8.3f}")
print("\n解读: 若 B/C 相比 A 大幅上升 => 处理没做好(可修); 若始终低 => 物理发散(改不了)")
