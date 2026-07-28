#!/usr/bin/env python3
"""Final viz for the seamless (full-image, padded) ResShift on real LR.
House style: field cmap='seismic', error cmap='afmhot'. Crop padded 256x192
outputs back to the real 200x148 domain."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import zoom
H0, W0 = 200, 148   # real domain (crop away the zero-padding)
NPZ = "/data1/user/lz/wave_movie_new/outputs/hatz_realLR_resshift_pad_vz_4x/test_samples.npz"
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_realLR_resshift_seamless.png"


def sq(a):
    a = np.asarray(a)
    while a.ndim > 2: a = a[..., 0] if a.shape[-1] <= a.shape[0] else a[0]
    return a


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])


d = np.load(NPZ); lr, sr, hr = d["lr"], d["sr"], d["hr"]
n = min(3, sr.shape[0])
fig, ax = plt.subplots(n, 4, figsize=(15, 4 * n))
if n == 1: ax = ax[None]
for i in range(n):
    HR = sq(hr[i])[:H0, :W0]; SR = sq(sr[i])[:H0, :W0]; LR = sq(lr[i])[:H0 // 4, :W0 // 4]
    LRu = zoom(LR, (HR.shape[0] / LR.shape[0], HR.shape[1] / LR.shape[1]), order=3)
    v = np.percentile(np.abs(HR), 99)
    err = np.abs(SR - HR); ev = np.percentile(err, 99)
    panels = [(LRu, "LR (bicubic up)", "seismic", -v, v),
              (SR, f"ResShift (seamless) c={corr(SR, HR):.2f}", "seismic", -v, v),
              (HR, "HR (truth)", "seismic", -v, v),
              (err, "|error|", "afmhot", 0, ev)]
    for j, (img, t, cm, lo, hi) in enumerate(panels):
        im = ax[i, j].imshow(img, cmap=cm, vmin=lo, vmax=hi, origin="lower")
        ax[i, j].set_title(f"[t{i}] {t}", fontsize=10); ax[i, j].axis("off")
        plt.colorbar(im, ax=ax[i, j], fraction=0.046, pad=0.02)
plt.tight_layout(); plt.savefig(OUT, dpi=120, bbox_inches="tight"); print("saved", OUT)
