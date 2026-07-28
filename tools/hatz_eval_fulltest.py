#!/usr/bin/env python3
"""Full test-set evaluation of the seamless ResShift (real LR).
Loads all predictions/*_sr.npy + paired HR/LR, crops to 200x148, reports
per-regime metrics, and plots a multi-frame comparison (seismic/afmhot)."""
import os, glob, re, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import zoom, gaussian_filter
RUN = "/data1/user/lz/wave_movie_new/outputs/hatz_realLR_resshift_pad_vz_4x"
DS  = "/data1/user/lz/wave_movie_new/outputs/hatz_oceannpy_realLR_vz_4x_pad"
H0, W0 = 200, 148
DROP_HEAD, OFFSET = 3, 2   # sample k -> HR frame k+DROP_HEAD


def corr(a, b, m=None):
    if m is not None: a, b = a[m], b[m]
    a, b = a.ravel(), b.ravel()
    return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])


rows = []
preds = sorted(glob.glob(f"{RUN}/predictions/*_sr.npy"))
for p in preds:
    stem = os.path.basename(p).replace("_sr.npy", "")
    k = int(re.search(r"(\d+)$", stem).group(1))
    frame = k + DROP_HEAD
    SR = np.load(p).squeeze()[:H0, :W0]
    HR = np.load(f"{DS}/test/hr/Vz/{stem}.npy").squeeze()[:H0, :W0]
    LR = np.load(f"{DS}/test/lr/Vz/{stem}.npy").squeeze()[:H0//4, :W0//4]
    LRu = zoom(LR, (H0/LR.shape[0], W0/LR.shape[1]), order=3)
    m = np.abs(HR) >= np.quantile(np.abs(HR), 0.85)
    rows.append(dict(k=k, frame=frame, SR=SR, HR=HR, LRu=LRu,
                     cw=corr(SR, HR), cwave=corr(SR, HR, m),
                     clarge=corr(gaussian_filter(SR, 8), gaussian_filter(HR, 8)),
                     cbic=corr(LRu, HR)))

def reg(f):
    return "early(<30)" if f < 30 else ("mid(30-60)" if f < 60 else "late(>=60)")
print(f"Full test set: {len(rows)} frames\n")
print(f"{'regime':12s} {'n':>3s} {'SR whole':>9s} {'SR wave':>8s} {'SR large':>9s} {'bicubic':>8s}")
for rg in ["early(<30)", "mid(30-60)", "late(>=60)"]:
    s = [r for r in rows if reg(r["frame"]) == rg]
    if not s: continue
    print(f"{rg:12s} {len(s):>3d} {np.mean([r['cw'] for r in s]):>+9.3f} "
          f"{np.mean([r['cwave'] for r in s]):>+8.3f} {np.mean([r['clarge'] for r in s]):>+9.3f} "
          f"{np.mean([r['cbic'] for r in s]):>+8.3f}")
allr = rows
print(f"{'ALL':12s} {len(allr):>3d} {np.mean([r['cw'] for r in allr]):>+9.3f} "
      f"{np.mean([r['cwave'] for r in allr]):>+8.3f} {np.mean([r['clarge'] for r in allr]):>+9.3f} "
      f"{np.mean([r['cbic'] for r in allr]):>+8.3f}")

# figure: pick frames spanning early->late
rows.sort(key=lambda r: r["frame"])
pick = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, 6)]
fig, ax = plt.subplots(len(pick), 4, figsize=(15, 3.6 * len(pick)))
for i, r in enumerate(pick):
    v = np.percentile(np.abs(r["HR"]), 99); err = np.abs(r["SR"] - r["HR"]); ev = np.percentile(err, 99)
    for j, (img, t, cm, lo, hi) in enumerate([
        (r["LRu"], "LR(up)", "seismic", -v, v),
        (r["SR"], f"ResShift c={r['cw']:.2f}", "seismic", -v, v),
        (r["HR"], "HR", "seismic", -v, v),
        (err, "|error|", "afmhot", 0, ev)]):
        im = ax[i, j].imshow(img, cmap=cm, vmin=lo, vmax=hi, origin="lower")
        ax[i, j].set_title(f"frame{r['frame']} {t}", fontsize=9); ax[i, j].axis("off")
        plt.colorbar(im, ax=ax[i, j], fraction=0.046, pad=0.02)
plt.tight_layout(); fp = f"/data1/user/lz/wave_movie_new/outputs/hatz_realLR_fulltest.png"
plt.savefig(fp, dpi=110, bbox_inches="tight"); print("\nsaved", fp)
