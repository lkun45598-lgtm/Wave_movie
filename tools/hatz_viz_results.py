#!/usr/bin/env python3
"""Visualize ResShift vs EDSR SR results on the real-LR HATZ test set.
Panels: LR(bicubic up) | EDSR-SR | ResShift-SR | HR, plus radial energy spectrum.
Reads each run's test_samples.npz (LR/SR/HR of held-out test samples)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/data1/user/lz/wave_movie_new/outputs"
RUNS = {
    "EDSR": f"{OUT}/hatz_realLR_edsr_vz_4x/test_samples.npz",
    "ResShift": f"{OUT}/hatz_realLR_resshift_vz_4x/test_samples.npz",
}


def load(npz):
    d = np.load(npz)
    return {k: d[k] for k in d.files}, d.files


def sq(a):  # -> (H,W) from various layouts, first sample/first channel
    a = np.asarray(a)
    while a.ndim > 2:
        a = a[0] if a.shape[0] <= a.shape[-1] else a[..., 0]
    return a


def radial_spectrum(img):
    f = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))**2
    cy, cx = np.array(f.shape) // 2
    y, x = np.indices(f.shape)
    r = np.hypot(x - cx, y - cy).astype(int)
    tbin = np.bincount(r.ravel(), f.ravel())
    nr = np.bincount(r.ravel())
    return tbin / np.maximum(nr, 1)


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else 0.0


def main():
    # inspect keys once
    for name, p in RUNS.items():
        if os.path.exists(p):
            _, files = load(p)
            print(f"{name} npz keys: {files}")

    ed, _ = load(RUNS["EDSR"]); rs, _ = load(RUNS["ResShift"])

    def pick(store, *cands):
        for c in cands:
            for k in store:
                if c in k.lower():
                    return store[k]
        return None

    lr = pick(ed, "lr", "input"); hr = pick(ed, "hr", "gt", "target", "true")
    sr_ed = pick(ed, "sr", "pred", "output"); sr_rs = pick(rs, "sr", "pred", "output")
    n = min(sr_ed.shape[0], sr_rs.shape[0], 2)

    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1: axes = axes[None]
    for i in range(n):
        HR = sq(hr[i]); LR = sq(lr[i]); ED = sq(sr_ed[i]); RS = sq(sr_rs[i])
        # upsample LR for display
        from scipy.ndimage import zoom
        LRu = zoom(LR, (HR.shape[0] / LR.shape[0], HR.shape[1] / LR.shape[1]), order=1)
        vmin, vmax = np.percentile(HR, 2), np.percentile(HR, 98)
        for ax, img, ttl in zip(
            axes[i],
            [LRu, ED, RS, HR],
            [f"LR(up)  corr={corr(LRu,HR):.2f}",
             f"EDSR  corr={corr(ED,HR):.2f}",
             f"ResShift  corr={corr(RS,HR):.2f}", "HR (truth)"]):
            ax.imshow(img, cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="lower")
            ax.set_title(f"[test {i}] {ttl}", fontsize=10); ax.axis("off")
    plt.tight_layout(); fp = f"{OUT}/hatz_realLR_compare.png"
    plt.savefig(fp, dpi=110, bbox_inches="tight"); print("saved", fp)

    # energy spectrum (sample 0)
    HR = sq(hr[0]); ED = sq(sr_ed[0]); RS = sq(sr_rs[0])
    plt.figure(figsize=(7, 5))
    for img, lab in [(HR, "HR (truth)"), (ED, "EDSR"), (RS, "ResShift")]:
        ps = radial_spectrum(img); plt.loglog(ps[1:], label=lab)
    plt.xlabel("radial wavenumber"); plt.ylabel("power")
    plt.title("Radial energy spectrum (test 0)"); plt.legend(); plt.grid(alpha=0.3, which="both")
    fp2 = f"{OUT}/hatz_realLR_spectrum.png"
    plt.savefig(fp2, dpi=110, bbox_inches="tight"); print("saved", fp2)


if __name__ == "__main__":
    main()
