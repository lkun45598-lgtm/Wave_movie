#!/usr/bin/env python3
"""Rigorously test whether the traditional LR is usable for SINGLE-FRAME SR.

For single-frame spatial SR we need: LR frame j is the spatial downsampling of
HR frame i for a clean, consistent index map i->j. We build the full 100x100
cross-correlation matrix C[i,j] = corr(downsample(HR_i), LR_j) and inspect:
  - is there a clean diagonal (identity/constant-offset) -> just a frame shift?
  - what is the best achievable single-frame correlation per HR frame?
  - does a linear combination of several HR frames explain LR far better
    (temporal-mixing signature -> single frame is fundamentally insufficient)?
Correlation is mean-removed and scale-invariant, so the 4-14x amplitude
mismatch does not affect it.
"""
from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect"
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_verify"


def down(stack, size=(51, 41)):
    t = torch.from_numpy(stack).float().unsqueeze(1)
    d = F.interpolate(t, size=size, mode="bilinear", align_corners=True)
    return d.squeeze(1).numpy()


def zscore_rows(M):  # M: (N, P) -> row-standardized
    m = M.mean(1, keepdims=True); s = M.std(1, keepdims=True) + 1e-20
    return (M - m) / s


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.load(os.path.join(ROOT, "hatz_stacks.npz"))
    hr, lr = d["hr"], d["lr"]                 # (100,201,151),(100,51,41)
    N = hr.shape[0]
    HRd = down(hr).reshape(N, -1)             # (100, 2091)
    LRf = lr.reshape(N, -1)                   # (100, 2091)

    A = zscore_rows(HRd); B = zscore_rows(LRf)
    P = A.shape[1]
    C = (A @ B.T) / P                         # C[i,j] = corr(HRd_i, LR_j)

    # 1) diagonal (frame i vs frame i)
    diag = np.diag(C)
    # 2) best single-frame match per HR frame
    best_j = C.argmax(1); best_v = C.max(1)
    offset = best_j - np.arange(N)
    print(f"=== single-frame correspondence (100 frames) ===")
    print(f"same-index corr  diag: mean={diag.mean():+.3f}  max={diag.max():+.3f}")
    print(f"best-match corr       : mean={best_v.mean():+.3f}  "
          f"median={np.median(best_v):.3f}  max={best_v.max():+.3f}")
    print(f"best-match offset(j-i): median={np.median(offset):+.0f}  "
          f"std={offset.std():.1f}  (consistent shift => small std)")
    # how many frames even reach a usable single-frame match?
    for thr in (0.5, 0.7, 0.9):
        print(f"  frames with best single-frame corr > {thr}: "
              f"{int((best_v > thr).sum())}/{N}")

    # 3) temporal-mixing test: least-squares fit LR_i from a window of HR frames
    #    (does a combo of several HR frames explain LR far better than one?)
    def multi_fit_corr(win):
        r = []
        half = win // 2
        for i in range(half, N - half):
            X = HRd[i - half:i + half + 1].T          # (P, win)
            y = LRf[i]                                  # (P,)
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            pred = X @ coef
            r.append(np.corrcoef(pred, y)[0, 1])
        return np.mean(r)

    print("\n=== temporal-mixing signature ===")
    print(f"1 HR frame  -> LR : corr = {abs(diag).mean():.3f} (|same-index|)")
    for w in (3, 5, 7, 9):
        print(f"{w} HR frames -> LR : corr = {multi_fit_corr(w):.3f}")

    # heatmap
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    im = ax[0].imshow(C, cmap="RdBu_r", vmin=-0.6, vmax=0.6, origin="lower")
    ax[0].set_title("corr( downsample(HR_i), LR_j )")
    ax[0].set_xlabel("LR frame j"); ax[0].set_ylabel("HR frame i")
    ax[0].plot([0, N - 1], [0, N - 1], "k--", lw=0.7, alpha=0.6)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    ax[1].plot(diag, label="same-index corr (i,i)")
    ax[1].plot(best_v, label="best single-frame corr")
    ax[1].axhline(0.7, color="g", ls=":", label="usable threshold ~0.7")
    ax[1].set_xlabel("HR frame i"); ax[1].set_ylabel("correlation")
    ax[1].set_title("single-frame recoverability"); ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    fp = os.path.join(OUT, "pairing_check.png")
    plt.savefig(fp, dpi=110, bbox_inches="tight")
    print("\nsaved", fp)


if __name__ == "__main__":
    main()


def offset_analysis(off=2):
    import numpy as np, torch, torch.nn.functional as F, os
    d = np.load(os.path.join(ROOT, "hatz_stacks.npz"))
    hr, lr = d["hr"], d["lr"]; N = hr.shape[0]
    HRd = down(hr).reshape(N, -1); LRf = lr.reshape(N, -1)
    A = zscore_rows(HRd); B = zscore_rows(LRf); P = A.shape[1]
    # pair HR_i with LR_{i-off}
    cs = []
    for i in range(N):
        j = i - off
        if 0 <= j < N:
            cs.append((i, (A[i] @ B[j]) / P))
    cs = np.array(cs)
    idx, c = cs[:,0].astype(int), cs[:,1]
    print(f"\n=== with offset {off} (HR_i <-> LR_(i-{off})) ===")
    for lo,hi in [(0,20),(20,40),(40,60),(60,100)]:
        m = (idx>=lo)&(idx<hi)
        print(f"  frames [{lo:3d},{hi:3d}): mean corr = {c[m].mean():+.3f}  "
              f">0.7: {int((c[m]>0.7).sum())}  >0.5: {int((c[m]>0.5).sum())}")
    print(f"  total frames with corr>0.7: {int((c>0.7).sum())}/{len(c)}; "
          f">0.5: {int((c>0.5).sum())}/{len(c)}")

if __name__ != "__main__":
    pass
