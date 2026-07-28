#!/usr/bin/env python3
"""Build a CLEAN OceanNPY dataset: LR = anti_alias downsample of HR (scale 4).

This is the well-posed setup every successful SR paper assumes: LR and HR are
the SAME field at two resolutions. anti_alias = Gaussian low-pass then point
sample -> correct way to downsample a signed band-limited field (no +/- block
cancellation). Pairing is HR_i <-> LR_i (same frame, no offset).
"""
import os
import numpy as np
from scipy.ndimage import gaussian_filter

SRC = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect/hatz_stacks.npz"
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_oceannpy_antialias_vz_4x"
SCALE = 4
HRH, HRW = 200, 148
OFF = SCALE // 2                       # sample offset (=2)


def anti_alias(img):
    return gaussian_filter(img, sigma=SCALE / 2.0)[OFF::SCALE, OFF::SCALE]


def main():
    d = np.load(SRC)
    hr = d["hr"][:, :HRH, :HRW]        # (100,200,148)
    hx, hy = d["hx"], d["hy"]
    N = hr.shape[0]
    lr = np.stack([anti_alias(hr[i]) for i in range(N)], 0)   # (100,50,37)
    print(f"HR {hr.shape[1:]}  ->  LR(anti_alias) {lr.shape[1:]}")

    def split_of(k):
        m = k % 5
        return "test" if m == 4 else ("valid" if m == 2 else "train")

    for sp in ("train", "valid", "test"):
        for res in ("hr", "lr"):
            os.makedirs(os.path.join(OUT, sp, res, "Vz"), exist_ok=True)
    for res in ("hr", "lr"):
        os.makedirs(os.path.join(OUT, "static_variables", res), exist_ok=True)

    counts = {"train": 0, "valid": 0, "test": 0}
    for k in range(N):
        sp = split_of(k); stem = f"hatz_{k:06d}.npy"
        np.save(os.path.join(OUT, sp, "hr", "Vz", stem), hr[k].astype(np.float32))
        np.save(os.path.join(OUT, sp, "lr", "Vz", stem), lr[k].astype(np.float32))
        counts[sp] += 1
    print("split counts:", counts)

    lh, lw = lr.shape[1], lr.shape[2]
    np.save(f"{OUT}/static_variables/hr/00_lon_rho.npy", hx[:HRW].astype(np.float32))
    np.save(f"{OUT}/static_variables/hr/10_lat_rho.npy", hy[:HRH].astype(np.float32))
    np.save(f"{OUT}/static_variables/hr/20_z.npy", np.zeros((HRH, HRW), np.float32))
    np.save(f"{OUT}/static_variables/hr/30_mask_rho.npy", np.ones((HRH, HRW), np.float32))
    np.save(f"{OUT}/static_variables/lr/00_lon_rho.npy", np.linspace(hx[0], hx[HRW-1], lw, dtype=np.float32))
    np.save(f"{OUT}/static_variables/lr/10_lat_rho.npy", np.linspace(hy[0], hy[HRH-1], lh, dtype=np.float32))
    np.save(f"{OUT}/static_variables/lr/20_z.npy", np.zeros((lh, lw), np.float32))
    np.save(f"{OUT}/static_variables/lr/30_mask_rho.npy", np.ones((lh, lw), np.float32))
    print("dataset_root:", OUT)


if __name__ == "__main__":
    main()
