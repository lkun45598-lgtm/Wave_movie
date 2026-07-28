#!/usr/bin/env python3
"""Cache HATZ AVS scattered .dat frames into stacked regular-grid npy arrays.

HR: 151x201 grid (30351 nodes), LR: 41x51 grid (2091 nodes), same domain,
column layout = utm-x utm-y z_displacement. Both are regular grids, so we
reshape by sorting on unique coordinates.
"""
from __future__ import annotations
import glob
import os
import numpy as np

HR_DIR = "/tmp/hatz_hr/HATZ-dat"
LR_DIR = "/tmp/hatz_lr/HATZ-dat"
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect"


def load_frame(path: str):
    a = np.loadtxt(path)
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    rx, ry = np.round(x, 1), np.round(y, 1)
    ux, uy = np.unique(rx), np.unique(ry)
    xi = np.searchsorted(ux, rx)
    yi = np.searchsorted(uy, ry)
    g = np.full((len(uy), len(ux)), np.nan, dtype=np.float64)
    g[yi, xi] = z
    assert not np.isnan(g).any(), f"non-regular grid in {path}"
    return ux, uy, g


def stack(dir_: str):
    files = sorted(glob.glob(os.path.join(dir_, "AVS_movie_*.dat")))
    grids = []
    ux = uy = None
    for f in files:
        ux, uy, g = load_frame(f)
        grids.append(g)
    return np.stack(grids).astype(np.float32), ux, uy, files


def main():
    os.makedirs(OUT, exist_ok=True)
    hr, hx, hy, hf = stack(HR_DIR)
    lr, lx, ly, lf = stack(LR_DIR)
    print(f"HR stack {hr.shape}  LR stack {lr.shape}")
    np.savez_compressed(
        os.path.join(OUT, "hatz_stacks.npz"),
        hr=hr, lr=lr, hx=hx, hy=hy, lx=lx, ly=ly,
    )
    print("saved", os.path.join(OUT, "hatz_stacks.npz"))
    # quick global stats
    for name, arr in [("HR", hr), ("LR", lr)]:
        print(f"{name}: mean={arr.mean():.3e} std={arr.std():.3e} "
              f"min={arr.min():.3e} max={arr.max():.3e}")


if __name__ == "__main__":
    main()
