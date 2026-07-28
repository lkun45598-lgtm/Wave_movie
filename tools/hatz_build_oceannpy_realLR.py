#!/usr/bin/env python3
"""Build an OceanNPY dataset from the REAL traditional LR + HR (user's request).

Pairing: HR_i  <->  LR_{i-2}   (verified constant +2 frame offset; drop the
first 3 HR frames that sit on the temporal-filter edge). Target = raw HR.
HR cropped to 200x148 (div by scale 4); real LR resampled to 50x37 = HR/4.
PGN normalization in the loader absorbs the ~4.4x amplitude difference, so we
write raw physical values here. Interleaved split so every time-regime (early/
mid/late) appears in train/valid/test.

Layout (consumed by datasets/OceanNPY.py):
  root/{train,valid,test}/{hr,lr}/Vz/hatz_XXXXXX.npy   each [H,W] float32
  root/static_variables/{hr,lr}/{00_lon_rho,10_lat_rho,20_z,30_mask_rho}.npy
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

SRC = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect/hatz_stacks.npz"
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_oceannpy_realLR_vz_4x"
SCALE = 4
HRH, HRW = 200, 148            # HR crop (divisible by scale)
LRH, LRW = HRH // SCALE, HRW // SCALE   # 50 x 37
OFFSET = 2                     # HR_i <-> LR_{i-OFFSET}
DROP_HEAD = 3                  # drop HR frames 0,1,2 (filter edge)


def resample(stack_np, size):
    t = torch.from_numpy(stack_np).float().unsqueeze(1)          # [N,1,h,w]
    r = F.interpolate(t, size=size, mode="bilinear", align_corners=True)
    return r.squeeze(1).numpy()


def main():
    d = np.load(SRC)
    hr, lr = d["hr"], d["lr"]            # (100,201,151),(100,51,41)
    hx, hy, lx, ly = d["hx"], d["hy"], d["lx"], d["ly"]
    N = hr.shape[0]

    hr_c = hr[:, :HRH, :HRW]                       # crop HR -> (N,200,148)
    lr_r = resample(lr, (LRH, LRW))                # resample LR -> (N,50,37)

    # build paired sample list: sample k -> HR frame i, LR frame i-OFFSET
    pairs = []
    for i in range(DROP_HEAD, N):
        j = i - OFFSET
        if 0 <= j < N:
            pairs.append((i, j))
    print(f"{len(pairs)} paired samples (HR_i <-> LR_(i-{OFFSET}), dropped first {DROP_HEAD})")

    # interleaved split: every regime represented
    def split_of(k):
        m = k % 5
        return "test" if m == 4 else ("valid" if m == 2 else "train")

    for sp in ("train", "valid", "test"):
        for res in ("hr", "lr"):
            os.makedirs(os.path.join(OUT, sp, res, "Vz"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "static_variables", "hr"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "static_variables", "lr"), exist_ok=True)

    counts = {"train": 0, "valid": 0, "test": 0}
    for k, (i, j) in enumerate(pairs):
        sp = split_of(k)
        stem = f"hatz_{k:06d}.npy"
        np.save(os.path.join(OUT, sp, "hr", "Vz", stem), hr_c[i].astype(np.float32))
        np.save(os.path.join(OUT, sp, "lr", "Vz", stem), lr_r[j].astype(np.float32))
        counts[sp] += 1
    print("split counts:", counts)

    # static variables (1D lon/lat, zero bathy, all-ocean mask)
    lon_hr = hx[:HRW].astype(np.float32); lat_hr = hy[:HRH].astype(np.float32)
    lon_lr = np.linspace(lx[0], lx[-1], LRW, dtype=np.float32)
    lat_lr = np.linspace(ly[0], ly[-1], LRH, dtype=np.float32)
    np.save(f"{OUT}/static_variables/hr/00_lon_rho.npy", lon_hr)
    np.save(f"{OUT}/static_variables/hr/10_lat_rho.npy", lat_hr)
    np.save(f"{OUT}/static_variables/hr/20_z.npy", np.zeros((HRH, HRW), np.float32))
    np.save(f"{OUT}/static_variables/hr/30_mask_rho.npy", np.ones((HRH, HRW), np.float32))
    np.save(f"{OUT}/static_variables/lr/00_lon_rho.npy", lon_lr)
    np.save(f"{OUT}/static_variables/lr/10_lat_rho.npy", lat_lr)
    np.save(f"{OUT}/static_variables/lr/20_z.npy", np.zeros((LRH, LRW), np.float32))
    np.save(f"{OUT}/static_variables/lr/30_mask_rho.npy", np.ones((LRH, LRW), np.float32))

    print(f"HR shape {hr_c.shape[1:]}, LR shape {lr_r.shape[1:]}, scale {SCALE}")
    print("dataset_root:", OUT)


if __name__ == "__main__":
    main()
