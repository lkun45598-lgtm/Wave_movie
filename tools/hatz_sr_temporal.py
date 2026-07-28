#!/usr/bin/env python3
"""Temporal-window SR test for HATZ.

Rationale: LR was produced from HR via a TEMPORAL FFT bandpass (per-node time
series, 13-50s). Each LR frame therefore mixes many HR times, so a single-frame
LR->HR model cannot invert it. Here we feed a window of T consecutive LR frames
and predict the HR center frame. We test two targets:
  (a) raw HR             (broadband -- partially unrecoverable)
  (b) bandpass HR        (same band as LR -- the physically recoverable target)
Compared against the single-frame baseline (corr ~0.20).
"""
from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn

ROOT = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect"
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_sr_temporal"
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
T = 7            # temporal window (odd)
H, W = 201, 151


def temporal_bandpass(stack, dt=4.0, f_lo=0.02, f_hi=0.075):
    n = stack.shape[0]
    freqs = np.fft.rfftfreq(n, d=dt)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    F_ = np.fft.rfft(stack, axis=0); F_[~mask] = 0
    return np.fft.irfft(F_, n=n, axis=0).astype(np.float32)


class ResBlock(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c1 = nn.Conv2d(c, c, 3, 1, 1); s.c2 = nn.Conv2d(c, c, 3, 1, 1)
    def forward(s, x): return x + s.c2(F.relu(s.c1(x)))


class TSRNet(nn.Module):
    def __init__(s, tin, c=64, n=8):
        super().__init__()
        s.head = nn.Conv2d(tin, c, 3, 1, 1)
        s.body = nn.Sequential(*[ResBlock(c) for _ in range(n)])
        s.tail = nn.Conv2d(c, 1, 3, 1, 1)
    def forward(s, lrwin):  # lrwin: (B,T,51,41)
        up = F.interpolate(lrwin, size=(H, W), mode="bilinear", align_corners=True)
        center = up[:, up.shape[1] // 2:up.shape[1] // 2 + 1]
        return center + s.tail(s.body(s.head(up)))


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() < 1e-20 or b.std() < 1e-20: return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def build(lr, hr):
    """Windows centered on each valid frame -> (X:(M,T,51,41), Y:(M,201,151), idx)."""
    half = T // 2
    xs, ys, idx = [], [], []
    for i in range(half, 100 - half):
        xs.append(lr[i - half:i + half + 1])
        ys.append(hr[i]); idx.append(i)
    return np.stack(xs), np.stack(ys), np.array(idx)


def run(lr, hr, tag):
    X, Y, idx = build(lr, hr)
    te = np.array([k for k, i in enumerate(idx) if i % 5 == 4])
    va = np.array([k for k, i in enumerate(idx) if i % 5 == 2])
    tr = np.array([k for k in range(len(idx)) if k not in set(te) | set(va)])
    lm, ls = lr[[i for i in idx[tr]]].mean(), lr[[i for i in idx[tr]]].std()
    hm, hs = Y[tr].mean(), Y[tr].std()
    Xn = (X - lm) / ls; Yn = (Y - hm) / hs
    xt = torch.tensor(Xn).float().to(DEV); yt = torch.tensor(Yn[:, None]).float().to(DEV)
    net = TSRNet(T).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1000)
    best, bs = 1e9, None
    for ep in range(1000):
        net.train()
        xb, yb = xt[tr], yt[tr]
        if ep % 2 == 0: xb, yb = torch.flip(xb, [3]), torch.flip(yb, [3])
        opt.zero_grad(); loss = F.l1_loss(net(xb), yb); loss.backward(); opt.step(); sch.step()
        if ep % 100 == 0 or ep == 999:
            net.eval()
            with torch.no_grad():
                pv = net(xt[va]).squeeze(1).cpu().numpy() * hs + hm
            c = np.mean([corr(pv[j], Y[va][j]) for j in range(len(va))])
            r = np.mean([np.sqrt(np.mean((pv[j] - Y[va][j]) ** 2)) for j in range(len(va))])
            if r < best: best, bs = r, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(bs); net.eval()
    with torch.no_grad():
        pt = net(xt[te]).squeeze(1).cpu().numpy() * hs + hm
    gt = Y[te]
    cc = np.mean([corr(pt[j], gt[j]) for j in range(len(te))])
    ss = np.mean([ssim_fn(gt[j], pt[j], data_range=float(gt[j].max() - gt[j].min()) or 1e-9) for j in range(len(te))])
    rm = np.mean([np.sqrt(np.mean((pt[j] - gt[j]) ** 2)) for j in range(len(te))])
    print(f"[{tag}]  test  CORR={cc:+.3f}  SSIM={ss:.3f}  RMSE={rm:.3e}")
    return cc, ss


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.load(os.path.join(ROOT, "hatz_stacks.npz"))
    hr, lr = d["hr"], d["lr"]
    hr_bp = temporal_bandpass(hr)
    print(f"Temporal-window T={T}. Single-frame baseline was CORR=+0.20 SSIM=0.58\n")
    run(lr, hr, "target=raw HR      ")
    run(lr, hr_bp, "target=bandpass HR ")


if __name__ == "__main__":
    main()
