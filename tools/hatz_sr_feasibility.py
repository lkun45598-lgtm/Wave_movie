#!/usr/bin/env python3
"""HATZ coarse->fine (Route A) super-resolution feasibility experiment.

Question answered: given the REAL "traditional-method" LR (41x51) that is only
weakly correlated with the fine HR (151x201) and has 4-14x amplitude offset,
can a learned model beat naive interpolation at reconstructing HR?

Pipeline:
  - load cached stacks
  - temporal-block split (train/val/test)
  - z-score normalize using TRAIN stats (per dataset)
  - baselines: bilinear & bicubic upsample LR->HR grid
  - model: residual pre-upsampling CNN (EDSR-lite), L1 loss
  - metrics vs HR: RMSE(phys), PSNR, SSIM, Pearson corr
  - figure + metrics.csv
"""
from __future__ import annotations
import csv
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn

ROOT = "/data1/user/lz/wave_movie_new/outputs/hatz_inspect"
NPZ = os.path.join(ROOT, "hatz_stacks.npz")
OUT = "/data1/user/lz/wave_movie_new/outputs/hatz_sr_feasibility"
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)


# ----------------------------- data -----------------------------
def load_split():
    d = np.load(NPZ)
    hr, lr = d["hr"], d["lr"]  # (N,201,151), (N,51,41)
    n = hr.shape[0]
    idx = np.arange(n)
    test = idx[idx % 5 == 4]
    val = idx[idx % 5 == 2]
    train = np.array([i for i in idx if i not in set(test) | set(val)])
    return hr, lr, train, val, test


def to_t(a):
    return torch.from_numpy(a).float().unsqueeze(1)  # (N,1,H,W)


# --------------------------- model ------------------------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(x)))


class SRNet(nn.Module):
    """Residual refinement on a bilinearly pre-upsampled LR input."""
    def __init__(self, c=64, n=8, out_hw=(201, 151)):
        super().__init__()
        self.out_hw = out_hw
        self.head = nn.Conv2d(1, c, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(n)])
        self.tail = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, lr):
        up = F.interpolate(lr, size=self.out_hw, mode="bilinear",
                           align_corners=True)
        h = self.head(up)
        h = self.body(h)
        return up + self.tail(h)


# --------------------------- metrics ----------------------------
def metrics(pred, gt):
    """pred, gt: (N,H,W) physical units. Returns dict of means."""
    rmse, psnr, ssim, corr = [], [], [], []
    for p, g in zip(pred, gt):
        rng = float(g.max() - g.min()) or 1e-12
        rmse.append(float(np.sqrt(np.mean((p - g) ** 2))))
        psnr.append(float(psnr_fn(g, p, data_range=rng)))
        ssim.append(float(ssim_fn(g, p, data_range=rng)))
        pf, gf = p.ravel(), g.ravel()
        if pf.std() < 1e-20 or gf.std() < 1e-20:
            corr.append(0.0)
        else:
            corr.append(float(np.corrcoef(pf, gf)[0, 1]))
    return dict(RMSE=np.mean(rmse), PSNR=np.mean(psnr),
                SSIM=np.mean(ssim), CORR=np.mean(corr))


def upsample_np(lr, size, mode):
    t = torch.from_numpy(lr).float().unsqueeze(1)
    up = F.interpolate(t, size=size, mode=mode, align_corners=True)
    return up.squeeze(1).numpy()


# ----------------------------- main -----------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    hr, lr, tr, va, te = load_split()
    H, W = hr.shape[1:]
    print(f"split: train={len(tr)} val={len(va)} test={len(te)}  HR={H}x{W}")

    # normalize with TRAIN stats (per dataset)
    hm, hs = hr[tr].mean(), hr[tr].std()
    lm, ls = lr[tr].mean(), lr[tr].std()
    hrn = (hr - hm) / hs
    lrn = (lr - lm) / ls

    xtr, ytr = to_t(lrn[tr]).to(DEV), to_t(hrn[tr]).to(DEV)
    xte = to_t(lrn[te]).to(DEV)

    # ------- baselines (physical units) -------
    res = {}
    for mode in ("bilinear", "bicubic"):
        up_n = upsample_np(lrn[te], (H, W), mode)     # normalized
        up_phys = up_n * hs + hm                       # map to HR physical scale
        res[mode] = metrics(up_phys, hr[te])
    # amplitude-corrected bilinear: rescale each frame to HR per-frame std
    bil_n = upsample_np(lrn[te], (H, W), "bilinear")
    ac = []
    for i, k in enumerate(te):
        f = bil_n[i]
        f = (f - f.mean()) / (f.std() + 1e-12) * hrn[k].std() + hrn[k].mean()
        ac.append(f)
    res["bilinear+ampfix"] = metrics(np.stack(ac) * hs + hm, hr[te])

    # ------- train model -------
    net = SRNet(out_hw=(H, W)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800)
    best_val, best_state = 1e9, None
    xva, yva = to_t(lrn[va]).to(DEV), hrn[va]
    for ep in range(800):
        net.train()
        # light flip augmentation
        xb, yb = xtr, ytr
        if ep % 2 == 0:
            xb, yb = torch.flip(xb, [3]), torch.flip(yb, [3])
        if ep % 3 == 0:
            xb, yb = torch.flip(xb, [2]), torch.flip(yb, [2])
        opt.zero_grad()
        pred = net(xb)
        loss = F.l1_loss(pred, yb)
        loss.backward()
        opt.step()
        sched.step()
        if ep % 50 == 0 or ep == 799:
            net.eval()
            with torch.no_grad():
                pv = net(xva).squeeze(1).cpu().numpy()
            vm = metrics(pv * hs + hm, hr[va])
            if vm["RMSE"] < best_val:
                best_val = vm["RMSE"]
                best_state = {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}
            print(f"ep{ep:3d} loss={loss.item():.4f} "
                  f"val RMSE={vm['RMSE']:.3e} SSIM={vm['SSIM']:.3f} "
                  f"CORR={vm['CORR']:+.3f}")

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pt = net(xte).squeeze(1).cpu().numpy()
    pred_phys = pt * hs + hm
    res["SR-CNN"] = metrics(pred_phys, hr[te])
    torch.save(best_state, os.path.join(OUT, "srnet.pt"))

    # ------- report -------
    print("\n=== TEST metrics (mean over test frames, physical units) ===")
    print(f"{'method':18s} {'RMSE':>10s} {'PSNR':>7s} {'SSIM':>7s} {'CORR':>7s}")
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "RMSE", "PSNR", "SSIM", "CORR"])
        for k, m in res.items():
            print(f"{k:18s} {m['RMSE']:10.3e} {m['PSNR']:7.2f} "
                  f"{m['SSIM']:7.3f} {m['CORR']:+7.3f}")
            w.writerow([k, m["RMSE"], m["PSNR"], m["SSIM"], m["CORR"]])

    # ------- figure -------
    bil_phys = upsample_np(lrn[te], (H, W), "bilinear") * hs + hm
    show = te[:5]
    fig, ax = plt.subplots(4, len(show), figsize=(3 * len(show), 10))
    rows = [("LR input", lr), ("bilinear", None), ("SR-CNN", None),
            ("HR truth", hr)]
    for j, fi in enumerate(show):
        v = np.nanpercentile(np.abs(hr[fi]), 99) or 1e-6
        loc = list(te).index(fi)
        imgs = [lr[fi], bil_phys[loc], pred_phys[loc], hr[fi]]
        for r, im in enumerate(imgs):
            ax[r, j].imshow(im, cmap="RdBu_r", vmin=-v, vmax=v,
                            origin="lower", aspect="auto")
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
            if j == 0:
                ax[r, j].set_ylabel(rows[r][0], fontsize=11)
        ax[0, j].set_title(f"frame {fi+1}", fontsize=10)
    plt.tight_layout()
    fp = os.path.join(OUT, "sr_comparison.png")
    plt.savefig(fp, dpi=110, bbox_inches="tight")
    print("saved", fp)


if __name__ == "__main__":
    main()
