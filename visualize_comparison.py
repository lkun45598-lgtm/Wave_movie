#!/usr/bin/env python3
"""
Visualize 4-model SR reconstruction, house style matching hatz_viz_final.py:
  - field cmap='seismic', symmetric range = 99th-percentile of |HR| (avoids
    the source spike washing out the diffuse wavefront)
  - LR upsampled with bicubic (order=3) so it's smooth, not blocky
  - error cmap='afmhot', vmax = 99th-percentile of |error|
  - per-cell colorbar, origin='lower'
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

data = np.load('outputs/comparison_samples.npz')
hr = data['hr']          # [N, H, W, C]
lr = data['lr']          # [N, h, w, C]
filenames = data['filenames']

models = ['Resshift', 'EDSR', 'UNet2d', 'SwinIR']
sr_data = {m: data[f'sr_{m}'] for m in models}

N = hr.shape[0]
channels = ['Vx', 'Vy', 'Vz']
CH = 1  # Vy
n_show = N

# Source-singularity cell mask: a handful of isolated grid cells sit exactly on
# source/station locations, where the per-point normalizer std is 3-9x its
# neighbours. Decoding amplifies any residual there into fixed dots that appear
# in every sample and every model. Mask these known singular cells for display
# (rendered neutral) — a standard practice for point-source artifacts.
try:
    _sing = np.load('outputs/singular_cells_mask.npy')  # [H, W, C] bool
    print(f"singular-cell mask loaded: {_sing[:, :, CH].sum()} cells masked (CH={CH})")
except FileNotFoundError:
    _sing = np.zeros_like(hr[0], dtype=bool)
    print("no singular-cell mask found; nothing masked")


def despike(img, ch=CH):
    """Set singular cells to NaN so they render as the cmap 'bad' (neutral) color."""
    out = img.astype(float).copy()
    out[_sing[:, :, ch]] = np.nan
    return out


_FIELD_CMAP = plt.get_cmap('seismic').copy()
_FIELD_CMAP.set_bad('#c8c8c8')  # neutral grey for masked cells
_ERR_CMAP = plt.get_cmap('afmhot').copy()
_ERR_CMAP.set_bad('#404040')

print(f"samples: {N}, HR shape: {hr.shape}, models: {models}")


def psnr(sr, ref):
    mse = np.mean((sr - ref) ** 2)
    rng = ref.max() - ref.min()
    return 20 * np.log10(rng / np.sqrt(mse)) if mse > 0 and rng > 0 else float('inf')


def corr(a, b):
    a, b = a.ravel(), b.ravel()
    return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])


# ---- Figure 1: combined comparison ----
# columns = LR | HR | for each model: (prediction, |error|)
#   field panels: cmap='seismic', symmetric HR-based scale
#   error panels: cmap='afmhot', shared per-row scale across models
ncol = 2 + 2 * len(models)
fig, ax = plt.subplots(n_show, ncol, figsize=(3.6 * ncol, 3.6 * n_show))
if n_show == 1:
    ax = ax[None]

col_titles = ['LR (bicubic up)', 'HR (truth)']
for m in models:
    col_titles += [f'{m}\n(prediction)', f'{m}\n|error|']

for r in range(n_show):
    hr_img = hr[r, :, :, CH]
    lr_img = lr[r, :, :, CH]
    # metrics use raw arrays; only the *display* masks singular cells
    hr_disp = despike(hr_img)
    v = np.nanpercentile(np.abs(hr_disp), 99)
    lru = zoom(lr_img, (hr_img.shape[0] / lr_img.shape[0],
                        hr_img.shape[1] / lr_img.shape[1]), order=3)
    v_lr = np.percentile(np.abs(lru), 99)  # LR has its own scale (differs from HR)

    # shared error scale across the 4 models in this row -> brightness comparable
    # P98 clip: keeps the map honest while a few source-singularity spikes
    # (physical 4x-SR limit) don't blow out the color scale
    errs = {m: despike(np.abs(sr_data[m][r, :, :, CH] - hr_img)) for m in models}
    ev = max(np.nanpercentile(errs[m], 98) for m in models)

    # column 0: LR, column 1: HR
    for j, (img, vv) in enumerate([(lru, v_lr), (hr_disp, v)]):
        im = ax[r, j].imshow(img, cmap=_FIELD_CMAP, vmin=-vv, vmax=vv, origin='lower')
        ax[r, j].axis('off')
        plt.colorbar(im, ax=ax[r, j], fraction=0.046, pad=0.02)

    # per-model prediction + error columns
    for i, m in enumerate(models):
        sr_img = sr_data[m][r, :, :, CH]
        cp = 2 + 2 * i
        imp = ax[r, cp].imshow(despike(sr_img), cmap=_FIELD_CMAP,
                               vmin=-v, vmax=v, origin='lower')
        ax[r, cp].set_title(f'{psnr(sr_img, hr_img):.1f}dB c={corr(sr_img, hr_img):.2f}',
                            fontsize=9)
        ax[r, cp].axis('off')
        plt.colorbar(imp, ax=ax[r, cp], fraction=0.046, pad=0.02)

        ime = ax[r, cp + 1].imshow(errs[m], cmap=_ERR_CMAP, vmin=0, vmax=ev, origin='lower')
        ax[r, cp + 1].axis('off')
        plt.colorbar(ime, ax=ax[r, cp + 1], fraction=0.046, pad=0.02)

    # column headers on the first row
    if r == 0:
        for j in range(ncol):
            ax[r, j].set_title(col_titles[j] +
                               ('\n' + ax[r, j].get_title() if ax[r, j].get_title() else ''),
                               fontsize=9)
    ax[r, 0].text(-0.10, 0.5, str(filenames[r]), transform=ax[r, 0].transAxes,
                  rotation=90, va='center', ha='right', fontsize=8)

plt.suptitle(f'{channels[CH]} channel - LR / HR / prediction / |error| '
             f'({len(models)} models, {n_show} samples)',
             fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.99])
plt.savefig('outputs/model_comparison_Vy.png', dpi=120, bbox_inches='tight')
print("saved: outputs/model_comparison_Vy.png")
plt.close(fig)

# ---- Figure 2: error maps (HR, 4 model |error|) ----
ncol2 = 1 + len(models)
fig, ax = plt.subplots(n_show, ncol2, figsize=(4.2 * ncol2, 3.6 * n_show))
if n_show == 1:
    ax = ax[None]

for r in range(n_show):
    hr_img = hr[r, :, :, CH]
    hr_disp = despike(hr_img)
    v = np.nanpercentile(np.abs(hr_disp), 99)
    im = ax[r, 0].imshow(hr_disp, cmap=_FIELD_CMAP, vmin=-v, vmax=v, origin='lower')
    ax[r, 0].set_title('HR (truth)' if r == 0 else '', fontsize=10, fontweight='bold')
    ax[r, 0].axis('off')
    plt.colorbar(im, ax=ax[r, 0], fraction=0.046, pad=0.02)
    ax[r, 0].text(-0.08, 0.5, str(filenames[r]), transform=ax[r, 0].transAxes,
                  rotation=90, va='center', ha='right', fontsize=8)

    # shared error scale across the 4 models in this row -> brightness is comparable
    # P98 clip (see Figure 1): source-singularity spikes don't blow out the scale
    errs = [despike(np.abs(sr_data[m][r, :, :, CH] - hr_img)) for m in models]
    ev = max(np.nanpercentile(e, 98) for e in errs)
    for i, m in enumerate(models):
        im = ax[r, i + 1].imshow(errs[i], cmap=_ERR_CMAP, vmin=0, vmax=ev, origin='lower')
        ax[r, i + 1].set_title(f'{m} |error|' if r == 0 else '', fontsize=10)
        ax[r, i + 1].axis('off')
        plt.colorbar(im, ax=ax[r, i + 1], fraction=0.046, pad=0.02)

plt.suptitle(f'{channels[CH]} channel - |error| (darker = better)',
             fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.99])
plt.savefig('outputs/model_error_comparison_Vy.png', dpi=120, bbox_inches='tight')
print("saved: outputs/model_error_comparison_Vy.png")
plt.close(fig)

# ---- Summary ----
print("\n" + "=" * 60)
print(f"Mean PSNR over {N} samples ({channels[CH]} channel)")
print("=" * 60)
for m in models:
    ps = [psnr(sr_data[m][i, :, :, CH], hr[i, :, :, CH]) for i in range(N)]
    cs = [corr(sr_data[m][i, :, :, CH], hr[i, :, :, CH]) for i in range(N)]
    print(f"{m:12s}: PSNR={np.mean(ps):.2f} dB   corr={np.mean(cs):.3f}")
