"""WDM-paper (Yi et al. 2026) evaluation metrics, ported for seismic wavefield SR.

Replicates the metric definitions from JGR:MLC 2026 Table 1/2:
  MAE, RMSE, PSNR (fixed MAX), SSIM (K=7 sliding window), CSI (multi-threshold),
  HIMSE (high-intensity MSE), quantile absolute error, radially-averaged power
  spectral error.

Seismic adaptation: intensity thresholds are data-driven percentiles of |amplitude|
(precipitation used absolute dBZ thresholds), since wavefield amplitude scale differs.
"""
import numpy as np
from scipy.ndimage import uniform_filter


def mae(sr, hr):
    return float(np.mean(np.abs(sr - hr)))


def rmse(sr, hr):
    return float(np.sqrt(np.mean((sr - hr) ** 2)))


def mse(sr, hr):
    return float(np.mean((sr - hr) ** 2))


def rel2(sr, hr):
    """Relative L2 error: ||sr-hr||_2 / ||hr||_2 (per sample)."""
    num = np.sqrt(np.sum((sr - hr) ** 2))
    den = np.sqrt(np.sum(hr ** 2))
    return float(num / den) if den > 0 else 0.0


def psnr(sr, hr, data_max):
    """PSNR with FIXED MAX (paper uses MAX(x_HR)=80). data_max: global |amp| max."""
    mse = np.mean((sr - hr) ** 2)
    if mse <= 0:
        return float('inf')
    return float(10.0 * np.log10((data_max ** 2) / mse))


def ssim(sr, hr, K=7, data_range=None):
    """SSIM with K x K sliding window (paper uses K=7), averaged over the image."""
    if data_range is None:
        data_range = hr.max() - hr.min()
    if data_range <= 0:
        return 1.0
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu_x = uniform_filter(sr, size=K)
    mu_y = uniform_filter(hr, size=K)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = uniform_filter(sr * sr, size=K) - mu_x2
    sig_y2 = uniform_filter(hr * hr, size=K) - mu_y2
    sig_xy = uniform_filter(sr * hr, size=K) - mu_xy
    ssim_map = ((2 * mu_xy + C1) * (2 * sig_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2))
    return float(ssim_map.mean())


def csi_at(sr, hr, tau):
    """Critical Success Index at threshold tau on |amplitude|: H/(H+M+F)."""
    p, g = np.abs(sr) > tau, np.abs(hr) > tau
    H = np.sum(p & g); M = np.sum(~p & g); F = np.sum(p & ~g)
    denom = H + M + F
    return 1.0 if denom == 0 else float(H / denom)


def csi_mean(sr, hr, taus):
    return float(np.mean([csi_at(sr, hr, t) for t in taus]))


def himse(sr, hr, tau):
    """High-Intensity MSE: MSE only over pixels where |hr| > tau."""
    idx = np.abs(hr) > tau
    n = np.sum(idx)
    return float(np.mean((sr[idx] - hr[idx]) ** 2)) if n > 0 else 0.0


def power_spectrum_1d(img):
    """Radially-averaged 2D power spectrum -> 1D profile."""
    F = np.fft.fftshift(np.fft.fft2(img))
    P = np.abs(F) ** 2
    h, w = img.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(int)
    tbin = np.bincount(r.ravel(), P.ravel())
    nr = np.bincount(r.ravel())
    return tbin / np.maximum(nr, 1)


def spectral_error(sr, hr):
    """Mean |log10 PSD_sr - log10 PSD_hr| over radial wavenumbers (log-spectral dist)."""
    ps_sr = power_spectrum_1d(sr) + 1e-12
    ps_hr = power_spectrum_1d(hr) + 1e-12
    n = min(len(ps_sr), len(ps_hr))
    return float(np.mean(np.abs(np.log10(ps_sr[:n]) - np.log10(ps_hr[:n]))))
