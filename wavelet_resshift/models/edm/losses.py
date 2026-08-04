"""EDM training loss (Karras et al., 2022).

Denoising loss with EDM weighting: L = E[λ(σ) * ||D_θ(x + n, σ) - x||²]
where λ(σ) = (σ² + σ_data²) / (σ * σ_data)² balances contributions across noise levels.
"""

import torch
import torch.nn as nn


class EDMLoss(nn.Module):
    """EDM denoising loss with noise-level-dependent weighting.

    Args:
        model: Preconditioned EDM model F_θ(x_noisy, σ) -> x_denoised
        sigma_data: Dataset noise scale (default 0.5)
    """

    def __init__(self, model: nn.Module, sigma_data: float = 0.5):
        super().__init__()
        self.model = model
        self.sigma_data = float(sigma_data)

    def forward(
        self,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        noise: torch.Tensor = None,
    ) -> dict:
        """Compute EDM training loss.

        Args:
            x_clean: Clean data [B, H, W, C] or [B, C, H, W]
            sigma: Noise levels per sample [B]
            noise: Optional pre-generated noise (same shape as x_clean)

        Returns:
            dict with keys:
                loss: Scalar loss
                mse: Unweighted MSE (for logging)
                weight: Mean loss weight (for logging)
        """
        if noise is None:
            noise = torch.randn_like(x_clean)

        # Add noise: x_noisy = x + σ * n
        if sigma.ndim == 1:
            # Broadcast sigma to match x_clean shape
            if x_clean.shape[-1] in (1, 3):  # NHWC heuristic
                sigma_expanded = sigma[:, None, None, None]
            else:  # NCHW
                sigma_expanded = sigma[:, None, None, None]
        else:
            sigma_expanded = sigma

        x_noisy = x_clean + sigma_expanded * noise

        # Denoise
        x_denoised = self.model(x_noisy, sigma)

        # Compute loss weight: λ(σ) = (σ² + σ_data²) / (σ * σ_data)²
        sigma_data_sq = self.sigma_data ** 2
        sigma_sq = sigma ** 2
        weight = (sigma_sq + sigma_data_sq) / ((sigma * self.sigma_data) ** 2)

        # Weighted MSE
        mse = (x_denoised - x_clean) ** 2
        mse_per_sample = mse.flatten(1).mean(dim=1)  # [B]
        weighted_loss = (weight * mse_per_sample).mean()

        return {
            "loss": weighted_loss,
            "mse": mse_per_sample.mean().item(),
            "weight": weight.mean().item(),
        }


class EDMSRLoss(nn.Module):
    """EDM loss for super-resolution with LR conditioning.

    Expects model(x_noisy, sigma, x_lr) -> x_hr_denoised
    """

    def __init__(self, model: nn.Module, sigma_data: float = 0.5):
        super().__init__()
        self.model = model
        self.sigma_data = float(sigma_data)

    def forward(
        self,
        x_hr_clean: torch.Tensor,
        x_lr: torch.Tensor,
        sigma: torch.Tensor,
        noise: torch.Tensor = None,
    ) -> dict:
        """Compute conditional EDM SR loss.

        Args:
            x_hr_clean: Clean HR target [B, H, W, C]
            x_lr: LR condition [B, h, w, C]
            sigma: Noise levels [B]
            noise: Optional noise

        Returns:
            Loss dict
        """
        if noise is None:
            noise = torch.randn_like(x_hr_clean)

        if sigma.ndim == 1:
            sigma_expanded = sigma[:, None, None, None]
        else:
            sigma_expanded = sigma

        x_noisy = x_hr_clean + sigma_expanded * noise
        x_denoised = self.model(x_noisy, sigma, x_lr)

        # EDM weighting
        sigma_data_sq = self.sigma_data ** 2
        sigma_sq = sigma ** 2
        weight = (sigma_sq + sigma_data_sq) / ((sigma * self.sigma_data) ** 2)

        mse = (x_denoised - x_hr_clean) ** 2
        mse_per_sample = mse.flatten(1).mean(dim=1)
        weighted_loss = (weight * mse_per_sample).mean()

        return {
            "loss": weighted_loss,
            "mse": mse_per_sample.mean().item(),
            "weight": weight.mean().item(),
        }
