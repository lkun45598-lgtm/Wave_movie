"""EDM preconditioning (Karras et al., 2022).

Wraps a denoising network D_θ(x, σ) with input/output scaling to stabilize training
and improve sample quality. The preconditioned network F_θ computes:

    F_θ(x, σ) = c_skip(σ) * x + c_out(σ) * D_θ(c_in(σ) * x, c_noise(σ))

where the c_* functions are derived from the noise level σ and data statistics.
"""

import torch
import torch.nn as nn


class EDMPrecondition(nn.Module):
    """EDM preconditioning wrapper for a denoising network.

    Args:
        model: The underlying denoising network D_θ(x_noisy, sigma).
               Expected signature: forward(x, sigma) -> denoised
        sigma_data: Dataset noise scale (default 0.5, tuned per dataset)
    """

    def __init__(self, model: nn.Module, sigma_data: float = 0.5):
        super().__init__()
        self.model = model
        self.sigma_data = float(sigma_data)

    def forward(
        self,
        x_noisy: torch.Tensor,
        sigma: torch.Tensor,
        x_lr: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply EDM preconditioning and denoise.

        Args:
            x_noisy: Noisy input [B, H, W, C] or [B, C, H, W]
            sigma: Noise level per sample [B] or [B, 1, 1, 1]
            x_lr: Optional LR conditioning [B, h, w, C] for super-resolution

        Returns:
            Denoised output (same shape as x_noisy)
        """
        # Ensure sigma is broadcastable: [B] -> [B, 1, 1, 1] if needed
        if sigma.ndim == 1:
            sigma = sigma[:, None, None, None]

        sigma_data_sq = self.sigma_data ** 2
        sigma_sq = sigma ** 2

        # EDM preconditioning coefficients (Eq. 7 in Karras et al.)
        c_skip = sigma_data_sq / (sigma_sq + sigma_data_sq)
        c_out = sigma * self.sigma_data / torch.sqrt(sigma_sq + sigma_data_sq)
        c_in = 1.0 / torch.sqrt(sigma_sq + sigma_data_sq)
        c_noise = 0.25 * torch.log(sigma)  # log(σ)/4 for noise conditioning

        # Preconditioned denoising. Pass LR conditioning through when provided.
        x_in = c_in * x_noisy
        c_noise_flat = c_noise.reshape(-1)  # [B]
        if x_lr is not None:
            D_out = self.model(x_in, c_noise_flat, x_lr)
        else:
            D_out = self.model(x_in, c_noise_flat)
        F_out = c_skip * x_noisy + c_out * D_out

        return F_out

    def get_scalings(self, sigma: torch.Tensor):
        """Return the c_skip, c_out, c_in, c_noise coefficients (for inspection)."""
        sigma_data_sq = self.sigma_data ** 2
        sigma_sq = sigma ** 2
        c_skip = sigma_data_sq / (sigma_sq + sigma_data_sq)
        c_out = sigma * self.sigma_data / torch.sqrt(sigma_sq + sigma_data_sq)
        c_in = 1.0 / torch.sqrt(sigma_sq + sigma_data_sq)
        c_noise = 0.25 * torch.log(sigma)
        return c_skip, c_out, c_in, c_noise
