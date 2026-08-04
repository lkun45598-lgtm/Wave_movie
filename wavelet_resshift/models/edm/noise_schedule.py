"""EDM noise schedule and sampling utilities (Karras et al., 2022).

Defines the continuous noise schedule σ(t) and discrete timestep sampling for training
and inference. Key parameters:
  - σ_min: Minimum noise level (default 0.002)
  - σ_max: Maximum noise level (default 80)
  - ρ: Schedule power (default 7 for good perceptual quality)
"""

import torch
import numpy as np


class EDMNoiseSchedule:
    """EDM continuous noise schedule with power-law discretization.

    σ(t) = (σ_max^(1/ρ) + t * (σ_min^(1/ρ) - σ_max^(1/ρ)))^ρ

    where t ∈ [0, 1] and ρ controls the density of steps (ρ=7 concentrates steps
    at low noise, improving perceptual quality).
    """

    def __init__(
        self,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        sigma_data: float = 0.5,
    ):
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.rho = float(rho)
        self.sigma_data = float(sigma_data)

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        """Compute noise level σ(t) for normalized time t ∈ [0, 1].

        Args:
            t: Normalized time [B] or scalar

        Returns:
            Noise level σ [B] or scalar
        """
        rho_inv = 1.0 / self.rho
        sigma_min_rho = self.sigma_min ** rho_inv
        sigma_max_rho = self.sigma_max ** rho_inv
        sigma = (sigma_max_rho + t * (sigma_min_rho - sigma_max_rho)) ** self.rho
        return sigma

    def sample_training_sigmas(
        self,
        batch_size: int,
        device: torch.device,
        P_mean: float = -1.2,
        P_std: float = 1.2,
    ) -> torch.Tensor:
        """Sample noise levels for training using log-normal distribution.

        Args:
            batch_size: Number of samples
            device: Target device
            P_mean: Mean of log(σ) (default -1.2)
            P_std: Std of log(σ) (default 1.2)

        Returns:
            Sampled σ values [B]
        """
        # Sample ln(σ) ~ N(P_mean, P_std^2) and exponentiate
        ln_sigma = torch.randn(batch_size, device=device) * P_std + P_mean
        sigma = torch.exp(ln_sigma).clamp(self.sigma_min, self.sigma_max)
        return sigma

    def discrete_schedule(self, num_steps: int) -> torch.Tensor:
        """Generate discrete σ schedule for inference.

        Args:
            num_steps: Number of diffusion steps

        Returns:
            Tensor of σ values [num_steps + 1], from σ_max to σ_min to 0
        """
        rho_inv = 1.0 / self.rho
        sigma_min_rho = self.sigma_min ** rho_inv
        sigma_max_rho = self.sigma_max ** rho_inv

        # Discretize t ∈ [0, 1] into num_steps + 1 points
        t = torch.linspace(0, 1, num_steps + 1)
        sigmas = (sigma_max_rho + t * (sigma_min_rho - sigma_max_rho)) ** self.rho

        # Append σ=0 for the final step (exact denoising)
        sigmas = torch.cat([sigmas, torch.zeros(1)])
        return sigmas

    def get_loss_weight(self, sigma: torch.Tensor) -> torch.Tensor:
        """Compute EDM loss weighting λ(σ) = (σ^2 + σ_data^2) / (σ * σ_data)^2.

        Args:
            sigma: Noise level [B]

        Returns:
            Loss weight [B]
        """
        sigma_data_sq = self.sigma_data ** 2
        sigma_sq = sigma ** 2
        weight = (sigma_sq + sigma_data_sq) / ((sigma * self.sigma_data) ** 2)
        return weight


def get_edm_sigmas_karras(
    num_steps: int,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Convenience function: generate Karras et al. (2022) σ schedule.

    Returns:
        Tensor [num_steps + 1] from σ_max down to 0
    """
    schedule = EDMNoiseSchedule(sigma_min, sigma_max, rho)
    return schedule.discrete_schedule(num_steps).to(device)
