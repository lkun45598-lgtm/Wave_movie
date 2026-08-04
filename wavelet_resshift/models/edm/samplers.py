"""EDM samplers: Heun, DPM++ 2M, DPM++ 2S-a (Karras et al., 2022).

High-order ODE solvers for diffusion sampling with improved efficiency and quality.
All samplers take a preconditioned model F_θ(x, σ) and a noise schedule.
"""

import torch
from typing import Callable, Optional


def edm_sampler_heun(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_noisy: torch.Tensor,
    sigmas: torch.Tensor,
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float('inf'),
    s_noise: float = 1.0,
) -> torch.Tensor:
    """Heun's 2nd order method (Algorithm 1 in Karras et al. 2022).

    Args:
        model: Preconditioned denoiser F_θ(x, σ) -> denoised x
        x_noisy: Initial noisy sample [B, H, W, C]
        sigmas: Noise schedule [num_steps + 1], from σ_max to 0
        s_churn: Stochasticity strength (0 = deterministic)
        s_tmin, s_tmax: Range for stochastic noise injection
        s_noise: Noise scale multiplier

    Returns:
        Denoised sample [B, H, W, C]
    """
    x = x_noisy
    for i in range(len(sigmas) - 1):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]

        # Optional stochastic noise injection
        if s_tmin <= sigma_cur <= s_tmax:
            gamma = min(s_churn / (len(sigmas) - 1), 2 ** 0.5 - 1)
            sigma_hat = sigma_cur * (1 + gamma)
            x = x + torch.randn_like(x) * (sigma_hat ** 2 - sigma_cur ** 2) ** 0.5 * s_noise
        else:
            sigma_hat = sigma_cur

        # Euler step
        denoised = model(x, sigma_hat.expand(x.shape[0]))
        d = (x - denoised) / sigma_hat
        x_euler = x + d * (sigma_next - sigma_hat)

        if sigma_next == 0:
            x = x_euler
        else:
            # Heun's correction (2nd order)
            denoised_next = model(x_euler, sigma_next.expand(x.shape[0]))
            d_next = (x_euler - denoised_next) / sigma_next
            x = x + (d + d_next) / 2 * (sigma_next - sigma_hat)

    return x


def edm_sampler_dpmpp_2m(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_noisy: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """DPM++ 2M sampler (2nd order multistep, deterministic).

    More efficient than Heun with similar quality. Uses a 2-step predictor-corrector
    with exponential integrator formulation.

    Args:
        model: Preconditioned denoiser F_θ(x, σ)
        x_noisy: Initial sample [B, H, W, C]
        sigmas: Noise schedule [num_steps + 1]

    Returns:
        Denoised sample
    """
    x = x_noisy
    old_denoised = None

    for i in range(len(sigmas) - 1):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]

        denoised = model(x, sigma_cur.expand(x.shape[0]))

        if sigma_next == 0:
            # Final step: exact denoising
            x = denoised
        else:
            # DPM++ 2M multistep
            t_cur = sigma_cur.log()
            t_next = sigma_next.log()
            h = t_next - t_cur

            if old_denoised is None or i == 0:
                # Euler step for first iteration
                x = (sigma_next / sigma_cur) * x - torch.expm1(-h) * denoised
            else:
                # 2nd order correction using previous denoised
                h_last = t_cur - sigmas[i - 1].log()
                r = h_last / h
                denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
                x = (sigma_next / sigma_cur) * x - torch.expm1(-h) * denoised_d

        old_denoised = denoised

    return x


def edm_sampler_dpmpp_2s(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_noisy: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """DPM++ 2S-a sampler (2nd order singlestep ancestral).

    Slightly slower than 2M but can handle stochastic sampling better.

    Args:
        model: Preconditioned denoiser F_θ(x, σ)
        x_noisy: Initial sample [B, H, W, C]
        sigmas: Noise schedule [num_steps + 1]

    Returns:
        Denoised sample
    """
    x = x_noisy

    for i in range(len(sigmas) - 1):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]

        denoised = model(x, sigma_cur.expand(x.shape[0]))

        if sigma_next == 0:
            x = denoised
        else:
            # Midpoint method (2-stage Runge-Kutta)
            t_cur = sigma_cur.log()
            t_next = sigma_next.log()
            h = t_next - t_cur

            # Predict at midpoint
            sigma_mid = (sigma_cur * sigma_next) ** 0.5
            t_mid = sigma_mid.log()
            h_mid = t_mid - t_cur

            x_mid = (sigma_mid / sigma_cur) * x - torch.expm1(-h_mid) * denoised
            denoised_mid = model(x_mid, sigma_mid.expand(x.shape[0]))

            # Corrector step using midpoint derivative
            x = (sigma_next / sigma_cur) * x - torch.expm1(-h) * denoised_mid

    return x


def sample_edm(
    model: Callable,
    shape: tuple,
    num_steps: int = 50,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    sampler: str = "heun",
    device: str = "cuda",
    **sampler_kwargs,
) -> torch.Tensor:
    """High-level interface for EDM sampling.

    Args:
        model: Preconditioned EDM model
        shape: Output shape (B, H, W, C)
        num_steps: Number of diffusion steps
        sigma_min, sigma_max, rho: Noise schedule params
        sampler: "heun", "dpmpp_2m", or "dpmpp_2s"
        device: Target device
        **sampler_kwargs: Additional sampler-specific args

    Returns:
        Generated samples [B, H, W, C]
    """
    from .noise_schedule import get_edm_sigmas_karras

    sigmas = get_edm_sigmas_karras(num_steps, sigma_min, sigma_max, rho, device)
    x_noisy = torch.randn(shape, device=device) * sigma_max

    if sampler == "heun":
        return edm_sampler_heun(model, x_noisy, sigmas, **sampler_kwargs)
    elif sampler == "dpmpp_2m":
        return edm_sampler_dpmpp_2m(model, x_noisy, sigmas)
    elif sampler == "dpmpp_2s":
        return edm_sampler_dpmpp_2s(model, x_noisy, sigmas)
    else:
        raise ValueError(f"Unknown sampler: {sampler}")
