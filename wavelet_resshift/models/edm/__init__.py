"""EDM (Elucidating Diffusion Models, Karras et al. 2022) baseline.

Full EDM implementation:
  - precondition.py:   EDMPrecondition wrapper (c_skip/c_out/c_in/c_noise)
  - noise_schedule.py: EDMNoiseSchedule (sigma_min/sigma_max/rho, log-normal training sampling)
  - samplers.py:       Heun, DPM++ 2M, DPM++ 2S-a ODE solvers
  - losses.py:         EDMLoss / EDMSRLoss (sigma-weighted denoising loss)
  - unet_edm.py:       EDMUNet denoising network with noise + LR conditioning
"""

from .precondition import EDMPrecondition
from .noise_schedule import EDMNoiseSchedule, get_edm_sigmas_karras
from .samplers import (
    edm_sampler_heun,
    edm_sampler_dpmpp_2m,
    edm_sampler_dpmpp_2s,
    sample_edm,
)
from .losses import EDMLoss, EDMSRLoss
from .unet_edm import EDMUNet, FourierEmbedding


def EDM_net(args):
    """Factory for the EDM model used by the registry (_model_dict['EDM']).

    Returns a preconditioned EDMUNet ready for training/inference.
    """
    sigma_data = args.get('sigma_data', 0.5)
    net = EDMUNet(args)
    return EDMPrecondition(net, sigma_data=sigma_data)


__all__ = [
    "EDMPrecondition",
    "EDMNoiseSchedule",
    "get_edm_sigmas_karras",
    "edm_sampler_heun",
    "edm_sampler_dpmpp_2m",
    "edm_sampler_dpmpp_2s",
    "sample_edm",
    "EDMLoss",
    "EDMSRLoss",
    "EDMUNet",
    "FourierEmbedding",
    "EDM_net",
]
