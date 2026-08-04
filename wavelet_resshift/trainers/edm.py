"""EDM Trainer (Elucidating Diffusion Models, Karras et al. 2022).

Trains a preconditioned EDM denoiser for super-resolution with LR conditioning.
Uses log-normal noise-level sampling during training and Heun/DPM++ sampling for
inference. Follows the same BaseTrainer interface as DDPM/ResShift trainers.
"""

import torch
import torch.distributed as dist
import torch.utils.checkpoint

from models.edm import EDMUNet, EDMPrecondition, EDMNoiseSchedule
from models.edm.samplers import edm_sampler_heun, edm_sampler_dpmpp_2m
from models.edm.noise_schedule import get_edm_sigmas_karras
from utils.loss import LossRecord

from .base import BaseTrainer


class EDMTrainer(BaseTrainer):
    """Trainer for the EDM super-resolution baseline."""

    def __init__(self, args):
        edm_cfg = args.get('edm', {})
        self.sigma_data = float(edm_cfg.get('sigma_data', 0.5))
        self.sigma_min = float(edm_cfg.get('sigma_min', 0.002))
        self.sigma_max = float(edm_cfg.get('sigma_max', 80.0))
        self.rho = float(edm_cfg.get('rho', 7.0))
        self.P_mean = float(edm_cfg.get('P_mean', -1.2))
        self.P_std = float(edm_cfg.get('P_std', 1.2))
        self.num_sampling_steps = int(edm_cfg.get('num_sampling_steps', 50))
        self.sampler = edm_cfg.get('sampler', 'heun')
        super().__init__(args)
        self.noise_schedule = EDMNoiseSchedule(
            self.sigma_min, self.sigma_max, self.rho, self.sigma_data
        )

    def build_model(self, **kwargs):
        """Build the preconditioned EDM denoising network."""
        net = EDMUNet(self.model_args)
        model = EDMPrecondition(net, sigma_data=self.sigma_data)
        return model

    def train(self, epoch, **kwargs):
        loss_record = LossRecord(["train_loss", "mse", "weight"])
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.model.train()

        for batch in self.train_loader:
            # Patch training: batch = (x, y, mask_hr_patch), else (x, y)
            if len(batch) == 3:
                x, y, mask_hr = batch
                mask_hr = mask_hr.to(self.device, non_blocking=True)
            else:
                x, y = batch
                mask_hr = self.mask_hr
            x = x.to(self.device, non_blocking=True)  # LR [B, h, w, C]
            y = y.to(self.device, non_blocking=True)  # HR [B, H, W, C]
            B = y.shape[0]

            # Sample noise levels (log-normal)
            sigma = self.noise_schedule.sample_training_sigmas(
                B, self.device, self.P_mean, self.P_std
            )
            noise = torch.randn_like(y)
            sigma_b = sigma[:, None, None, None]
            y_noisy = y + sigma_b * noise

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                if self.gradient_checkpointing:
                    def _forward(yn, sig, lr):
                        return self.model(yn, sig, lr)
                    y_denoised = torch.utils.checkpoint.checkpoint(
                        _forward, y_noisy, sigma, x, use_reentrant=False
                    )
                else:
                    y_denoised = self.model(y_noisy, sigma, x)

                # EDM loss weighting: λ(σ) = (σ² + σ_data²) / (σ * σ_data)²
                sigma_data_sq = self.sigma_data ** 2
                sigma_sq = sigma ** 2
                weight = (sigma_sq + sigma_data_sq) / ((sigma * self.sigma_data) ** 2)

                # Masked weighted MSE (exclude land pixels)
                mse = (y_denoised - y) ** 2  # [B, H, W, C]
                if mask_hr is not None:
                    mask_exp = mask_hr.expand(B, y.shape[1], y.shape[2], -1)
                    mse = mse * mask_exp
                    per_sample = mse.flatten(1).sum(dim=1) / (
                        mask_exp.flatten(1).sum(dim=1) * y.shape[-1] + 1e-8
                    )
                else:
                    per_sample = mse.flatten(1).mean(dim=1)
                loss = (weight * per_sample).mean()

            loss_record.update(
                {
                    "train_loss": loss.item(),
                    "mse": per_sample.mean().item(),
                    "weight": weight.mean().item(),
                },
                n=B,
            )
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        if self.scheduler is not None:
            self.scheduler.step()
        return loss_record

    @torch.no_grad()
    def inference(self, x, y, **kwargs):
        """Sample HR from LR using the EDM ODE solver.

        Args:
            x: LR condition [B, h, w, C]
            y: HR reference (for output shape) [B, H, W, C]

        Returns:
            Super-resolved HR [B, H, W, C]
        """
        B, H, W, C = y.shape
        sigmas = get_edm_sigmas_karras(
            self.num_sampling_steps, self.sigma_min, self.sigma_max, self.rho, self.device
        )

        # Initialize from pure noise at sigma_max
        y_noisy = torch.randn(B, H, W, C, device=self.device) * self.sigma_max

        # Wrap model to inject LR conditioning into the sampler's F_θ(x, σ) call
        model = self._unwrap()

        def denoise_fn(x_t, sigma_t):
            return model(x_t, sigma_t, x)

        if self.sampler == 'dpmpp_2m':
            y_pred = edm_sampler_dpmpp_2m(denoise_fn, y_noisy, sigmas)
        else:
            y_pred = edm_sampler_heun(denoise_fn, y_noisy, sigmas)

        # Safety crop to reference size
        y_pred = y_pred[:, :H, :W, :]
        return y_pred
