"""Frequency-balanced Haar-wavelet ResShift trainer."""

import functools

import torch
import torch.nn.functional as F

from models.resshift.models.wavelet import (
    denormalize_wavelet,
    haar_dwt2d,
    haar_iwt2d,
    normalize_wavelet,
)
from utils.loss import LossRecord

from .resshift import ResshiftTrainer, apply_sparse_known_constraint


class WaveletResshiftTrainer(ResshiftTrainer):
    """Run ResShift in a standardized one-level Haar coefficient space."""

    def build_model(self, **kwargs):
        model = super().build_model(**kwargs)
        self.wavelet_cfg = self.args.get("wavelet", {})
        self.wavelet_standardize = bool(
            self.wavelet_cfg.get("standardize", True)
        )
        self.wavelet_eps = float(self.wavelet_cfg.get("eps", 1e-6))
        self.wavelet_amplitude_weight = float(
            self.wavelet_cfg.get("amplitude_weight", 0.05)
        )
        self.wavelet_amplitude_min_std = float(
            self.wavelet_cfg.get("amplitude_min_std", 1e-3)
        )
        self.wavelet_relative_l2_weight = float(
            self.wavelet_cfg.get("relative_l2_weight", 0.0)
        )
        self.wavelet_relative_l2_min_rms = float(
            self.wavelet_cfg.get("relative_l2_min_rms", 0.05)
        )
        self.wavelet_sobolev_relative_weight = float(
            self.wavelet_cfg.get("sobolev_relative_weight", 0.0)
        )
        self.wavelet_sobolev_min_rms = float(
            self.wavelet_cfg.get("sobolev_min_rms", 0.05)
        )
        self.wavelet_direct_aux_weights = bool(
            self.wavelet_cfg.get("direct_aux_weights", False)
        )
        self.wavelet_pixel_weight = float(
            self.wavelet_cfg.get("pixel_weight", 1.0)
        )
        for name, value in (
            ("relative_l2_weight", self.wavelet_relative_l2_weight),
            ("sobolev_relative_weight", self.wavelet_sobolev_relative_weight),
        ):
            if value < 0:
                raise ValueError(f"wavelet.{name} must be non-negative")
        for name, value in (
            ("relative_l2_min_rms", self.wavelet_relative_l2_min_rms),
            ("sobolev_min_rms", self.wavelet_sobolev_min_rms),
        ):
            if value <= 0:
                raise ValueError(f"wavelet.{name} must be positive")

        model_params = self.resshift_cfg["model"]["params"]
        coeff_channels = int(model_params["out_channels"])
        if coeff_channels % 4:
            raise ValueError(
                "Wavelet ResShift output channels must be divisible by four, "
                f"got {coeff_channels}"
            )
        if model_params.get("in_channels") != coeff_channels:
            raise ValueError("Wavelet ResShift requires matching input/output channels")
        physical_channel_count = coeff_channels // 4
        self.wavelet_physical_channels = tuple(
            int(channel)
            for channel in self.wavelet_cfg.get(
                "physical_channels", range(physical_channel_count)
            )
        )
        self.wavelet_auxiliary_channels = tuple(
            int(channel)
            for channel in self.wavelet_cfg.get("auxiliary_channels", [])
        )
        if len(self.wavelet_physical_channels) != physical_channel_count:
            raise ValueError(
                f"wavelet.physical_channels must contain {physical_channel_count} "
                f"channels, got {self.wavelet_physical_channels}"
            )
        if len(set(self.wavelet_physical_channels)) != len(self.wavelet_physical_channels):
            raise ValueError("wavelet.physical_channels contains duplicates")
        if len(set(self.wavelet_auxiliary_channels)) != len(self.wavelet_auxiliary_channels):
            raise ValueError("wavelet.auxiliary_channels contains duplicates")
        if set(self.wavelet_physical_channels) & set(self.wavelet_auxiliary_channels):
            raise ValueError("wavelet physical and auxiliary channels must not overlap")
        expected_lq_channels = coeff_channels + len(self.wavelet_auxiliary_channels)
        if int(model_params.get("lq_channels", coeff_channels)) != expected_lq_channels:
            raise ValueError(
                "Wavelet ResShift lq_channels mismatch: expected four physical "
                f"bands plus auxiliary maps = {expected_lq_channels}"
            )
        configured_aux_count = model_params.get("wavelet_aux_channels")
        if configured_aux_count is not None and int(configured_aux_count) != len(
            self.wavelet_auxiliary_channels
        ):
            raise ValueError(
                "resshift model wavelet_aux_channels does not match "
                "wavelet.auxiliary_channels"
            )
        if self.resshift_cfg["diffusion"]["params"].get("predict_type") != "xstart":
            raise ValueError("Wavelet band-weighted loss currently requires predict_type=xstart")
        if self.resshift_data_consistency:
            raise ValueError("Pixel-space ResShift data consistency is not wavelet-safe")

        if self.wavelet_standardize:
            if not self.wavelet_cfg.get("stats_ready", False):
                raise ValueError(
                    "Wavelet statistics are not ready; run compute_nz_wavelet_stats.py "
                    "on the resolved training config first"
                )
            mean = self.wavelet_cfg.get("mean", [])
            std = self.wavelet_cfg.get("std", [])
        else:
            mean = [0.0] * coeff_channels
            std = [1.0] * coeff_channels
        if len(mean) != coeff_channels or len(std) != coeff_channels:
            raise ValueError(
                f"Expected {coeff_channels} wavelet means/stds, got "
                f"{len(mean)}/{len(std)}"
            )

        band_weights = self.wavelet_cfg.get(
            "band_weights", [1.0, 1.5, 1.5, 1.25]
        )
        if len(band_weights) != 4 or any(float(weight) <= 0 for weight in band_weights):
            raise ValueError("wavelet.band_weights must contain four positive values")

        model.register_buffer("wavelet_mean", torch.tensor(mean, dtype=torch.float32))
        model.register_buffer("wavelet_std", torch.tensor(std, dtype=torch.float32))
        model.register_buffer(
            "wavelet_band_weights",
            torch.tensor(band_weights, dtype=torch.float32),
        )
        return model

    def _wavelet_buffers(self):
        model = self._unwrap()
        return model.wavelet_mean, model.wavelet_std

    def _to_wavelet(self, pixel_nchw):
        coefficients = haar_dwt2d(pixel_nchw)
        mean, std = self._wavelet_buffers()
        return normalize_wavelet(coefficients, mean, std, eps=self.wavelet_eps)

    def _from_wavelet(self, coefficients):
        mean, std = self._wavelet_buffers()
        coefficients = denormalize_wavelet(
            coefficients, mean, std, eps=self.wavelet_eps
        )
        return haar_iwt2d(coefficients)

    def _weighted_diffusion_loss(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError(
                f"Wavelet prediction/target mismatch: {prediction.shape} != {target.shape}"
            )
        channels_per_band = target.shape[1] // 4
        error = (prediction.float() - target.float()).square().reshape(
            target.shape[0], 4, channels_per_band, target.shape[2], target.shape[3]
        )
        band_mse = error.mean(dim=(0, 2, 3, 4))
        weights = self._unwrap().wavelet_band_weights.float()
        return (band_mse * weights).sum() / weights.sum()

    def _band_relative_l2_loss(self, prediction, target):
        """Frequency-balanced relative L2 with a quiet-patch RMS floor."""
        if prediction.shape != target.shape:
            raise ValueError(
                f"Wavelet prediction/target mismatch: {prediction.shape} != {target.shape}"
            )
        channels_per_band = target.shape[1] // 4
        shape = (
            target.shape[0],
            4,
            channels_per_band,
            target.shape[2],
            target.shape[3],
        )
        prediction = prediction.float().reshape(shape)
        target = target.float().reshape(shape)
        diff_rms = (prediction - target).square().mean(dim=(-2, -1)).sqrt()
        target_rms = target.square().mean(dim=(-2, -1)).sqrt()
        relative = diff_rms / target_rms.clamp_min(
            self.wavelet_relative_l2_min_rms
        )
        weights = self._unwrap().wavelet_band_weights.float().view(1, 4, 1)
        return ((relative * weights).sum(dim=1) / weights.sum()).mean()

    def _diffusion_objective(self, prediction, target):
        weighted_mse = self._weighted_diffusion_loss(prediction, target)
        if self.wavelet_relative_l2_weight <= 0:
            return weighted_mse
        relative_l2 = self._band_relative_l2_loss(prediction, target)
        return weighted_mse + self.wavelet_relative_l2_weight * relative_l2

    @staticmethod
    def _gradient_relative_score(prediction, target, valid_mask, min_rms):
        error = prediction - target
        if valid_mask is None:
            diff_rms = error.square().mean(dim=(1, 2, 3)).sqrt()
            target_rms = target.square().mean(dim=(1, 2, 3)).sqrt()
        else:
            weights = valid_mask.to(device=error.device, dtype=error.dtype)
            weights = weights.expand_as(error)
            count = weights.sum(dim=(1, 2, 3)).clamp_min(1.0)
            diff_rms = ((error.square() * weights).sum(dim=(1, 2, 3)) / count).sqrt()
            target_rms = ((target.square() * weights).sum(dim=(1, 2, 3)) / count).sqrt()
        return diff_rms / target_rms.clamp_min(min_rms)

    def _sobolev_relative_loss(self, prediction, target, mask=None):
        """Relative first-order spatial-gradient loss in the decoded field."""
        prediction = prediction.float()
        target = target.float()
        pred_dy = prediction[:, 1:, :, :] - prediction[:, :-1, :, :]
        target_dy = target[:, 1:, :, :] - target[:, :-1, :, :]
        pred_dx = prediction[:, :, 1:, :] - prediction[:, :, :-1, :]
        target_dx = target[:, :, 1:, :] - target[:, :, :-1, :]

        dy_mask = dx_mask = None
        if mask is not None:
            mask = mask.to(device=prediction.device)
            if mask.dtype != torch.bool:
                mask = mask > 0
            while mask.ndim < prediction.ndim:
                mask = mask.unsqueeze(-1)
            dy_mask = mask[:, 1:, :, :] & mask[:, :-1, :, :]
            dx_mask = mask[:, :, 1:, :] & mask[:, :, :-1, :]

        dy_score = self._gradient_relative_score(
            pred_dy, target_dy, dy_mask, self.wavelet_sobolev_min_rms
        )
        dx_score = self._gradient_relative_score(
            pred_dx, target_dx, dx_mask, self.wavelet_sobolev_min_rms
        )
        return 0.5 * (dy_score + dx_score).mean()

    def _amplitude_loss(self, prediction_nhwc, target_nhwc):
        prediction = prediction_nhwc.float()
        target = target_nhwc.float()
        pred_std = prediction.std(dim=(1, 2), unbiased=False)
        target_std = target.std(dim=(1, 2), unbiased=False)
        valid = target_std >= self.wavelet_amplitude_min_std
        if not torch.any(valid):
            return prediction.new_tensor(0.0)
        relative_error = torch.abs(pred_std - target_std) / target_std.clamp_min(
            self.wavelet_eps
        )
        return relative_error[valid].mean()

    def _wavelet_conditions(self, x_nhwc, target_hw):
        """Build DWT physical conditions and plain low-frequency metadata maps."""
        if x_nhwc.ndim != 4:
            raise ValueError(f"Expected NHWC LR input, got {tuple(x_nhwc.shape)}")
        all_channels = self.wavelet_physical_channels + self.wavelet_auxiliary_channels
        if all_channels and max(all_channels) >= x_nhwc.shape[-1]:
            raise ValueError(
                f"Wavelet condition channel {max(all_channels)} is out of range for "
                f"LR input with {x_nhwc.shape[-1]} channels"
            )
        if min(all_channels, default=0) < 0:
            raise ValueError("Wavelet condition channel indices must be non-negative")
        if target_hw[0] % 2 or target_hw[1] % 2:
            raise ValueError(f"Wavelet target size must be even, got {target_hw}")

        physical = x_nhwc[..., list(self.wavelet_physical_channels)].permute(0, 3, 1, 2)
        physical = F.interpolate(
            physical,
            size=target_hw,
            mode="bicubic",
            align_corners=False,
        )
        physical_coefficients = self._to_wavelet(physical)
        degraded = physical_coefficients

        if not self.wavelet_auxiliary_channels:
            return physical_coefficients, degraded

        auxiliary = x_nhwc[..., list(self.wavelet_auxiliary_channels)].permute(0, 3, 1, 2)
        auxiliary = F.interpolate(
            auxiliary,
            size=(target_hw[0] // 2, target_hw[1] // 2),
            mode="bilinear",
            align_corners=False,
        )
        lq = torch.cat((physical_coefficients, auxiliary), dim=1)
        return lq, degraded

    def train(self, epoch, **kwargs):
        loss_record = LossRecord(
            [
                "train_loss",
                "diffusion_loss",
                "wavelet_relative_l2",
                "aux_loss",
                "pixel_loss",
                "amplitude_loss",
                "sobolev_relative",
            ]
        )
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.model.train()

        for batch in self.train_loader:
            if len(batch) == 5:
                x, y, mask_hr, _x_seq, _y_seq = batch
            elif len(batch) == 4:
                x, y, _x_seq, _y_seq = batch
                mask_hr = None
            elif len(batch) == 3:
                x, y, mask_hr = batch
            else:
                x, y = batch
                mask_hr = None

            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            if mask_hr is not None:
                mask_hr = mask_hr.to(self.device, non_blocking=True)
            x_nhwc = x
            y_nhwc = y
            y_pixel = y.permute(0, 3, 1, 2)
            lq, degraded = self._wavelet_conditions(
                x_nhwc, target_hw=y_pixel.shape[2:]
            )
            target = self._to_wavelet(y_pixel)
            timesteps = torch.randint(
                0,
                self.base_diffusion.num_timesteps,
                size=(target.shape[0],),
                device=target.device,
            )

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                if self.gradient_checkpointing:
                    def _forward(gt, condition, diffusion_y, tt):
                        _losses, _z_t, pred_zstart = self.base_diffusion.training_losses(
                            self.model,
                            gt,
                            diffusion_y,
                            tt,
                            first_stage_model=None,
                            model_kwargs={"lq": condition},
                            noise=None,
                        )
                        return self._diffusion_objective(pred_zstart, gt), pred_zstart

                    diffusion_loss, pred_zstart = torch.utils.checkpoint.checkpoint(
                        _forward,
                        target,
                        lq,
                        degraded,
                        timesteps,
                        use_reentrant=False,
                    )
                else:
                    compute_losses = functools.partial(
                        self.base_diffusion.training_losses,
                        self.model,
                        target,
                        degraded,
                        timesteps,
                        first_stage_model=None,
                        model_kwargs={"lq": lq},
                        noise=None,
                    )
                    _losses, _z_t, pred_zstart = compute_losses()
                    diffusion_loss = self._diffusion_objective(pred_zstart, target)

                if self.wavelet_relative_l2_weight > 0:
                    relative_l2_loss = self._band_relative_l2_loss(
                        pred_zstart, target
                    )
                else:
                    relative_l2_loss = target.new_tensor(0.0)

                pred_pixel = self._from_wavelet(pred_zstart)
                pred_nhwc = pred_pixel.permute(0, 2, 3, 1)
                base_mask = mask_hr if mask_hr is not None else self.mask_hr
                loss_mask = self.build_loss_mask(base_mask, x_nhwc, y_nhwc)
                with torch.amp.autocast("cuda", enabled=False):
                    spatial_loss = self.loss_fn(
                        pred_nhwc.float(),
                        y_nhwc.float(),
                        mask=loss_mask,
                        input_tensor=x_nhwc.float(),
                        observed_mask_channel=self.loss_mask_observed_channel,
                    )
                    amplitude_loss = self._amplitude_loss(pred_nhwc, y_nhwc)
                    if self.wavelet_sobolev_relative_weight > 0:
                        sobolev_relative_loss = self._sobolev_relative_loss(
                            pred_nhwc,
                            y_nhwc,
                            mask=loss_mask,
                        )
                    else:
                        sobolev_relative_loss = target.new_tensor(0.0)
                if self.wavelet_direct_aux_weights:
                    aux_loss = (
                        self.wavelet_pixel_weight * spatial_loss
                        + self.wavelet_amplitude_weight * amplitude_loss
                        + self.wavelet_sobolev_relative_weight * sobolev_relative_loss
                    )
                    loss = diffusion_loss + aux_loss
                else:
                    aux_loss = (
                        spatial_loss
                        + self.wavelet_amplitude_weight * amplitude_loss
                        + self.wavelet_sobolev_relative_weight * sobolev_relative_loss
                    )
                    loss = diffusion_loss + self.resshift_aux_loss_weight * aux_loss

            batch_size = target.shape[0]
            loss_record.update(
                {
                    "train_loss": loss.item(),
                    "diffusion_loss": diffusion_loss.item(),
                    "wavelet_relative_l2": relative_l2_loss.item(),
                    "aux_loss": aux_loss.item(),
                    "pixel_loss": spatial_loss.item(),
                    "amplitude_loss": amplitude_loss.item(),
                    "sobolev_relative": sobolev_relative_loss.item(),
                },
                n=batch_size,
            )
            if getattr(self, "_batch_bar", None) is not None:
                self._batch_bar.set_postfix(
                    {
                        "loss": f"{loss_record.to_dict()['train_loss']:.4f}",
                        "diff": f"{loss_record.to_dict()['diffusion_loss']:.4f}",
                    },
                    refresh=False,
                )
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        if self.scheduler is not None:
            self.scheduler.step()
        return loss_record

    def inference(self, x, y, **kwargs):
        x_input = x
        y_pixel = y.permute(0, 3, 1, 2)
        orig_h, orig_w = y_pixel.shape[2:]
        divisor = self.model_divisor
        if divisor > 1:
            aligned_h = ((orig_h + divisor - 1) // divisor) * divisor
            aligned_w = ((orig_w + divisor - 1) // divisor) * divisor
        else:
            aligned_h, aligned_w = orig_h, orig_w

        lq, degraded = self._wavelet_conditions(
            x_input, target_hw=(aligned_h, aligned_w)
        )
        prediction = self.base_diffusion.p_sample_loop(
            y=degraded,
            model=self._unwrap(),
            first_stage_model=None,
            noise=None,
            clip_denoised=False,
            model_kwargs={"lq": lq},
            denoised_fn=kwargs.get("denoised_fn"),
            device=degraded.device,
            progress=bool(kwargs.get("progress", False)),
        )
        prediction = self._from_wavelet(prediction)
        prediction = prediction[:, :, :orig_h, :orig_w].permute(0, 2, 3, 1)
        if self.sparse_known_constraint and kwargs.get("apply_known_constraint", True):
            prediction = apply_sparse_known_constraint(
                prediction,
                x_input,
                observed_value_channels=self.sparse_known_value_channels,
                mask_channel=self.sparse_known_mask_channel,
            )
        return prediction
