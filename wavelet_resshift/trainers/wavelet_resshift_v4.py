"""Trainer for phase-coherent wavefront-guided Wavelet-ResShift V4."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from utils.loss import LossRecord

from .wavefront_losses import (
    DTCWTPhaseLoss,
    PolarizationConsistencyLoss,
    WavefrontCoherenceLoss,
    delayed_linear_warmup,
)
from .wavelet_resshift import WaveletResshiftTrainer


class WaveletResshiftV4Trainer(WaveletResshiftTrainer):
    """Fine-tune V3 weights with local phase and wavefront supervision."""

    @staticmethod
    def resolve_v4_settings(args):
        config = dict(args.get("wavefront_v4", {}))
        wavelet = dict(args.get("wavelet", {}))
        settings = {
            "pretrained_v3_path": str(config.get("pretrained_v3_path", "")),
            "phase_weight": float(config.get("phase_weight", 0.002)),
            "coherence_weight": float(config.get("coherence_weight", 0.003)),
            "polarization_weight": float(config.get("polarization_weight", 0.001)),
            "loss_delay_epochs": int(config.get("loss_delay_epochs", 5)),
            "loss_warmup_epochs": int(config.get("loss_warmup_epochs", 15)),
            "band_weights": [
                float(value)
                for value in wavelet.get("band_weights", [1.0, 1.0, 1.0, 1.0])
            ],
        }
        for name in ("phase_weight", "coherence_weight", "polarization_weight"):
            if settings[name] < 0:
                raise ValueError(f"wavefront_v4.{name} must be nonnegative")
        if settings["loss_delay_epochs"] < 0:
            raise ValueError("wavefront_v4.loss_delay_epochs must be nonnegative")
        if settings["loss_warmup_epochs"] <= 0:
            raise ValueError("wavefront_v4.loss_warmup_epochs must be positive")
        if len(settings["band_weights"]) != 4 or any(
            value <= 0 for value in settings["band_weights"]
        ):
            raise ValueError("wavelet.band_weights must contain four positive values")
        return settings

    @staticmethod
    def wavefront_loss_is_enabled(weight, warmup):
        return float(weight) > 0.0 and float(warmup) > 0.0

    @staticmethod
    def update_loss_record(record, values, batch_size):
        # AverageRecord increments count by n but does not multiply val by n.
        # Supply weighted sums here so V4 logs remain true per-sample means.
        record.update(
            {name: float(value) * batch_size for name, value in values.items()},
            n=batch_size,
        )

    def __init__(self, args):
        # V4's neutral default avoids re-emphasizing detail bands after each
        # band has already been standardized to unit variance.
        args = dict(args)
        args["wavelet"] = dict(args.get("wavelet", {}))
        args["wavelet"].setdefault("band_weights", [1.0, 1.0, 1.0, 1.0])
        self.v4_settings = self.resolve_v4_settings(args)
        self.phase_weight = self.v4_settings["phase_weight"]
        self.coherence_weight = self.v4_settings["coherence_weight"]
        self.polarization_weight = self.v4_settings["polarization_weight"]
        self.loss_delay_epochs = self.v4_settings["loss_delay_epochs"]
        self.loss_warmup_epochs = self.v4_settings["loss_warmup_epochs"]

        super().__init__(args)

        self.phase_loss_module = (
            DTCWTPhaseLoss().to(self.device) if self.phase_weight > 0 else None
        )
        self.coherence_loss_module = WavefrontCoherenceLoss().to(self.device)
        self.polarization_loss_module = PolarizationConsistencyLoss().to(self.device)
        pretrained_path = self.v4_settings["pretrained_v3_path"]
        if pretrained_path:
            self.load_v3_model_only(pretrained_path)

    def build_model(self, **kwargs):
        model = super().build_model(**kwargs)
        if not hasattr(model, "load_v3_state_dict"):
            raise TypeError(
                "WaveletResshiftV4 requires UNetModelSwinWaveletV4 as the "
                "configured ResShift model target"
            )
        return model

    def load_v3_model_only(self, checkpoint_path):
        """Load only denoiser weights; never resume V3 optimizer/epoch state."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"V3 checkpoint does not exist: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError("V3 checkpoint must contain a state-dict mapping")
        state_dict = payload.get("model_state_dict", payload)
        if not isinstance(state_dict, dict):
            raise TypeError("V3 model_state_dict must be a mapping")
        if state_dict and all(key.startswith("module.") for key in state_dict):
            state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

        model = self._unwrap()
        report = model.load_v3_state_dict(state_dict)
        self.main_log(
            "Initialized V4 from V3 model weights only: {} ({} new V4 tensors)".format(
                checkpoint_path,
                len(report["added_v4_keys"]),
            )
        )
        return report

    def _new_parameter_grad_norm(self):
        prefixes = self._unwrap().v4_state_prefixes
        squared_norm = None
        for name, parameter in self._unwrap().named_parameters():
            if parameter.grad is None or not name.startswith(prefixes):
                continue
            contribution = parameter.grad.detach().float().square().sum()
            squared_norm = contribution if squared_norm is None else squared_norm + contribution
        if squared_norm is None:
            return 0.0
        return float(torch.sqrt(squared_norm).item())

    def train(self, epoch, **kwargs):
        metric_names = [
            "train_loss",
            "diffusion_loss",
            "wavelet_relative_l2",
            "aux_loss",
            "pixel_loss",
            "phase_loss",
            "coherence_loss",
            "polarization_loss",
            "weighted_phase_loss",
            "weighted_coherence_loss",
            "weighted_polarization_loss",
            "wavefront_warmup",
            "active_fraction",
            "v4_grad_norm",
        ]
        loss_record = LossRecord(metric_names)
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        self.model.train()
        warmup = delayed_linear_warmup(
            epoch,
            delay=self.loss_delay_epochs,
            duration=self.loss_warmup_epochs,
        )
        sequence_mode = self.temporal_output_window > 1

        for batch in self.train_loader:
            x, y, mask_hr, x_seq, y_seq = self._parse_batch(batch, self.mask_hr)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            if mask_hr is not None:
                mask_hr = mask_hr.to(self.device, non_blocking=True)

            # For temporal_output_window > 1 the network predicts a whole HR
            # sequence stacked along channels (T frames x C physical). The pixel
            # target is the flattened supervision sequence; single-frame runs keep
            # the historical center-frame target.
            if sequence_mode:
                if x_seq is None or y_seq is None:
                    raise ValueError(
                        "temporal_output_window > 1 requires the dataloader to "
                        "provide temporal sequences; set "
                        "data.temporal_supervision_window to match"
                    )
                x_seq = x_seq.to(self.device, non_blocking=True)
                y_seq = y_seq.to(self.device, non_blocking=True)
                if y_seq.shape[1] != self.temporal_output_window:
                    raise ValueError(
                        "temporal_output_window must match y_seq length: "
                        f"{self.temporal_output_window} != {y_seq.shape[1]}"
                    )
                y_target_nhwc = self._temporal_sequence_target_from_y_seq(y_seq)
            else:
                y_target_nhwc = y

            x_nhwc = x
            y_pixel = y_target_nhwc.permute(0, 3, 1, 2)
            lq, degraded = self._wavelet_conditions(
                x_nhwc,
                target_hw=y_pixel.shape[2:],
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
                    def _forward(gt, condition, diffusion_y, sampled_timesteps):
                        _losses, _z_t, prediction = self.base_diffusion.training_losses(
                            self.model,
                            gt,
                            diffusion_y,
                            sampled_timesteps,
                            first_stage_model=None,
                            model_kwargs={"lq": condition},
                            noise=None,
                        )
                        return self._diffusion_objective(prediction, gt), prediction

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

                relative_l2_loss = (
                    self._band_relative_l2_loss(pred_zstart, target)
                    if self.wavelet_relative_l2_weight > 0
                    else target.new_tensor(0.0)
                )
                pred_pixel = self._from_wavelet(pred_zstart)
                pred_nhwc = pred_pixel.permute(0, 2, 3, 1)

            with torch.amp.autocast("cuda", enabled=False):
                if sequence_mode:
                    # Per-frame masked reconstruction over the predicted sequence.
                    pred_seq = self._temporal_sequence_channels_to_seq(
                        pred_nhwc.float(),
                        self.temporal_output_window,
                    )
                    spatial_loss = self._temporal_sequence_reconstruction_loss(
                        pred_seq,
                        y_seq.float(),
                        x_seq.float(),
                        mask_hr,
                    )
                    # Wavefront structure losses only operate on the 3 physical
                    # Vx/Vy/Vz components, so they see the center frame alone.
                    center = self.temporal_output_window // 2
                    struct_pred = pred_seq[:, center].permute(0, 3, 1, 2)
                    struct_target = y_seq[:, center].permute(0, 3, 1, 2).float()
                else:
                    base_mask = mask_hr if mask_hr is not None else self.mask_hr
                    loss_mask = self.build_loss_mask(base_mask, x_nhwc, y)
                    spatial_loss = self.loss_fn(
                        pred_nhwc.float(),
                        y.float(),
                        mask=loss_mask,
                        input_tensor=x_nhwc.float(),
                        observed_mask_channel=self.loss_mask_observed_channel,
                    )
                    struct_pred = pred_pixel.float()
                    struct_target = y.permute(0, 3, 1, 2).float()

                connected_zero = pred_pixel.float().sum() * 0.0
                phase_loss = (
                    self.phase_loss_module(struct_pred, struct_target)
                    if self.wavefront_loss_is_enabled(self.phase_weight, warmup)
                    else connected_zero
                )
                coherence_loss = (
                    self.coherence_loss_module(struct_pred, struct_target)
                    if self.wavefront_loss_is_enabled(self.coherence_weight, warmup)
                    else connected_zero
                )
                polarization_loss = (
                    self.polarization_loss_module(struct_pred, struct_target)
                    if self.wavefront_loss_is_enabled(self.polarization_weight, warmup)
                    else connected_zero
                )
                weighted_phase = warmup * self.phase_weight * phase_loss
                weighted_coherence = warmup * self.coherence_weight * coherence_loss
                weighted_polarization = (
                    warmup * self.polarization_weight * polarization_loss
                )
                aux_loss = (
                    self.wavelet_pixel_weight * spatial_loss
                    + weighted_phase
                    + weighted_coherence
                    + weighted_polarization
                )
                loss = diffusion_loss.float() + aux_loss

            if self.nan_guard and not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite V4 loss at epoch={epoch}: {loss.detach().item()}"
                )
            amplitude = torch.linalg.vector_norm(struct_target, dim=1)
            peak = amplitude.amax(dim=(-2, -1), keepdim=True)
            active_fraction = (
                (amplitude >= 0.05 * peak) & (peak > 1e-8)
            ).float().mean()

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            v4_grad_norm = self._new_parameter_grad_norm()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    float(self.grad_clip),
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = target.shape[0]
            self.update_loss_record(
                loss_record,
                {
                    "train_loss": loss.detach().item(),
                    "diffusion_loss": diffusion_loss.detach().item(),
                    "wavelet_relative_l2": relative_l2_loss.detach().item(),
                    "aux_loss": aux_loss.detach().item(),
                    "pixel_loss": spatial_loss.detach().item(),
                    "phase_loss": phase_loss.detach().item(),
                    "coherence_loss": coherence_loss.detach().item(),
                    "polarization_loss": polarization_loss.detach().item(),
                    "weighted_phase_loss": weighted_phase.detach().item(),
                    "weighted_coherence_loss": weighted_coherence.detach().item(),
                    "weighted_polarization_loss": weighted_polarization.detach().item(),
                    "wavefront_warmup": warmup,
                    "active_fraction": active_fraction.detach().item(),
                    "v4_grad_norm": v4_grad_norm,
                },
                batch_size=batch_size,
            )
            if getattr(self, "_batch_bar", None) is not None:
                metrics = loss_record.to_dict()
                self._batch_bar.set_postfix(
                    {
                        "loss": f"{metrics['train_loss']:.4f}",
                        "phase": f"{metrics['phase_loss']:.4f}",
                        "warm": f"{warmup:.2f}",
                    },
                    refresh=False,
                )

        if self.scheduler is not None:
            self.scheduler.step()
        return loss_record


__all__ = ["WaveletResshiftV4Trainer"]
