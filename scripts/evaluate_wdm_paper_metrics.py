#!/usr/bin/env python3
"""Full test-set evaluation replicating WDM-paper (Yi et al. 2026) metrics.

Metrics (physical space, per-channel then averaged, all test samples):
  MAE, RMSE, PSNR(fixed MAX), SSIM(K=7), CSI(P90/95/99), HIMSE(P99),
  quantile abs-error (P68.3/93.6/97.5), spectral error.
Handles patch-stitching models (V5) and full-image models (EDM/UNet2d/FNO).
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[0]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics" / "wdm_paper"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
os.chdir(PROJECT_ROOT)
import numpy as np, torch
from tqdm import tqdm
from utils.helper import load_config
from trainers import _trainer_dict
from wavelet_resshift.evaluation import wdm_metrics as M

CHANS = ['Vx', 'Vy', 'Vz']
QUANTILES = [68.3, 93.6, 97.5]

MODELS = [
    ("V5(ours)", "outputs/nz_wavefield_wavelet_resshift_xyz_4x_v5_f5to59_20260729_033341", "patch"),
    ("EDM",      "outputs/nz_wavefield_edm_xyz_4x_f5to59", "full"),
    ("UNet2d",   "outputs/nz_wavefield_unet2d_xyz_4x_f5to59", "full"),
    ("FNO",      "outputs/nz_wavefield_fno2d_xyz_4x_highmodes_f5to59_20260729_095631", "full"),
]

# Populated by main() after CLI parsing. Importing this module must not require
# external run directories or threshold artifacts.
DATA_MAX = None
CSI_TAUS = None
HIMSE_TAU = None


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate configured models with the WDM-paper metrics."
    )
    parser.add_argument("--wavelet-run", default=MODELS[0][1], type=Path)
    parser.add_argument("--edm-run", default=MODELS[1][1], type=Path)
    parser.add_argument("--unet-run", default=MODELS[2][1], type=Path)
    parser.add_argument("--fno-run", default=MODELS[3][1], type=Path)
    parser.add_argument(
        "--threshold-stats",
        default=RESULTS_DIR / "threshold_stats.npy",
        type=Path,
    )
    parser.add_argument("--output-dir", default=RESULTS_DIR, type=Path)
    parser.add_argument(
        "--temporal-run",
        default=None,
        type=Path,
        help=(
            "Evaluate every output slot of a temporal run instead of the legacy "
            "center-frame-only model table. Writes temporal_metrics_<run>.json."
        ),
    )
    parser.add_argument(
        "--temporal-mode",
        choices=["patch", "full"],
        default="patch",
        help="Temporal run reconstruction mode (default: patch).",
    )
    return parser


def build(run_dir, data_overrides=None):
    args = load_config({"config": f"{run_dir}/config.yaml"})
    args["mode"] = "predict"; args.setdefault("data", {})["predict_only"] = True
    stats_path = os.environ.get("OCEAN_NPY_NORMALIZER_STATS")
    if stats_path:
        args["data"]["normalizer_stats_path"] = stats_path
    if data_overrides:
        args["data"].update(data_overrides)
    args["train"]["distribute"] = False; args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = run_dir; args["train"]["cuda"] = True; args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = run_dir
    t = _trainer_dict[args["model"]["name"]](args)
    t.load_model(f"{run_dir}/best_model.pth"); t.model.eval()
    # Evaluation only consumes the held-out split. Normalization statistics
    # are already constructed by the trainer, so retaining train/valid tensors
    # in every multi-GPU shard wastes several GiB of host memory per worker.
    t.train_loader = None
    t.valid_loader = None
    gc.collect()
    return t


def iter_pairs(t, mode):
    """Yield (sr, hr) numpy arrays [H,W,C] in physical space, per test sample."""
    if mode == "patch":
        n = len(t.test_loader.dataset.x)  # full-image count (not patch count)
        for idx in range(n):
            with torch.no_grad():
                res = t._reconstruct_full_image(idx)
            yield res['sr'], res['hr']
    else:
        _norm = t.normalizer['hr'] if isinstance(t.normalizer, dict) else t.normalizer
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=t.use_amp):
            for batch in t.test_loader:
                x, y, _, _, _ = t._parse_batch(batch, t.mask_hr)
                x = x.to(t.device, non_blocking=True); y = y.to(t.device, non_blocking=True)
                yp = t.inference(x, y, output_shape=t._temporal_output_shape(y))
                yp = t._select_center_temporal_output(yp, t.temporal_output_window)
                if _norm is not None:
                    yp = _norm.decode(yp); y = _norm.decode(y)
                sr = yp.float().cpu().numpy(); hr = y.float().cpu().numpy()
                for b in range(sr.shape[0]):
                    yield sr[b], hr[b]


def iter_sequence_pairs(t, mode):
    """Yield every temporal output and its matching HR target.

    The legacy :func:`iter_pairs` intentionally selects the center output so
    that single-frame and temporal models share one comparison protocol.  A
    temporal model must additionally be evaluated without that selector: this
    iterator yields ``(sr_sequence, hr_sequence, target_indices)`` where the
    first two arrays have shape ``[T, H, W, C]``.  ``target_indices`` maps each
    slot to the corresponding center-sample index in the temporal dataset.
    """
    temporal_window = int(getattr(t, "temporal_output_window", 1))
    if temporal_window <= 1:
        raise ValueError(
            "iter_sequence_pairs requires a model with temporal_output_window > 1"
        )

    if mode == "patch":
        dataset = t.test_loader.dataset
        n = len(dataset.x)
        for index in range(n):
            result = t._reconstruct_full_image(
                index,
                return_temporal_sequence=True,
            )
            yield (
                result["sr_sequence"],
                result["hr_sequence"],
                result["target_indices"],
            )
        return

    if mode != "full":
        raise ValueError("mode must be 'patch' or 'full'")

    norm_hr = t.normalizer["hr"] if isinstance(t.normalizer, dict) else t.normalizer
    offset = 0
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=t.use_amp):
        for batch in t.test_loader:
            x, y, _, x_seq, y_seq = t._parse_batch(batch, t.mask_hr)
            if x_seq is None or y_seq is None:
                raise ValueError(
                    "Temporal evaluation requires temporal supervision sequences"
                )
            x = x.to(t.device, non_blocking=True)
            y = y.to(t.device, non_blocking=True)
            prediction = t.inference(
                x,
                y,
                output_shape=t._temporal_output_shape(y),
            )
            prediction = t._temporal_sequence_channels_to_seq(
                prediction,
                temporal_window,
            )
            if norm_hr is not None:
                prediction = norm_hr.decode(prediction)
                y_seq = norm_hr.decode(y_seq)
            prediction = prediction.float().cpu().numpy()
            target = y_seq.float().cpu().numpy()
            temporal_indices = t.test_loader.dataset.temporal_supervision_indices
            # DataLoader preserves sampler order in the non-distributed
            # evaluation path, so batch offsets identify the matching rows.
            # For distributed callers, this branch is not used by the WDM
            # evaluation scripts (they build with distribute=False).
            batch_size = prediction.shape[0]
            index_rows = temporal_indices[offset:offset + batch_size].cpu().numpy()
            if len(index_rows) != batch_size:
                raise ValueError(
                    "Temporal supervision indices do not cover the full test loader: "
                    f"needed {batch_size} rows at offset {offset}, got {len(index_rows)}"
                )
            offset += batch_size
            for batch_index in range(batch_size):
                yield prediction[batch_index], target[batch_index], index_rows[batch_index]


TEMPORAL_METRIC_KEYS = [
    "mae",
    "mse",
    "rmse",
    "psnr",
    "ssim",
    "csi",
    "himse",
    "q0",
    "q1",
    "q2",
    "spec",
]


def _temporal_accumulator():
    return {
        channel: {key: [] for key in TEMPORAL_METRIC_KEYS}
        for channel in range(3)
    }


def _update_temporal_accumulator(acc, sr, hr):
    """Append WDM metrics for one physical-space [H,W,C] prediction pair."""
    for channel in range(3):
        prediction = sr[:, :, channel]
        target = hr[:, :, channel]
        acc[channel]["mae"].append(M.mae(prediction, target))
        acc[channel]["mse"].append(M.mse(prediction, target))
        acc[channel]["rmse"].append(M.rmse(prediction, target))
        acc[channel]["psnr"].append(M.psnr(prediction, target, DATA_MAX))
        acc[channel]["ssim"].append(M.ssim(prediction, target, K=7, data_range=DATA_MAX))
        acc[channel]["csi"].append(M.csi_mean(prediction, target, CSI_TAUS))
        acc[channel]["himse"].append(M.himse(prediction, target, HIMSE_TAU))
        acc[channel]["spec"].append(M.spectral_error(prediction, target))
        for index, quantile in enumerate(QUANTILES):
            acc[channel][f"q{index}"].append(
                abs(
                    np.percentile(np.abs(prediction), quantile)
                    - np.percentile(np.abs(target), quantile)
                )
            )


def _summarize_temporal_accumulator(acc):
    avg = {
        key: float(np.mean([np.mean(acc[channel][key]) for channel in range(3)]))
        for key in TEMPORAL_METRIC_KEYS
    }
    per_channel = {
        CHANS[channel]: {
            key: float(np.mean(acc[channel][key])) for key in TEMPORAL_METRIC_KEYS
        }
        for channel in range(3)
    }
    return {"avg": avg, "per_channel": per_channel}


def _summarize_target_accumulators(target_acc):
    """Summarize duplicate predictions with equal weight per target frame."""
    if not target_acc:
        return {"avg": {}, "per_channel": {}}

    target_summaries = {
        target: _summarize_temporal_accumulator(acc)
        for target, acc in target_acc.items()
    }
    avg = {
        key: float(
            np.mean(
                [target_summaries[target]["avg"][key] for target in target_summaries]
            )
        )
        for key in TEMPORAL_METRIC_KEYS
    }
    per_channel = {
        CHANS[channel]: {
            key: float(
                np.mean(
                    [
                        target_summaries[target]["per_channel"][CHANS[channel]][key]
                        for target in target_summaries
                    ]
                )
            )
            for key in TEMPORAL_METRIC_KEYS
        }
        for channel in range(3)
    }
    return {"avg": avg, "per_channel": per_channel}


def evaluate_temporal(name, run_dir, mode="patch"):
    """Evaluate every output slot of a temporal model on the full test set.

    Unlike ``evaluate()``, this function never calls the center-frame selector.
    Each temporal slot gets its own metrics, and ``all_slots_avg`` is the
    slot-balanced mean.  ``unique_target_samples`` reports how many distinct
    temporal target samples were covered; boundary clamping can otherwise make
    a few targets appear in more than one slot/window.
    """
    t = build(run_dir)
    temporal_window = int(getattr(t, "temporal_output_window", 1))
    if temporal_window <= 1:
        raise ValueError("evaluate_temporal requires temporal_output_window > 1")

    slot_acc = [_temporal_accumulator() for _ in range(temporal_window)]
    # A target frame can occur in several overlapping temporal windows.  Keep
    # a separate accumulator per target index so the all-frame summary gives
    # every physical test frame equal weight instead of counting overlaps
    # multiple times.
    target_acc = {}
    target_counts = {}
    unique_targets = set()
    sample_count = 0
    try:
        for sr_sequence, hr_sequence, target_indices in tqdm(
            iter_sequence_pairs(t, mode),
            desc=f"{name} (all temporal slots)",
        ):
            sr_sequence = np.asarray(sr_sequence)
            hr_sequence = np.asarray(hr_sequence)
            target_indices = np.asarray(target_indices).reshape(-1)
            if sr_sequence.shape != hr_sequence.shape:
                raise ValueError(
                    "Temporal prediction/target shape mismatch: "
                    f"{sr_sequence.shape} != {hr_sequence.shape}"
                )
            if sr_sequence.ndim != 4 or sr_sequence.shape[0] != temporal_window:
                raise ValueError(
                    "Expected temporal fields [T,H,W,C] with T="
                    f"{temporal_window}, got {sr_sequence.shape}"
                )
            if sr_sequence.shape[-1] < 3 or target_indices.size != temporal_window:
                raise ValueError(
                    "Temporal evaluation requires three physical channels and one "
                    "target index per output slot"
                )
            for slot in range(temporal_window):
                _update_temporal_accumulator(
                    slot_acc[slot],
                    sr_sequence[slot, :, :, :3],
                    hr_sequence[slot, :, :, :3],
                )
                target_index = int(target_indices[slot])
                unique_targets.add(target_index)
                target_counts[target_index] = target_counts.get(target_index, 0) + 1
                if target_index not in target_acc:
                    target_acc[target_index] = _temporal_accumulator()
                _update_temporal_accumulator(
                    target_acc[target_index],
                    sr_sequence[slot, :, :, :3],
                    hr_sequence[slot, :, :, :3],
                )
            sample_count += 1
    finally:
        del t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    slot_results = {}
    for slot, acc in enumerate(slot_acc):
        summary = _summarize_temporal_accumulator(acc)
        summary.update(
            {
                "slot": slot,
                "offset": slot - temporal_window // 2,
                "samples": sample_count,
            }
        )
        slot_results[f"slot_{slot}"] = summary

    all_slots_avg = {
        key: float(
            np.mean([slot_results[f"slot_{slot}"]["avg"][key] for slot in range(temporal_window)])
        )
        for key in TEMPORAL_METRIC_KEYS
    }
    all_slots_per_channel = {
        CHANS[channel]: {
            key: float(
                np.mean(
                    [
                        slot_results[f"slot_{slot}"]["per_channel"][CHANS[channel]][key]
                        for slot in range(temporal_window)
                    ]
                )
            )
            for key in TEMPORAL_METRIC_KEYS
        }
        for channel in range(3)
    }

    all_frames = _summarize_target_accumulators(target_acc)

    coverage = {
        "min_predictions_per_target": int(min(target_counts.values()))
        if target_counts
        else 0,
        "max_predictions_per_target": int(max(target_counts.values()))
        if target_counts
        else 0,
        "mean_predictions_per_target": float(np.mean(list(target_counts.values())))
        if target_counts
        else 0.0,
    }
    return {
        "model": name,
        "run": str(run_dir),
        "samples": sample_count,
        "temporal_window": temporal_window,
        "output_predictions": sample_count * temporal_window,
        "unique_target_samples": len(unique_targets),
        "target_coverage": coverage,
        "protocol": "WDM-paper physical-space metrics for every temporal output slot",
        "slot_metrics": slot_results,
        "all_slots_avg": {
            "avg": all_slots_avg,
            "per_channel": all_slots_per_channel,
        },
        "all_frames_avg": {
            "avg": all_frames["avg"],
            "per_channel": all_frames["per_channel"],
        },
        "center_slot": slot_results[f"slot_{temporal_window // 2}"],
    }


def evaluate(name, run_dir, mode):
    t = build(run_dir)
    acc = {c: {k: [] for k in ['mae','mse','rmse','psnr','ssim','csi','himse','q0','q1','q2','spec']}
           for c in range(3)}
    for sr, hr in tqdm(iter_pairs(t, mode), desc=name):
        for c in range(3):
            a, g = sr[:, :, c], hr[:, :, c]
            acc[c]['mae'].append(M.mae(a, g))
            acc[c]['mse'].append(M.mse(a, g))
            acc[c]['rmse'].append(M.rmse(a, g))
            acc[c]['psnr'].append(M.psnr(a, g, DATA_MAX))
            acc[c]['ssim'].append(M.ssim(a, g, K=7, data_range=DATA_MAX))
            acc[c]['csi'].append(M.csi_mean(a, g, CSI_TAUS))
            acc[c]['himse'].append(M.himse(a, g, HIMSE_TAU))
            acc[c]['spec'].append(M.spectral_error(a, g))
            for qi, q in enumerate(QUANTILES):
                acc[c][f'q{qi}'].append(abs(np.percentile(np.abs(a), q) - np.percentile(np.abs(g), q)))
    del t; torch.cuda.empty_cache()
    return acc


def main(argv=None):
    global DATA_MAX, CSI_TAUS, HIMSE_TAU

    cli = build_parser().parse_args(argv)
    results_dir = cli.output_dir.resolve()
    threshold_path = cli.threshold_stats.resolve()
    if not threshold_path.is_file():
        raise FileNotFoundError(f"threshold stats do not exist: {threshold_path}")
    stats = np.load(threshold_path, allow_pickle=True).item()
    required_stats = {"gmax", "P90", "P95", "P99"}
    missing = sorted(required_stats.difference(stats))
    if missing:
        raise ValueError(f"threshold stats missing keys: {missing}")
    DATA_MAX = float(stats["gmax"])
    CSI_TAUS = [float(stats["P90"]), float(stats["P95"]), float(stats["P99"])]
    HIMSE_TAU = float(stats["P99"])

    if cli.temporal_run is not None:
        temporal_run = cli.temporal_run.resolve()
        result = evaluate_temporal(
            temporal_run.name,
            temporal_run,
            mode=cli.temporal_mode,
        )
        output_path = cli.output_dir.resolve() / f"temporal_metrics_{temporal_run.name}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"Temporal evaluation: windows={result['samples']} "
            f"slots={result['temporal_window']} "
            f"unique_targets={result['unique_target_samples']}"
        )
        print("Per-slot metrics (avg over Vx/Vy/Vz):")
        for slot_name, slot in result["slot_metrics"].items():
            metrics = slot["avg"]
            print(
                f"  {slot_name} (offset={slot['offset']:+d}) "
                f"PSNR={metrics['psnr']:.3f} SSIM={metrics['ssim']:.4f} "
                f"RMSE={metrics['rmse']:.3e}"
            )
        metrics = result["all_frames_avg"]["avg"]
        print(
            "All unique target frames: "
            f"PSNR={metrics['psnr']:.3f} SSIM={metrics['ssim']:.4f} "
            f"RMSE={metrics['rmse']:.3e}"
        )
        print(f"saved: {output_path}")
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    models = [
        ("V5(ours)", cli.wavelet_run, "patch"),
        ("EDM", cli.edm_run, "full"),
        ("UNet2d", cli.unet_run, "full"),
        ("FNO", cli.fno_run, "full"),
    ]
    keys = ['mae','mse','rmse','psnr','ssim','csi','himse','q0','q1','q2','spec']
    out = {}
    for name, run_dir, mode in models:
        acc = evaluate(name, run_dir, mode)
        # average over channels
        avg = {k: float(np.mean([np.mean(acc[c][k]) for c in range(3)])) for k in keys}
        # per-channel averages too
        per_ch = {CHANS[c]: {k: float(np.mean(acc[c][k])) for k in keys} for c in range(3)}
        out[name] = {'avg': avg, 'per_channel': per_ch}
        # per-sample arrays (for stats / plots without re-inference)
        np.savez(results_dir / f'per_sample_{name.replace("(","_").replace(")","")}.npz',
                 **{f'{CHANS[c]}_{k}': np.array(acc[c][k]) for c in range(3) for k in keys})
    with (results_dir / "wdm_eval_results.json").open("w", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2)

    print("\n" + "=" * 100)
    print("WDM-paper metrics, full test set (physical space, avg over Vx/Vy/Vz)")
    print("=" * 100)
    hdr = f"{'model':<10}{'MAE↓':>10}{'RMSE↓':>10}{'PSNR↑':>9}{'SSIM↑':>8}{'CSI↑':>8}{'HIMSE↓':>11}{'SpecErr↓':>10}"
    print(hdr); print("-" * 100)
    for name in out:
        m = out[name]['avg']
        print(f"{name:<10}{m['mae']:>10.6f}{m['rmse']:>10.6f}{m['psnr']:>9.3f}{m['ssim']:>8.4f}"
              f"{m['csi']:>8.4f}{m['himse']:>11.2e}{m['spec']:>10.4f}")
    print("\nQuantile abs-error (|amp| percentiles):")
    print(f"{'model':<10}{'P68.3↓':>10}{'P93.6↓':>10}{'P97.5↓':>10}")
    for name in out:
        m = out[name]['avg']
        print(f"{name:<10}{m['q0']:>10.6f}{m['q1']:>10.6f}{m['q2']:>10.6f}")


if __name__ == "__main__":
    main()
