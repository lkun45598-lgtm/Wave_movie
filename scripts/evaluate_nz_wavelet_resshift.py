#!/usr/bin/env python3
"""Evaluate a Wavelet ResShift run on decoded full wavefields."""

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))

from wavelet_resshift.evaluation.physical_metrics import (  # noqa: E402
    DEFAULT_CSI_THRESHOLDS,
    compute_sample_metrics,
    metric_configuration,
    validate_csi_thresholds,
)
from utils.helper import load_config, set_seed  # noqa: E402
from trainers import _trainer_dict  # noqa: E402


CHANNEL_NAMES = ("Vx", "Vy", "Vz")
TARGET_FRAME_PATTERN = re.compile(r"_(\d+)$")


def target_frame(filename):
    """Parse the target HR frame from the final filename suffix."""
    name = Path(str(filename)).name
    if name.endswith(".npy"):
        name = name[:-4]
    match = TARGET_FRAME_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot parse target frame from {filename}")
    return int(match.group(1))


def select_sample_indices(
    filenames,
    frame_min=None,
    frame_max_exclusive=None,
    limit=None,
):
    """Filter by target frame before deterministic optional subsampling."""
    if limit is not None and limit < 1:
        raise ValueError("sample limit must be positive")
    indices = [
        index
        for index, name in enumerate(filenames)
        if (frame_min is None or target_frame(name) >= frame_min)
        and (
            frame_max_exclusive is None
            or target_frame(name) < frame_max_exclusive
        )
    ]
    if limit is not None and limit < len(indices):
        positions = np.linspace(0, len(indices) - 1, limit).astype(int)
        indices = [indices[int(position)] for position in positions]
    return indices


def parse_frame_regime(value):
    """Parse NAME:START:END into a validated half-open frame regime."""
    fields = value.split(":")
    if len(fields) != 3 or not fields[0]:
        raise ValueError("frame regime must use NAME:START:END")
    name, start_text, end_text = fields
    try:
        start = int(start_text)
        end = int(end_text)
    except ValueError as error:
        raise ValueError("frame regime must use NAME:START:END integers") from error
    if end <= start:
        raise ValueError("frame regime END must be greater than START")
    return name, start, end


def group_record_indices(filenames, regimes):
    """Map each named frame regime to positions in an evaluated record list."""
    grouped = {name: [] for name, _, _ in regimes}
    if len(grouped) != len(regimes):
        raise ValueError("frame regime names must be unique")
    for record_index, filename in enumerate(filenames):
        frame = target_frame(filename)
        for name, start, end in regimes:
            if start <= frame < end:
                grouped[name].append(record_index)
    return grouped


def apply_schedule_override(args, steps=None, power=None, kappa=None):
    """Apply an inference-only ResShift diffusion schedule override."""
    params = args["resshift"]["diffusion"]["params"]
    if steps is not None:
        params["steps"] = int(steps)
    if power is not None:
        params.setdefault("schedule_kwargs", {})["power"] = float(power)
    if kappa is not None:
        params["kappa"] = float(kappa)
    return args


def summarize(records):
    metric_names = tuple(records[0][0])
    summary = {}
    for channel_index, channel_name in enumerate(CHANNEL_NAMES):
        summary[channel_name] = {
            metric: float(
                np.mean([record[channel_index][metric] for record in records])
            )
            for metric in metric_names
        }
    summary["all_channels"] = {
        metric: float(np.mean([summary[name][metric] for name in CHANNEL_NAMES]))
        for metric in metric_names
    }
    return summary


def build_trainer(
    run_dir,
    checkpoint_path,
    seed_offset=0,
    schedule_steps=None,
    schedule_power=None,
    schedule_kappa=None,
):
    config_path = run_dir / "config.yaml"
    args = load_config({"config": str(config_path)})
    apply_schedule_override(
        args,
        steps=schedule_steps,
        power=schedule_power,
        kappa=schedule_kappa,
    )
    args["mode"] = "predict"
    args["train"]["distribute"] = False
    args["train"]["load_ckpt"] = False
    args["train"]["saving_path"] = str(run_dir)
    args["train"]["cuda"] = True
    args["train"]["device"] = 0
    args.setdefault("log", {})["log_dir"] = str(run_dir)
    seed = int(args["train"].get("seed", 42)) + int(seed_offset)
    set_seed(seed)
    trainer = _trainer_dict[args["model"]["name"]](args)
    trainer.load_model(str(checkpoint_path))
    trainer.model.eval()

    # Prediction only needs the test split.  The trainer constructs all three
    # loaders so that the training-time PGN statistics stay exactly the same,
    # but retaining train/valid tensors in every evaluation shard causes severe
    # host-memory contention.  Release those two loaders after normalization and
    # checkpoint loading; the test dataset and normalizer remain unchanged.
    trainer.train_loader = None
    trainer.valid_loader = None
    gc.collect()
    return trainer, seed


def reconstruct_sample(trainer, dataset, index):
    if trainer.patch_mode:
        return trainer._reconstruct_full_image(index)

    x = dataset.x[index]
    y = dataset.y[index]
    x_batch = x.unsqueeze(0).to(trainer.device)
    y_batch = y.unsqueeze(0).to(trainer.device)
    with torch.amp.autocast("cuda", enabled=trainer.use_amp):
        prediction = trainer.inference(
            x_batch,
            y_batch,
            output_shape=trainer._temporal_output_shape(y_batch),
        )
        prediction = trainer._select_center_temporal_output(
            prediction,
            trainer.temporal_output_window,
        )

    norm_hr = (
        trainer.normalizer.get("hr")
        if isinstance(trainer.normalizer, dict)
        else trainer.normalizer
    )
    norm_lr = (
        trainer.normalizer.get("lr")
        if isinstance(trainer.normalizer, dict)
        else trainer.normalizer
    )
    if norm_hr is not None:
        prediction = norm_hr.decode(prediction)
        y_batch = norm_hr.decode(y_batch)
    if norm_lr is not None:
        x_batch = norm_lr.decode(x_batch)

    return {
        "lr": x_batch.squeeze(0).cpu().float().numpy(),
        "sr": prediction.squeeze(0).cpu().float().numpy(),
        "hr": y_batch.squeeze(0).cpu().float().numpy(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--checkpoint",
        default="best_model.pth",
        help="Checkpoint filename inside the run directory, or an absolute path.",
    )
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--structure-metrics",
        action="store_true",
        help=(
            "Add DTCWT phase, structure-tensor orientation, ridge Chamfer, "
            "and fragmentation metrics."
        ),
    )
    parser.add_argument(
        "--csi-thresholds",
        nargs="+",
        type=float,
        default=list(DEFAULT_CSI_THRESHOLDS),
        metavar="FRACTION",
        help=(
            "CSI event thresholds as fractions of each HR component's "
            "absolute peak (default: 0.05 0.10 0.20)."
        ),
    )
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Offset added to the configured inference seed.",
    )
    parser.add_argument(
        "--frame-min",
        type=int,
        default=None,
        help="Optional inclusive target-frame lower bound.",
    )
    parser.add_argument(
        "--frame-max-exclusive",
        type=int,
        default=None,
        help="Optional exclusive target-frame upper bound.",
    )
    parser.add_argument(
        "--frame-regime",
        action="append",
        default=[],
        metavar="NAME:START:END",
        help="Repeatable half-open frame regime for separate metric summaries.",
    )
    parser.add_argument("--override-steps", type=int, default=None)
    parser.add_argument("--override-power", type=float, default=None)
    parser.add_argument("--override-kappa", type=float, default=None)
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path. Defaults to physical_metrics.json for best_model.pth.",
    )
    cli = parser.parse_args()

    run_dir = Path(cli.run).resolve()
    checkpoint_path = Path(cli.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = run_dir / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if cli.num_shards < 1:
        raise ValueError("--num-shards must be at least 1")
    if not 0 <= cli.shard_index < cli.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= index < num_shards")
    if (
        cli.frame_min is not None
        and cli.frame_max_exclusive is not None
        and cli.frame_max_exclusive <= cli.frame_min
    ):
        raise ValueError("--frame-max-exclusive must be greater than --frame-min")
    csi_thresholds = validate_csi_thresholds(cli.csi_thresholds)
    regimes = [parse_frame_regime(value) for value in cli.frame_regime]

    trainer, inference_seed = build_trainer(
        run_dir,
        checkpoint_path,
        seed_offset=cli.seed_offset,
        schedule_steps=cli.override_steps,
        schedule_power=cli.override_power,
        schedule_kappa=cli.override_kappa,
    )
    dataset = trainer.test_loader.dataset
    if dataset.filenames is None:
        raise ValueError("Frame-filtered evaluation requires dataset filenames")
    dataset_filenames = [str(filename) for filename in dataset.filenames]
    selected_indices = select_sample_indices(
        dataset_filenames,
        frame_min=cli.frame_min,
        frame_max_exclusive=cli.frame_max_exclusive,
        limit=cli.num_samples,
    )
    if not selected_indices:
        raise ValueError("Frame filter selected no test samples")
    index_shards = np.array_split(np.asarray(selected_indices, dtype=np.int64), cli.num_shards)
    indices = [int(index) for index in index_shards[cli.shard_index].tolist()]
    if not indices:
        raise ValueError(
            f"Shard {cli.shard_index}/{cli.num_shards} contains no samples"
        )

    records = []
    filenames = []
    structure_records = []
    structure_aggregator = None
    if cli.structure_metrics:
        try:
            from wavefront_structure_metrics import (
                StructureMetricAggregator,
                compute_wavefront_structure_metrics,
            )
        except ImportError as error:
            raise ImportError(
                "Structure metrics require pytorch-wavelets and PyWavelets; "
                "install requirements-pcwg.txt before evaluation"
            ) from error
        structure_aggregator = StructureMetricAggregator()
    with torch.no_grad():
        for index in tqdm(indices, desc="Wavelet ResShift physical evaluation"):
            result = reconstruct_sample(trainer, dataset, index)
            records.append(
                compute_sample_metrics(
                    result["sr"],
                    result["hr"],
                    csi_thresholds,
                )
            )
            filenames.append(str(dataset.filenames[index]))
            if structure_aggregator is not None:
                structure_metrics = compute_wavefront_structure_metrics(
                    result["sr"],
                    result["hr"],
                )
                structure_records.append(structure_metrics)
                structure_aggregator.update(structure_metrics)

    payload = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "n_samples": len(indices),
        "selected_sample_count": len(selected_indices),
        "num_shards": cli.num_shards,
        "shard_index": cli.shard_index,
        "inference_seed": inference_seed,
        "channel_names": list(CHANNEL_NAMES),
        "sample_indices": indices,
        "sample_filenames": filenames,
        "metrics": summarize(records),
        "metric_configuration": metric_configuration(csi_thresholds),
        "frame_filter": {
            "min_inclusive": cli.frame_min,
            "max_exclusive": cli.frame_max_exclusive,
        },
        "frame_regimes": [
            {"name": name, "min_inclusive": start, "max_exclusive": end}
            for name, start, end in regimes
        ],
        "schedule_override": {
            "steps": cli.override_steps,
            "power": cli.override_power,
            "kappa": cli.override_kappa,
        },
    }
    if regimes:
        grouped_positions = group_record_indices(filenames, regimes)
        payload["metrics_by_frame_regime"] = {}
        for name, positions in grouped_positions.items():
            if not positions:
                raise ValueError(f"Frame regime {name} selected no evaluated samples")
            regime_records = [records[position] for position in positions]
            payload["metrics_by_frame_regime"][name] = {
                "n_samples": len(positions),
                "metrics": summarize(regime_records),
            }
            if structure_aggregator is not None:
                regime_aggregator = StructureMetricAggregator()
                for position in positions:
                    regime_aggregator.update(structure_records[position])
                payload["metrics_by_frame_regime"][name]["structure_metrics"] = (
                    regime_aggregator.summary()
                )
    if structure_aggregator is not None:
        payload["structure_metrics"] = {
            "per_sample": structure_records,
            "summary": structure_aggregator.summary(),
        }
    if cli.output is not None:
        output_path = Path(cli.output)
        if not output_path.is_absolute():
            output_path = run_dir / output_path
    elif checkpoint_path.name == "best_model.pth":
        output_path = run_dir / "physical_metrics.json"
    else:
        output_path = run_dir / f"physical_metrics_{checkpoint_path.stem}.json"
    output_path = output_path.resolve()
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(payload["metrics"], indent=2, ensure_ascii=False))
    if "structure_metrics" in payload:
        print(
            json.dumps(
                payload["structure_metrics"]["summary"],
                indent=2,
                ensure_ascii=False,
            )
        )
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
