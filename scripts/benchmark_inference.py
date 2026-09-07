#!/usr/bin/env python3
"""Benchmark inference wall-clock on the common NZ test set.

The benchmark deliberately excludes checkpoint loading from steady-state
inference numbers, but records it separately.  All model timings use the same
test samples, one GPU, AMP setting from each checkpoint, and CUDA
synchronization around timed regions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "wavelet_resshift"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))
MAIN_RUN = Path("outputs/wavelet_resshift")
MODEL_RUNS = {
    "Bicubic": (Path("outputs/baselines/unet"), "bicubic"),
    "Wavelet-ResShift": (MAIN_RUN, "patch"),
    "EDM": (Path("outputs/baselines/edm"), "full"),
    "UNet2d": (Path("outputs/baselines/unet"), "full"),
    "FNO": (Path("outputs/baselines/fno"), "full"),
    "EDSR": (Path("outputs/baselines/edsr"), "full"),
    "MWCNN": (Path("outputs/baselines/mwcnn"), "full"),
    "SwinIR": (Path("outputs/baselines/swinir"), "full"),
    "HAT": (Path("outputs/baselines/hat"), "full"),
    "DRCT": (Path("outputs/baselines/drct"), "full"),
}


def _sync(torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _load_threshold_run(run: Path) -> Path:
    run = run if run.is_absolute() else PROJECT_ROOT / run
    if not (run / "config.yaml").is_file():
        raise FileNotFoundError(run / "config.yaml")
    if not (run / "best_model.pth").is_file():
        raise FileNotFoundError(run / "best_model.pth")
    return run.resolve()


def _bench_bicubic(trainer, torch, limit: int | None):
    import torch.nn.functional as F

    normalizer_hr = trainer.normalizer["hr"] if isinstance(trainer.normalizer, dict) else trainer.normalizer
    normalizer_lr = trainer.normalizer["lr"] if isinstance(trainer.normalizer, dict) else trainer.normalizer
    batches = []
    count = 0
    for batch in trainer.test_loader:
        x, y, _, _, _ = trainer._parse_batch(batch, trainer.mask_hr)
        x = normalizer_lr.decode(x[..., :3]) if normalizer_lr is not None else x[..., :3]
        y = normalizer_hr.decode(y) if normalizer_hr is not None else y
        batches.append((x, y))
        count += int(x.shape[0])
        if limit and count >= limit:
            break
    if not batches:
        raise RuntimeError("empty test loader")
    batches = batches[:]

    def one_pass():
        seen = 0
        with torch.no_grad():
            for x, y in batches:
                x = x.to(trainer.device, non_blocking=True)
                h, w = y.shape[1:3]
                _ = F.interpolate(x.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False)
                seen += int(x.shape[0])
                if limit and seen >= limit:
                    break
        return seen

    return one_pass, min(count, limit) if limit else count


def _bench_full(trainer, torch, limit: int | None):
    # Materialize the same physical test batches used by the paper evaluator.
    batches = []
    count = 0
    with torch.no_grad():
        for batch in trainer.test_loader:
            x, y, _, _, _ = trainer._parse_batch(batch, trainer.mask_hr)
            batches.append((x.to(trainer.device), y.to(trainer.device)))
            count += int(x.shape[0])
            if limit and count >= limit:
                break

    def one_pass():
        seen = 0
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=trainer.use_amp):
            for x, y in batches:
                _ = trainer.inference(x, y, output_shape=trainer._temporal_output_shape(y), progress=False)
                seen += int(x.shape[0])
                if limit and seen >= limit:
                    break
        return seen

    return one_pass, min(count, limit) if limit else count


def _bench_patch(trainer, torch, limit: int | None):
    dataset = trainer.test_loader.dataset
    n = len(dataset.x)
    n = min(n, limit) if limit else n

    def one_pass():
        with torch.no_grad():
            for index in range(n):
                # Full-image reconstruction includes patch stitching and decode,
                # which is the user-visible cost of the Wavelet-ResShift model.
                from scripts.evaluate_nz_wavelet_resshift import reconstruct_sample

                reconstruct_sample(trainer, dataset, index)
        return n

    return one_pass, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="frames (0=all 1265)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--models", nargs="*", choices=sorted(MODEL_RUNS), default=None)
    parser.add_argument("--output", type=Path, default=Path("results/metrics/inference_benchmark.json"))
    cli = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cli.gpu)
    import numpy as np
    import torch
    from utils.helper import load_config, set_seed
    from trainers import _trainer_dict
    from scripts import evaluate_wdm_paper_metrics as W
    from scripts.evaluate_nz_wavelet_resshift import build_trainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this benchmark on a GPU node")
    selected = cli.models or list(MODEL_RUNS)
    limit = cli.limit or None
    output = (PROJECT_ROOT / cli.output).resolve() if not cli.output.is_absolute() else cli.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in selected:
        run, mode = MODEL_RUNS[name]
        run = _load_threshold_run(run)
        print(f"[load] {name} <- {run}", flush=True)
        load_start = time.perf_counter()
        if name == "Wavelet-ResShift":
            trainer, seed = build_trainer(run, run / "best_model.pth")
        else:
            trainer = W.build(run)
            set_seed(42)
        _sync(torch)
        load_seconds = time.perf_counter() - load_start
        if mode == "bicubic":
            one_pass, n_samples = _bench_bicubic(trainer, torch, limit)
        elif mode == "patch":
            one_pass, n_samples = _bench_patch(trainer, torch, limit)
        else:
            one_pass, n_samples = _bench_full(trainer, torch, limit)
        for _ in range(max(0, cli.warmup)):
            one_pass()
            _sync(torch)
        times = []
        for repeat in range(max(1, cli.repeats)):
            _sync(torch)
            start = time.perf_counter()
            seen = one_pass()
            _sync(torch)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"  repeat {repeat + 1}: {elapsed:.3f}s ({seen} frames)", flush=True)
        values = np.asarray(times, dtype=np.float64)
        result = {
            "run": str(run),
            "mode": mode,
            "samples": int(n_samples),
            "load_seconds": float(load_seconds),
            "warmup_repeats": int(cli.warmup),
            "steady_state_seconds": [float(v) for v in values],
            "mean_seconds": float(values.mean()),
            "median_seconds": float(np.median(values)),
            "std_seconds": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "seconds_per_frame": float(values.mean() / n_samples),
            "seconds_per_55_frame_event": float(values.mean() / n_samples * 55.0),
            "gpu_visible_index": int(cli.gpu),
        }
        results[name] = result
        print(f"  mean={result['mean_seconds']:.3f}s/frame={result['seconds_per_frame']:.5f}s", flush=True)
        del trainer
        torch.cuda.empty_cache()
    payload = {
        "protocol": {
            "test_set": "NZ event-split test",
            "samples": int(cli.limit or 1265),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_visible_index": int(cli.gpu),
            "warmup_repeats": int(cli.warmup),
            "timed_repeats": int(cli.repeats),
            "cuda_synchronization": True,
            "checkpoint_loading_separate": True,
            "event_projection_frames": 55,
        },
        "models": results,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved: {output}", flush=True)


if __name__ == "__main__":
    main()
