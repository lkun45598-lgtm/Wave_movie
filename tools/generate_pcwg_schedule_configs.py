#!/usr/bin/env python3
"""Generate, run, and select validation-only PCWG diffusion schedules."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "Ocean-Agent-SDK_core/scripts/ocean-SR-training-masked"
CANDIDATES = {
    "S0": {"steps": 15, "power": 0.3, "kappa": 1.5},
    "S1": {"steps": 15, "power": 1.0, "kappa": 1.5},
    "S2": {"steps": 15, "power": 2.0, "kappa": 1.5},
    "S3": {"steps": 10, "power": 1.0, "kappa": 1.5},
    "S4": {"steps": 10, "power": 2.0, "kappa": 1.5},
}


def _load_yaml(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _write_yaml(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)


def _write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def apply_schedule(config, candidate_name, params):
    resolved = copy.deepcopy(config)
    diffusion = resolved["resshift"]["diffusion"]["params"]
    diffusion["steps"] = int(params["steps"])
    diffusion["kappa"] = float(params["kappa"])
    diffusion.setdefault("schedule_kwargs", {})["power"] = float(params["power"])
    resolved["pcwg_schedule"]["selected_candidate"] = candidate_name
    return resolved


def generate_candidates(base_config, output_dir):
    base = _load_yaml(base_config)
    if base.get("pcwg_schedule", {}).get("status") != "provisional":
        raise ValueError("Schedule candidates must be generated from a provisional V4 config")
    output_dir = Path(output_dir).resolve()
    generated = {}
    for name, params in CANDIDATES.items():
        candidate = apply_schedule(base, name, params)
        candidate["pcwg_schedule"]["status"] = "validation_candidate"
        candidate["pcwg_schedule"]["validation_only"] = True
        model_params = candidate["resshift"]["model"]["params"]
        model_params["enable_joint_mixers"] = False
        model_params["enable_wavefront_attention"] = False
        model_params["enable_direction_bias"] = False
        candidate["wavefront_v4"]["phase_weight"] = 0.0
        candidate["wavefront_v4"]["coherence_weight"] = 0.0
        candidate["wavefront_v4"]["polarization_weight"] = 0.0
        candidate["wavelet"]["band_weights"] = [1.0, 1.0, 1.0, 1.0]
        candidate["train"]["epochs"] = 30
        candidate["train"]["eval_freq"] = 10
        candidate["train"]["saving_ckpt"] = False
        candidate["train"]["saving_best"] = True
        candidate_dir = output_dir / name
        candidate["train"]["saving_name"] = f"pcwg_schedule_{name}"
        candidate["train"]["saving_path"] = str(candidate_dir)
        candidate["log"]["log_dir"] = str(candidate_dir)
        config_path = candidate_dir / "config.yaml"
        _write_yaml(candidate, config_path)
        generated[name] = str(config_path)
    _write_json(
        {"base_config": str(Path(base_config).resolve()), "candidates": generated},
        output_dir / "candidate_manifest.json",
    )
    return generated


def _validation_only_train(config_path, output_dir):
    """DDP entry point that never calls the trainer's test evaluation path."""
    import torch
    import torch.distributed as dist

    sys.path.insert(0, str(TRAINING_DIR))
    os.chdir(TRAINING_DIR)
    from trainers import _trainer_dict
    from utils.helper import set_seed

    args = _load_yaml(config_path)
    if not args.get("pcwg_schedule", {}).get("validation_only", False):
        raise ValueError("Refusing validation-only runner for an unmarked config")
    if any(
        float(args["wavefront_v4"].get(name, 0.0)) != 0.0
        for name in ("phase_weight", "coherence_weight", "polarization_weight")
    ):
        raise ValueError("Schedule candidates must disable all V4 scientific losses")

    dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    output_dir = Path(output_dir).resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    args["train"]["local_rank"] = local_rank
    args["train"]["rank"] = rank
    args["train"]["world_size"] = dist.get_world_size()
    args["train"]["saving_path"] = str(output_dir)
    args["log"]["log_dir"] = str(output_dir)
    set_seed(int(args["train"].get("seed", 42)))

    try:
        trainer = _trainer_dict[args["model"]["name"]](args)
        best_loss = math.inf
        best_epoch = -1
        best_path = output_dir / "best_model.pth"
        history = []
        for epoch in range(trainer.start_epoch, trainer.epochs):
            trainer._current_epoch = epoch
            train_record = trainer.train(epoch)
            if (epoch + 1) % trainer.eval_freq != 0:
                continue
            valid_record = trainer.evaluate(split="valid")
            metrics = valid_record.to_dict()
            history.append({"epoch": epoch, "metrics": metrics})
            if float(metrics["valid_loss"]) < best_loss:
                best_loss = float(metrics["valid_loss"])
                best_epoch = epoch
                if rank == 0:
                    trainer.save_model(best_path)
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "candidate": args["pcwg_schedule"]["selected_candidate"],
                            "epoch": epoch + 1,
                            "train": train_record.to_dict(),
                            "valid": metrics,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

        dist.barrier()
        if best_epoch < 0:
            raise RuntimeError("No validation checkpoint was produced")
        trainer.load_model(best_path)
        final_metrics = trainer.evaluate(split="valid").to_dict()
        if rank == 0:
            payload = {
                "candidate": args["pcwg_schedule"]["selected_candidate"],
                "schedule": {
                    "steps": args["resshift"]["diffusion"]["params"]["steps"],
                    "power": args["resshift"]["diffusion"]["params"]["schedule_kwargs"]["power"],
                    "kappa": args["resshift"]["diffusion"]["params"]["kappa"],
                },
                "best_epoch": best_epoch,
                "best_valid_loss": best_loss,
                "validation_metrics": final_metrics,
                "history": history,
                "test_evaluated": False,
            }
            _write_json(payload, output_dir / "validation_metrics.json")
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _zscore(values):
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if std <= 1e-12:
        return [0.0 for _ in values]
    return [(value - mean) / std for value in values]


def select_candidate(gate_dir, output_path):
    gate_dir = Path(gate_dir).resolve()
    results = {}
    for name in CANDIDATES:
        result_path = gate_dir / name / "validation_metrics.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing validation metrics for {name}: {result_path}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("test_evaluated") is not False:
            raise ValueError(f"Candidate {name} does not prove validation-only selection")
        results[name] = result["validation_metrics"]

    names = list(CANDIDATES)
    objective_sign = {"psnr": 1.0, "ssim": 1.0, "rmse": -1.0, "valid_loss": -1.0}
    zscores = {name: {} for name in names}
    for metric, sign in objective_sign.items():
        values = [float(results[name][metric]) for name in names]
        standardized = _zscore(values)
        for name, value in zip(names, standardized):
            zscores[name][metric] = sign * value
    fidelity_scores = {
        name: sum(zscores[name].values()) / len(objective_sign) for name in names
    }
    winner = max(names, key=lambda name: (fidelity_scores[name], -names.index(name)))
    payload = {
        "status": "selected",
        "selection_scope": "validation_only",
        "selected_candidate": winner,
        "selected_schedule": CANDIDATES[winner],
        "raw_validation_metrics": results,
        "signed_z_scores": zscores,
        "S_fid": fidelity_scores,
    }
    _write_json(payload, output_path)
    return payload


def apply_selection(base_config, selection_path, output_path):
    base = _load_yaml(base_config)
    selection_path = Path(selection_path).resolve()
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("status") != "selected" or selection.get("selection_scope") != "validation_only":
        raise ValueError("Selection file must contain a completed validation-only decision")
    winner = selection["selected_candidate"]
    if winner not in CANDIDATES or selection["selected_schedule"] != CANDIDATES[winner]:
        raise ValueError("Selection schedule does not match the frozen S0-S4 candidates")
    resolved = apply_schedule(base, winner, CANDIDATES[winner])
    resolved["pcwg_schedule"]["status"] = "selected"
    resolved["pcwg_schedule"]["selection_file"] = str(selection_path)
    _write_yaml(resolved, output_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate")
    generate.add_argument("--base-config", required=True)
    generate.add_argument("--output-dir", required=True)
    train = subparsers.add_parser("train-validation-only")
    train.add_argument("--config", required=True)
    train.add_argument("--output-dir", required=True)
    select = subparsers.add_parser("select")
    select.add_argument("--gate-dir", required=True)
    select.add_argument("--output", required=True)
    apply = subparsers.add_parser("apply-selection")
    apply.add_argument("--base-config", required=True)
    apply.add_argument("--selection", required=True)
    apply.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "generate":
        generate_candidates(args.base_config, args.output_dir)
    elif args.command == "train-validation-only":
        _validation_only_train(args.config, args.output_dir)
    elif args.command == "select":
        select_candidate(args.gate_dir, args.output)
    elif args.command == "apply-selection":
        apply_selection(args.base_config, args.selection, args.output)


if __name__ == "__main__":
    main()
