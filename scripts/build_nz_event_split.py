#!/usr/bin/env python3
"""Build a leakage-free NZ wavefield split grouped by seismic event."""

import argparse
import json
import random
import re
from pathlib import Path


SOURCE_SPLITS = ("train", "valid", "test")
TARGET_SPLITS = ("train", "valid", "test")
RESOLUTIONS = ("hr", "lr")
VARIABLES = ("Vx", "Vy", "Vz")
FILENAME_PATTERN = re.compile(r"^(?P<event>.+)_(?P<frame>\d+)\.npy$")


def parse_sample_name(filename):
    match = FILENAME_PATTERN.match(filename)
    if match is None:
        raise ValueError(f"Cannot parse event/frame from {filename!r}")
    return match.group("event"), int(match.group("frame"))


def collect_files(source_root, resolution, variable, max_frame):
    files = {}
    for source_split in SOURCE_SPLITS:
        source_dir = source_root / source_split / resolution / variable
        for path in sorted(source_dir.glob("*.npy")):
            _, frame = parse_sample_name(path.name)
            if max_frame is not None and frame >= max_frame:
                continue
            if path.name in files:
                raise ValueError(f"Duplicate sample across source splits: {path.name}")
            files[path.name] = path.resolve()
    return files


def split_events(events, train_ratio, valid_ratio, seed):
    shuffled = list(sorted(events))
    random.Random(seed).shuffle(shuffled)

    event_count = len(shuffled)
    train_count = int(event_count * train_ratio + 0.5)
    valid_count = int(event_count * valid_ratio + 0.5)
    train_count = max(1, min(train_count, event_count - 2))
    valid_count = max(1, min(valid_count, event_count - train_count - 1))

    return {
        "train": sorted(shuffled[:train_count]),
        "valid": sorted(shuffled[train_count : train_count + valid_count]),
        "test": sorted(shuffled[train_count + valid_count :]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frame", type=int, default=80)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    cli = parser.parse_args()

    test_ratio = 1.0 - cli.train_ratio - cli.valid_ratio
    if cli.train_ratio <= 0 or cli.valid_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train/valid/test ratios must all be positive")

    source_root = Path(cli.source).resolve()
    output_root = Path(cli.output).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    file_maps = {
        (resolution, variable): collect_files(
            source_root, resolution, variable, cli.max_frame
        )
        for resolution in RESOLUTIONS
        for variable in VARIABLES
    }
    reference_names = set(file_maps[("hr", "Vx")])
    for key, file_map in file_maps.items():
        names = set(file_map)
        if names != reference_names:
            missing = sorted(reference_names - names)[:5]
            extra = sorted(names - reference_names)[:5]
            raise ValueError(
                f"Sample mismatch for {key}: missing={missing}, extra={extra}"
            )

    event_to_names = {}
    for filename in sorted(reference_names):
        event, _ = parse_sample_name(filename)
        event_to_names.setdefault(event, []).append(filename)
    split_events_map = split_events(
        event_to_names,
        cli.train_ratio,
        cli.valid_ratio,
        cli.seed,
    )

    manifest = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "group_key": "filename prefix before the trailing frame number",
        "max_frame_exclusive": cli.max_frame,
        "seed": cli.seed,
        "ratios": {
            "train": cli.train_ratio,
            "valid": cli.valid_ratio,
            "test": test_ratio,
        },
        "splits": {},
    }

    for target_split in TARGET_SPLITS:
        split_event_names = split_events_map[target_split]
        split_sample_names = [
            filename
            for event in split_event_names
            for filename in event_to_names[event]
        ]
        for resolution in RESOLUTIONS:
            for variable in VARIABLES:
                destination_dir = output_root / target_split / resolution / variable
                destination_dir.mkdir(parents=True, exist_ok=True)
                source_files = file_maps[(resolution, variable)]
                for filename in split_sample_names:
                    (destination_dir / filename).symlink_to(source_files[filename])

        frame_ids = [parse_sample_name(name)[1] for name in split_sample_names]
        manifest["splits"][target_split] = {
            "event_count": len(split_event_names),
            "sample_count": len(split_sample_names),
            "frame_min": min(frame_ids),
            "frame_max": max(frame_ids),
            "events": split_event_names,
        }

    static_source = source_root / "static_variables"
    (output_root / "static_variables").symlink_to(static_source, target_is_directory=True)

    manifest_path = output_root / "event_split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)

    all_split_events = [
        set(manifest["splits"][split]["events"]) for split in TARGET_SPLITS
    ]
    if any(
        left & right
        for index, left in enumerate(all_split_events)
        for right in all_split_events[index + 1 :]
    ):
        raise RuntimeError("Event leakage detected after split construction")

    print(f"Built event-level split: {output_root}")
    for split in TARGET_SPLITS:
        record = manifest["splits"][split]
        print(
            f"{split}: events={record['event_count']}, "
            f"samples={record['sample_count']}, "
            f"frames={record['frame_min']}..{record['frame_max']}"
        )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
