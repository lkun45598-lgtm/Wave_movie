#!/usr/bin/env python3
"""Validate a frame-cutoff NZ wavefield dataset against a reference split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


SPLITS = ("train", "valid", "test")
RESOLUTIONS = ("hr", "lr")
COMPONENT_DIRS = ("Vx", "Vy", "Vz")
FRAME_PATTERN = re.compile(r"_(\d+)$")


def validate_manifest(
    candidate: dict,
    reference: dict,
    min_frame: int = 5,
    max_frame_exclusive: int = 60,
) -> dict[str, int]:
    """Validate the immutable data protocol and return expected split counts."""
    if max_frame_exclusive <= min_frame:
        raise ValueError("max_frame_exclusive must be greater than min_frame")
    if candidate.get("time_pairing", {}).get("offset") != 2:
        raise ValueError("time pairing offset must be 2")
    if candidate.get("frame_min_inclusive") != min_frame:
        raise ValueError("candidate minimum frame mismatch")
    if candidate.get("frame_max_exclusive") != max_frame_exclusive:
        raise ValueError("candidate maximum frame mismatch")
    if candidate.get("components") != reference.get("components"):
        raise ValueError("candidate components differ from reference")

    frames_per_event = max_frame_exclusive - min_frame
    expected_counts: dict[str, int] = {}
    for split in SPLITS:
        candidate_split = candidate.get("splits", {}).get(split, {})
        reference_split = reference.get("splits", {}).get(split, {})
        candidate_events = candidate_split.get("events")
        reference_events = reference_split.get("events")
        if candidate_events != reference_events:
            raise ValueError(f"{split} event membership differs from reference")
        event_count = len(candidate_events or [])
        if candidate_split.get("event_count") != event_count:
            raise ValueError(f"{split} event count mismatch")
        expected_count = event_count * frames_per_event
        if candidate_split.get("sample_count") != expected_count:
            raise ValueError(f"{split} sample count mismatch")
        if candidate_split.get("frame_min") != min_frame:
            raise ValueError(f"{split} minimum frame mismatch")
        if candidate_split.get("frame_max") != max_frame_exclusive - 1:
            raise ValueError(f"{split} maximum frame mismatch")
        expected_counts[split] = expected_count
    return expected_counts


def _target_frame(path: Path) -> int:
    match = FRAME_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"cannot parse target frame from {path.name}")
    return int(match.group(1))


def scan_dataset_filenames(
    dataset_root: str | Path,
    min_frame: int = 5,
    max_frame_exclusive: int = 60,
) -> dict[str, dict[str, dict[str, int]]]:
    """Scan all split/resolution/component files and reject out-of-range frames."""
    root = Path(dataset_root)
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for split in SPLITS:
        counts[split] = {}
        for resolution in RESOLUTIONS:
            counts[split][resolution] = {}
            for component in COMPONENT_DIRS:
                directory = root / split / resolution / component
                if not directory.is_dir():
                    raise FileNotFoundError(f"missing dataset directory: {directory}")
                files = sorted(directory.glob("*.npy"))
                for path in files:
                    frame = _target_frame(path)
                    if not min_frame <= frame < max_frame_exclusive:
                        raise ValueError(
                            f"frame {frame} outside [{min_frame}, "
                            f"{max_frame_exclusive}) in {path}"
                        )
                counts[split][resolution][component] = len(files)
    return counts


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, help="Candidate dataset root")
    parser.add_argument("--reference", required=True, help="Reference dataset root")
    parser.add_argument("--min-frame", type=int, default=5)
    parser.add_argument("--max-frame-exclusive", type=int, default=60)
    args = parser.parse_args()

    candidate_root = Path(args.candidate).resolve()
    reference_root = Path(args.reference).resolve()
    candidate = _load_json(candidate_root / "event_split_manifest.json")
    reference = _load_json(reference_root / "event_split_manifest.json")
    expected_counts = validate_manifest(
        candidate,
        reference,
        min_frame=args.min_frame,
        max_frame_exclusive=args.max_frame_exclusive,
    )
    file_counts = scan_dataset_filenames(
        candidate_root,
        min_frame=args.min_frame,
        max_frame_exclusive=args.max_frame_exclusive,
    )
    for split, expected_count in expected_counts.items():
        for resolution in RESOLUTIONS:
            for component in COMPONENT_DIRS:
                actual_count = file_counts[split][resolution][component]
                if actual_count != expected_count:
                    raise ValueError(
                        f"{split}/{resolution}/{component} file count "
                        f"{actual_count} != {expected_count}"
                    )

    payload = {
        "status": "protocol valid",
        "candidate": str(candidate_root),
        "reference": str(reference_root),
        "frame_range": [args.min_frame, args.max_frame_exclusive],
        "sample_counts": expected_counts,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
