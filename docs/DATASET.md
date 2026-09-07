# Dataset Preparation

The code expects a preprocessed New Zealand wavefield dataset with an event-level train/validation/test split. Dataset arrays are intentionally excluded from Git.

## Spatial and Physical Layout

- LR grid: `50 × 37`
- HR grid: `200 × 148`
- Scale factor: 4× per spatial axis
- Dynamic variables: `Vx`, `Vy`, and `Vz`
- Frame range used by the released configurations: 5–59 (`max_frame: 60`)
- Expected array dtype: floating point NumPy arrays

## Directory Structure

```text
DATASET_ROOT/
├── event_split_manifest.json
├── train/
│   ├── lr/{Vx,Vy,Vz}/*.npy
│   └── hr/{Vx,Vy,Vz}/*.npy
├── valid/
│   ├── lr/{Vx,Vy,Vz}/*.npy
│   └── hr/{Vx,Vy,Vz}/*.npy
├── test/
│   ├── lr/{Vx,Vy,Vz}/*.npy
│   └── hr/{Vx,Vy,Vz}/*.npy
└── static_variables/
    ├── lr/*.npy
    └── hr/*.npy
```

LR and HR filenames must match across all three physical variables within each split. Filenames must end with a numeric frame index, for example `S1.HNCZ_000030.npy`.

Static variables provide projected coordinates and optional masks/elevation fields. The loader searches for common longitude/x, latitude/y, elevation/z, and mask names in the LR and HR static-variable directories.

## Conditioning Metadata

The final Wavelet-ResShift model derives normalized `x` and `y` maps from the
static coordinate grids and derives `t_norm` from each filename's frame index.
It also uses normalized horizontal offsets from the event source and normalized
source distance. Supply the source-location table through `SOURCE_INFO_PATH`;
the event identifiers in that table must match the event prefix used by the
wavefield filenames.

## Data Leakage Controls

- Split complete events, not individual frames, across train, validation, and test sets.
- Compute PGN normalization statistics from the training split only.
- Compute the 12-channel Haar-wavelet statistics from the training split only.
- Preserve the released frame cutoff so later frames are not silently added.

The released best run used 5,995 training samples. Its frozen wavelet statistics
are embedded directly in the portable main-model configuration.

## Dataset Builder

`scripts/build_nz_event_split.py` builds an event-level split from prepared component arrays. Run `python scripts/build_nz_event_split.py --help` for required arguments. Always inspect the generated manifest before training.
