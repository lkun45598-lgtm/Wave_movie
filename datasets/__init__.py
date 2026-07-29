"""Dataset registry — NZ wavefield NPY loader only."""

from .OceanNPY import OceanNPYDataset

_dataset_dict = {
    "OceanNPY": OceanNPYDataset,
}
