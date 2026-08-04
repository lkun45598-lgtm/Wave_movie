from .base import BaseTrainer
from .edm import EDMTrainer
from .resshift import ResshiftTrainer
from .wavelet_resshift import WaveletResshiftTrainer
from .wavelet_resshift_v4 import WaveletResshiftV4Trainer

_trainer_dict = {
    'FNO2d': BaseTrainer,
    'UNet2d': BaseTrainer,
    "EDM": EDMTrainer,
    "Resshift": ResshiftTrainer,
    "WaveletResshift": WaveletResshiftTrainer,
    "WaveletResshiftV4": WaveletResshiftV4Trainer,
}
