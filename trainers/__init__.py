"""Trainer registry — wavelet wavefront ResShift line."""

from .base import BaseTrainer
from .resshift import ResshiftTrainer
from .wavelet_resshift import WaveletResshiftTrainer
from .wavelet_wavefront import WaveletWavefrontTrainer

_trainer_dict = {
    "Resshift": ResshiftTrainer,
    "WaveletResshift": WaveletResshiftTrainer,
    "WaveletWavefront": WaveletWavefrontTrainer,
}
