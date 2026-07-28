from .base import BaseTrainer
from .ddpm import DDPMTrainer
from .resshift import ResshiftTrainer
from .wavelet_resshift import WaveletResshiftTrainer
from .wavelet_resshift_v4 import WaveletResshiftV4Trainer
from .remig import ReMiGTrainer

_trainer_dict = {
    'FNO2d': BaseTrainer,
    'UNet2d': BaseTrainer,
    'M2NO2d': BaseTrainer,
    "Galerkin_Transformer": BaseTrainer,
    "MWT2d": BaseTrainer,
    "SRNO": BaseTrainer,
    "Swin_Transformer": BaseTrainer,
    "EDSR": BaseTrainer,
    "HiNOTE": BaseTrainer,
    "SwinIR": BaseTrainer,
    "Temporal3DUNet": BaseTrainer,
    'DDPM': DDPMTrainer,
    'SR3': DDPMTrainer,
    "MG-DDPM": DDPMTrainer,
    "Resshift": ResshiftTrainer,
    "WaveletResshift": WaveletResshiftTrainer,
    "WaveletResshiftV4": WaveletResshiftV4Trainer,
    "ReMiG": ReMiGTrainer,
}
