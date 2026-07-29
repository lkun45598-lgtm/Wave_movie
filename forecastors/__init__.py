"""Forecaster registry — ResShift inference only."""

from .base import BaseForecaster
from .resshift import ResshiftForecaster

_forecastor_dict = {
    "Resshift": ResshiftForecaster,
    "WaveletResshift": ResshiftForecaster,
    "WaveletWavefront": ResshiftForecaster,
}
