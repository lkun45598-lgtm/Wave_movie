from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.plot_wavelet_resshift_point_waveform import (
    TIME_LEGEND_POSITION,
    load_saved_point_data,
    plot_waveform,
    sequence_span_seconds,
)


def test_time_legend_uses_clear_upper_left_position():
    assert TIME_LEGEND_POSITION == {
        "loc": "upper left",
        "bbox_to_anchor": (0.03, 0.97),
    }


def test_load_saved_point_data_returns_named_series_and_spectra(tmp_path: Path):
    path = tmp_path / "point.npz"
    np.savez(
        path,
        frames=np.array([5, 6], dtype=np.int64),
        time_s=np.array([0.0, 4.0]),
        hr_truth=np.array([1.0, 2.0]),
        wavelet_resshift=np.array([0.9, 1.8]),
        lr_bicubic=np.array([0.7, 1.4]),
        frequency_hz=np.array([0.0, 0.125]),
        fft_hr_truth=np.array([0.0, 0.5]),
        fft_wavelet_resshift=np.array([0.0, 0.4]),
        fft_lr_bicubic=np.array([0.0, 0.2]),
    )

    loaded = load_saved_point_data(path)

    assert loaded["frames"].tolist() == [5, 6]
    assert loaded["series"]["hr"].tolist() == [1.0, 2.0]
    assert loaded["series"]["wavelet_resshift"].tolist() == [0.9, 1.8]
    assert loaded["spectra"]["lr_bicubic"].tolist() == [0.0, 0.2]


def test_load_saved_point_data_rejects_nonfinite_values(tmp_path: Path):
    path = tmp_path / "point.npz"
    np.savez(
        path,
        frames=np.array([5], dtype=np.int64),
        time_s=np.array([0.0]),
        hr_truth=np.array([np.nan]),
        wavelet_resshift=np.array([0.0]),
        lr_bicubic=np.array([0.0]),
        frequency_hz=np.array([0.0]),
        fft_hr_truth=np.array([0.0]),
        fft_wavelet_resshift=np.array([0.0]),
        fft_lr_bicubic=np.array([0.0]),
    )

    with pytest.raises(ValueError, match="non-finite"):
        load_saved_point_data(path)


def test_load_saved_point_data_selects_requested_candidate(tmp_path: Path):
    path = tmp_path / "candidates.npz"
    np.savez(
        path,
        points=np.array([[100, 40], [80, 120]], dtype=np.int64),
        frames=np.array([5, 6], dtype=np.int64),
        time_s=np.array([0.0, 4.0]),
        hr_truth=np.array([[1.0, 10.0], [2.0, 20.0]]),
        wavelet_resshift=np.array([[0.9, 9.0], [1.8, 18.0]]),
        lr_bicubic=np.array([[0.7, 7.0], [1.4, 14.0]]),
    )

    loaded = load_saved_point_data(path, row=100, col=40, time_step=4.0)

    assert loaded["series"]["hr"].tolist() == [1.0, 2.0]
    assert loaded["frequency"].tolist() == [0.0, 0.125]


def test_sequence_span_uses_first_and_last_sample_times():
    assert sequence_span_seconds(np.array([0.0, 4.0, 216.0])) == pytest.approx(216.0)


def test_plot_waveform_honors_requested_dpi(tmp_path: Path):
    path = tmp_path / "waveform.png"
    time_s = np.array([0.0, 4.0])
    frequency = np.array([0.0, 0.125])
    series = {
        "hr": np.array([0.0, 0.001]),
        "wavelet_resshift": np.array([0.0, 0.0009]),
        "lr_bicubic": np.array([0.0, 0.0007]),
    }
    spectra = {
        "hr": np.array([0.0, 0.001]),
        "wavelet_resshift": np.array([0.0, 0.0009]),
        "lr_bicubic": np.array([0.0, 0.0007]),
    }

    plot_waveform(
        path,
        "S1.HNCZ",
        "Vx",
        100,
        40,
        time_s,
        5.68,
        series,
        frequency,
        spectra,
        dpi=600,
    )

    with Image.open(path) as image:
        assert image.info["dpi"] == pytest.approx((600, 600), abs=0.1)
