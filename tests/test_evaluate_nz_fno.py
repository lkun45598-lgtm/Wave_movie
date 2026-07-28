import json

import numpy as np

from tools.evaluate_nz_fno import sample_metrics, summarize_metrics


def test_sample_metrics_exact_prediction():
    target = np.arange(24, dtype=np.float64).reshape(2, 4, 3)

    metrics = sample_metrics(target.copy(), target)

    for channel in metrics:
        assert channel["rmse"] == 0.0
        assert np.isclose(channel["corr"], 1.0)
        assert channel["std_ratio"] == 1.0
        assert np.isinf(channel["psnr"])


def test_sample_metrics_scaled_prediction():
    target = np.arange(1, 25, dtype=np.float64).reshape(2, 4, 3)
    metrics = sample_metrics(2.0 * target, target)

    for channel_index, channel in enumerate(metrics):
        values = target[..., channel_index]
        expected_rmse = float(np.sqrt(np.mean(values**2)))
        assert np.isclose(channel["rmse"], expected_rmse)
        assert np.isclose(channel["corr"], 1.0)
        assert np.isclose(channel["std_ratio"], 2.0)


def test_sample_metrics_constant_array_correlation_is_zero():
    target = np.ones((2, 2, 1), dtype=np.float64)
    pred = np.full_like(target, 2.0)

    metrics = sample_metrics(pred, target)

    assert metrics[0]["corr"] == 0.0
    assert metrics[0]["std_ratio"] == 0.0


def test_summarize_metrics_aggregates_channels_and_is_json_serializable():
    records = [
        [
            {"psnr": 10.0, "corr": 0.5, "rmse": 2.0, "std_ratio": 0.8},
            {"psnr": 20.0, "corr": 0.7, "rmse": 1.0, "std_ratio": 1.2},
        ],
        [
            {"psnr": 14.0, "corr": 0.7, "rmse": 4.0, "std_ratio": 1.0},
            {"psnr": 24.0, "corr": 0.9, "rmse": 3.0, "std_ratio": 1.4},
        ],
    ]

    summary = summarize_metrics(records, ["Vx", "Vy"])

    assert summary["Vx"] == {
        "psnr": 12.0,
        "corr": 0.6,
        "rmse": 3.0,
        "std_ratio": 0.9,
    }
    assert summary["Vy"] == {
        "psnr": 22.0,
        "corr": 0.8,
        "rmse": 2.0,
        "std_ratio": 1.2999999999999998,
    }
    assert summary["all_channels"] == {
        "psnr": 17.0,
        "corr": 0.7,
        "rmse": 2.5,
        "std_ratio": 1.0999999999999999,
    }
    json.dumps(summary, allow_nan=False)
