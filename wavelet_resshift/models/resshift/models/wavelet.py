"""Fixed orthonormal Haar transforms used by wavelet-domain ResShift."""

import torch


def haar_dwt2d(x):
    """Convert NCHW pixels to band-major N(4C)HW Haar coefficients."""
    if x.ndim != 4:
        raise ValueError(f"Haar DWT expects NCHW input, got shape {tuple(x.shape)}")
    height, width = x.shape[-2:]
    if height % 2 or width % 2:
        raise ValueError(
            f"Haar DWT requires even spatial dimensions, got {height}x{width}"
        )

    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (-a - b + c + d) * 0.5
    hl = (-a + b - c + d) * 0.5
    hh = (a - b - c + d) * 0.5
    return torch.cat((ll, lh, hl, hh), dim=1)


def haar_iwt2d(coefficients):
    """Invert band-major N(4C)HW Haar coefficients to NCHW pixels."""
    if coefficients.ndim != 4:
        raise ValueError(
            "Haar IWT expects NCHW coefficients, got shape "
            f"{tuple(coefficients.shape)}"
        )
    channels = coefficients.shape[1]
    if channels % 4:
        raise ValueError(
            f"Haar IWT requires a channel count divisible by 4, got {channels}"
        )

    ll, lh, hl, hh = coefficients.chunk(4, dim=1)
    a = (ll - lh - hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll + lh + hl + hh) * 0.5

    output = coefficients.new_empty(
        coefficients.shape[0],
        channels // 4,
        coefficients.shape[2] * 2,
        coefficients.shape[3] * 2,
    )
    output[..., 0::2, 0::2] = a
    output[..., 0::2, 1::2] = b
    output[..., 1::2, 0::2] = c
    output[..., 1::2, 1::2] = d
    return output


def normalize_wavelet(coefficients, mean, std, eps=1e-6):
    mean = torch.as_tensor(mean, device=coefficients.device, dtype=coefficients.dtype)
    std = torch.as_tensor(std, device=coefficients.device, dtype=coefficients.dtype)
    if mean.numel() != coefficients.shape[1] or std.numel() != coefficients.shape[1]:
        raise ValueError(
            "Wavelet statistics do not match coefficient channels: "
            f"mean={mean.numel()}, std={std.numel()}, C={coefficients.shape[1]}"
        )
    return (coefficients - mean.reshape(1, -1, 1, 1)) / std.clamp_min(eps).reshape(
        1, -1, 1, 1
    )


def denormalize_wavelet(coefficients, mean, std, eps=1e-6):
    mean = torch.as_tensor(mean, device=coefficients.device, dtype=coefficients.dtype)
    std = torch.as_tensor(std, device=coefficients.device, dtype=coefficients.dtype)
    if mean.numel() != coefficients.shape[1] or std.numel() != coefficients.shape[1]:
        raise ValueError(
            "Wavelet statistics do not match coefficient channels: "
            f"mean={mean.numel()}, std={std.numel()}, C={coefficients.shape[1]}"
        )
    return coefficients * std.clamp_min(eps).reshape(1, -1, 1, 1) + mean.reshape(
        1, -1, 1, 1
    )
