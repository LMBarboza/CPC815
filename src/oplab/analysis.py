"""Spectral content of the datasets."""

from __future__ import annotations

import numpy as np


def truncation_error(fields: np.ndarray, modes: int) -> np.ndarray:
    """Relative L2 error of keeping only the Fourier modes an FNO layer keeps, per sample.

    ``fields`` has shape ``(N, H, W, C)``. The retained modes are ``|k_y| < modes`` and ``0 <= k_x < modes`` of the
    ``rfft2``, the same block as ``SpectralConv2d`` (the field is treated as periodic, as the FFT does).
    """
    N, H, W, C = fields.shape
    f_hat = np.fft.rfft2(fields, axes=(1, 2))
    m1, m2 = min(modes, H // 2), min(modes, W // 2 + 1)
    mask = np.zeros((H, W // 2 + 1), dtype=bool)
    mask[:m1, :m2] = True
    mask[-m1:, :m2] = True
    kept = np.fft.irfft2(np.where(mask[None, :, :, None], f_hat, 0.0), s=(H, W), axes=(1, 2))
    diff = (fields - kept).reshape(N, -1)
    return np.linalg.norm(diff, axis=1) / np.linalg.norm(fields.reshape(N, -1), axis=1)


def truncation_curve(fields: np.ndarray, modes: list[int]) -> np.ndarray:
    """Mean ``truncation_error`` for each number of modes."""
    return np.array([truncation_error(fields, m).mean() for m in modes])
