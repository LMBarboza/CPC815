"""Random collocation points."""

from __future__ import annotations

from jax import random

from .problems import Domain2D


def sample_batch(key, batch_size: int, domain: Domain2D) -> dict:
    """Uniform interior points, reused on the four edges."""
    kx, ky = random.split(key)
    x = random.uniform(kx, (batch_size,), minval=domain.xmin, maxval=domain.xmax)
    y = random.uniform(ky, (batch_size,), minval=domain.ymin, maxval=domain.ymax)
    return {"x": x, "y": y}
