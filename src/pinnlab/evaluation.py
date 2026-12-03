"""Evaluation on a regular grid."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import vmap

from .problems import Domain2D


@dataclass(frozen=True)
class Grid:
    """Regular evaluation grid, with ``U[j, i] = u(x[i], y[j])``."""

    x: jnp.ndarray
    y: jnp.ndarray
    X: jnp.ndarray
    Y: jnp.ndarray

    @classmethod
    def build(cls, domain: Domain2D, resolution: int) -> "Grid":
        x = jnp.linspace(domain.xmin, domain.xmax, resolution)
        y = jnp.linspace(domain.ymin, domain.ymax, resolution)
        X, Y = jnp.meshgrid(x, y, indexing="xy")
        return cls(x, y, X, Y)

    def evaluate(self, fn) -> jnp.ndarray:
        """Evaluate ``fn(x, y)`` on every grid node."""
        return vmap(fn)(self.X.ravel(), self.Y.ravel()).reshape(self.X.shape)


def relative_l2_error(u_pred, u_true) -> jnp.ndarray:
    """Relative L2 error over the grid."""
    return jnp.linalg.norm((u_pred - u_true).ravel()) / jnp.linalg.norm(u_true.ravel())
