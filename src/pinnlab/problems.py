"""PDE definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp
from jax import grad

ScalarFn = Callable[[float, float], float]


@dataclass(frozen=True)
class Domain2D:
    """Rectangle [xmin, xmax] x [ymin, ymax]."""

    xmin: float = -1.0
    xmax: float = 1.0
    ymin: float = -1.0
    ymax: float = 1.0

    @property
    def lower(self) -> list[float]:
        return [self.xmin, self.ymin]

    @property
    def upper(self) -> list[float]:
        return [self.xmax, self.ymax]


@dataclass(frozen=True)
class Helmholtz2D:
    """Helmholtz equation Delta u + k^2 u = q on [-1, 1]^2 with exact solution u = (x + y) sin(k pi x) sin(k pi y)."""

    k: float = 1.0
    domain: Domain2D = Domain2D()

    def exact_solution(self, x, y):
        k, pi = self.k, jnp.pi
        return (x + y) * jnp.sin(k * pi * x) * jnp.sin(k * pi * y)

    def forcing(self, x, y):
        """Forcing q = Delta u + k^2 u of the exact solution, by automatic differentiation."""
        u = self.exact_solution
        u_xx = grad(grad(u, 0), 0)(x, y)
        u_yy = grad(grad(u, 1), 1)(x, y)
        return u_xx + u_yy + self.k**2 * u(x, y)

    def boundary_value(self, x, y):
        """Dirichlet data, zero for integer k."""
        return self.exact_solution(x, y)

    def residual(self, u_fn: ScalarFn, x, y, k=None):
        """Residual R = u_xx + u_yy + k^2 u - q at (x, y); ``k`` defaults to the true wave number."""
        k = self.k if k is None else k
        u_xx = grad(grad(u_fn, 0), 0)(x, y)
        u_yy = grad(grad(u_fn, 1), 1)(x, y)
        return u_xx + u_yy + k**2 * u_fn(x, y) - self.forcing(x, y)
