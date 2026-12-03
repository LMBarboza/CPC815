"""Physics-informed loss functions."""

from __future__ import annotations

import jax.numpy as jnp
from jax import vmap

from .problems import Helmholtz2D


def boundary_loss(u_fn, problem: Helmholtz2D, batch) -> jnp.ndarray:
    """Mean squared Dirichlet mismatch, summed over the four edges."""
    d = problem.domain
    x, y = batch["x"], batch["y"]
    walls = [
        (jnp.full_like(y, d.xmin), y),
        (jnp.full_like(y, d.xmax), y),
        (x, jnp.full_like(x, d.ymax)),
        (x, jnp.full_like(x, d.ymin)),
    ]
    total = 0.0
    for xw, yw in walls:
        mismatch = vmap(u_fn)(xw, yw) - problem.boundary_value(xw, yw)
        total += jnp.mean(mismatch**2)
    return total


def direct_loss(params, batch, *, model, problem: Helmholtz2D,
                bc_weight: float, normalize_residual: bool):
    """Direct problem loss J = J_r + bc_weight * J_b, with the residual divided by k^2."""
    u_fn = lambda x, y: model.apply(params, x, y)
    res = vmap(lambda x, y: problem.residual(u_fn, x, y))(batch["x"], batch["y"])
    if normalize_residual:
        res = res / problem.k**2

    pde = jnp.mean(res**2)
    bc = boundary_loss(u_fn, problem, batch)
    total = pde + bc_weight * bc
    return total, {"total_loss": total, "pde_loss": pde, "bc_loss": bc}


def inverse_loss(params, batch, *, model, problem: Helmholtz2D, measurements: dict | None,
                 bc_weight: float, data_weight: float, residual_scale: float = 1.0):
    """Inverse problem loss J = J_r + bc_weight * J_b + data_weight * J_d, learning log(k^2), with the residual divided by residual_scale."""
    u_fn = lambda x, y: model.apply(params["net"], x, y)
    k = jnp.exp(0.5 * params["log_k2"])
    res = vmap(lambda x, y: problem.residual(u_fn, x, y, k=k))(batch["x"], batch["y"])
    pde = jnp.mean((res / residual_scale) ** 2)

    if measurements is None:
        x_obs, y_obs = batch["x"], batch["y"]
        u_obs = problem.exact_solution(x_obs, y_obs)
    else:
        x_obs, y_obs, u_obs = measurements["x"], measurements["y"], measurements["u"]
    data = jnp.mean((vmap(u_fn)(x_obs, y_obs) - u_obs) ** 2)

    bc = boundary_loss(u_fn, problem, batch)
    total = pde + bc_weight * bc + data_weight * data
    return total, {"total_loss": total, "pde_loss": pde, "bc_loss": bc, "data_loss": data}
