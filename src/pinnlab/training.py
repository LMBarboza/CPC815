"""Generic training loop."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import random

from .config import Config


def make_optimizer(cfg: Config) -> optax.GradientTransformation:
    """Adam with exponential learning-rate decay."""
    schedule = optax.exponential_decay(
        init_value=cfg.learning_rate,
        transition_steps=cfg.lr_decay_steps,
        decay_rate=cfg.lr_decay_rate,
    )
    return optax.adam(learning_rate=schedule)


@dataclass
class History:
    """Quantities logged during training."""

    step: list[int] = field(default_factory=list)
    metrics: dict[str, list[float]] = field(default_factory=dict)
    wall_time: float = 0.0

    def append(self, step: int, values: dict[str, float]) -> None:
        self.step.append(step)
        for name, value in values.items():
            self.metrics.setdefault(name, []).append(float(value))

    def __getitem__(self, name: str) -> np.ndarray:
        return np.asarray(self.metrics[name])


def train(
    loss_fn: Callable,
    params,
    cfg: Config,
    sample_fn: Callable,
    eval_fn: Callable | None = None,
    verbose: bool = True,
    print_every: int = 2000,
):
    """Minimize ``loss_fn(params, batch) -> (total, components)`` with fresh batches from ``sample_fn``."""
    tx = make_optimizer(cfg)
    opt_state = tx.init(params)

    def one_step(carry, key):
        params, opt_state = carry
        batch = sample_fn(key)
        (_, components), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return (params, opt_state), components

    @jax.jit
    def run_chunk(params, opt_state, key):
        keys = random.split(key, cfg.log_every)
        (params, opt_state), components = jax.lax.scan(one_step, (params, opt_state), keys)
        return params, opt_state, jax.tree.map(jnp.mean, components)

    eval_fn = jax.jit(eval_fn) if eval_fn is not None else None
    key = random.PRNGKey(cfg.seed + 1)
    history = History()
    num_chunks = max(1, cfg.num_epochs // cfg.log_every)

    start = time.perf_counter()
    for chunk in range(num_chunks):
        key, subkey = random.split(key)
        params, opt_state, components = run_chunk(params, opt_state, subkey)
        step = (chunk + 1) * cfg.log_every
        values = dict(components)
        if eval_fn is not None:
            values.update(eval_fn(params))
        history.append(step, values)

        if verbose and (step % print_every == 0 or chunk == num_chunks - 1):
            msg = " | ".join(f"{k}: {float(v):.3e}" for k, v in values.items())
            print(f"step {step:>7d} | {msg}")
    jax.block_until_ready(params)
    history.wall_time = time.perf_counter() - start
    return params, history
