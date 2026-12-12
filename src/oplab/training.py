"""Training loop for operator learning: data are passed as arguments so they are not baked into the compiled graph."""

from __future__ import annotations

import time
from typing import Callable

import jax
import jax.numpy as jnp
import optax
from jax import random

from pinnlab.training import History, make_optimizer


def relative_l2(pred, true) -> jnp.ndarray:
    """Relative L2 error of each function, over every point and channel: shape ``(N,)``."""
    n = true.shape[0]
    diff = (pred - true).reshape(n, -1)
    return jnp.linalg.norm(diff, axis=1) / jnp.linalg.norm(true.reshape(n, -1), axis=1)


def train(loss_fn: Callable, params, cfg, sample_fn: Callable, train_data, eval_fn: Callable, eval_data,
          verbose: bool = True, print_every: int = 1000):
    """Minimize ``loss_fn(params, batch)`` with batches ``sample_fn(key, train_data)``.

    Every ``cfg.log_every`` steps the mean training loss and ``eval_fn(params, eval_data)`` are recorded.
    The reported wall time excludes compilation.
    """
    tx = make_optimizer(cfg)
    opt_state = tx.init(params)

    def one_step(carry, key):
        params, opt_state, data = carry
        loss, grads = jax.value_and_grad(loss_fn)(params, sample_fn(key, data))
        updates, opt_state = tx.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state, data), loss

    def run_chunk(params, opt_state, key, data):
        keys = random.split(key, cfg.log_every)
        (params, opt_state, _), losses = jax.lax.scan(one_step, (params, opt_state, data), keys)
        return params, opt_state, jnp.mean(losses)

    key = random.PRNGKey(cfg.seed + 1)
    run_chunk = jax.jit(run_chunk).lower(params, opt_state, key, train_data).compile()
    eval_fn = jax.jit(eval_fn).lower(params, eval_data).compile()

    history = History()
    num_chunks = max(1, cfg.num_epochs // cfg.log_every)
    start = time.perf_counter()
    for chunk in range(num_chunks):
        key, subkey = random.split(key)
        params, opt_state, loss = run_chunk(params, opt_state, subkey, train_data)
        step = (chunk + 1) * cfg.log_every
        values = {"train_loss": loss, **eval_fn(params, eval_data)}
        history.append(step, values)
        if verbose and (step % print_every == 0 or chunk == num_chunks - 1):
            print(f"step {step:>6d} | " + " | ".join(f"{k}: {float(v):.3e}" for k, v in values.items()))
    jax.block_until_ready(params)
    history.wall_time = time.perf_counter() - start
    return params, history
