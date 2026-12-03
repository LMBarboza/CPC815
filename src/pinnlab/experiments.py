"""Running, sweeping and saving experiments."""

from __future__ import annotations

import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from .config import Config
from .evaluation import Grid, relative_l2_error
from .losses import direct_loss, inverse_loss
from .models import build_model
from .problems import Helmholtz2D
from .sampling import sample_batch
from .training import History, train


@dataclass
class RunResult:
    config: Config
    history: History
    params: Any = None
    model: Any = None
    problem: Helmholtz2D | None = None
    grid: Grid | None = None
    u_pred: np.ndarray | None = None
    u_true: np.ndarray | None = None

    @property
    def final_error(self) -> float:
        return float(self.history["rel_l2_error"][-1])

    @property
    def best_error(self) -> float:
        return float(self.history["rel_l2_error"].min())

    @property
    def k_estimate(self) -> float | None:
        if "k_estimate" not in self.history.metrics:
            return None
        return float(self.history["k_estimate"][-1])

    @property
    def k_rel_error(self) -> float | None:
        if self.k_estimate is None:
            return None
        return abs(self.k_estimate - self.config.k) / abs(self.config.k)

    def summary(self) -> dict:
        """One row for a results table."""
        row = {
            **self.config.to_dict(),
            "final_error": self.final_error,
            "best_error": self.best_error,
            "final_loss": float(self.history["total_loss"][-1]),
            "wall_time_s": round(self.history.wall_time, 1),
        }
        if self.k_estimate is not None:
            row.update(k_estimate=self.k_estimate, k_rel_error=self.k_rel_error)
        return row


def run_direct(cfg: Config, verbose: bool = True, keep_fields: bool = True) -> RunResult:
    """Train a PINN for the direct problem."""
    problem = Helmholtz2D(k=cfg.k)
    model = build_model(cfg, problem.domain)

    init_key = random.PRNGKey(cfg.seed)
    params = model.init(init_key, jnp.asarray(0.0), jnp.asarray(0.0))

    loss_fn = partial(direct_loss, model=model, problem=problem,
                      bc_weight=cfg.bc_weight, normalize_residual=cfg.normalize_residual)
    sample_fn = partial(sample_batch, batch_size=cfg.batch_size, domain=problem.domain)

    grid = Grid.build(problem.domain, cfg.eval_resolution)
    u_true = grid.evaluate(problem.exact_solution)

    def predict(params):
        return grid.evaluate(lambda x, y: model.apply(params, x, y))

    def eval_fn(params):
        return {"rel_l2_error": relative_l2_error(predict(params), u_true)}

    params, history = train(loss_fn, params, cfg, sample_fn, eval_fn, verbose=verbose)

    result = RunResult(config=cfg, history=history)
    if keep_fields:
        result.params, result.model, result.problem, result.grid = params, model, problem, grid
        result.u_pred = np.asarray(jax.jit(predict)(params))
        result.u_true = np.asarray(u_true)
    return result


def make_measurements(problem: Helmholtz2D, cfg: Config) -> dict | None:
    """Fixed random sensors with Gaussian noise, or None to observe u at every collocation point."""
    if cfg.num_measurements <= 0:
        return None
    d = problem.domain
    kx, ky, kn = random.split(random.PRNGKey(cfg.seed + 2), 3)
    x = random.uniform(kx, (cfg.num_measurements,), minval=d.xmin, maxval=d.xmax)
    y = random.uniform(ky, (cfg.num_measurements,), minval=d.ymin, maxval=d.ymax)
    u = problem.exact_solution(x, y)
    u = u + cfg.noise_level * jnp.std(u) * random.normal(kn, u.shape)
    return {"x": x, "y": y, "u": u}


def run_inverse(cfg: Config, verbose: bool = True, keep_fields: bool = True) -> RunResult:
    """Train a PINN that recovers u and the unknown wave number k."""
    problem = Helmholtz2D(k=cfg.k)
    model = build_model(cfg, problem.domain)

    net_params = model.init(random.PRNGKey(cfg.seed), jnp.asarray(0.0), jnp.asarray(0.0))
    params = {"net": net_params, "log_k2": jnp.log(jnp.asarray(cfg.k_init, dtype=jnp.float32) ** 2)}

    grid = Grid.build(problem.domain, cfg.eval_resolution)
    u_true = grid.evaluate(problem.exact_solution)

    rms = lambda p: jnp.sqrt(jnp.mean(grid.evaluate(p.forcing) ** 2))
    residual_scale = float(rms(problem) / rms(Helmholtz2D(k=1.0))) if cfg.normalize_residual else 1.0
    loss_fn = partial(inverse_loss, model=model, problem=problem,
                      measurements=make_measurements(problem, cfg),
                      bc_weight=cfg.bc_weight, data_weight=cfg.data_weight,
                      residual_scale=residual_scale)
    sample_fn = partial(sample_batch, batch_size=cfg.batch_size, domain=problem.domain)

    def predict(params):
        return grid.evaluate(lambda x, y: model.apply(params["net"], x, y))

    def eval_fn(params):
        return {"rel_l2_error": relative_l2_error(predict(params), u_true),
                "k_estimate": jnp.exp(0.5 * params["log_k2"])}

    params, history = train(loss_fn, params, cfg, sample_fn, eval_fn, verbose=verbose)

    result = RunResult(config=cfg, history=history)
    if keep_fields:
        result.params, result.model, result.problem, result.grid = params, model, problem, grid
        result.u_pred = np.asarray(jax.jit(predict)(params))
        result.u_true = np.asarray(u_true)
    return result


def expand_grid(base: Config, **axes) -> list[Config]:
    """Cartesian product of configurations."""
    names = list(axes)
    return [base.with_(**dict(zip(names, values)))
            for values in itertools.product(*(axes[n] for n in names))]


def _run_in_child(runner, cfg, keep_fields):
    result = runner(cfg, verbose=False, keep_fields=keep_fields)
    result.params = jax.device_get(result.params)
    if result.grid is not None:
        g = result.grid
        result.grid = Grid(*(np.asarray(a) for a in (g.x, g.y, g.X, g.Y)))
    return result


def run_isolated(runner: Callable[..., RunResult], cfg: Config, keep_fields: bool = True,
                 retries: int = 10) -> RunResult:
    """Run one experiment in a fresh process, retrying if it crashes."""
    for attempt in range(retries + 1):
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            try:
                return pool.submit(_run_in_child, runner, cfg, keep_fields).result()
            except BrokenProcessPool:
                if attempt == retries:
                    raise
                print(f"  worker crashed ({cfg.diff()}); retrying ({attempt + 1}/{retries})")


def sweep(base: Config, runner: Callable[..., RunResult] = run_direct,
          keep_fields: bool = True, workers: int = 1, **axes) -> list[RunResult]:
    """Run ``runner`` for every combination in ``axes``."""
    configs = expand_grid(base, **axes)
    label = lambda cfg: ", ".join(f"{n}={getattr(cfg, n)}" for n in axes)
    results: list[RunResult | None] = [None] * len(configs)
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as threads:
        futures = {threads.submit(run_isolated, runner, cfg, keep_fields): i
                   for i, cfg in enumerate(configs)}
        for future in as_completed(futures):
            i = futures[future]
            result = results[i] = future.result()
            done += 1
            k_info = "" if result.k_estimate is None else f"  k_est = {result.k_estimate:.4f}"
            print(f"[{done:>2}/{len(configs)}] {label(configs[i]):<45} "
                  f"rel. L2 error = {result.final_error:.2e}{k_info}  ({result.history.wall_time:.0f}s)",
                  flush=True)
    return results


def results_table(results: list[RunResult], columns: list[str]) -> str:
    """Plain-text table of config fields and metrics."""
    rows = [r.summary() for r in results]
    extra = ["k_estimate", "k_rel_error"] if "k_estimate" in rows[0] else []
    cols = columns + ["final_error", "best_error", *extra, "wall_time_s"]
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
    cells = [[fmt(row[c]) for c in cols] for row in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(cols)]
    line = lambda vals: "  ".join(v.rjust(w) for v, w in zip(vals, widths))
    return "\n".join([line(cols), line(["-" * w for w in widths]), *map(line, cells)])


def save_results(results: list[RunResult], path: str | Path) -> None:
    """Append runs to a JSON-lines file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for r in results:
            record = {**r.summary(), "history": {"step": r.history.step, **r.history.metrics}}
            fh.write(json.dumps(record) + "\n")


def load_results(path: str | Path) -> list[dict]:
    with Path(path).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]
