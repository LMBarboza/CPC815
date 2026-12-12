"""Running, sweeping and saving operator-learning experiments."""

from __future__ import annotations

import itertools
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import random, vmap

from pinnlab.training import History

from .config import Config, DataSpec
from .data import Normalizer, load, sensors
from .models import build_model, count_params
from .training import relative_l2, train


@dataclass
class RunResult:
    config: Config
    history: History
    test_errors: np.ndarray
    n_params: int
    inference_time: float
    u_pred: np.ndarray | None = None
    params: Any = None
    seed_errors: np.ndarray | None = None

    @property
    def final_error(self) -> float:
        """Mean relative L2 error over the test set at the end of training."""
        return float(np.mean(self.test_errors, dtype=np.float64))

    @property
    def median_error(self) -> float:
        return float(np.median(np.asarray(self.test_errors, np.float64)))

    @property
    def best_error(self) -> float:
        return float(self.history["test_error"].min())

    @classmethod
    def from_record(cls, record: dict) -> "RunResult":
        """Rebuild a result (without fields or parameters) from a line written by ``save_results``."""
        h = record["history"]
        history = History(step=list(h["step"]), metrics={k: list(v) for k, v in h.items() if k != "step"},
                          wall_time=record["wall_time_s"])
        return cls(Config.from_dict(record), history, np.asarray(record["test_errors"]), record["n_params"],
                   record["inference_ms"] / 1e3)

    def summary(self) -> dict:
        """One row for a results table."""
        return {
            **self.config.to_dict(),
            "final_error": self.final_error,
            "median_error": self.median_error,
            "best_error": self.best_error,
            "final_train_loss": float(self.history["train_loss"][-1]),
            "n_params": self.n_params,
            "wall_time_s": round(self.history.wall_time, 1),
            "inference_ms": round(1e3 * self.inference_time, 2),
            **({"final_error_std": float(np.std(self.seed_errors)), "n_seeds": len(self.seed_errors)}
               if self.seed_errors is not None else {}),
        }


def _fno_setup(cfg, model, norm, ds):
    coords = jnp.asarray(ds.coords, jnp.float32)
    apply = lambda p, q: vmap(model.apply, (None, 0, None))(p, q, coords)
    train_data = {"q": jnp.asarray(norm.encode_q(ds.q_train)), "u": jnp.asarray(norm.encode_u(ds.u_train))}
    test_q = jnp.asarray(norm.encode_q(ds.q_test))

    def sample(key, data):
        idx = random.randint(key, (cfg.batch_size,), 0, data["q"].shape[0])
        return {"q": data["q"][idx], "u": data["u"][idx]}

    def loss(params, batch):
        return relative_l2(apply(params, batch["q"]), batch["u"]).mean()

    init = lambda key: model.init(key, test_q[0], coords)
    return init, apply, loss, sample, train_data, test_q


def _deeponet_setup(cfg, model, norm, ds):
    n, H, W, C = ds.q_train.shape
    xy = jnp.asarray(ds.coords.reshape(-1, 2), jnp.float32)
    q_train = sensors(jnp.asarray(norm.encode_q(ds.q_train)), cfg.n_sensors)
    test_q = sensors(jnp.asarray(norm.encode_q(ds.q_test)), cfg.n_sensors)
    train_data = {"q": q_train, "u": jnp.asarray(norm.encode_u(ds.u_train)).reshape(n, H * W, C), "xy": xy}

    def apply(params, q):
        return vmap(model.apply, (None, 0, None))(params, q, xy).reshape(q.shape[0], H, W, C)

    def sample(key, data):
        kf, kp = random.split(key)
        idx = random.randint(kf, (cfg.batch_size,), 0, data["q"].shape[0])
        pts = random.randint(kp, (cfg.batch_size, cfg.batch_points), 0, H * W)
        return {"q": data["q"][idx], "xy": data["xy"][pts], "u": data["u"][idx[:, None], pts]}

    def loss(params, batch):
        pred = vmap(model.apply, (None, 0, 0))(params, batch["q"], batch["xy"])
        return relative_l2(pred, batch["u"]).mean()

    init = lambda key: model.init(key, test_q[0], xy[:1])
    return init, apply, loss, sample, train_data, test_q


def run(cfg: Config, verbose: bool = True, keep_fields: bool = True) -> RunResult:
    """Train the operator described by ``cfg`` on its dataset and evaluate it on the test split."""
    ds = load(cfg.data)
    norm = Normalizer.fit(ds)
    model = build_model(cfg, out_channels=ds.u_train.shape[-1])
    setup = {"fno": _fno_setup, "deeponet": _deeponet_setup}[cfg.model]
    init, apply, loss, sample, train_data, test_q = setup(cfg, model, norm, ds)

    params = init(random.PRNGKey(cfg.seed))
    u_scale = jnp.asarray(norm.u_std, jnp.float32)
    eval_data = {"q": test_q, "u": jnp.asarray(ds.u_test)}

    def eval_fn(params, data):
        return {"test_error": relative_l2(apply(params, data["q"]) * u_scale, data["u"]).mean()}

    params, history = train(loss, params, cfg, sample, train_data, eval_fn, eval_data, verbose=verbose)

    predict = jax.jit(lambda p, q: apply(p, q) * u_scale)
    jax.block_until_ready(predict(params, test_q))
    start = time.perf_counter()
    u_pred = jax.block_until_ready(predict(params, test_q))
    inference_time = time.perf_counter() - start

    u_pred = np.asarray(u_pred)
    errors = np.asarray(relative_l2(u_pred, ds.u_test), np.float64)
    result = RunResult(cfg, history, errors, count_params(params), inference_time)
    if keep_fields:
        result.u_pred = u_pred
        result.params = jax.device_get(params)
    return result


def average_seeds(results: list[RunResult]) -> list[RunResult]:
    """Merge runs that differ only in ``seed``: histories, per-sample errors and times are averaged.

    ``seed_errors`` keeps the mean test error of each seed, and the fields and parameters are those of the first run.
    """
    groups: dict[Config, list[RunResult]] = {}
    for r in results:
        groups.setdefault(r.config.with_(seed=0), []).append(r)
    merged = []
    for cfg, rs in groups.items():
        rs = sorted(rs, key=lambda r: r.config.seed)
        history = History(step=list(rs[0].history.step),
                          metrics={k: list(np.mean([r.history[k] for r in rs], axis=0)) for k in rs[0].history.metrics},
                          wall_time=float(np.mean([r.history.wall_time for r in rs])))
        merged.append(RunResult(cfg, history, np.mean([r.test_errors for r in rs], axis=0), rs[0].n_params,
                                float(np.mean([r.inference_time for r in rs])), u_pred=rs[0].u_pred,
                                params=rs[0].params, seed_errors=np.array([r.final_error for r in rs])))
    return merged


def expand_grid(base: Config, **axes) -> list[Config]:
    """Cartesian product of configurations."""
    names = list(axes)
    return [base.with_(**dict(zip(names, values)))
            for values in itertools.product(*(axes[n] for n in names))]


def _run_in_child(cfg, keep_fields):
    return run(cfg, verbose=False, keep_fields=keep_fields)


def run_isolated(cfg: Config, keep_fields: bool = True, retries: int = 10) -> RunResult:
    """Run one experiment in a fresh process, retrying if it crashes (XLA on the GB10 occasionally segfaults)."""
    for attempt in range(retries + 1):
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            try:
                return pool.submit(_run_in_child, cfg, keep_fields).result()
            except BrokenProcessPool:
                if attempt == retries:
                    raise
                print(f"  worker crashed ({cfg.diff()}); retrying ({attempt + 1}/{retries})", flush=True)


def _fmt(value) -> str:
    return value.label if isinstance(value, DataSpec) else str(value)


def sweep(base: Config, keep_fields: bool = True, workers: int = 1, cache: str | Path | None = None,
          tag: str = "", **axes) -> list[RunResult]:
    """Run every combination in ``axes``, each run in its own process, ``workers`` at a time.

    Keep ``workers = 1`` when training times matter: concurrent runs share the GPU. With ``cache``, runs already saved
    in that JSON-lines file under ``tag`` are loaded instead of trained (they carry no fields or parameters), and each
    new run is appended to it as soon as it finishes, so an interrupted sweep resumes where it stopped.
    """
    configs = expand_grid(base, **axes)
    label = lambda cfg: ", ".join(f"{n}={_fmt(getattr(cfg, n))}" for n in axes)
    cached = {}
    if cache is not None and Path(cache).exists():
        cached = {r.config: r for r in load_results(cache, tag=tag)}
    results: list[RunResult | None] = [cached.get(cfg) for cfg in configs]
    todo = [i for i, r in enumerate(results) if r is None]
    if cache is not None:
        print(f"{len(configs) - len(todo)}/{len(configs)} runs loaded from {Path(cache).name} [{tag}]", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as threads:
        futures = {threads.submit(run_isolated, configs[i], keep_fields): i for i in todo}
        for future in as_completed(futures):
            i = futures[future]
            r = results[i] = future.result()
            if cache is not None:
                save_results([r], cache, tag=tag)
            done += 1
            print(f"[{done:>2}/{len(todo)}] {label(configs[i]):<50} test rel. L2 = {r.final_error:.2e}"
                  f"  ({r.history.wall_time:.0f}s)", flush=True)
    return results


def results_table(results: list[RunResult], columns: list[str]) -> str:
    """Plain-text table of config fields and metrics."""
    rows = [r.summary() for r in results]
    std = ["final_error_std"] if "final_error_std" in rows[0] else []
    cols = columns + ["final_error", *std, "median_error", "n_params", "wall_time_s"]
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
    cells = [[fmt(row[c]) for c in cols] for row in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(cols)]
    line = lambda vals: "  ".join(v.rjust(w) for v, w in zip(vals, widths))
    return "\n".join([line(cols), line(["-" * w for w in widths]), *map(line, cells)])


def save_results(results: list[RunResult], path: str | Path, tag: str = "") -> None:
    """Append runs to a JSON-lines file, with the training history and the per-sample test errors."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for r in results:
            record = {"tag": tag, **r.summary(), "test_errors": r.test_errors.tolist(),
                      "history": {"step": r.history.step, **r.history.metrics}}
            fh.write(json.dumps(record) + "\n")


def load_results(path: str | Path, tag: str | None = None) -> list[RunResult]:
    """Results saved by ``save_results``, optionally only those with ``tag``; the latest run of each config wins."""
    with Path(path).open() as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    latest = {}
    for rec in records:
        if tag is None or rec["tag"] == tag:
            latest[(rec["tag"], json.dumps({k: v for k, v in rec.items() if k in _CONFIG_KEYS or k.startswith("data.")}, sort_keys=True))] = rec
    return [RunResult.from_record(rec) for rec in latest.values()]


_CONFIG_KEYS = set(Config().to_dict())
