"""Generating, caching, loading and normalizing the pbml-data datasets."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .config import DataSpec

DATA_DIR = Path(os.environ.get("OPLAB_DATA", Path(__file__).resolve().parents[2] / "data"))


def dataset_path(spec: DataSpec) -> Path:
    return DATA_DIR / f"{spec.name}.npz"


def _generate(spec: DataSpec) -> Path:
    from pbml_data import (BurgersConfig, ElasticityConfig, generate_burgers_dataset,
                           generate_elasticity_dataset, save_dataset)

    common = dict(nx=spec.nx, ny=spec.nx, length_scale_x=spec.length_scale_x,
                  length_scale_y=spec.length_scale_y, seed=spec.seed)
    if spec.problem == "elasticity":
        cfg = ElasticityConfig(field_kind=spec.field, e_lo=spec.e_lo, e_hi=spec.e_hi,
                               e_std=spec.e_std, **common)
        data, meta = generate_elasticity_dataset(spec.n_samples, cfg, verbose=False)
    elif spec.problem == "burgers":
        cfg = BurgersConfig(t_final=spec.t_final, **common)
        data, meta = generate_burgers_dataset(spec.n_samples, cfg, verbose=False)
    else:
        raise ValueError(f"Unknown problem {spec.problem!r}")
    path = dataset_path(spec)
    save_dataset(str(path), data, {**meta, "n_train": spec.n_train, "n_test": spec.n_test})
    return path


def generate(spec: DataSpec, force: bool = False) -> Path:
    """Generate the dataset unless it is already cached in ``DATA_DIR``."""
    path = dataset_path(spec)
    if path.exists() and not force:
        return path
    return _generate(spec)


def generate_all(specs: list[DataSpec], workers: int = 4, force: bool = False) -> list[Path]:
    """Generate several datasets in parallel processes, skipping cached ones."""
    todo = [s for s in specs if force or not dataset_path(s).exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for spec, path in zip(todo, pool.map(_generate, todo)):
                print(f"generated {spec.label:<16} -> {path.name}", flush=True)
    return [dataset_path(s) for s in specs]


@dataclass(frozen=True)
class Dataset:
    """Train/test split, channel-last fields of shape ``(N, ny, nx, C)``; ``field[:, j, i] = f(x[i], y[j])``."""

    spec: DataSpec
    q_train: np.ndarray
    u_train: np.ndarray
    q_test: np.ndarray
    u_test: np.ndarray
    x: np.ndarray
    y: np.ndarray
    meta: dict

    @property
    def resolution(self) -> tuple[int, int]:
        return self.q_train.shape[1:3]

    @property
    def coords(self) -> np.ndarray:
        """Grid coordinates ``(ny, nx, 2)`` with last axis ``(x, y)``."""
        X, Y = np.meshgrid(self.x, self.y, indexing="xy")
        return np.stack([X, Y], axis=-1)


def _channel_last(a: np.ndarray) -> np.ndarray:
    return a[..., None] if a.ndim == 3 else a


def load(spec: DataSpec, generate_missing: bool = True) -> Dataset:
    """Load a dataset (generating it first if needed); the first ``n_train`` samples train, the rest test."""
    path = generate(spec) if generate_missing else dataset_path(spec)
    with np.load(path, allow_pickle=False) as npz:
        q, u = _channel_last(npz["q"]), _channel_last(npz["u"])
        x, y, meta = npz["x"], npz["y"], json.loads(str(npz["meta"][()]))
    n = spec.n_train
    return Dataset(spec, q[:n], u[:n], q[n:n + spec.n_test], u[n:n + spec.n_test], x, y, meta)


@dataclass(frozen=True)
class Normalizer:
    """Per-channel standardization of the input and per-channel scaling of the output, fitted on the training set."""

    q_mean: np.ndarray
    q_std: np.ndarray
    u_std: np.ndarray

    @classmethod
    def fit(cls, ds: Dataset) -> "Normalizer":
        axes = (0, 1, 2)
        return cls(ds.q_train.mean(axes), ds.q_train.std(axes), ds.u_train.std(axes))

    def encode_q(self, q):
        return (q - self.q_mean) / self.q_std

    def encode_u(self, u):
        return u / self.u_std

    def decode_u(self, u):
        return u * self.u_std


def sensors(q: jnp.ndarray, n_sensors: int) -> jnp.ndarray:
    """Input fields ``(N, ny, nx, C)`` on an ``n_sensors x n_sensors`` grid (bilinear resize, as pbml-data does)."""
    if q.shape[1] == n_sensors and q.shape[2] == n_sensors:
        return q
    return jax.image.resize(q, (q.shape[0], n_sensors, n_sensors, q.shape[-1]), method="bilinear")
