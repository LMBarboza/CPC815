"""Plots for the operator-learning notebooks."""

from __future__ import annotations

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from pinnlab.plotting import SERIES_COLORS, _style

from .analysis import truncation_curve

INPUT_NAMES = {"elasticity": ["E"], "burgers": ["u_0", "v_0"]}
OUTPUT_NAMES = {"elasticity": ["w"], "burgers": ["u(T)", "v(T)"]}


def _field(ax, ds, values, title, cmap="viridis", vmin=None, vmax=None):
    im = ax.imshow(values, origin="lower", extent=(ds.x[0], ds.x[-1], ds.y[0], ds.y[-1]), cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    cbar = plt.colorbar(im, ax=ax, location="bottom", shrink=0.85, format="%.2g", pad=0.12)
    cbar.locator = MaxNLocator(nbins=4)
    cbar.update_ticks()


def _symmetric(values):
    v = float(np.abs(values).max()) or 1.0
    return dict(cmap="RdBu_r", vmin=-v, vmax=v)


def plot_dataset_samples(datasets, sample: int = 0):
    """One training sample per dataset: every input channel, then every output channel."""
    n_cols = max(2 * ds.q_train.shape[-1] for ds in datasets)
    fig, axs = plt.subplots(len(datasets), n_cols, figsize=(2.9 * n_cols, 3.3 * len(datasets)), squeeze=False)
    for row, ds in enumerate(datasets):
        problem = ds.spec.problem
        C = ds.q_train.shape[-1]
        for c in range(C):
            q = ds.q_train[sample, ..., c]
            style = _symmetric(q) if problem == "burgers" else dict(cmap="viridis")
            _field(axs[row, c], ds, q, f"{ds.spec.label}: {INPUT_NAMES[problem][c]}", **style)
            u = ds.u_train[sample, ..., c]
            style = _symmetric(u) if problem == "burgers" else dict(cmap="plasma")
            _field(axs[row, C + c], ds, u, f"{OUTPUT_NAMES[problem][c]}", **style)
        for c in range(2 * C, n_cols):
            axs[row, c].axis("off")
    fig.tight_layout()
    return fig


def plot_predictions(result, ds, samples=(0, 1), channel: int = 0, title: str | None = None):
    """Rows: test samples. Columns: input, true output, prediction, absolute error (one channel)."""
    problem = ds.spec.problem
    fig, axs = plt.subplots(len(samples), 4, figsize=(12, 3.4 * len(samples)), squeeze=False)
    for row, i in enumerate(samples):
        q, u, p = ds.q_test[i, ..., channel], ds.u_test[i, ..., channel], result.u_pred[i, ..., channel]
        q_style = _symmetric(q) if problem == "burgers" else dict(cmap="viridis")
        u_style = _symmetric(u) if problem == "burgers" else dict(cmap="plasma", vmin=u.min(), vmax=u.max())
        _field(axs[row, 0], ds, q, f"input {INPUT_NAMES[problem][channel]}  (test #{i})", **q_style)
        _field(axs[row, 1], ds, u, f"true {OUTPUT_NAMES[problem][channel]}", **u_style)
        _field(axs[row, 2], ds, p, "prediction", **u_style)
        _field(axs[row, 3], ds, np.abs(p - u), f"|error|  (rel. L2 {result.test_errors[i]:.1e})", cmap="Blues")
    fig.suptitle(title or f"{result.config.model.upper()} on {ds.spec.label}: "
                          f"mean test rel. L2 = {result.final_error:.2e}")
    fig.tight_layout()
    return fig


def plot_error_histogram(results, label_fn, title="Relative L2 error over the test set", bins=30):
    """Histogram of the per-sample test errors, log-spaced bins."""
    all_errors = np.concatenate([r.test_errors for r in results])
    edges = np.logspace(np.log10(all_errors.min()), np.log10(all_errors.max()), bins + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, r in enumerate(results):
        ax.hist(r.test_errors, bins=edges, histtype="step", linewidth=1.8,
                color=SERIES_COLORS[i % len(SERIES_COLORS)], label=f"{label_fn(r)} (mean {r.final_error:.1e})")
    ax.set_xscale("log")
    ax.set_xlabel("relative L2 error")
    ax.set_ylabel("test samples")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_learning_curves(results, label_fn, title="Learning curves"):
    """Training loss (dashed) and test error (solid) vs. step for several runs."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, r in enumerate(results):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        ax.plot(r.history.step, r.history["test_error"], color=color, linewidth=1.5, label=label_fn(r))
        ax.plot(r.history.step, r.history["train_loss"], color=color, linewidth=1.0, linestyle="--", alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("relative L2 error")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.set_title(f"{title}  (solid: test, dashed: train)")
    _style(ax)
    fig.tight_layout()
    return fig


def _value(r, name):
    """A summary field of a run, or ``name(r)`` when ``name`` is a function."""
    return name(r) if callable(name) else r.summary()[name]


_METRIC_LABELS = {"final_error": "test relative L2 error", "median_error": "median test relative L2 error"}


def _name(key) -> str:
    return getattr(key, "__name__", str(key)).replace("_", " ")


def plot_sweep(results, x, group=None, metric: str = "final_error", title=None, logx=False):
    """Metric vs. ``x``, one line per ``group`` value; ``x`` and ``group`` are summary fields or functions of a run.

    Seed-averaged runs get error bars of one standard deviation over the seeds.
    """
    series = defaultdict(list)
    for r in results:
        err = r.summary().get(f"{metric}_std") if isinstance(metric, str) else None
        series[_value(r, group) if group else ""].append((_value(r, x), _value(r, metric), err))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (name, points) in enumerate(series.items()):
        xs, ys, errs = zip(*sorted(points))
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        ax.plot(xs, ys, marker="o", markersize=7, linewidth=1.5, color=color, label=f"{name}" if group else None)
        if all(e is not None for e in errs):
            ax.errorbar(xs, ys, yerr=errs, fmt="none", ecolor=color, elinewidth=1.2, capsize=4)
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(_name(x))
    ax.set_ylabel(_METRIC_LABELS.get(metric, metric.replace("_", " ")))
    if group:
        ax.legend(frameon=False, title=None if callable(group) else _name(group), fontsize=9)
    ax.set_title(title or f"{metric.replace('_', ' ')} vs {_name(x)}")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_heatmaps(results, x: str, y: str, panel: str = "dataset", metric: str = "final_error", title=None):
    """One annotated ``y`` x ``x`` grid of ``metric`` per value of ``panel``, on a shared log color scale."""
    panels = list(dict.fromkeys(_value(r, panel) for r in results))
    xs = sorted({_value(r, x) for r in results})
    ys = sorted({_value(r, y) for r in results})
    values = np.array([_value(r, metric) for r in results])
    vmin, vmax = np.log10(values.min()), np.log10(values.max())

    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 0.8, 3.4), squeeze=False)
    for ax, name in zip(axs[0], panels):
        grid = np.full((len(ys), len(xs)), np.nan)
        for r in results:
            if _value(r, panel) == name:
                grid[ys.index(_value(r, y)), xs.index(_value(r, x))] = _value(r, metric)
        im = ax.imshow(np.log10(grid), cmap="viridis_r", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
        for (j, i), v in np.ndenumerate(grid):
            if np.isfinite(v):
                ax.text(i, j, f"{v:.1e}", ha="center", va="center", fontsize=8,
                        color="white" if np.log10(v) > (vmin + vmax) / 2 else "black")
        ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs])
        ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
        ax.set_xlabel(x)
        if ax is axs[0, 0]:
            ax.set_ylabel(y)
        ax.set_title(str(name), fontsize=10)
    fig.subplots_adjust(wspace=0.15)
    cbar = fig.colorbar(im, ax=axs[0].tolist(), shrink=0.9)
    cbar.set_label(f"log10 {metric.replace('_', ' ')}")
    if title:
        fig.suptitle(title)
    return fig


def plot_grouped_bars(results, category: str, group_fn, metric: str = "final_error", title=None):
    """Bars of ``metric`` per ``category`` value, one bar per group (e.g. model)."""
    cats = list(dict.fromkeys(_value(r, category) for r in results))
    groups = list(dict.fromkeys(group_fn(r) for r in results))
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(min(12, max(7, 0.4 * len(cats) * len(groups))), 4.5))
    for g_i, g in enumerate(groups):
        for c_i, c in enumerate(cats):
            vals = [_value(r, metric) for r in results if group_fn(r) == g and _value(r, category) == c]
            if vals:
                ax.bar(c_i + (g_i - (len(groups) - 1) / 2) * width, vals[0], width,
                       color=SERIES_COLORS[g_i % len(SERIES_COLORS)], label=g if c_i == 0 else None)
    ax.set_xticks(range(len(cats)), cats, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel(_METRIC_LABELS.get(metric, metric.replace("_", " ")))
    ax.legend(frameon=False)
    ax.set_title(title or f"{metric.replace('_', ' ')} per {category}")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_truncation(datasets, modes=range(1, 17), title="Error of keeping only the lowest Fourier modes"):
    """Relative L2 error of the mode-truncated input (dashed) and output (solid) vs. number of modes."""
    modes = list(modes)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, ds in enumerate(datasets):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        ax.plot(modes, truncation_curve(ds.u_train, modes), color=color, linewidth=1.8, label=ds.spec.label)
        ax.plot(modes, truncation_curve(ds.q_train, modes), color=color, linewidth=1.0, linestyle="--")
    ax.set_yscale("log")
    ax.set_xlabel("modes kept per axis")
    ax.set_ylabel("relative L2 truncation error")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.set_title(f"{title}\n(solid: output, dashed: input)", fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_model_comparison(results, labels, ds, sample: int, channel: int = 0):
    """One test sample: input and truth, then prediction and error of each run (rows)."""
    problem = ds.spec.problem
    q, u = ds.q_test[sample, ..., channel], ds.u_test[sample, ..., channel]
    u_style = _symmetric(u) if problem == "burgers" else dict(cmap="plasma", vmin=u.min(), vmax=u.max())
    errs = [np.abs(r.u_pred[sample, ..., channel] - u) for r in results]
    emax = max(float(e.max()) for e in errs)
    fig, axs = plt.subplots(1, 2 + 2 * len(results), figsize=(3.0 * (2 + 2 * len(results)), 3.6))
    _field(axs[0], ds, q, f"input {INPUT_NAMES[problem][channel]}",
           **(_symmetric(q) if problem == "burgers" else dict(cmap="viridis")))
    _field(axs[1], ds, u, f"true {OUTPUT_NAMES[problem][channel]}", **u_style)
    for k, (r, label, err) in enumerate(zip(results, labels, errs)):
        _field(axs[2 + 2 * k], ds, r.u_pred[sample, ..., channel], label, **u_style)
        _field(axs[3 + 2 * k], ds, err, f"|error| (rel. {r.test_errors[sample]:.1e})", cmap="Blues", vmin=0, vmax=emax)
    fig.suptitle(f"{ds.spec.label}, test sample #{sample}")
    fig.tight_layout()
    return fig
