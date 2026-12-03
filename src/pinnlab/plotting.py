"""Plots shared by the Helmholtz notebooks."""

from __future__ import annotations

from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LOSS_COLORS = {"total_loss": "#191919", "pde_loss": SERIES_COLORS[0],
               "bc_loss": SERIES_COLORS[1], "rel_l2_error": SERIES_COLORS[2],
               "data_loss": SERIES_COLORS[3]}


def _style(ax):
    ax.grid(True, which="major", color="#e7e7e7", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _field(ax, grid, values, title, cmap, symmetric):
    if symmetric:
        vmax = float(np.abs(values).max()) or 1.0
        levels = np.linspace(-vmax, vmax, 129)
    else:
        levels = 128
    im = ax.contourf(grid.x, grid.y, values, levels=levels, cmap=cmap)
    im.set_rasterized(True)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cbar = plt.colorbar(im, ax=ax, location="bottom", shrink=0.85, format="%.2g")
    cbar.locator = MaxNLocator(nbins=4)
    cbar.update_ticks()


def plot_problem(problems, grid_builder, resolution=201):
    """Exact solution and forcing for several problems."""
    fig, axs = plt.subplots(2, len(problems), figsize=(3.2 * len(problems), 7), squeeze=False)
    for col, p in enumerate(problems):
        grid = grid_builder(p.domain, resolution)
        _field(axs[0, col], grid, np.asarray(grid.evaluate(p.exact_solution)),
               f"u(x, y),  k = {p.k:g}", "RdBu_r", True)
        _field(axs[1, col], grid, np.asarray(grid.evaluate(p.forcing)),
               f"q(x, y),  k = {p.k:g}", "RdBu_r", True)
    fig.tight_layout()
    return fig


def plot_prediction(result, title=None):
    """Exact solution, prediction and absolute error."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 5))
    _field(axs[0], result.grid, result.u_true, "exact  u(x, y)", "RdBu_r", True)
    _field(axs[1], result.grid, result.u_pred, "PINN prediction", "RdBu_r", True)
    _field(axs[2], result.grid, np.abs(result.u_pred - result.u_true), "|error|", "Blues", False)
    fig.suptitle(title or f"k = {result.config.k:g}   relative L2 error = {result.final_error:.2e}")
    fig.tight_layout()
    return fig


def plot_history(result, title=None):
    """Losses and error vs. training step."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in result.history.metrics.items():
        if name == "k_estimate":
            continue
        ax.plot(result.history.step, values, label=name.replace("_", " "),
                color=LOSS_COLORS.get(name), linewidth=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.legend(frameon=False)
    ax.set_title(title or f"Training history, k = {result.config.k:g}")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_error_curves(results, label_fn, title="Test error during training"):
    """Relative error vs. step for several runs."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, r in enumerate(results):
        ax.plot(r.history.step, r.history["rel_l2_error"], label=label_fn(r),
                color=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("relative L2 error")
    ax.legend(frameon=False, ncol=2)
    ax.set_title(title)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_sweep(results, x: str, group: str | None = None, metric: str = "final_error",
               title=None, logx=False):
    """Metric vs. one config field, one line per ``group`` value."""
    series = defaultdict(list)
    for r in results:
        s = r.summary()
        series[s[group] if group else metric].append((s[x], s[metric]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (name, points) in enumerate(series.items()):
        xs, ys = zip(*sorted(points))
        ax.plot(xs, ys, marker="o", markersize=7, linewidth=1.5,
                color=SERIES_COLORS[i % len(SERIES_COLORS)],
                label=f"{group} = {name}" if group else None)
    ax.axhline(1.0, color="#c2c2c2", linewidth=1, linestyle="--")
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(metric.replace("_", " "))
    if group:
        ax.legend(frameon=False)
    ax.set_title(title or f"{metric.replace('_', ' ')} vs {x}")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_prediction_grid(results, label_fn):
    """Prediction and error for several runs."""
    n = len(results)
    fig, axs = plt.subplots(2, n, figsize=(3.2 * n, 7), squeeze=False)
    for col, r in enumerate(results):
        _field(axs[0, col], r.grid, r.u_pred, label_fn(r), "RdBu_r", True)
        _field(axs[1, col], r.grid, np.abs(r.u_pred - r.u_true),
               f"|error|  (rel. {r.final_error:.1e})", "Blues", False)
    fig.tight_layout()
    return fig


def plot_k_history(results, label_fn=lambda r: f"k = {r.config.k:g}", title="Recovered wave number"):
    """Estimated k / true k vs. training step."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, r in enumerate(results):
        ax.plot(r.history.step, r.history["k_estimate"] / r.config.k, label=label_fn(r),
                color=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=1.5)
    ax.axhline(1.0, color="#c2c2c2", linewidth=1, linestyle="--")
    ax.set_xlabel("training step")
    ax.set_ylabel("k estimate / k true")
    ax.legend(frameon=False, ncol=2)
    ax.set_title(title)
    _style(ax)
    fig.tight_layout()
    return fig
