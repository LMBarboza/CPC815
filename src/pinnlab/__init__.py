"""pinnlab: PINN toolkit for the CPC815 Helmholtz notebooks."""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from .config import Config
from .evaluation import Grid, relative_l2_error
from .experiments import (RunResult, expand_grid, load_results, results_table, run_direct,
                          run_inverse, make_measurements, run_isolated,
                          save_results, sweep)
from .models import ARCHITECTURES, build_model, get_activation, register_activation
from .problems import Domain2D, Helmholtz2D

__all__ = [
    "ARCHITECTURES", "Config", "Domain2D", "Grid", "Helmholtz2D", "RunResult",
    "build_model", "expand_grid", "get_activation", "load_results", "register_activation",
    "relative_l2_error", "results_table", "run_direct", "run_inverse", "make_measurements", "run_isolated", "save_results", "sweep",
]
