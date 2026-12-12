"""oplab: neural operators (FNO, DeepONet) for the CPC815 elasticity and Burgers datasets."""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from .config import Config, DataSpec, study_datasets
from .data import Dataset, Normalizer, generate, generate_all, load, sensors
from .experiments import (RunResult, average_seeds, expand_grid, load_results, results_table, run, run_isolated,
                          save_results, sweep)
from .models import CnnBranch, DeepONet, FNO2d, MlpBranch, SpectralConv2d, Trunk, build_model, count_params

__all__ = [
    "CnnBranch", "Config", "DataSpec", "Dataset", "DeepONet", "FNO2d", "MlpBranch", "Normalizer", "RunResult", "average_seeds",
    "SpectralConv2d", "Trunk", "build_model", "count_params", "expand_grid", "generate", "generate_all", "load",
    "load_results", "results_table", "run", "run_isolated", "save_results", "sensors", "study_datasets", "sweep",
]
