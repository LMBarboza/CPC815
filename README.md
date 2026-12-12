# CPC815 — Physics-based Machine Learning

## Assignment 1: neural operators (FNO and DeepONet)

- `report/operators/report.pdf`: the report (source: `report/operators/report.tex`; its tables are generated from
  `results/` by `report/operators/tables.py`).
- `notebooks/OperatorDatasets.ipynb`: generates the 11 elasticity and Burgers datasets with `pbml-data` and studies
  their spectral content.
- `notebooks/FNO.ipynb`: FNO on every dataset; modes, padding, width, depth and coordinate inputs.
- `notebooks/DeepONet.ipynb`: DeepONet with MLP and CNN branches; sensors, latent dimension, widths, periodic trunk
  features.
- `notebooks/Comparison.ipynb`: FNO vs. DeepONet on accuracy, discontinuous inputs, correlation length and cost.
- `src/oplab/`: code used by these notebooks (datasets, models, training, sweeps, plotting).
- `results/operators_fno.jsonl`, `results/operators_deeponet.jsonl`: every run (configuration, per-sample test
  errors, training history). Sweeps read finished runs from these files instead of retraining them.

The datasets are written to `data/` (not versioned), or to `$OPLAB_DATA`. `OperatorDatasets.ipynb`
generates any that are missing.

## Helmholtz PINN

- `report/report.pdf`: the report (source: `report/report.tex`).
- `notebooks/Helmholtz2D.ipynb`: direct problem, executed, with all outputs.
- `notebooks/Helmholtz2DInverse.ipynb`: inverse problem, executed, with all outputs.
- `src/pinnlab/`: code used by the notebooks (problem, networks, losses, training, plotting).
- `results/`: every run of the notebooks (configuration, metrics, training history), JSON lines.

## Running

`uv sync`, then `./start_jupyter.sh`, and open the notebooks. The figures used by the reports are written to
`report/figures/` and `report/operators/figures/` when the notebooks run.

Hardware: NVIDIA DGX Spark (GB10 Grace Blackwell, 20-core Arm CPU, 128 GB unified memory), JAX 0.11.2 on CUDA.
XLA on the GB10 occasionally segfaults, so every operator training runs in its own process and is retried if it
crashes (`oplab.experiments.run_isolated`).
