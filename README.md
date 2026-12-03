# CPC815 — Physics-based Machine Learning

- `report/report.pdf`: the report (source: `report/report.tex`).
- `notebooks/Helmholtz2D.ipynb`: direct problem, executed, with all outputs.
- `notebooks/Helmholtz2DInverse.ipynb`: inverse problem, executed, with all outputs.
- `src/pinnlab/`: code used by the notebooks (problem, networks, losses, training, plotting).
- `results/`: every run of the notebooks (configuration, metrics, training history), JSON lines.

To run: `uv sync`, then `./start_jupyter.sh` and open the notebooks. The figures used by the report are
written to `report/figures/` when the notebooks run.

Hardware: NVIDIA DGX Spark (GB10 Grace Blackwell, 20-core Arm CPU, 128 GB unified memory), JAX 0.11.2 on CUDA.
