# CPC815 — Physics-based Machine Learning

Leon Barboza, 2026.3

- `report/report.pdf`: the report (source: `report/report.tex`).
- `notebooks/Helmholtz2D.ipynb`: direct problem, executed, with all outputs.
- `notebooks/Helmholtz2DInverse.ipynb`: inverse problem, executed, with all outputs.
- `src/pinnlab/`: code used by the notebooks (problem, networks, losses, training, plotting).
- `results/`: every run of the notebooks (configuration, metrics, training history), JSON lines.
- `archive/`: the original course notebooks.

To run: `uv sync`, then `./start_jupyter.sh` and open the notebooks. The figures used by the report are
written to `report/figures/` when the notebooks run.
