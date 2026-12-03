#!/usr/bin/env bash
# Start JupyterLab on the DGX Spark (localhost only — reach it through an SSH tunnel).
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec uv run jupyter lab --no-browser --ip=127.0.0.1 --port="${PORT:-8888}" --notebook-dir=.
