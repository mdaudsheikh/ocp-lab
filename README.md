# ocp-lab

Raceline and trajectory optimization benchmarking harness for F1TENTH-style tracks.
Learning-first project: build optimization math/solvers from scratch, then compare against
CVXPY / Ceres / CasADi-IPOPT.

## Quick start

``powershell
cd C:\Users\sheik\Documents\projects\ocp-lab
uv sync --extra notebook
uv run pytest
``

## Download tracks

``powershell
uv run python scripts/download_tracks.py
``

## Demo notebook

``powershell
uv run jupyter lab notebooks/dataset_loading_demo.notebook.py
``

## Layout

- src/raceline/data - track/trajectory containers and schemas
- src/raceline/geometry - centerline, curvature, Frenet frame utilities
- src/raceline/micro_algorithms - from-scratch optimization/math building blocks
- src/raceline/formulations - CVXPY/CasADi/Ceres problem formulations
- src/raceline/algorithms - full solver pipelines (raceline, MPC)
- src/raceline/stats - metrics and benchmark results
- src/raceline/visualizations - Plotly interactive figures

