# Papers (Focused: Trajectory Optimization / Optimal Control)

Focus: **one cohesive algorithm family** (DDP/iLQR -> constrained trajectory optimization), optimized for learning/pedagogy.

Target outcome: implement one solver family in `src/ocp/algorithms/` and write a report with ablation studies comparing to traditional baselines.

## Selected papers (read in this order)

### 1) Tassa, Erez, Todorov (2012) — *Synthesis and Stabilization of Complex Behaviors through Online Trajectory Optimization* (IROS)
- **Role in the thread:** Base algorithm (iLQR/DDP in practice).
- **Learn:** finite-horizon optimal control, local linear-quadratic approximations, backward pass (Riccati-like gains), forward rollout/line search, why iLQR works.
- **Implement:** vanilla iLQR solver (unconstrained except dynamics rollout) on a toy system (cartpole/pendulum/point-mass).
- **Deliverable:** working baseline + convergence plots.

### 2) Tassa, Mansard, Todorov (2014) — *Control-Limited Differential Dynamic Programming* (ICRA)
- **Role in the thread:** Pedagogical extension #1 (handle control bounds).
- **Learn:** how control constraints change the backward pass / Q-function minimization; constrained quadratic subproblem intuition.
- **Implement:** box-constrained control projection/limited-DDP step on top of paper 1's solver.
- **Deliverable:** same tasks with control limits; compare to naive clamping.

### 3) Howell et al. (2019) — *ALTRO: A Fast Solver for Constrained Trajectory Optimization* (IROS)
- **Role in the thread:** Pedagogical extension #2 (general constraints).
- **Learn:** augmented Lagrangian for constraints, combining unconstrained iLQR-style solves with constraint satisfaction, feasibility/optimality tradeoffs.
- **Implement:** ALTRO-style constrained iLQR (start with augmented Lagrangian outer loop + your iLQR inner solver; projection step optional later).
- **Deliverable:** constrained trajectory optimization benchmark.

## One algorithm to build (cohesive)
**Project:** "From iLQR to constrained trajectory optimization"

Build one code path:
1. `iLQR` (paper 1 baseline)
2. `+ control limits` (paper 2)
3. `+ augmented Lagrangian constraints` (paper 3, ALTRO-style)

This is one solver family, incrementally extended.

## Traditional baselines for the report
- Direct single shooting + nonlinear optimizer (SciPy)
- Direct collocation / transcription + IPOPT or SQP (traditional baseline)
- Naive control clamping (vs CLDDP)

## Ablation study plan (for report)
Use the same tasks/dynamics and same initial guess where possible.

- **A1 Solver core:** vanilla DDP/iLQR vs single-shooting baseline
- **A2 Control limits:** unconstrained + clamp vs CLDDP/control-limited backward pass
- **A3 General constraints:** penalty-only vs augmented Lagrangian (ALTRO-style) vs collocation+NLP baseline
- **A4 Robustness/efficiency:** iterations to converge, runtime, constraint violation, objective cost, sensitivity to initial guess

## Suggested toy problems (pedagogical)
- 2D point-mass / double integrator with goal + control bounds (easy to visualize)
- Cartpole swing-up (classic iLQR benchmark)
- (Optional later) raceline min-time/min-curvature as application benchmark

## Report structure (end)
- Problem formulation (states/controls/dynamics/cost/constraints)
- Method (paper 1 -> 2 -> 3 derivation/implementation notes)
- Experimental setup (tasks, metrics, hyperparameters)
- Ablations (A1-A4)
- Comparison vs traditional methods
- Discussion: what math/constraint handling mattered and why

## Folder convention
- `papers/<short-name>/paper.pdf`
- `papers/<short-name>/notes.md` (key equations, assumptions, implementation checklist)