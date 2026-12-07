# %%
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # HW1 - Dynamics Integration and Nonlinear Optimization — Q4 (Python Version)
#
# **Course context:** 16-745 Optimal Control (CMU) homework, translated to a Python workflow for `ocp-lab`.
#
# **Assignment focus:** Explicit/implicit integrators, Newton's method with line search, QP/log-domain interior-point methods.
#
# ## Learning objectives
# - Practice the core mathematical/algorithmic idea from this question in Python.
# - Write clear, testable numerical code (vectorized where sensible, with explicit shapes/units).
# - Verify correctness with small tests, plots, and sanity checks before scaling up.
#
# ## Working instructions
# - Keep the original assignment intent: do not alter the problem statement logic.
# - Use Python tools (`numpy`, `scipy`, `matplotlib`, `cvxpy`/`casadi` as needed) instead of Julia packages.
# - Add short markdown notes after major steps explaining *why* the math/code works.
# - When a Julia utility is referenced, either port it minimally or replace with an equivalent Python helper.
#
# ## Deliverables for this notebook
# - Completed Python implementations for all TODO sections.
# - Plots/printed diagnostics requested by the questions.
# - Brief observations on correctness, convergence, and failure cases.

# %% [markdown]
# Fill out project proposal form: [https://forms.gle/NcbaNHSeNjTQa4e58](https://forms.gle/NcbaNHSeNjTQa4e58)

