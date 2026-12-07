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
# # HW1 - Dynamics Integration and Nonlinear Optimization — Q3 (Python Version)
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

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# import Pkg
# Pkg.activate(@__DIR__)
# Pkg.instantiate()
# using LinearAlgebra, Plots
# import ForwardDiff as FD
# using Printf
# using JLD2

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# # Q3 (31 pts): Log-Domain Interior Point Quadratic Program Solver
#
# Here we are going to use the log-domain interior point method described in Lecture 5 to create a QP solver for the following general problem:
#
# $$\begin{align}
# \min_x \quad & \frac{1}{2}x^TQx + q^Tx \\ 
# \text{s.t.}\quad &  Ax -b = 0 \\ 
# &  Gx - h \geq 0 
# \end{align}$$
# where the cost function is described by $Q \in \mathbb{R}^{n \times n}$, $q \in \mathbb{R}^n$, an equality constraint is described by $A \in \mathbb{R}^{m \times n}$ and $b \in \mathbb{R}^m$, and an inequality constraint is described by $G \in \mathbb{R}^{p \times n}$ and $h \in \mathbb{R}^p$.
#
# We'll first walk you through the steps to reformulate the problem into an interior point log-domain form that we can solve.

# %% [markdown]
# ## Part (A): KKT Conditions (2 pts)
# To reduce ambiguity (and make sure the test cases pass) for the KKT conditions, make sure that the stationarity condition term for the equality constraint is ($ + A^T\mu$) (not minus). The sign on $G^T\lambda$ is determined by the condition $\lambda \geq 0$.
#
#
# **TASK**: Introduce Lagrange multipliers $\mu$ for the equality constraint, and $\lambda$ for the inequality constraint and fill in the following for the KKT conditions for the QP above. For complementarity use the $\circ$ symbol (i.e. $a \circ b = 0$).
#
# Your KKT conditions should be in terms of problem data ($Q, q, A, b, G, h$) and decision variables ($x, \mu \text{ and } \lambda$)
#
# $$\begin{align}
# \text{PUT YOUR ANSWER HERE}&= 0 \quad \quad \text{(stationarity)} \\
# \text{PUT YOUR ANSWER HERE}&= 0 \quad \quad \text{(primal feasibility)} \\
# \text{PUT YOUR ANSWER HERE}&\geq 0 \quad \quad \text{(primal feasibility)} \\
# \text{PUT YOUR ANSWER HERE}&\geq 0 \quad \quad \text{(dual feasibility)} \\
# \text{PUT YOUR ANSWER HERE}&= 0 \quad \quad \text{(complementarity)} 
# \end{align}$$

# %% [markdown]
# ## Part (B): Relaxed Complementarity (2 pts)
#
# In order to apply the log-domain trick, we can introduce a slack variable to represent our inequality constraints ($s$). This new variable lets us enforce the inequality constraint ($s \geq 0$) by using a log-domain substitution which is always positive by construction. 
#
# We'll also relax the complementarity condition as shown in class.
#
# **TASK**: Modify the primal feasibility and complementarity by doing the following
# 1. Modify the primal feasiblity condition for the inequalities by adding a slack variable to split it into $Gx - h \geq 0$ condition into $Gx - h = s$ and $s \geq 0$ (there are now two conditions)
# 2. Relax the complementarity condition so $\lambda \circ s = 0$ becomes $\lambda \circ s = 1^T\rho$ where $\rho$ will be some positive barrier parameter and $1$ is a vector of ones.
#
# The rest of the KKT conditions should remain the same. Write down the KKT conditions (there should now be six) after you've done the above steps.
#
# The decision variables are now $x, \mu, \lambda\text{ and }s$. $\rho$ is the barrier parameter, which is a hyperparameter that will be set by your solver (not a decision variable).
#
# $$\begin{align}
# \text{PUT YOUR ANSWER HERE}
# \end{align}$$

# %% [markdown]
# ## Part (C): Log-domain Substitution (2 pts)
#
# Finally, to enforce positivity on both $\lambda$ and $s$, we can perform a variable substitution. By using a particular substitution $\lambda = \sqrt\rho e^{-\sigma}$ and $s = \sqrt\rho e^\sigma$ we can also make sure that our relaxed complementarity condition $\lambda \circ s = 1^T\rho$ is always satisfied. 
#
# **TASK**: Finally do the following:
# 1. Define a new variable $\sigma$ and define $\lambda = \sqrt\rho e^{-\sigma}$ and $s = \sqrt\rho e^\sigma$. 
# 2. Replace $\lambda$ and $s$ in your KKT conditions with the new definitions
#
# After the steps above, the decision variables in your KKT conditions should be $x, \mu,\text{ and }\sigma$. QP solvers work by finding values for the decision variables that satisfy the KKT conditions if they exist.
#
# With these new 6 KKT conditions, three of them are now always true for any value of $x, \mu\text{ and }\sigma$, meaning our solver doesn't need to consider them (think about properties of exponentials). Eliminate those 3 KKT conditions, leaving 3 conditions that are all equalities (can be written as $=0$). Since our final conditions are equalities, we can use a root-finding method (specifically Newton's method) to solve for our decision variables.
#
# Write the remaing 3 KKT conditions below (hint: they should all be $=0$ and the only variables should be x, $\mu$, and $\sigma$).
#
# $$\begin{align}
# \text{PUT YOUR ANSWER HERE}
# \end{align}$$

# %% [markdown]
# ## Part (D): Log-domain Interior Point Solver
# We can now write our solver! You'll implement two residual functions (matching your residuals in Part A and C), and a function to solve the QP using Newton's method. The solver should work according to the following pseudocode where:
# - $\rho$ is the barrier parameter
# - kkt_conditions is the KKT conditions from part A
# - ip_kkt_conditions is the KKT conditions from part C
#
# ```
# rho = 0.1 (penalty parameter) 
# for max_iters
#     calculate the Newton step using ip_kkt_conditions and ip_kkt_jac
#     perform a linesearch (use the same condition as in Q2, with the norm of the ip_kkt_conditions as the merit function)
#     
#     if norm(kkt_conditions, Inf) < tol
#         return the solution
#     else if norm(ip_kkt_conditions, Inf) < tol, update the barrier parameter
#         rho = rho * 0.1
#     end
# end
# ```

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # TODO: read below
# # NOTE: DO NOT USE A WHILE LOOP ANYWHERE
# """
# The data for the QP is stored in `qp` the following way:
#     @load joinpath(@__DIR__, "qp_data.jld2") qp 
#
# which is a NamedTuple, where
#     Q, q, A, b, G, h, xi, μi, σi = qp.Q, qp.q, qp.A, qp.b, qp.G, qp.h
#
# contains all of the problem data you will need for the QP.
#
# Your job is to make the following functions where z = [x; μ; σ], λ = sqrt(ρ).*exp.(-σ), and s = sqrt(ρ).*exp.(σ)
#     
#     kkt_res = kkt_conditions(qp, z, ρ)
#     ip_res = ip_kkt_conditions(qp, z)
#     ip_jac = ip_kkt_jacobian(qp, z)
#     x, μ, λ = solve_qp(qp; verbose = true, max_iters = 100, tol = 1e-8)
#
# """
#
# # Helper functions (you can use or not use these)
# function c_eq(qp::NamedTuple, x::Vector)::Vector
#     qp.A*x - qp.b 
# end
# function h_ineq(qp::NamedTuple, x::Vector)::Vector
#     qp.G*x - qp.h
# end
#
# """
#     kkt_res = kkt_conditions(qp, z, ρ)
#
# Return the KKT residual from part A as a vector (make sure to clamp the inequalities!)
# In Julia, use the following for elementwise min.
# elementwise_min = min.(a, b) # This is elementwise min
# scalar_elementwise_min = min.(a, 0) # You can also take an elementwise min with a scalar
# """
# function kkt_conditions(qp::NamedTuple, z::Vector, ρ::Float64)::Vector
#     x, μ, σ = z[qp.xi], z[qp.μi], z[qp.σi]
#
#     # TODO compute λ from σ and ρ
#
#     # TODO compute and return KKT conditions
#     error("kkt_conditions not implemented")
#     return nothing 
# end
#
# """
#     ip_res = ip_kkt_conditions(qp, z)
#
# Return the interior point KKT residual from part C as a vector
# """
# function ip_kkt_conditions(qp::NamedTuple, z::Vector, ρ::Float64)::Vector
#     x, μ, σ = z[qp.xi], z[qp.μi], z[qp.σi]
#
#     # TODO compute λ and s from σ and ρ
#
#     # TODO compute and return IP KKT conditions
#     error("ip_kkt_conditions not implemented")
#     return nothing 
# end
#
# """
#     ip_jac = ip_jacobian(qp, z, ρ)
#
# Return the full Newton jacobian of the interior point KKT conditions (part C) with respect to z
# Construct it analytically (don't use auto differentiation)
# """
# function ip_kkt_jac(qp::NamedTuple, z::Vector, ρ::Float64)::Matrix
#     x, μ, σ = z[qp.xi], z[qp.μi], z[qp.σi]
#
#     # TODO: return full Newton jacobian (don't use ForwardDiff)
#     error("ip_kkt_jac not implemented")
#     return nothing 
# end
#
# function logging(qp::NamedTuple, main_iter::Int, z::Vector, ρ::Real, α::Real)
#     x, μ, σ = z[qp.xi], z[qp.μi], z[qp.σi]
#
#     # TODO: compute λ
#     λ = 0.0
#
#     # TODO: stationarity norm
#     stationarity_norm = 0.0 # fill this in 
#
#     @printf("%3d  % 7.2e  % 7.2e  % 7.2e  % 7.2e  %5.0e  %5.0e\n",
#           main_iter, stationarity_norm, minimum(h_ineq(qp,x)),
#           norm(c_eq(qp,x),Inf), abs(dot(λ,h_ineq(qp,x))), ρ, α)
# end
#
# """
#     x, μ, λ = solve_qp(qp; verbose = true, max_iters = 100, tol = 1e-8)
#
# Solve the QP using the method defined in the pseudocode above, where z = [x; μ; σ], λ = sqrt(ρ).*exp.(-σ), and s = sqrt(ρ).*exp.(σ)
# """
# function solve_qp(qp; verbose = true, max_iters = 100, tol = 1e-8)
#     # Init solution vector z = [x; μ; σ]
#     z = zeros(length(qp.q) + length(qp.b) + length(qp.h))
#
#     if verbose
#         @printf "iter   |∇Lₓ|      min(h)       |c|       compl     ρ      α\n"
#         @printf "----------------------------------------------------------------\n"
#     end
#
#     # TODO: implement your solver according to the above pseudocode
#     for main_iter = 1:max_iters 
#
#         # TODO: make sure to save the step length (α) from your linesearch for logging
#
#         if verbose
#             logging(qp, main_iter, z, ρ, α) 
#         end
#
#         # TODO: convergence criteria based on tol
#         if true
#             return 0 # Compute and return x, μ, λ
#         end
#
#     end
#     error("qp solver did not converge")
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# ### QP Solver test

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # 10 points 
# using Test 
# @testset "qp solver" begin 
#     @load joinpath(@__DIR__, "qp_data.jld2") qp 
#     x, λ, μ = solve_qp(qp; verbose = true, max_iters = 100, tol = 1e-6)
#     
#     @load joinpath(@__DIR__, "qp_solutions.jld2") qp_solutions
#     @test norm(kkt_conditions(qp, qp_solutions.z, qp_solutions.ρ))<1e-3;
#     @test norm(ip_kkt_conditions(qp, qp_solutions.z, qp_solutions.ρ))<1e-3;
#     @test norm(ip_kkt_jac(qp, qp_solutions.z, qp_solutions.ρ) - FD.jacobian(dz -> ip_kkt_conditions(qp, dz, qp_solutions.ρ), qp_solutions.z), Inf) < 1e-3
#     @test norm(x - qp_solutions.x,Inf)<1e-3;
#     @test norm(λ - qp_solutions.λ,Inf)<1e-3;
#     @test norm(μ - qp_solutions.μ,Inf)<1e-3;
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# # Simulating a Falling Brick with QPs
# In this question we'll be simulating a brick falling and sliding on ice in 2D. You will show that this problem can be formulated as a QP, which you will solve using an Interior Point method.
#
# ## The Dynamics
# The dynamics of the brick can be written in continuous time as
# $$ M \dot{v}  + M g = J^T \mu \\ \text{ where } M = mI_{2\times 2}, \; g = \begin{bmatrix} 0 \\ 9.81 \end{bmatrix},\; J = \begin{bmatrix} 0 & 1 \end{bmatrix} $$
# and $\mu \in \mathbb{R}$ is the normal force. The velocity $v \in \mathbb{R}^2$ and position $q \in \mathbb{R}^2$ are composed of the horizontal and vertical components.
#
# We can discretize the dynamics with backward Euler:
# $$ \begin{bmatrix} v_{k+1} \\ q_{k+1} \end{bmatrix} = \begin{bmatrix} v_k \\ q_k \end{bmatrix}
# + \Delta t \cdot \begin{bmatrix} \frac{1}{m} J^T \mu_{k+1} - g \\ v_{k+1} \end{bmatrix}$$
#
# We also have the following contact constraints:
# $$ \begin{align}
# J q_{k+1} &\geq 0 &&\text{(don't fall through the ice)} \\
# \mu_{k+1} &\geq 0 &&\text{(normal forces only push, not pull)} \\
# \mu_{k+1} J q_{k+1} &= 0 &&\text{(no force at a distance)}
# \end{align} $$

# %% [markdown]
# ## Part (E): QP formulation for Falling Brick (5 pts)
# Show that these discrete-time dynamics are equivalent to the following QP by writing down the KKT conditions.
#
# $$ \begin{align}
#     &\text{minimize}_{v_{k+1}} && \frac{1}{2} v_{k+1}^T M v_{k+1} + [M (\Delta t \cdot g - v_k)]^Tv_{k+1} \\
#     &\text{subject to} && J(q_k + \Delta t \cdot v_{k+1}) \geq 0 \\
# \end{align} $$

# %% [markdown]
# **TASK**: Write down the KKT conditions for the optimization problem above, and show that it's equivalent to the dynamics problem stated previously. Use LaTeX markdown.
#
# **PUT ANSWER HERE:**

# %% [markdown]
# ## Part (F): Brick Simulation (5 pts)

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# function brick_simulation_qp(q, v; mass = 1.0, Δt = 0.01)
#     
#     # TODO: fill in the QP problem data for a simulation step 
#     # fill in Q, q, G, h, but leave A, b the same 
#     # this is because there are no equality constraints in this qp 
#     
#     qp = (
#         Q = zeros(2,2), 
#         q = zeros(2),
#         A = zeros(0,2), # don't edit this
#         b = zeros(0),   # don't edit this 
#         G = zeros(1,2),
#         h = zeros(1),
#         xi = 1:2,       # don't edit this
#         μi = [],        # don't edit this
#         σi = 3:3        # don't edit this
#     )
#     
#     return qp 
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# @testset "brick qp" begin 
#     
#     q = [1,3.0]
#     v = [2,-3.0]
#     
#     qp = brick_simulation_qp(q,v)
#     
#     # check all the types to make sure they're right
#     qp.Q::Matrix{Float64}
#     qp.q::Vector{Float64}
#     qp.A::Matrix{Float64}
#     qp.b::Vector{Float64}
#     qp.G::Matrix{Float64}
#     qp.h::Vector{Float64}
#     
#     @test size(qp.Q) == (2,2)
#     @test size(qp.q) == (2,)
#     @test size(qp.A) == (0,2)
#     @test size(qp.b) == (0,)
#     @test size(qp.G) == (1,2)
#     @test size(qp.h) == (1,)
#     
#     @test abs(tr(qp.Q) - 2) < 1e-10
#     @test norm(qp.q - [-2.0, 3.0981]) < 1e-10 
#     @test norm(qp.G - [0 .01]) < 1e-10 
#     @test abs(qp.h[1] - -3) < 1e-10
#     
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# include(joinpath(@__DIR__, "animate_brick.jl"))
# let 
#     
#     dt = 0.01 
#     T = 3.0 
#     
#     t_vec = 0:dt:T
#     N = length(t_vec)
#     
#     qs = [zeros(2) for i = 1:N]
#     vs = [zeros(2) for i = 1:N]
#     
#     qs[1] = [0, 1.0]
#     vs[1] = [1, 4.5]
#     
#     # TODO: simulate the brick by forming and solving a qp 
#     # at each timestep. Your QP should solve for vs[k+1], and
#     # you should use this to update qs[k+1]
#     
#     xs = [q[1] for q in qs]
#     ys = [q[2] for q in qs]
#     
#     @show @test abs(maximum(ys)-2)<1e-1
#     @show @test minimum(ys) > -1e-2
#     @show @test abs(xs[end] - 3) < 1e-2
#     
#     xdot = diff(xs)/dt
#     @show @test maximum(xdot) < 1.0001
#     @show @test minimum(xdot) > 0.9999
#     @show @test ys[110] > 1e-2
#     @show @test abs(ys[111]) < 1e-2
#     @show @test abs(ys[112]) < 1e-2
#     
#     display(plot(xs, ys, ylabel = "y (m)", xlabel = "x (m)"))
#     
#     animate_brick(qs)
#     
#     
#     
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# # Part G (5 pts): Solve a QP
#
# Use your QP solver to solve the following optimization problem:
#
#
# $$
# \begin{align} 
# \min_{y\in\mathbb{R}^2,a\in\mathbb{R},b\in\mathbb{R}} \quad & \frac{1}{2}y^T \begin{bmatrix} 1 & .3 \\ .3 & 1 \end{bmatrix} y + a^2 + 2b^2  + \begin{bmatrix} -2 & 3.4 \end{bmatrix} y + 2a + 4b \\ 
# \text{st} \quad & a + b = 1 \\ 
# & \begin{bmatrix}-1 & 2.3 \end{bmatrix} y + a - 2b =3 \\
# & -0.5 \leq y \leq 1 \\ 
# & -1 \leq a \leq 1 \\ 
# & -1 \leq b \leq 1
# \end{align}
# $$
#
# You should be able to put this into our standard QP form that we used above, and solve.

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# @testset "part D" begin
#
#     y = randn(2)
#     a = randn()
#     b = randn()
#     
#     #TODO: Create your qp and solve it. Don't forget the indices (xi, μi, and σi)
#     
#     @test norm(y - [-0.080823; 0.834424]) < 1e-3 
#     @test abs(a - 1) < 1e-3 
#     @test abs(b) < 1e-3 
# end

# Python implementation (fill in):
# raise NotImplementedError

