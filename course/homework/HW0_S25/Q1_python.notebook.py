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
# # HW0 - Julia/Python Primer and Foundations — Q1 (Python Version)
#
# **Course context:** 16-745 Optimal Control (CMU) homework, translated to a Python workflow for `ocp-lab`.
#
# **Assignment focus:** Environment setup, linear algebra/numerics basics, and optimization warm-up for optimal control.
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
# # here is how we activate an environment in our current directory
# import Pkg; Pkg.activate(@__DIR__)
#
# # instantate this environment (download packages if you haven't)
# Pkg.instantiate();
#
# # let's load LinearAlgebra in
# using LinearAlgebra
# using Test

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# # Question 1: Differentiation in Julia (10 pts)
# Julia has a fast and easy to use forward-mode automatic differentiation package called [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) that we will make use of throughout this course. In general it is easy to use and very fast, but there are a few quirks that are detailed below. This notebook will start by walking through general usage for the following cases:
# - functions with a single input 
# - functions with multiple inputs
# - composite functions
#
# as well as a guide on how to avoid the most common ForwardDiff.jl error caused by creating arrays inside the function being differentiated. First, let's look at the ForwardDiff.jl functions that we are going to use:
# - `FD.derivative(f,x)` derivative of scalar or vector valued f wrt scalar x 
# - `FD.jacobian(f,x)` jacobian of vector valued f wrt vector x
# - `FD.gradient(f,x)` gradient of scalar valued f wrt vector x 
# - `FD.hessian(f,x)` hessian of scalar valued f wrt vector x 

# %% [markdown]
# ### Note on gradients:
# For an arbitrary function $f(x):\mathbb{R}^N \rightarrow \mathbb{R}^M$, the jacobian is the following:
#
#
# $$\frac{\partial f(x)}{\partial x} = \left[\begin{array}{ccc}
# \frac{\partial f_{1}}{\partial x_{1}} & \cdots & \frac{\partial f_{1}}{\partial x_{n}} \\
# \vdots & \ddots & \vdots \\
# \frac{\partial f_{m}}{\partial x_{1}} & \cdots & \frac{\partial f_{m}}{\partial x_{n}}
# \end{array}\right] $$
#
#
# Now if we have a scalar valued function (like a cost function) $f(x):\mathbb{R}^N \rightarrow \mathbb{R}$, the jacobian is the following row vector:
#
# $$\frac{\partial f(x)}{\partial x} = \left[\begin{array}{ccc}
# \frac{\partial f_{1}}{\partial x_{1}} & \cdots & \frac{\partial f_{1}}{\partial x_{n}}
# \end{array}\right] $$
#
# The transpose of this jacobian for scalar valued functions is called the gradient:
#
# $$ \nabla f(x) = \bigg[\frac{\partial f(x)}{\partial x}\bigg]^T $$
#
# TLDR:
# - the jacobian of a scalar value function is a row vector 
# - the gradient is the transpose of this jacobian, making the gradient a column vector 
# - ForwardDiff.jl will give you an error if you try to take a jacobian of a scalar valued function, use the gradient function instead

# %% [markdown]
# ## Part (a): General usage (2 pts)
# The API for functions with one input is detailed below:

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out.
#
# #---------load the package-----------
# # using ForwardDiff # this puts all exported functions into our namespace 
# # import ForwardDiff # this means we have to use ForwardDiff.<function name>
# import ForwardDiff as FD # this let's us do FD.<function name> 
#
# function foo1(x)
#     #scalar input, scalar output
#     return sin(x)*cos(x)^2
# end
#
# function foo2(x)
#     # vector input, scalar output
#     return sin(x[1]) + cos(x[2])
# end
# function foo3(x)
#     # vector input, vector output
#     return [sin(x[1])*x[2];cos(x[2])*x[1]]
# end
#
#
# let # we just use this to avoid creating global variables
#     
#     # evaluate the derivative of foo1 at x1
#     x1 = 5*randn();
#     @show ∂foo1_∂x = FD.derivative(foo1, x1);
#     
#     # evaluate the gradient and hessian of foo2 at x2
#     x2 = 5*randn(2);
#     @show ∇foo2 = FD.gradient(foo2, x2);
#     @show ∇²foo2 = FD.hessian(foo2, x2);
#     
#     # evluate the jacobian of foo3 at x2
#     @show ∂foo3_∂x = FD.jacobian(foo3,x2);
#     
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # here is our function of interest
# function foo4(x)
#     Q = diagm([1;2;3.0]) # this creates a diagonal matrix from a vector
#     return 0.5*x'*Q*x/x[1] - log(x[1])*exp(x[2])^x[3] 
# end
#
# function foo4_expansion(x)
#     # TODO: this function should output the hessian H and gradient g of the function foo4
#     
#     # TODO: calculate the gradient of foo4 evaluated at x
#     g = zeros(length(x))
#     
#     # TODO: calculate the hessian of foo4 evaluated at x
#     H = zeros(length(x),length(x))
#     
#     return g, H
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# @testset "1a" begin                        
#     x = [.2;.4;.5]
#     g,H = foo4_expansion(x)
#     @test isapprox(g,[-18.98201379080085, 4.982885952667278, 8.286308762133823],atol = 1e-8)        
#     @test norm(H -[164.2850689540042 -23.053506895400425 -39.942805516320334;
#                              -23.053506895400425 10.491442976333639 2.3589262864014673;
#                              -39.94280551632034 2.3589262864014673 15.314523504853529]) < 1e-8 
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# ## Part (b): Derivatives for functions with multiple input arguments (2 pts)

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out. 
#
# # calculate derivatives for functions with multiple inputs 
# function dynamics(x,a,b,c)
#     return [x[1]*a; b*c*x[2]*x[1]]
# end
#
# let 
#     x1 = randn(2)
#     a = randn()
#     b = randn()
#     c = randn()
#     
#     # this evaluates the jacobian with respect to x, given a, b, and c
#     A1 = FD.jacobian(dx -> dynamics(dx, a, b, c), x1)
#     
#     # it doesn't matter what we call the new variable
#     A2 = FD.jacobian(_x -> dynamics(_x, a, b, c), x1)
#     
#     # alternatively we can do it like this using a closure
#     dynamics_just_x(_x) = dynamics(_x, a, b, c) 
#     A3 = FD.jacobian(dynamics_just_x, x1)
#     
#     @test norm(A1 - A2) < 1e-13 
#     @test norm(A1 - A3) < 1e-13
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# function eulers(x,u,J)
#     # dynamics when x is angular velocity and u is an input torque
#     ẋ = J\(u - cross(x,J*x))
#     return ẋ
# end
#
# function eulers_jacobians(x,u,J)
#     # given x, u, and J, calculate the following two jacobians 
#     
#     # TODO: fill in the following two jacobians
#     
#     # ∂ẋ/∂x
#     A = zeros(3,3)
#     
#     # ∂ẋ/∂u
#     B = zeros(3,3)
#     
#     return A, B
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# @testset "1b" begin                                                
#     
#     x = [.2;-7;.2]
#     u = [.1;-.2;.343]
#     J = diagm([1.03;4;3.45])
#     
#     A,B = eulers_jacobians(x,u,J)
#
#     skew(v) = [0 -v[3] v[2]; v[3] 0 -v[1]; -v[2] v[1] 0]
#     @test isapprox(A,-J\(skew(x)*J - skew(J*x)), atol = 1e-8)  
#
#     @test norm(B - inv(J)) < 1e-8                
#
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# ## Part (c): Derivatives of composite functions (1 pts)

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out. 
# function f(x)
#     return x[1]*x[2]
# end
# function g(x)
#     return [x[1]^2; x[2]^3]
# end
#
# let 
#     x1 = 2*randn(2)
#     
#     # using gradient of the composite function
#     ∇f_1 = FD.gradient(dx -> f(g(dx)), x1)
#     
#     # using the chain rule 
#     J = FD.jacobian(g, x1)
#     ∇f_2 = J'*FD.gradient(f, g(x1))
#     
#     @show norm(∇f_1 - ∇f_2)
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# function f2(x)
#     return x*sin(x)/2
# end
# function g2(x)
#     return cos(x)^2 - tan(x)^3
# end
#
# function composite_derivs(x)
#     
#     # TODO: return ∂y/∂x where y = g2(f2(x)) 
#     # (hint: this is 1D input and 1D output, so it's ForwardDiff.derivative)
#     return 0.0
# end    

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# @testset "1c" begin                                           
#     x = 1.34 
#     deriv = composite_derivs(x)
#
#     @test isapprox(deriv,-2.390628273373545,atol = 1e-8)  
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# ## Part (d): Fixing the most common ForwardDiff error (2 pt)
# First we will show an example of this error:

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out. 
# function f_zero_1(x)
#     println("-------types of input x---------")
#     @show typeof(x) # print out type of x 
#     @show eltype(x) # print out the element type of x 
#     
#     
#     xdot = zeros(length(x)) # this default creates zeros of type Float64
#     println("-------types of output xdot---------")
#     @show typeof(xdot)
#     @show eltype(xdot)
#     
#     # these lines will error because i'm trying to put a ForwardDiff.dual 
#     # inside of a Vector{Float64}
#     xdot[1] = x[1]*x[2]
#     xdot[2] = x[2]^2
#     
#     return xdot 
# end
#
# let 
#     # try and calculate the jacobian of f_zero_1 on x1
#     x1 = randn(2)
#     @info "this error is expected:"
#     try 
#         FD.jacobian(f_zero_1,x1)
#     catch e 
#         buf = IOBuffer()
#         showerror(buf,e)
#         message = String(take!(buf))
#         Base.showerror(stdout,e)
#     end
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# This is the most common ForwardDiff error that you will encounter. ForwardDiff works by pushing `ForwardDiff.Dual` variables through the function being differentiated. Normally this works without issue, but if you create a vector of `Float64` (like you would with `xdot = zeros(5)`, it is unable to fit the `ForwardDiff.Dual`'s in with the `Float64`'s. To get around this, you have two options:

# %% [markdown]
# ### Option 1 
# Our first option is just creating xdot directly, without creating an array of zeros to index into. 

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out. 
# function f_zero_1(x)
#     
#     # let's create xdot directly, without first making a vector of zeros 
#     xdot = [x[1]*x[2], x[2]^2]
#     
#     # NOTE: the compiler figures out which type to make xdot, so when you call the function normally
#     # it's a Float64, and when it's being diffed, it's automatically promoted to a ForwardDiff.Dual type
#     
#     println("-------types of input x---------")
#     @show typeof(x) # print out type of x 
#     @show eltype(x) # print out the element type of x 
#     
#     println("-------types of output xdot---------")
#     @show typeof(xdot)
#     @show eltype(xdot)
#     
#     return xdot 
# end
#
# let 
#     # try and calculate the jacobian of f_zero_1 on x1
#     x1 = randn(2)
#     FD.jacobian(f_zero_1,x1) # this will work
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# ### Option 2
# The second option is to create the array of zeros in a way that accounts for the input type. This can be done by replacing `zeros(length(x))` with `zeros(eltype(x),length(x))`. The first argument `eltype(x)` simply creates a vector of zeros that is the same type as the element type in vector x. 

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out. 
# function f_zero_1(x)
#     
#     xdot = zeros(eltype(x), length(x))
#     
#     xdot[1] = x[1]*x[2]
#     xdot[2] = x[2]^2
#     
#     println("-------types of input x---------")
#     @show typeof(x) # print out type of x 
#     @show eltype(x) # print out the element type of x 
#     
#     println("-------types of output xdot---------")
#     @show typeof(xdot)
#     @show eltype(xdot)
#     
#     return xdot 
# end
#
# let 
#     # try and calculate the jacobian of f_zero_1 on x1
#     x1 = randn(2)
#     FD.jacobian(f_zero_1,x1) # this will fail! 
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# Now you can show that you understand these two options by fixing two broken functions.

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # TODO: fix this error when trying to diff through this function
# # hint: you can use promote_type(eltype(x),eltype(u)) to return the correct type if either x or u is a ForwardDiff.Dual (option 1)
#
# function dynamics(x,u)
#     xdot = zeros(length(x))
#     xdot[1] = x[1]*sin(u[1])
#     xdot[2] = x[2]*cos(u[2])
#     return xdot
# end

# Python implementation (fill in):
# raise NotImplementedError

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# @testset "1d" begin                                     
#     x = [.1;.4]
#     u = [.2;-.3]
#     A = FD.jacobian(_x -> dynamics(_x,u),x) 
#     B = FD.jacobian(_u -> dynamics(x,_u),u) 
#     @test typeof(A) == Matrix{Float64}                  
#     @test typeof(B) == Matrix{Float64}                  
# end

# Python implementation (fill in):
# raise NotImplementedError

# %% [markdown]
# ## Finite Difference Derivatives 
# If you ever have trouble working through a ForwardDiff error, you should always feel free to use the [FiniteDiff.jl](https://github.com/JuliaDiff/FiniteDiff.jl) FiniteDiff.jl package instead. This computes derivatives through a [finite difference method](https://en.wikipedia.org/wiki/Finite_difference_method). This is slower and less accurate than ForwardDiff, but it will always work so long as the function works.  
#
# Before with ForwardDiff we had this:
#
# - `FD.derivative(f,x)` derivative of scalar or vector valued f wrt scalar x 
# - `FD.jacobian(f,x)` jacobian of vector valued f wrt vector x
# - `FD.gradient(f,x)` gradient of scalar valued f wrt vector x 
# - `FD.hessian(f,x)` hessian of scalar valued f wrt vector x 
#
# Now with FiniteDiff we have this:
#
# - `FD2.finite_difference_derivative(f,x)` derivative of scalar or vector valued f wrt scalar x 
# - `FD2.finite_difference_jacobian(f,x)` jacobian of vector valued f wrt vector x
# - `FD2.finite_difference_gradient(f,x)` gradient of scalar valued f wrt vector x 
# - `FD2.finite_difference_hessian(f,x)` hessian of scalar valued f wrt vector x 

# %%
# --- Python translation scaffold ---
# Original Julia code is preserved below as comments for reference.
# TODO: Translate this cell into Python (NumPy/SciPy/JAX/CasADi as appropriate).
#
# # NOTE: this block is a tutorial, you do not have to fill anything out.
#
# # load the package 
# import FiniteDiff as FD2 
#
# function foo1(x)
#     #scalar input, scalar output
#     return sin(x)*cos(x)^2
# end
#
# function foo2(x)
#     # vector input, scalar output
#     return sin(x[1]) + cos(x[2])
# end
# function foo3(x)
#     # vector input, vector output
#     return [sin(x[1])*x[2];cos(x[2])*x[1]]
# end
#
#
# let # we just use this to avoid creating global variables
#     
#     # evaluate the derivative of foo1 at x1
#     x1 = 5*randn();
#     @show ∂foo1_∂x = FD2.finite_difference_derivative(foo1, x1);
#     
#     # evaluate the gradient and hessian of foo2 at x2
#     x2 = 5*randn(2);
#     @show ∇foo2 = FD2.finite_difference_gradient(foo2, x2);
#     @show ∇²foo2 = FD2.finite_difference_hessian(foo2, x2);
#     
#     # evluate the jacobian of foo3 at x2
#     @show ∂foo3_∂x = FD2.finite_difference_jacobian(foo3,x2);
#     
#     @test norm(∂foo1_∂x - FD.derivative(foo1, x1)) < 1e-4 
#     @test norm(∇foo2 - FD.gradient(foo2, x2)) < 1e-4 
#     @test norm(∇²foo2 - FD.hessian(foo2, x2)) < 1e-4 
#     @test norm(∂foo3_∂x - FD.jacobian(foo3, x2)) < 1e-4 
#     
#     
# end

# Python implementation (fill in):
# raise NotImplementedError

