
# ProjectedHypersurfaces.jl
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliaalgebra.github.io/ProjectedHypersurfaces.jl/dev/)
[![CI](https://github.com/JuliaAlgebra/ProjectedHypersurfaces.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/JuliaAlgebra/ProjectedHypersurfaces.jl/actions/workflows/ci.yml)

This package implements **numerical elimination** techniques for real algebraic hypersurfaces that arise as the Zariski closure of the projection of a variety with known defining equations. 

The key concept from numerical algebraic geometry that underlies the package is that of **pseudo-witness sets**. For an accessible introduction, as well as some new results on which this package builds, see the recent preprint [Numerical Elimination: Computing Complements of Real Hypersurfaces Using Pseudo-Witness Sets](https://arxiv.org/abs/2601.04383) by Paul Breiding, John Cobb, Aviva Englander, Nayda Farnsworth, Jon Hauenstein, Oskar Henriksson, David Johnson, Jordy Lopez Garcia, and Deepak Mundayur (2026).

> [!NOTE]
> This package is under active early development. Interfaces and behavior may change as the package evolves. In particular, no versioned releases are available yet. For reproducible use, consider pinning to a specific git commit. If you encounter bugs, have questions or want to propose features, feel free to raise an [issue](https://github.com/JuliaAlgebra/ProjectedHypersurfaces.jl/issues) or reach out directly to one of the authors.

## Installation

You can install the package directly from the repository as follows:

```julia-repl
julia> using Pkg
julia> Pkg.add(url="https://github.com/JuliaAlgebra/ProjectedHypersurfaces.jl")
```
To use the package, make sure that you have activated a Julia environment where the package is added. 

The package works with HomotopyContinuation.jl v2.24 and later. It also works with the unreleased v3 (the `main` branch of HomotopyContinuation.jl, which requires Julia 1.13 or later). With v3, routing points are computed by a simpler monodromy solver that is part of this package.

You can then load the package in a Julia session by running the following command:

```julia-repl
julia> using ProjectedHypersurfaces
```

## Examples of usage

As a case study, suppose that we want to study the complement of the discriminant for the quadratic polynomial 
```math
f_{a,b}(x)=x^2+ax+b
``` 
with parameters $a$ and $b$.

We start by setting up the incidence variety $`\{(a,b,x)\in ℂ^3\mid f_{a,b}(x)=f′_{a,b}(x)=0\}`$ of the discriminant, which we use to form a `ProjectedHypersurface` that represents the discriminant via a pseudo-witness set.

```julia-repl
julia> @var a b x;
julia> F = System([x^2 + a * x + b, 2x + a], variables = [a, b, x]);
julia> h = ProjectedHypersurface(F, [a, b])
Projected hypersurface of degree 2 in ambient dimension 2
```

### Degree
We can extract the degree of the hypersurface as follows:

```julia-repl
julia> degree(h)
2
```

### Trace test
To verify the completeness of the pseudowitness set (and hence the correctness of the degree), we can run a *trace test*. Theoretically, and for each irreducible component of the hypersurface, this value is zero if and only if the pseudowitness set is complete. Hence, a value close to machine precision is strong evidence (albeit not a certificate) of completeness.

```julia-repl
julia> trace_test(h)
1.4101715336057762e-18
```

### Membership test
The pseudo-witness set constitutes a powerful implicit representation of the hypersurface. For instance, we can test membership with the `in` command (with alias `∈` and `membership`) by moving the pseudowitness line so that it passes through the candidate point, and check if the pseudowitness points converge to the candidate.

```julia-repl
julia> [2, 1] ∈ h
true

julia> [1, 1] ∈ h
false
```

### Sampling
By moving around the pseudowitness line, we can easily obtain a large set of sample points from the hypersurface.

```julia-repl
julia> sample_points(h, 10)
10-element Vector{Vector{ComplexF64}}:
 [-0.44365770524121323 + 0.2686256389642566im, 0.031168106377736024 - 0.05958891727591836im]
 [11.842559600352642 - 4.795419017670839im, 29.312543583216335 - 28.395017762715714im]
 [-0.8996583995828127 + 0.8399604833359556im, 0.025962905593483965 - 0.37783875207541584im]
 [12.298560294694239 - 5.3667538620425415im, 30.613134576620286 - 33.00167297955668im]
 [-0.4922927872348897 - 0.2919171871604691im, 0.03928413605095399 + 0.07185436285449809im]
 [11.89119468234632 - 4.234876191546116im, 30.86658365393431 - 25.1788686246541im]
 [0.7673031891362762 - 0.5085351244614289im, 0.08253655281192462 - 0.1951003113935338im]
 [10.631598705975149 - 4.018258254245153im, 24.2211229117708 - 21.36025462805337im]
 [-0.40224428636217896 - 0.29158223834385893im, 0.019195066048350917 + 0.05864364468925615im]
 [11.801146181473607 - 4.2352111403627255im, 30.332509448264137 - 24.990172888413024im]
```

### Interpolation
Based on a large sample, we can attempt to *interpolate* a defining polynomial for the hypersurface. This works best if the degree of `h` is low.

```julia-repl
julia> interpolate(h)
Interpolation result for projected hypersurface
===============================================
 Smallest singular value: 9.2901e-17
 Ratio of next-smallest to smallest singular value: 1.0873e16
 Residual: 1.1115e-16
-----------------------------------------------
 Variables: a, b
 Polynomial: -4*b + a^2
```

### Irreducible decomposition
We can do a numerical irreducible decomposition of the hypersurfaces. For instance:

```julia-repl
julia> @var a b x;
julia> f = (x^2 + a*x + b) * (x^3 + a*x^2 + b*x + 1);
julia> F = System([f, differentiate(f, x)], variables=[a, b, x]);
julia> h_reducible = ProjectedHypersurface(F, [a, b])
Projected hypersurface of degree 6 in ambient dimension 2

julia> irreducible_components = decompose(h_reducible)
2-element Vector{ProjectedHypersurface}:
 Projected hypersurface of degree 4 in ambient dimension 2
 Projected hypersurface of degree 2 in ambient dimension 2

julia> polynomial.(interpolate.(irreducible_components))
2-element Vector{Expression}:
 27 - 18*a*b - a^2*b^2 + 4*a^3 + 4*b^3
                            -4*b + a^2 

```

### Evaluation
We can use `h` to evaluate (up to an additive constant) *the logarithm of the absolute value* of the defining polynomial of the discriminant, as well as the gradient and Hessian of the logarithm of the absolute value. 

```julia-repl
julia> p = [1, 1];

julia> log_evaluate(h, p) # the value depends on the direction of the pseudo-witness line
1.5362619674238103

julia> log_gradient(h, p)
2-element Vector{ComplexF64}:
 -0.6666666666666665 + 4.440892098500626e-16im
  1.3333333333333335 - 2.220446049250313e-16im

julia> log_hessian(h, p)
2×2 Matrix{ComplexF64}:
 -1.11111-9.99201e-16im  0.888889+4.44089e-16im
 0.888889+7.77156e-16im  -1.77778+9.71445e-16im

```

### Gradient roadmaps
We use `h` to form a *routing function* as follows. (If we don't specify the center `c` for the denominator, it is chosen randomly.)

```julia-repl
julia> r = RoutingFunction(h; c=[13, 2])
Routing function for projected hypersurface
===========================================
 Variables: a, b
 Numerator: Projected hypersurface of degree 2 in ambient dimension 2
 Denominator: (1 + (-13 + a)^2 + (-2 + b)^2)^2
```

We find the critical points via the `critical_points` function:

```julia-repl   
julia> routing_result = critical_points(r)
Routing points result with 4 routing point(s)

julia> pts = routing_points(routing_result)
4-element Vector{Vector{Float64}}:
 [13.040296300414134, 1.993819726256856]
 [3.2168112092392143, 8.082538361382136]
 [-3.9180890683992504, -6.635887940807433]
 [-12.339018441254092, -2.1071368134982262]
```

Finally, we connect the critical points that belong to the same component of the complement, to obtain a *gradient roadmap* of the complement of the hypersurface.

```julia-repl
julia> roadmap = gradient_roadmap(r, routing_result)
Gradient roadmap of a hypersurface complement
=============================================
• 2 connected component(s)
• 4 routing point(s)
• return_code → :success
```

The gradient roadmap represents each connected component as a `Region` object.

```julia-repl
julia> connected_comps = regions(roadmap)
2-element Vector{Region}:
 Region 1
========
• 3 routing point(s)
• morse_indices → [0, 1, 0]
• χ → 1
 Region 2
========
• 1 routing point(s)
• morse_indices → [0]
• χ → 1
```

We can obtain the routing points for each region via the `routing_points` command:

```julia-repl
julia> C1 = connected_comps[1];

julia> routing_points(C1)
3-element Vector{Vector{Float64}}:
 [13.040296300414134, 1.993819726256856]
 [-3.9180890683992433, -6.635887940807435]
 [-12.339018441254096, -2.1071368134982267]

julia> C2 = connected_comps[2];

julia> routing_points(C2)
1-element Vector{Vector{Float64}}:
 [3.2168112092392134, 8.082538361382136]
```

We see that the first, third and fourth critical points belong to the same connected component, and that the second one belongs to its own component. We can obtain this partition via the `partition` command:

```julia-repl
julia> partition(roadmap)
2-element Vector{Vector{Int64}}:
 [1, 3, 4]
 [2]
```

The roadmap also allows a *membership test* for points in the complement by tracing them via gradient flow and determining which region's routing points they converge to.

```julia-repl
julia> membership([1, 1], roadmap)
Region 2
========
• 1 routing point(s)
• morse_indices → [0]
• χ → 1
```

The resulting roadmap is illustrated by the following picture.

<img src="figures/quadratic.svg" height="200px"/>

`region_samples(roadmap)` returns one point of each region.

The monodromy runs in parallel when Julia is started with several threads, for example `julia -t 8`.

To reproduce a result exactly, pass `seed` to `ProjectedHypersurface`, `RoutingFunction` and `critical_points`.

The equations have to be reduced: a component of higher multiplicity is an error, since its part of the hypersurface would be missed.

### Plotting

Plotting is loaded only when needed. Install `Plots` and `ImplicitPlots` and load them next to the package:

```julia
using ProjectedHypersurfaces, Plots, ImplicitPlots
generate_plot(r, result, roadmap)
```

## Further examples

The following pictures show gradient roadmaps for other examples of discriminants. Code for computing the roadmaps with `ProjectedHypersurfaces.jl` can be found in the `examples` directory. The examples have their own environment; from the root of the repository run

```
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples examples/quadratic.jl
```

<p align="center"><img src="figures/cubic.svg" height="180px"/><img src="figures/kuramoto_zoomed_in.svg" height="180px"/><img src="figures/3RPR_zoomed_in.svg" height="180px"/></p>

## Dependencies
The code relies on the following Julia packages:
- `HomotopyContinuation.jl` (for numerical algebraic geometry)
- `OrdinaryDiffEq.jl` (for gradient flow)
- `Graphs.jl` (for building the connectivity graph).

## Statement on AI use
This repository was developed with the assistance of AI tools, including large language models such as Codex and GitHub Copilot, which have been used to assist with tasks such as code review, memory allocation optimization, documentation, and minor code generation for routine tasks. The authors have reviewed, edited, and verified the outputs from these tools, and take full responsibility for the correctness.
