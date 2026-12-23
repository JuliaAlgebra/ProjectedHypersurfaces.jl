# ProjectedHypersurfaces.jl

This repository implements "numerical elimination" techniques for representing, and computing the complement of, real hypersurfaces that arise through projection of a known variety.

It is based on the paper [Numerical Elimination: Computing Complements of Real Hypersurfaces Using Pseudo-Witness Sets](https://arxiv.org/abs/2601.04383) by Paul Breiding, John Cobb, Aviva Englander, Nayda Farnsworth, Jon Hauenstein, Oskar Henriksson, David Johnson, Jordy Lopez Garcia, and Deepak Mundayur.

How derivatives of the hypersurface are computed is explained in
[Numerical linear algebra for gradients and Hessians](derivatives.md).

## Projected hypersurfaces

```@autodocs
Modules = [ProjectedHypersurfaces]
Pages = ["hypersurfaces.jl"]
Private = false
Order = [:type, :function]
```

## Pseudo-witness sets

```@autodocs
Modules = [ProjectedHypersurfaces]
Pages = ["pseudo_witness_sets.jl"]
Private = false
Order = [:type, :function]
```

## Interpolation

```@autodocs
Modules = [ProjectedHypersurfaces]
Pages = ["interpolation.jl"]
Private = false
Order = [:type, :function]
```

## Routing functions and gradient roadmaps

```@autodocs
Modules = [ProjectedHypersurfaces]
Pages = ["routing_functions.jl", "critical_points.jl", "regions.jl"]
Private = false
Order = [:type, :function]
```

## Plotting

Plotting requires `using Plots, ImplicitPlots` in addition to `using ProjectedHypersurfaces`.

```@autodocs
Modules = [ProjectedHypersurfaces]
Pages = ["plotting.jl"]
Private = false
Order = [:type, :function]
```
