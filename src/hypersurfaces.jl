export ProjectedHypersurface, 
log_evaluate,
log_gradient,
log_hessian,
degree,
membership,
trace_test,
sample_points,
decompose,
fiber_tracking_stats,
reset_fiber_cache!,
set_warm_fiber_tracking!

@doc raw"""
    ProjectedHypersurface{TC} <: HC.AbstractSystem


A hypersurface $\mathcal{H}$ in $\mathbb{C}^k$ that arises through projection of $(k-1)$-dimensional variety in a higher-dimensional ambient space.

The hypersurface $\mathcal{H}$ is represented by a pseudo-witness set.
"""
struct ProjectedHypersurface{TC} <: HC.AbstractSystem
    PWS::PseudoWitnessSet
    projection_vars::Vector{HC.Variable}
    GC::TC
end
function ProjectedHypersurface(
    F,
    projection_vars;
    PWS::Union{Nothing, PseudoWitnessSet} = nothing,
    start_system_for_PWS::Symbol = :polyhedral,
    compile::Union{Bool,Symbol} = :mixed,
    seed::Union{Integer,Nothing} = nothing,
    check_reduced::Bool = true,
)
    isnothing(seed) || Random.seed!(seed)

    all_vars = ModelKit.variables(F)
    x_vars = setdiff(all_vars, projection_vars)
    F_ordered = System(F.expressions, variables = [projection_vars; x_vars])
    k = length(projection_vars)
    if isnothing(PWS)
        PWS = PseudoWitnessSet(F_ordered, k; start_system = start_system_for_PWS, compile = compile,
                               threading = isnothing(seed) && Threads.nthreads() > 1,
                               check_reduced = check_reduced)
    end
    GC = GradientCache(PWS)

    ProjectedHypersurface{typeof(GC)}(PWS, projection_vars, GC)
end

@doc raw"""
    degree(h::ProjectedHypersurface)

Return the degree of the projected hypersurface `h`, that is, the number of points in its
pseudo-witness set.
"""
degree(h::ProjectedHypersurface) = degree(h.PWS)


@doc raw"""
    trace_test(h::ProjectedHypersurface)

Performs a trace test to verify completeness of the underlying pseudo-witness set and therefore correctness of the degree.
A value close to zero (e.g., in the order to 1e-16) indicates that the pseudo-witness set is likely complete.

See [`trace_test(::PseudoWitnessSet)`](@ref) for details.

"""
trace_test(h::ProjectedHypersurface) = trace_test(h.PWS)

@doc raw"""
    sample_points(h::ProjectedHypersurface, N::Int)

Generate a sample of `N` points from a projected hypersurface `h`. See also [`sample_points(::PseudoWitnessSet,::Int)`](@ref)
"""
sample_points(h::ProjectedHypersurface, N::Int) = sample_points(h.PWS, N::Int)

Base.show(io::IO, h::ProjectedHypersurface) = println(io, "Projected hypersurface of degree $(degree(h)) in ambient dimension $(nvariables(h))")
    
ModelKit.variables(h::ProjectedHypersurface{TC}) where {TC} = h.projection_vars
ModelKit.nvariables(h::ProjectedHypersurface{TC}) where {TC} = length(h.projection_vars)

@doc raw"""
    decompose(h::ProjectedHypersurface)

Decomposes the projected hypersurface `h` into its irreducible components. 
Returns a vector of [`ProjectedHypersurface`](@ref) objects, one for each component.

See [`decompose(::PseudoWitnessSet)`](@ref) for details.

"""
function decompose(h::ProjectedHypersurface)
    PWS_components = decompose(h.PWS)
    map(PWS_components) do PWS_comp
        ProjectedHypersurface(PWS_comp.F, h.projection_vars; PWS = PWS_comp)
    end
end


function Base.in(
    p::AbstractVector,
    h::ProjectedHypersurface;
    atol = sqrt(eps(Float64)),
    residual_atol = atol,
)
    length(p) == nvariables(h) || throw(ArgumentError("Expected $(nvariables(h)) coordinates."))

    PWS, GC = h.PWS, h.GC
    complete = track!(GC, PWS, p)

    # If some paths failed, extract the points we managed to get from fiber_scratch
    intersections = complete ? GC.line_hypersurface_intersections : GC.fiber_scratch

    direction_norm = norm(PWS.L.direction)
    for (track_succeeded, sol) in zip(PWS.track_report, intersections)
        if !track_succeeded || !all(isfinite, sol)
            continue
        end

        t = sol[1]
        w = sol[2:end]
        if abs(t) * direction_norm <= atol && norm(PWS.F([p; w])) <= residual_atol
            return true
        end
    end
    
    # To assert non-membership, we need a complete witness set
    complete || error("Cannot determine membership: pseudo-witness fibre tracking failed.")

    false
end
membership(p, h::ProjectedHypersurface; kwargs...) = Base.in(p, h; kwargs...)

"""
    log_evaluate(h::ProjectedHypersurface, x, p = nothing)

Evaluate `log(abs(f(x)))`, up to an additive constant determined by the
pseudo-witness line, where `f` defines `h`.
The optional argument `p` is ignored.
"""
function log_evaluate(h::ProjectedHypersurface{TC}, x, p = nothing) where {TC}
    PWS, GC = h.PWS, h.GC

    track!(GC, PWS, x) || return NaN

    u = 0.0
    for w in GC.line_hypersurface_intersections
        u += log(abs(w[1]))
    end

    u
end

# Assemble the Jacobian of F with respect to w = [t; u] at the fibre point w, factorise it and
# solve the adjoint system Jwᵀ λ = e₁. Returns `false` if the Jacobian is singular.
function _factorize_fiber!(GC::GradientCache, PWS::PseudoWitnessSet, p, w)
    k = n_projection_variables(PWS)
    N, n = size(PWS.F)
    b = PWS.L.direction
    x, Jx, Jw, λ = GC.x, GC.Jx, GC.Jw, GC.λ

    t = w[1]
    @inbounds for i = 1:k
        x[i] = p[i] + t * b[i]
    end
    @inbounds for i = (k+1):n
        x[i] = w[i-k+1]
    end
    evaluate_and_jacobian!(GC.residual, Jx, GC.F, x)

    @inbounds for row = 1:N
        d = zero(ComplexF64)
        for i = 1:k
            d += Jx[row, i] * b[i]
        end
        Jw[row, 1] = d
    end
    @inbounds for col = 2:N, row = 1:N
        Jw[row, col] = Jx[row, k+col-1]
    end

    _, _, info = LinearAlgebra.LAPACK.getrf!(Jw, GC.ipiv)
    info == 0 || return false

    fill!(λ, zero(ComplexF64))
    λ[1] = one(ComplexF64)
    LinearAlgebra.LAPACK.getrs!('T', Jw, GC.ipiv, λ)
    true
end

function log_gradient!(u, h::ProjectedHypersurface{TC}, x, p = nothing) where {TC}

    PWS, GC = h.PWS, h.GC
    N = size(PWS.F, 1)
    k = n_projection_variables(PWS)

    u .= zero(eltype(u))

    if !track!(GC, PWS, x) || !GC.fiber_regular
        fill!(u, NaN)
        return nothing
    end

    # Adjoint implicit differentiation: ∂t/∂p = -λᵀ F_p, so one solve per fibre point
    # gives its contribution (∂t/∂p)/t to ∇log|h|.
    for (j, w) in enumerate(GC.line_hypersurface_intersections)

        PWS.track_report[j] || continue # skip if j-th track failed

        if !_factorize_fiber!(GC, PWS, x, w)
            fill!(u, NaN)
            return nothing
        end
        @inbounds for c = 1:k
            d = zero(ComplexF64)
            for row = 1:N
                d += GC.λ[row] * GC.Jx[row, c]
            end
            u[c] -= d / w[1]
        end
    end

    if !isnothing(p)
        @inbounds for ii = 1:length(u)
            u[ii] -= p[ii]
        end
    end

    nothing
end
"""
    log_gradient(h::ProjectedHypersurface, x, p = nothing)

Compute the gradient of `log(abs(f(x)))` for real `x`, where `f` defines `h`.
For complex `x`, return the analytic continuation `∇f(x) / f(x)`.
If supplied, subtract the offset vector `p` from the result.
"""
function log_gradient(h::ProjectedHypersurface{TC}, x, p = nothing) where {TC}
    k = nvariables(h)
    u = zeros(ComplexF64, k)
    log_gradient!(u, h, x, p)
    u
end

function log_gradient_and_hessian!(u, U, h::ProjectedHypersurface{TC}, x, p = nothing) where {TC}

    PWS, GC = h.PWS, h.GC
    N, n = size(PWS.F)
    k = n_projection_variables(PWS)
    b = PWS.L.direction
    Jw, λ, Z, V = GC.Jw, GC.λ, GC.Z, GC.V
    data, diagonal, mixed = GC.taylor_x.data, GC.taylor_diagonal, GC.taylor_mixed

    u .= zero(eltype(u))
    U .= zero(eltype(U))

    if !track!(GC, PWS, x) || !GC.fiber_regular
        fill!(u, NaN)
        fill!(U, NaN)
        return nothing
    end

    for (j, w) in enumerate(GC.line_hypersurface_intersections)

        PWS.track_report[j] || continue # skip if j-th track failed

        if !_factorize_fiber!(GC, PWS, x, w)
            fill!(u, NaN)
            fill!(U, NaN)
            return nothing
        end

        # first derivatives of the fibre point: Jw * Z = -F_p
        @inbounds for c = 1:k, row = 1:N
            Z[row, c] = -GC.Jx[row, c]
        end
        LinearAlgebra.LAPACK.getrs!('N', Jw, GC.ipiv, Z)

        # V[:, c] = ∂x/∂p_c for x = [p + t * b; u]
        @inbounds for c = 1:k
            for i = 1:k
                V[i, c] = (i == c) + Z[1, c] * b[i]
            end
            for i = (k+1):n
                V[i, c] = Z[i-k+1, c]
            end
        end

        # second order coefficients ½ D²F[v, v] along each column of V
        @inbounds for i = 1:n
            data[1, i] = GC.x[i]
            data[3, i] = 0
        end
        for c = 1:k
            @inbounds for i = 1:n
                data[2, i] = V[i, c]
            end
            # (HomotopyContinuation only returns the top coefficient for a `Vector`)
            taylor!(mixed, Val(2), GC.F, GC.taylor_x, nothing)
            copyto!(view(diagonal, :, c), mixed)
        end

        # ∂²t/∂p_r∂p_c = -λᵀ D²F[v_r, v_c], with the mixed terms obtained by polarisation
        t = w[1]
        for c = 1:k, r = 1:c
            d2 = zero(ComplexF64)
            if r == c
                @inbounds for row = 1:N
                    d2 += 2 * λ[row] * diagonal[row, c]
                end
            else
                @inbounds for i = 1:n
                    data[2, i] = V[i, r] + V[i, c]
                end
                taylor!(mixed, Val(2), GC.F, GC.taylor_x, nothing)
                @inbounds for row = 1:N
                    d2 += λ[row] * (mixed[row] - diagonal[row, r] - diagonal[row, c])
                end
            end
            value = -d2 / t - (Z[1, r] / t) * (Z[1, c] / t)
            U[r, c] += value
            r == c || (U[c, r] += value)
        end
        @inbounds for c = 1:k
            u[c] += Z[1, c] / t
        end
    end

    if !isnothing(p)
        @inbounds for ii = 1:length(u)
            u[ii] -= p[ii]
        end
    end

    nothing
end


function log_gradient_and_hessian(h::ProjectedHypersurface{TC}, x, p = nothing) where {TC}

    k = nvariables(h)
    u = zeros(ComplexF64, k)
    U = zeros(ComplexF64, k, k)
    log_gradient_and_hessian!(u, U, h, x, p)
    u, U
end

"""
    log_hessian(h::ProjectedHypersurface, x, p = nothing)

Compute the Hessian of `log(abs(f(x)))` for real `x`, where `f` defines `h`,
and its analytic continuation for complex `x`. The optional offset `p` does
not affect the Hessian.
"""
log_hessian(h::ProjectedHypersurface{TC}, x, p = nothing) where {TC} = log_gradient_and_hessian(h, x, p)[2]

"""
    fiber_tracking_stats(h::ProjectedHypersurface)

Return cumulative fibre-tracking diagnostics for this hypersurface evaluator.
"""
fiber_tracking_stats(h::ProjectedHypersurface) = fiber_tracking_stats(h.GC)

"""
    reset_fiber_cache!(h::ProjectedHypersurface)

Discard the cached pseudo-witness fibre and reset the statistics reported by
[`fiber_tracking_stats`](@ref).
"""
reset_fiber_cache!(h::ProjectedHypersurface) = reset_fiber_cache!(h.GC)

"""
    set_warm_fiber_tracking!(h::ProjectedHypersurface, enabled::Bool)

Choose whether an evaluation continues the fibre of the previous evaluation (`true`, the
default) or always tracks from the pseudo-witness set (`false`).
"""
set_warm_fiber_tracking!(h::ProjectedHypersurface, enabled::Bool) =
    set_warm_fiber_tracking!(h.GC, enabled)
