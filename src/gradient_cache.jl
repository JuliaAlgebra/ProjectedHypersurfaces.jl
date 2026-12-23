# Buffers for evaluating a projected hypersurface.
#
# The hypersurface is restricted to lines p + t * b with fixed direction b. The fibre over p
# consists of the points w = [t; u] with F([p + t * b; u]) = 0, one for each of the
# deg(h) intersections, and h(p) = C(b) * ∏ (-t). All derivatives of log(h) follow from the
# derivatives of the fibre with respect to p (Breiding et al., Theorem 3.9), which only
# need the Jacobian and second order Taylor coefficients of F.
mutable struct GradientCache{T}
    line_hypersurface_intersections::Vector{Vector{T}}
    F::InterpretedSystem
    x::Vector{T} # ambient point [p + t * b; u]
    residual::Vector{T} # F(x)
    Jx::Matrix{T} # Jacobian of F at x
    Jw::Matrix{T} # Jacobian with respect to w = [t; u]
    λ::Vector{T} # adjoint solution Jwᵀ λ = e₁
    Z::Matrix{T} # ∂w/∂p
    V::Matrix{T} # ∂x/∂p
    taylor_x::TaylorVector{3,T}
    taylor_diagonal::Matrix{T} # second order coefficients along the columns of V
    taylor_mixed::Vector{T}
    ipiv::Vector{LinearAlgebra.LAPACK.BlasInt} # allocation for pivot for lu! in place linear solving
    gradient_temp::Vector{T}
    Hess_temp::Matrix{T}
    # A path-local moving copy of the pseudo-witness fibre.  Consecutive calls made by
    # an outer path tracker are close, so continuing this fibre is much cheaper than
    # restarting at the original witness slice for every evaluation.
    fiber_point::Vector{T}
    fiber_solutions::Vector{Vector{T}}
    fiber_scratch::Vector{Vector{T}}
    warm_fiber_tracking::Bool
    fiber_valid::Bool
    fiber_regular::Bool
    fiber_evaluations::Int
    fiber_exact_hits::Int
    fiber_warm_tracks::Int
    fiber_cold_tracks::Int
    fiber_fallbacks::Int
    fiber_failures::Int
    fiber_tracking_ns::UInt64
end

function GradientCache(PWS)
    d = degree(PWS)
    k = n_projection_variables(PWS)
    N, n = size(PWS.F)

    @assert N == n-k+1 "Unexpected length of system"

    # The restricted tracker stores [t; u], so each tracked point has length n - k + 1.
    GradientCache{ComplexF64}(
        [zeros(ComplexF64, N) for _ in 1:d],
        InterpretedSystem(PWS.F),
        zeros(ComplexF64, n),
        zeros(ComplexF64, N),
        zeros(ComplexF64, N, n),
        zeros(ComplexF64, N, N),
        zeros(ComplexF64, N),
        zeros(ComplexF64, N, k),
        zeros(ComplexF64, n, k),
        TaylorVector{3}(zeros(ComplexF64, 3, n)),
        zeros(ComplexF64, N, k),
        zeros(ComplexF64, N),
        Vector{LinearAlgebra.LAPACK.BlasInt}(undef, N),
        zeros(ComplexF64, k),
        zeros(ComplexF64, k, k),
        zeros(ComplexF64, k),
        [copy(z) for z in PWS.tZ],
        [similar(z) for z in PWS.tZ],
        true,
        false,
        false,
        0, 0, 0, 0, 0, 0,
        UInt64(0),
    )
end

@inline function _same_fiber_point(a, b)
    length(a) == length(b) || return false
    @inbounds for i in eachindex(a, b)
        a[i] == b[i] || return false
    end
    true
end

#Track the pseudo-witness fibre to `p`, reusing the most recent fibre when possible.
# Updates are transactional: a failed warm track is discarded and retried from the
# original witness slice.  An incomplete fibre is never used for differentiation.
# Return false on numerical tracking failure so evaluators can signal an
# undefined value to the outer tracker without aborting the other paths.
function track!(GC::GradientCache, PWS::PseudoWitnessSet, p)
    GC.fiber_evaluations += 1

    if GC.warm_fiber_tracking && GC.fiber_valid && _same_fiber_point(GC.fiber_point, p)
        GC.fiber_exact_hits += 1
        for i in eachindex(GC.line_hypersurface_intersections)
            copyto!(GC.line_hypersurface_intersections[i], GC.fiber_solutions[i])
            PWS.track_report[i] = true
        end
        return true
    end

    t0 = time_ns()
    success = false
    if GC.warm_fiber_tracking && GC.fiber_valid
        GC.fiber_warm_tracks += 1
        result = _track_fiber_from!(
            GC.fiber_scratch, PWS, GC.fiber_solutions, GC.fiber_point, p,
        )
        success, regular = result.succeeded, result.regular
        if !success
            GC.fiber_fallbacks += 1
        end
    end

    if !success
        GC.fiber_cold_tracks += 1
        result = _track_fiber_from!(GC.fiber_scratch, PWS, PWS.tZ, PWS.L.point, p)
        success, regular = result.succeeded, result.regular
    end
    GC.fiber_tracking_ns += UInt64(time_ns() - t0)

    if !success
        GC.fiber_failures += 1
        GC.fiber_valid = false
        GC.fiber_regular = false
        return false
    end

    copyto!(GC.fiber_point, p)
    for i in eachindex(GC.fiber_solutions)
        copyto!(GC.fiber_solutions[i], GC.fiber_scratch[i])
        copyto!(GC.line_hypersurface_intersections[i], GC.fiber_scratch[i])
        PWS.track_report[i] = true
    end
    GC.fiber_regular = regular
    GC.fiber_valid = GC.warm_fiber_tracking && regular
    true
end

function set_warm_fiber_tracking!(GC::GradientCache, enabled::Bool)
    GC.warm_fiber_tracking = enabled
    GC.fiber_valid = false
    GC
end

function reset_fiber_cache!(GC::GradientCache)
    GC.fiber_valid = false
    GC.fiber_evaluations = 0
    GC.fiber_exact_hits = 0
    GC.fiber_warm_tracks = 0
    GC.fiber_cold_tracks = 0
    GC.fiber_fallbacks = 0
    GC.fiber_failures = 0
    GC.fiber_tracking_ns = UInt64(0)
    GC
end

fiber_tracking_stats(GC::GradientCache) = (
    enabled = GC.warm_fiber_tracking,
    evaluations = GC.fiber_evaluations,
    exact_hits = GC.fiber_exact_hits,
    warm_tracks = GC.fiber_warm_tracks,
    cold_tracks = GC.fiber_cold_tracks,
    fallbacks = GC.fiber_fallbacks,
    failures = GC.fiber_failures,
    tracking_seconds = Float64(GC.fiber_tracking_ns) / 1e9,
)

