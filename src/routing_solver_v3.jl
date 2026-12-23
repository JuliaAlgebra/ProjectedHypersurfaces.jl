# Routing points with HomotopyContinuation v3.
#
# The routing gradient is not a polynomial system: it is evaluated by tracking a
# pseudo-witness fibre. HomotopyContinuation v3 offers no public way to run Newton's
# method, path tracking or monodromy on such a system, so this file implements them
# for the homotopy ∇log(r)(x) = t * p + (1 - t) * q.

# Result of a monodromy run or of tracking a set of paths.
struct RoutingPathResult
    solutions::Vector{Vector{ComplexF64}}
    parameters::Vector{ComplexF64}
end

solutions(R::RoutingPathResult) = R.solutions
results(R::RoutingPathResult) = R.solutions
nsolutions(R::RoutingPathResult) = length(R.solutions)
parameters(R::RoutingPathResult) = R.parameters
real_solutions(R::RoutingPathResult; tol = 1e-6) =
    [real.(x) for x in R.solutions if maximum(abs ∘ imag, x) < tol]

# Newton's method for ∇r(x) = rhs. Returns `(success, x)`.
function _routing_newton(∇r, x0, rhs; max_iters = 20, tol = 1e-12)
    k = size(∇r, 2)
    x = Vector{ComplexF64}(x0)
    u = zeros(ComplexF64, k)
    U = zeros(ComplexF64, k, k)
    for _ = 1:max_iters
        evaluate_and_jacobian!(u, U, ∇r, x)
        u .-= rhs
        all(isfinite, u) && all(isfinite, U) || return false, x
        factorization = lu!(U; check = false)
        issuccess(factorization) || return false, x
        Δ = factorization \ u
        all(isfinite, Δ) || return false, x
        x .-= Δ
        norm(Δ) <= tol * max(1.0, norm(x)) && return true, x
    end
    false, x
end

# Predictor-corrector tracking of a solution of ∇r(x) = p to a solution of ∇r(x) = q.
# Returns `nothing` if the path fails.
function _routing_track(∇r, x0, p, q; max_steps = 2_000, min_step = 1e-10, tol = 1e-8)
    k = size(∇r, 2)
    x = Vector{ComplexF64}(x0)
    u = zeros(ComplexF64, k)
    U = zeros(ComplexF64, k, k)
    Δp = q .- p

    # dx/ds = J⁻¹ (q - p); `nothing` if the Jacobian cannot be used
    function velocity(y)
        evaluate_and_jacobian!(u, U, ∇r, y)
        all(isfinite, U) || return nothing
        factorization = lu!(U; check = false)
        issuccess(factorization) ? factorization \ Δp : nothing
    end

    s = 0.0
    h = 0.05
    streak = 0
    for _ = 1:max_steps
        s >= 1.0 && break
        h = min(h, 1.0 - s)

        # RK4 predictor
        k1 = velocity(x)
        k2 = isnothing(k1) ? nothing : velocity(x .+ (h / 2) .* k1)
        k3 = isnothing(k2) ? nothing : velocity(x .+ (h / 2) .* k2)
        k4 = isnothing(k3) ? nothing : velocity(x .+ h .* k3)

        accepted = false
        if !isnothing(k4)
            y = x .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
            rhs = p .+ (s + h) .* Δp
            # Newton corrector. A large first correction indicates a risk of path jumping.
            for iter = 1:3
                evaluate_and_jacobian!(u, U, ∇r, y)
                u .-= rhs
                all(isfinite, u) && all(isfinite, U) || break
                factorization = lu!(U; check = false)
                issuccess(factorization) || break
                Δ = factorization \ u
                y .-= Δ
                relative = norm(Δ) / max(1.0, norm(y))
                iter == 1 && !(relative <= 1e-4) && break
                if relative <= tol
                    accepted = true
                    break
                end
            end
        end

        if accepted
            x = y
            s = h >= 1.0 - s ? 1.0 : s + h
            streak += 1
            if streak >= 3
                h *= 2
                streak = 0
            end
            norm(x) > 1e10 && return nothing
        else
            h /= 2
            streak = 0
            h < min_step && return nothing
        end
    end
    s >= 1.0 || return nothing

    success, x = _routing_newton(∇r, x, q)
    success ? x : nothing
end

# Tracking in parallel needs separate buffers and fibre trackers for each thread. The
# witness data is only read and can be shared.
function _worker_copy(h::ProjectedHypersurface)
    P = h.PWS
    tracker = _fiber_tracker(P.F, P.L.direction, P.k, P.L.point; compile = :mixed)
    PWS = PseudoWitnessSet{typeof(P.F),ComplexF64,typeof(tracker)}(
        P.F, P.k, P.L, P.generic_witness_set, P.W, P.πW, P.tZ, tracker,
        zeros(Bool, length(P.tZ)),
    )
    GC = GradientCache(PWS)
    GC.warm_fiber_tracking = h.GC.warm_fiber_tracking
    ProjectedHypersurface{typeof(GC)}(PWS, h.projection_vars, GC)
end

_worker_copy(r::RoutingFunction) = RoutingFunction(
    map(_worker_copy, r.H);
    e = r.e,
    c = r.c,
    g = isnothing(r.G) ? nothing : _expressions(r.G),
)

# Apply `f(∇r, x)` to all `items`, using one of the `workers` (copies of `∇r`) per task.
function _parallel_map(f, workers, items)
    length(workers) == 1 && return [f(only(workers), x) for x in items]
    out = Vector{Any}(undef, length(items))
    next = Threads.Atomic{Int}(1)
    @sync for ∇r in workers
        Threads.@spawn while true
            i = Threads.atomic_add!(next, 1)
            i > length(items) && break
            out[i] = f(∇r, items[i])
        end
    end
    out
end

function _routing_workers(∇r, threading)
    threading || return [∇r]
    [∇r; [RoutingGradient(_worker_copy(∇r.r)) for _ = 2:Threads.nthreads()]]
end

function _routing_track_all(∇r, starts, p, q; threading = false)
    workers = _routing_workers(∇r, threading && length(starts) > 1)
    endpoints = _parallel_map((∇w, x) -> _routing_track(∇w, x, p, q), workers, starts)
    RoutingPathResult(
        Vector{ComplexF64}[x for x in endpoints if !isnothing(x)],
        Vector{ComplexF64}(q),
    )
end

# Monodromy for ∇r(x) = rhs: track the known solutions along random loops in rhs-space.
function _routing_monodromy(∇r, S0, rhs0, options; threading = false)
    base = Vector{ComplexF64}(rhs0)
    found = Vector{ComplexF64}[]
    add!(x) =
        any(y -> norm(x - y) <= 1e-8 * max(1.0, norm(y)), found) ? false :
        (push!(found, x); true)
    for x in S0
        success, y = _routing_newton(∇r, x, base)
        success && add!(y)
    end

    target_reached() = !isnothing(options.expected) && length(found) >= options.expected
    sample() =
        isnothing(options.parameter_sampler) ? 10 .* randn(ComplexF64, length(base)) :
        Vector{ComplexF64}(options.parameter_sampler(base))

    workers = _routing_workers(∇r, threading)
    loops_without_progress = 0
    while !isempty(found) &&
          !target_reached() &&
          loops_without_progress < options.max_loops_no_progress
        q1, q2 = sample(), sample()
        function loop(∇w, x)
            y = _routing_track(∇w, x, base, q1)
            isnothing(y) && return nothing
            y = _routing_track(∇w, y, q1, q2)
            isnothing(y) && return nothing
            _routing_track(∇w, y, q2, base)
        end

        progress = false
        # with a target count, work in small batches so that we can stop early
        batch = isnothing(options.expected) ? length(found) : length(workers)
        for starts in collect(Iterators.partition(copy(found), batch))
            for y in _parallel_map(loop, workers, starts)
                isnothing(y) || (progress |= add!(y))
            end
            target_reached() && break
        end
        loops_without_progress = progress ? 0 : loops_without_progress + 1
    end

    RoutingPathResult(found, base)
end
