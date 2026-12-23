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

function _routing_track_all(∇r, starts, p, q)
    endpoints = [_routing_track(∇r, x, p, q) for x in starts]
    RoutingPathResult(
        Vector{ComplexF64}[x for x in endpoints if !isnothing(x)],
        Vector{ComplexF64}(q),
    )
end

# Monodromy for ∇r(x) = rhs: track the known solutions along random loops in rhs-space.
function _routing_monodromy(∇r, S0, rhs0, options)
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

    loops_without_progress = 0
    while !isempty(found) &&
          !target_reached() &&
          loops_without_progress < options.max_loops_no_progress
        q1, q2 = sample(), sample()
        progress = false
        for x in copy(found)
            y = _routing_track(∇r, x, base, q1)
            isnothing(y) && continue
            y = _routing_track(∇r, y, q1, q2)
            isnothing(y) && continue
            y = _routing_track(∇r, y, q2, base)
            isnothing(y) && continue
            progress |= add!(y)
            target_reached() && break
        end
        loops_without_progress = progress ? 0 : loops_without_progress + 1
    end

    RoutingPathResult(found, base)
end
