
export critical_points

export RoutingPointsResult,
    routing_points,
    complex_critical_points,
    result,
    monodromy_result

import HomotopyContinuation: MonodromyOptions, UniquePoints
import HomotopyContinuation: solutions, real_solutions, nsolutions, results

@doc raw"""
    critical_points(r, S0, rhs0; kwargs...)

Find critical points of the routing function using monodromy and gradient flow.
Returns a [`RoutingPointsResult`](@ref).

Start solutions are first collected by applying Newton's method to ``∇r = rhs0`` from `newton_start_points` and gradient flow to ``∇r = 0`` from `flow_start_points`. The two lists are independent, and their default lengths do not depend on the number of projection variables ``k``.

# Keyword arguments
- `verbose = true`: print progress information.
- `threading = Threads.nthreads() > 1`: track the monodromy paths in parallel. Start Julia with several threads, e.g. `julia -t 4`.
- `seed = nothing`: an integer makes the computation reproducible. It reseeds the global random number generator and disables multithreading.
- `flow_start_points`: list of real vectors of length `k` for gradient flow (default: 100 independent standard normal points). Pass `[]` to skip gradient flow.
- `newton_start_points`: list of vectors of length `k` for Newton's method (default: 10 independent standard normal points). Pass `[]` to skip Newton's method.
- `monodromy_at_zero = false`: run monodromy at the right-hand side ``0`` instead of a random one.
- `max_loops_no_progress = 15`: maximum number of consecutive monodromy loops generated without finding new solutions when using the default monodromy options.
- `options`: `MonodromyOptions` for the monodromy solver. If supplied explicitly, these options take precedence over `max_loops_no_progress`.

# Example
```julia
flow_points = [collect(p) for p in Iterators.product(fill(-2:1:2, nvariables(r))...)]
critical_points(r; flow_start_points = flow_points, newton_start_points = [])
```
"""
function critical_points(
    r::RoutingFunction,
    S0::Union{AbstractVector{<:AbstractVector{<:Number}},Nothing} = nothing,
    rhs0::Union{AbstractVector{<:Number},Nothing} = nothing;
    verbose = true,
    seed::Union{Integer,Nothing} = nothing,
    threading::Bool = Threads.nthreads() > 1 && isnothing(seed),
    flow_start_points = nothing,
    newton_start_points = nothing,
    monodromy_at_zero = false,
    max_loops_no_progress = 15,
    options = MonodromyOptions(
        parameter_sampler = p -> 10 .* randn(ComplexF64, length(p)),
        max_loops_no_progress = max_loops_no_progress
    ),
)

    if !isnothing(seed)
        Random.seed!(seed)
        foreach(reset_fiber_cache!, r.H)
    end
    if isnothing(flow_start_points)
        flow_start_points = [randn(nvariables(r)) for _ in 1:100]
    end
    if isnothing(newton_start_points)
        newton_start_points = [randn(nvariables(r)) for _ in 1:10]
    end

    ∇r = RoutingGradient(r)

    # Step 1: Setup monodromy solver
    MS, H, S0, rhs0 = _setup_monodromy_solver(
        ∇r, S0, rhs0;
        monodromy_at_zero = monodromy_at_zero,
        options = options,
    )

    # Step 2: Expand start solutions via Newton's method and gradient flow
    S0, new_pts = _expand_start_solutions(
        ∇r, H, S0, rhs0;
        verbose = verbose,
        flow_start_points = flow_start_points,
        newton_start_points = newton_start_points,
        monodromy_at_zero = monodromy_at_zero,
        threading = threading,
    )

    # Step 3: Solve and trace to critical points
    return _solve_and_trace(
        ∇r, MS, H, S0, rhs0, new_pts;
        monodromy_at_zero = monodromy_at_zero,
        verbose = verbose,
        threading = threading,
    )
end

"""
    _setup_monodromy_solver(∇r, S0, rhs0; monodromy_at_zero, options)

Set up the monodromy solver and initial start pair.
Returns (MS, H, S0, rhs0) where MS is the MonodromySolver, H is the homotopy,
S0 are the start solutions, and rhs0 is the target parameters.
"""
function _setup_monodromy_solver(
    ∇r::RoutingGradient,
    S0::Union{AbstractVector{<:AbstractVector{<:Number}},Nothing} = nothing,
    rhs0::Union{AbstractVector{<:Number},Nothing} = nothing;
    monodromy_at_zero = false,
    options = MonodromyOptions(
        parameter_sampler = p -> 10 .* randn(ComplexF64, length(p)),
        max_loops_no_progress = 15
    ),
)
    k = size(∇r, 2) # number of variables
    p1 = zeros(k)
    q1 = randn(k)
    H = RoutingPointsHomotopy(∇r, p1, q1)

    MS = _monodromy_solver(H, options)

    #### set up start pair
    if !monodromy_at_zero
        if isnothing(rhs0) || isnothing(S0)
            s0 = randn(ComplexF64, k)
            rhs0 = evaluate(∇r, s0)
            S0 = [s0]
        end
    else
        rhs0 = zeros(k)
        if isnothing(S0)
            S0 = Vector{ComplexF64}[]
        end
    end

    return MS, H, S0, rhs0
end

"""
    _expand_start_solutions(∇r, H, S0, rhs0; verbose, flow_start_points, newton_start_points, monodromy_at_zero)

Expand S0 using Newton's method on ∇r=rhs0 and gradient flow followed by tracing from ∇r=0 to ∇r=rhs0.
The start-point lists are required; their defaults are chosen by `critical_points`.
Returns (S0, new_pts) where S0 is the expanded set of start solutions and new_pts are the points found at ∇r=0.
"""
function _expand_start_solutions(
    ∇r::RoutingGradient,
    H::RoutingPointsHomotopy,
    S0::AbstractVector{<:AbstractVector{<:Number}},
    rhs0::AbstractVector{<:Number};
    verbose = true,
    flow_start_points,
    newton_start_points,
    monodromy_at_zero = false,
    threading = Threads.nthreads() > 1,
)
    k = size(∇r, 2)
    new_pts = Vector{ComplexF64}[]
    for points in (flow_start_points, newton_start_points)
        all(p -> length(p) == k, points) || throw(DimensionMismatch("Start points must have length $k."))
    end
    if isempty(flow_start_points) && isempty(newton_start_points)
        return S0, new_pts
    end

    # First we try to find start solutions via blindly applying Newton's method to ∇r=rhs0.
    verbose && println("Expanding start solutions via Newton's method...")
    newton_success_count = 0
    start_pt = zeros(ComplexF64, k)
    ProgressMeter.@showprogress enabled = verbose for start_point in newton_start_points
            start_pt .= start_point # reuse the buffer without modifying the supplied point
            # Newton's method on each initial guess
            try
                pt = _newton(∇r, start_pt, rhs0; max_iters = 200)[2]
                if norm(evaluate(∇r, pt, rhs0)) < 1e-10
                    newton_success_count += 1
                    push!(new_pts, pt)
                end
            catch e
                continue
            end

    end

    num_newton_pts = 0
    if length(new_pts) > 0
        new_pts = HC.unique_points(new_pts)
        num_newton_pts += length(new_pts)
    end

    # since the points obtained via Newton's method are already solutions to ∇r=rhs0, we can directly add them to S0 if monodromy_at_zero is false
    if !monodromy_at_zero && !isempty(new_pts)
        S0 = HC.unique_points([S0; new_pts])
        # to avoid redundant work later, we remove the points found via Newton's method from new_pts so that we aren't tracing them using monodromy
        empty!(new_pts)
    end

    verbose && !isempty(newton_start_points) && println("Successful Newton's method attempts: $(newton_success_count) out of $(length(newton_start_points)) ($(round(newton_success_count / length(newton_start_points) * 100, digits=2))%)")
    verbose && println("Found $num_newton_pts solutions to ∇r(z)=rhs0.")
    
    # Now we try gradient flow
    g(x, param, t) = real(evaluate(∇r, x))
    tspan = (0.0, 1e4)
    
    verbose && println("Expanding the set of start solutions via gradient flow...")

    gradient_success_count = 0
    start_pt = zeros(k)
    ProgressMeter.@showprogress enabled = verbose for start_point in flow_start_points
        try
            start_pt .= start_point # reuse the buffer without modifying the supplied point
            prob = SciMLBase.ODEProblem(g, start_pt, tspan)
            sol = DE.solve(prob, reltol = 1e-6, abstol = 1e-6)
            convergence_point = last(sol.u)
            converged, improved_point = _newton(∇r, convergence_point, zeros(ComplexF64, k))
            converged || continue # skip points for which Newton didn't converge
            push!(new_pts, improved_point)
            gradient_success_count += 1                
        catch e
            continue
        end
    end
    if length(new_pts) > 0
        new_pts = HC.unique_points(new_pts)
    end
    verbose && !isempty(flow_start_points) && println("Successful gradient flow attempts: $(gradient_success_count) out of $(length(flow_start_points)) ($(round(gradient_success_count / length(flow_start_points) * 100, digits=2))%)")
    verbose && println("Found $(length(new_pts)) routing points via gradient flow.")

    isempty(new_pts) && return S0, new_pts

    if !monodromy_at_zero
        S0_new_sols = solutions(
            _track(H, new_pts, zeros(ComplexF64, length(rhs0)), rhs0; verbose, threading),
        )
        number_of_old_sols = length(S0)
        S0 = HC.unique_points([S0; S0_new_sols])
        verbose && println(
            "Traced to $(length(S0)-number_of_old_sols) additional start solutions for the monodromy.",
        )
    else
        S0 = [S0; new_pts]
    end

    return S0, new_pts
end

"""
    _solve_and_trace(∇r, MS, H, S0, rhs0, new_pts; monodromy_at_zero)

Perform monodromy solving and trace solutions to ∇r=0.
Returns a [`RoutingPointsResult`](@ref).
"""
function _solve_and_trace(
    ∇r::RoutingGradient,
    MS,
    H::RoutingPointsHomotopy,
    S0::AbstractVector{<:AbstractVector{<:Number}},
    rhs0::AbstractVector{<:Number},
    new_pts::AbstractVector{<:AbstractVector{<:Number}};
    monodromy_at_zero = false,
    verbose = true,
    threading = Threads.nthreads() > 1,
)
    ### Monodromy
    mon_result = _monodromy(MS, H, S0, rhs0; verbose, threading)

    ### Trace to ∇r=0
    if !monodromy_at_zero
        intermediate_rhs = randn(ComplexF64, length(rhs0))
        result_intermediate = _track(H, solutions(mon_result), rhs0, intermediate_rhs; verbose, threading)
        result = _track(H, solutions(result_intermediate), intermediate_rhs,
                        zeros(ComplexF64, length(rhs0)); verbose, threading)
        routing_points = real_solutions(result)

        # Make sure none of the routing points found via gradient flow are lost
        if !isempty(new_pts)
            routing_points = HC.unique_points([routing_points; real.(new_pts)])
        end
        return RoutingPointsResult(routing_points, result, mon_result, ∇r.r)
    else
        routing_points = real_solutions(results(mon_result))
        return RoutingPointsResult(routing_points, mon_result, mon_result, ∇r.r)
    end
end



@doc raw"""
    RoutingPointsResult

Result returned by [`critical_points`](@ref). Use [`routing_points`](@ref) for the
real routing points, [`result`](@ref) for the final result from tracking to to `∇r = 0`,
[`monodromy_result`](@ref) for the underlying monodromy computation.
"""
struct RoutingPointsResult{P,T,M}
    routing_points::P
    result::T
    monodromy_result::M
    r::RoutingFunction
end

@doc raw"""
    routing_points(result::RoutingPointsResult)

Return the real critical points used for routing.
"""
routing_points(R::RoutingPointsResult) = R.routing_points

@doc raw"""
    result(result::RoutingPointsResult)

Return the final HomotopyContinuation result obtained by tracing to ∇r = 0.
"""
result(R::RoutingPointsResult) = R.result

@doc raw"""
    complex_critical_points(result::RoutingPointsResult)

Return the complex critical points of the routing function (the real points are routing points).
"""
complex_critical_points(R::RoutingPointsResult) = solutions(R.result)

@doc raw"""
    monodromy_result(result::RoutingPointsResult)

Return the underlying monodromy computation result.
"""
monodromy_result(R::RoutingPointsResult) = R.monodromy_result


function Base.show(io::IO, R::RoutingPointsResult)
    npts = length(routing_points(R))
    println(io, "Routing points result with $npts routing point(s)")
end
