# Everything that differs between HomotopyContinuation v2 and v3 lives in this file
# (the routing-point solver that v3 additionally needs is in `routing_solver_v3.jl`).

const HC_V3 = !isdefined(HomotopyContinuation, :CompiledSystem)

# Points whose first coordinates differ by more than this cannot coincide.
_coincidence_gap(points; tol = 1e-8) =
    tol * max(1.0, maximum(x -> sum(abs, x), points; init = 0.0))

# Two paths that end at the same regular solution indicate that the tracker jumped from one
# path to another; anything computed from such a fibre would silently be wrong.
function _coinciding(x, y; tol = 1e-8)
    norm(x - y) <= tol * max(1.0, norm(x), norm(y))
end

# Mark regular paths that share their endpoint as failed. Singular endpoints are exempt,
# since there paths do meet. Returns `false` if any path was rejected.
function _reject_jumps!(points, report, singular)
    jumped = false
    gap = _coincidence_gap(points)
    for i in eachindex(points), j in 1:(i-1)
        # almost all pairs are told apart by their first coordinate alone
        abs(points[i][1] - points[j][1]) > gap && continue
        (singular[i] || singular[j]) && continue
        report[i] || report[j] || continue
        if _coinciding(points[i], points[j])
            report[i] = report[j] = false
            jumped = true
        end
    end
    !jumped
end

@static if HC_V3

    const FixedSystem = HC.InterpretedSystem
    # The system whose derivatives are needed; v3 has no compiled systems.
    const DerivativeSystem = HC.InterpretedSystem
    _fixed_system(F::System) = HC.InterpretedSystem(F)
    _expressions(F::FixedSystem) = expressions(F.system)

    ## Witness sets

    _witness_set(F, L, points) = HC.witness_set(F, L, points)

    # The polyhedral solve can report diverged paths as solutions, and v3 rejects a witness
    # set containing any point with a large residual. Refine the points with Newton's method
    # and drop those for which it does not converge.
    function _clean_points(F, L, points)
        G = HC.InterpretedSystem(F)
        A, b = L.extrinsic.A, L.extrinsic.b
        u = zeros(ComplexF64, size(F, 1))
        J = zeros(ComplexF64, size(F, 1), size(F, 2))
        refined = Vector{ComplexF64}[]
        for point in points
            x = Vector{ComplexF64}(point)
            step = Inf
            for _ = 1:3
                ModelKit.evaluate_and_jacobian!(u, J, G, x)
                all(isfinite, J) && all(isfinite, u) || break
                factorization = lu!([J; A]; check = false)
                issuccess(factorization) || break
                Δ = factorization \ [u; A * x - b]
                x -= Δ
                step = norm(Δ)
            end
            if step <= 1e-8 * max(1.0, norm(x)) && norm(x) < 1e10
                push!(refined, x)
            end
        end
        HC.unique_points(refined)
    end
    _witness_subspace(W) = W.slice
    _witness_points(W) = solutions(W)
    _decompose_witness_set(W) = HC.components(HC.decompose(W))
    _singular_solutions(result) =
        [HC.solution(r) for r in HC.path_results(result) if HC.is_singular(r)]

    ## Tracking of the pseudo-witness fibre

    # v3 tracks symbolic systems natively, so the restriction to the line is formed by substitution.
    struct FiberTracker{S<:System,T<:HC.Tracker}
        system::S
        tracker::T # reused for every fibre; retargeted before tracking
    end

    function _fiber_tracker(F::System, direction, k::Int, base_point; compile)
        vars = ModelKit.variables(F)
        @unique_var t p[1:k]
        w = vars[(k+1):end]
        restriction = [p .+ t .* direction; w]
        expressions_on_line = [subs(f, vars => restriction) for f in expressions(F)]
        system = System(expressions_on_line; variables = [t; w], parameters = p)
        H = HC.ParameterHomotopy(HC.InterpretedSystem(system), base_point, base_point)
        # Fibres are mostly close by, so first try to reach the target in one step.
        options = HC.TrackerOptions(initial_step = 1.0)
        FiberTracker(system, HC.Tracker(H; options))
    end

    const _SOLVE_LOCK = ReentrantLock()

    # Fills `dest` and `report`; returns whether all paths succeeded and ended at regular points.
    function _track_paths!(dest, report, fiber::FiberTracker, starts, p_start, p_target)
        HC.retarget_homotopy!(fiber.tracker.homotopy, p_start, p_target)
        succeeded = true
        for (i, start) in enumerate(starts)
            r = HC.track(fiber.tracker, start)
            ok = HC.is_success(r) && all(isfinite, r.x)
            ok && copyto!(dest[i], r.x)
            report[i] = ok
            succeeded &= ok
        end

        # The tracker alone neither has an endgame (needed at singular endpoints) nor detects
        # two paths jumping onto the same solution. `solve` does both, but is much more costly.
        succeeded && _distinct(dest) && return (; succeeded, regular = true)
        _track_with_solve!(dest, report, fiber, starts, p_start, p_target)
    end

    function _distinct(points)
        gap = _coincidence_gap(points)
        for i in eachindex(points), j in 1:(i-1)
            abs(points[i][1] - points[j][1]) > gap && continue
            _coinciding(points[i], points[j]) && return false
        end
        true
    end

    function _track_with_solve!(dest, report, fiber::FiberTracker, starts, p_start, p_target)
        # `solve` builds symbolic objects, which must not happen on two threads at once
        result = @lock _SOLVE_LOCK HC.solve(
            fiber.system,
            [copy(s) for s in starts];
            start_parameters = ComplexF64.(p_start),
            target_parameters = ComplexF64.(p_target),
            certify = :none,
            show_progress = false,
            threading = false,
        )
        succeeded = true
        regular = true
        for (i, r) in enumerate(HC.path_results(result))
            x = HC.solution(r)
            singular = HC.is_singular(r)
            ok = (HC.is_success(r) || singular) && all(isfinite, x)
            ok && copyto!(dest[i], x)
            report[i] = ok
            succeeded &= ok
            regular &= ok && !singular
        end
        singular_endpoints = map(HC.is_singular, HC.path_results(result))
        succeeded &= _reject_jumps!(dest, report, singular_endpoints)
        (; succeeded, regular)
    end

    ## Newton's method, path tracking and monodromy for the routing gradient
    # implemented in `routing_solver_v3.jl`

    _monodromy_solver(H, options) = options
    _monodromy(options, H, S0, rhs0; verbose, threading) =
        _routing_monodromy(H.∇r, S0, rhs0, options; threading)
    _newton(∇r, x, rhs; max_iters = 20) = _routing_newton(∇r, x, rhs; max_iters = max_iters)
    _track(H, starts, p, q; verbose = true, threading = false) =
        _routing_track_all(H.∇r, starts, ComplexF64.(p), ComplexF64.(q); threading)

else

    const FixedSystem = MixedSystem
    # The system whose derivatives are needed. Compiled code is faster than the interpreter.
    const DerivativeSystem = HC.CompiledSystem
    _fixed_system(F::System) = fixed(F)
    _expressions(F::FixedSystem) = F.compiled.system.expressions

    ## Witness sets

    _witness_set(F, L, points) = WitnessSet(HC.CompiledSystem(F), L, points)
    _clean_points(F, L, points) = points
    _witness_subspace(W) = W.L
    _witness_points(W) = W.R isa Vector{PathResult} ? solutions(W.R) : W.R
    _decompose_witness_set(W) = HC.decompose(W)
    _singular_solutions(result) = HC.solution.(HC.singular(result))

    ## Tracking of the pseudo-witness fibre

    function _fiber_tracker(F::System, direction, k::Int, base_point; compile)
        F_L = RestrictionToLineSystem(F, direction, k; compile = compile)
        HC.EndgameTracker(Tracker(ParameterHomotopy(F_L, base_point, base_point)))
    end

    # Fills `dest` and `report`; returns whether all paths succeeded and ended at regular points.
    function _track_paths!(dest, report, tracker, starts, p_start, p_target)
        start_parameters!(tracker, p_start)
        target_parameters!(tracker, p_target)
        succeeded = true
        regular = true
        singular_endpoints = falses(length(starts))
        for (i, start) in enumerate(starts)
            code = HC.track!(tracker, start, 1)
            copyto!(dest[i], tracker.state.solution)
            ok = HC.is_success(code) && all(isfinite, dest[i])
            report[i] = ok
            succeeded &= ok
            regular &= ok && !tracker.state.singular
            singular_endpoints[i] = tracker.state.singular
        end
        succeeded &= _reject_jumps!(dest, report, singular_endpoints)
        (; succeeded, regular)
    end

    ## Newton's method, path tracking and monodromy for the routing gradient

    function _monodromy_solver(H, options)
        ### Use monodromy to the system ∇r = rhs0 where we view the right-hand side are the parameters of the system
        trackers = [EndgameTracker(H)]
        x₀ = zeros(ComplexF64, size(H, 2))

        unique_points = UniquePoints(x₀, 1;)

        trace = zeros(ComplexF64, length(x₀) + 1, 3)
        P = Vector{ComplexF64}
        MS = HomotopyContinuation.MonodromySolver(
            trackers,
            HomotopyContinuation.MonodromyLoop{P}[],
            unique_points,
            ReentrantLock(),
            nothing,
            options,
            HomotopyContinuation.MonodromyStatistics(),
            trace,
            ReentrantLock(),
        )

        MS
    end

    _monodromy(MS, H, S0, rhs0; verbose, threading) =
        monodromy_solve(MS, S0, rhs0, rand(UInt32); show_progress = verbose, threading)

    function _newton(∇r, x, rhs; max_iters = 20)
        result = newton(∇r, x, rhs; max_iters = max_iters)
        HC.is_success(result), HC.solution(result)
    end

    function _track(H, starts, p, q; verbose, threading)
        start_parameters!(H, p)
        target_parameters!(H, q)
        HC.solve(H, starts; show_progress = verbose, threading)
    end

end
