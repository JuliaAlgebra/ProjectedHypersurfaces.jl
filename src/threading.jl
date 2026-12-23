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

# HomotopyContinuation v2 creates its thread-local trackers with `deepcopy`. A generic deep
# copy would also copy the symbolic expressions, which point to C++ objects.
Base.deepcopy_internal(H::RoutingPointsHomotopy, dict::IdDict) = get!(dict, H) do
    RoutingPointsHomotopy(RoutingGradient(_worker_copy(H.∇r.r)), copy(H.p), copy(H.q))
end
