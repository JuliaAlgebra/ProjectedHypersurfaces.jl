export GradientRoadmap,
    gradient_roadmap

export return_code,
    regions,
    partition,
    morse_indices,
    failed_info,
    nregions

export Region,
    routing_points,
    routing_point_indices,
    euler_characteristic,
    number

export membership, routing_function, sample_point, region_samples

### This is adapted from https://github.com/JuliaAlgebra/HypersurfaceRegions.jl/blob/main/src/partition.jl


# return index and unstable eigenvectors of the hessian
function index_unstable_eigenvector!(u, U, ∇r, a)
    evaluate_and_jacobian!(u, U, ∇r, a)
    if is_almost_singular(U)
        return nothing, nothing, true
    end
    eigvals, eigvecs = LinearAlgebra.eigen!(real(U))
    eigvals = eigvals
    index = sum(eigvals .> 0)
    unstable_eigenvectors = eigvecs[:, eigvals.>0]
    return index, unstable_eigenvectors, false
end

function is_almost_singular(matrix::Matrix; threshold = 1e10)
    condition_number = LinearAlgebra.cond(matrix)
    return condition_number > threshold
end

## calculate the index and unstable eigenvectors of the critical points
function _index_list(∇r, crit_pts)
    index_list::Vector{Int} = []
    unstable_vector_list::Vector{Matrix{Float64}} = []
    k = size(∇r, 1)
    u = randn(ComplexF64, k)
    U = zeros(ComplexF64, k, k)

    for a in crit_pts
        index, unstable_eigenvectors, flag = index_unstable_eigenvector!(u, U, ∇r, a)
        if flag == true
            error("The Hessian is almost singular at the critical point $a.")
        end

        push!(index_list, index)
        push!(unstable_vector_list, unstable_eigenvectors)
    end

    return index_list, unstable_vector_list
end


# input a list, output a list of indices that have the same value in the list
function partition_indices(lst)
    regions = Dict()
    for (index, element) in enumerate(lst)
        if haskey(regions, element)
            push!(regions[element], index)
        else
            regions[element] = [index]
        end
    end
    return regions
end


### Adapted from the `Region` struct in
### https://github.com/JuliaAlgebra/HypersurfaceRegions.jl/blob/main/src/output.jl

@doc raw"""
    Region

A single region of a [`RoutingFunction`](@ref) `r`, i.e. one connected component
of critical points as computed by [`gradient_roadmap`](@ref).
Modelled after the `Region` struct in
[HypersurfaceRegions.jl](https://github.com/JuliaAlgebra/HypersurfaceRegions.jl).

A `Region` bundles the routing points lying in the region together with their
Morse indices, the Euler characteristic of the region, and a region number. The
routing points are the **real** critical points of `r` (a subset of its complex
critical points). The routing function `r` is stored so that a point in the
parameter space can be flowed to a routing point in a membership test.

# Fields
- `routing_points::Vector{Vector{Float64}}`: the routing points in the region.
- `routing_point_indices::Vector{Int}`: the position of each routing point in the
  list of routing points the region was computed from.
- `morse_indices::Vector{Int}`: the Morse index of each routing point.
- `χ::Int`: the Euler characteristic of the region, `∑ᵢ (-1)^μᵢ`.
- `r::RoutingFunction`: the routing function whose routing points these are.
- `region_number::Int`: the index of this region within the roadmap.

See also [`routing_points`](@ref), [`routing_point_indices`](@ref),
[`morse_indices`](@ref), [`euler_characteristic`](@ref) and [`number`](@ref).
"""
struct Region
    routing_points::Vector{Vector{Float64}}
    routing_point_indices::Vector{Int}
    morse_indices::Vector{Int}
    χ::Int
    r::RoutingFunction
    region_number::Int
end

@doc raw"""
    Region(routing_points, morse_indices, r::RoutingFunction, region_number;
           routing_point_indices = 1:length(routing_points))

Construct a [`Region`](@ref) from its routing points and their Morse indices,
computing the Euler characteristic `χ = ∑ᵢ (-1)^μᵢ` automatically.

`routing_point_indices` records where each routing point sits in the list of
routing points the region was carved out of; it defaults to `1:n`, which is the
right answer when the region is built directly from a standalone list of points.
"""
function Region(
    routing_points::AbstractVector{<:AbstractVector{<:Real}},
    morse_indices::AbstractVector{<:Integer},
    r::RoutingFunction,
    region_number::Integer;
    routing_point_indices::AbstractVector{<:Integer} = 1:length(routing_points),
)
    @assert length(routing_points) == length(morse_indices) "There must be one Morse index per routing point"
    @assert length(routing_points) == length(routing_point_indices) "There must be one routing point index per routing point"
    χ = sum(μ -> (-1)^μ, morse_indices; init = 0)
    Region(
        [Float64.(c) for c in routing_points],
        collect(Int, routing_point_indices),
        collect(Int, morse_indices),
        χ,
        r,
        Int(region_number),
    )
end

@doc raw"""
    routing_points(C::Region)

Return the routing points (real critical points) of the routing function that
lie in the region `C`.
"""
routing_points(C::Region) = C.routing_points

@doc raw"""
    routing_point_indices(C::Region)

Return the position of each routing point of `C` within the list of routing
points the region was computed from.
"""
routing_point_indices(C::Region) = C.routing_point_indices

@doc raw"""
    morse_indices(C::Region)

Return the Morse index of each critical point in the region `C`.
"""
morse_indices(C::Region) = C.morse_indices

@doc raw"""
    euler_characteristic(C::Region)

Return the Euler characteristic `∑ᵢ (-1)^μᵢ` of the region `C`.
"""
euler_characteristic(C::Region) = C.χ

@doc raw"""
    sample_point(C::Region)

Return a point of the region `C`: a routing point of index 0 if there is one.
"""
function sample_point(C::Region)
    i = findfirst(==(0), C.morse_indices)
    C.routing_points[something(i, 1)]
end

@doc raw"""
    number(C::Region)

Return the number identifying the region `C` within its roadmap.
"""
number(C::Region) = C.region_number

function Base.show(io::IO, C::Region)
    header = "Region $(number(C))"
    println(io, header)
    println(io, "="^length(header))
    println(io, "• $(length(routing_points(C))) routing point(s)")
    println(io, "• morse_indices → ", morse_indices(C))
    print(io, "• χ → ", euler_characteristic(C))
end


@doc raw"""
    GradientRoadmap

Result returned by [`gradient_roadmap`](@ref). Use [`regions`](@ref) for the
[`Region`](@ref) objects, [`partition`](@ref) for the partition of routing point indices,
and [`failed_info`](@ref) for failed connection attempts.
"""
struct GradientRoadmap{F}
    regions::Vector{Region}
    routing_function::RoutingFunction
    routing_points::Vector{Vector{Float64}}
    morse_indices::Vector{Int}
    failed_info::F
    return_code::Symbol
end

@doc raw"""
    regions(R::GradientRoadmap)

Return the connected components of `R` as a vector of [`Region`](@ref) objects.

Each region carries the coordinates of its routing points, their Morse indices,
the Euler characteristic, and the routing function, so the returned vector is
self-contained and can be passed directly to [`membership`](@ref).
"""
regions(R::GradientRoadmap) = R.regions

@doc raw"""
    routing_points(R::GradientRoadmap)

Return the routing points (real critical points) of the routing function that
lie in the region `R`.
"""
routing_points(R::GradientRoadmap) = R.routing_points

@doc raw"""
    routing_function(R::GradientRoadmap)

Return the routing function of the gradient roadmap `R`.
"""
routing_function(R::GradientRoadmap) = R.routing_function

@doc raw"""
    partition(R::GradientRoadmap)

Return the partition of the indices of the routing points induced by the regions.

The ordering of the blocks of the partition is the same as the ordering of the regions
in the output of [`regions`](@ref).
"""
partition(R::GradientRoadmap) = [routing_point_indices(C) for C in regions(R)]

@doc raw"""
    morse_indices(result::GradientRoadmap)

Return the Morse index computed for each routing point, or `nothing` if the
roadmap failed before indices were available.
"""
morse_indices(R::GradientRoadmap) = R.morse_indices

@doc raw"""
    failed_info(R::GradientRoadmap)

Return information collected from failed connection attempts.

"""
failed_info(R::GradientRoadmap) = R.failed_info

@doc raw"""
    return_code(R::GradientRoadmap)

Return a symbolic status code for a gradient roadmap. It can take two values:
* `:success` if all connection attempts succeeded
* `:partial_success` if some connection attempts failed, or if a region has no routing
  point of index 0 (which means that routing points or connections are missing)

"""
return_code(R::GradientRoadmap) = R.return_code

@doc raw"""
    region_samples(R::GradientRoadmap)

Return one point of each region, in the order of [`regions`](@ref). See [`sample_point`](@ref).
"""
region_samples(R::GradientRoadmap) = map(sample_point, regions(R))

@doc raw"""
    nregions(R::GradientRoadmap)

Return the number of connected components in the gradient roadmap.
"""
nregions(R::GradientRoadmap) = length(regions(R))

function Base.show(io::IO, R::GradientRoadmap)
    header = "Gradient roadmap of a hypersurface complement"
    println(io, header)
    println(io, "="^length(header))
    println(io, "• $(nregions(R)) connected component(s)")
    println(io, "• $(length(routing_points(R))) routing point(s)")
    println(io, "• return_code → :$(return_code(R))")
end

# Wrap each connected component (a vector of indices into `crit_pts`) in a `Region`.
function _regions_from_components(
    component_indices,
    index_list,
    r::RoutingFunction,
    crit_pts::AbstractVector{<:AbstractVector{<:Real}},
)
    map(enumerate(component_indices)) do (i, component)
        Region(
            [crit_pts[j] for j in component],
            [index_list[j] for j in component],
            r,
            i;
            routing_point_indices = component,
        )
    end
end


@doc raw"""
    gradient_roadmap(
        r::RoutingFunction,
        crit_pts::AbstractVector{<:AbstractVector{<:Real}},
        epsilon::Float64 = 1e-6,
        reltol::Float64 = 1e-6,
        abstol::Float64 = 1e-9;
        verbose = true,
    )

Partition a collection `crit_pts` of critical points of a routing function `r` into connected components via gradient flow.
The function returns a [`GradientRoadmap`](@ref) containing the connected components, Morse indices, and any failed connection attempts.
Set `verbose = false` to hide the progress bars.
"""
function gradient_roadmap(
    r::RoutingFunction,
    crit_pts::AbstractVector{<:AbstractVector{<:Real}},
    epsilon::Float64 = 1e-6,
    reltol::Float64 = 1e-6,
    abstol::Float64 = 1e-9;
    verbose::Bool = true,
)

    ∇r = RoutingGradient(r)

    index_list, unstable_eigenvector_list = _index_list(∇r, crit_pts)

    ode_log! = set_up_ode(∇r)

    graph = Graphs.SimpleGraph(length(crit_pts))
    connectivity_status = zeros(Int, length(crit_pts))
    critical_points_indices = collect(1:length(crit_pts))

    # count the number of index 0 critical points
    count_index_0 = sum([index == 0 for index in index_list])

    if count_index_0 == 1
        # we do not need to do any path tracking in this case
        return GradientRoadmap(
            _regions_from_components([critical_points_indices], index_list, r, crit_pts),
            r,
            crit_pts,
            index_list,
            [],
            :success,
        )
    end

    failed_info_list = []
    ProgressMeter.@showprogress enabled = verbose for i = 1:length(index_list)
        if connectivity_status[i] == 0 && index_list[i] == 1
            # need to do path tracking in two directions
            critical_point_index = critical_points_indices[i]
            unstable_eigenvector = unstable_eigenvector_list[critical_point_index]
            pair_pos, failed_info_pos = limit_critical_point_from_critical_point(
                ode_log!,
                crit_pts,
                i,
                index_list,
                unstable_eigenvector,
                epsilon,
                reltol,
                abstol,
                _region_guard(r, crit_pts[i]),
            )
            if isempty(failed_info_pos)
                Graphs.add_edge!(graph, pair_pos[1], pair_pos[2])
            else
                push!(
                    failed_info_list,
                    [critical_point_index, epsilon, unstable_eigenvector, failed_info_pos],
                )
            end

            pair_neg, failed_info_neg = limit_critical_point_from_critical_point(
                ode_log!,
                crit_pts,
                i,
                index_list,
                unstable_eigenvector,
                -epsilon,
                reltol,
                abstol,
                _region_guard(r, crit_pts[i]),
            )

            if isempty(failed_info_neg)
                Graphs.add_edge!(graph, pair_neg[1], pair_neg[2])
            else
                push!(

                    failed_info_list,
                    [critical_point_index, -epsilon, unstable_eigenvector, failed_info_neg],
                )
            end
            connectivity_status[i] = 1
        end
    end

    ProgressMeter.@showprogress enabled = verbose for i = 1:length(index_list)
        if connectivity_status[i] == 0 && index_list[i] > 1
            # track paths and stop whenever one path converges
            critical_point_index = critical_points_indices[i]
            sub_failed_info_list = []
            for v in eachcol(unstable_eigenvector_list[critical_point_index])
                pair, failed_info = limit_critical_point_from_critical_point(
                    ode_log!,
                    crit_pts,
                    i,
                    index_list,
                    v,
                    epsilon,
                    reltol,
                    abstol,
                    _region_guard(r, crit_pts[i]),
                )
                if isempty(failed_info)
                    Graphs.add_edge!(graph, pair[1], pair[2])
                    connectivity_status[i] = 1
                    sub_failed_info_list = []
                    break
                else
                    push!(
                        sub_failed_info_list,
                        [critical_point_index, epsilon, v, failed_info],
                    )
                end

                pair, failed_info = limit_critical_point_from_critical_point(
                    ode_log!,
                    crit_pts,
                    i,
                    index_list,
                    v,
                    -epsilon,
                    reltol,
                    abstol,
                    _region_guard(r, crit_pts[i]),
                )
                if isempty(failed_info)
                    Graphs.add_edge!(graph, pair[1], pair[2])
                    connectivity_status[i] = 1
                    sub_failed_info_list = []
                    break
                else
                    push!(
                        sub_failed_info_list,
                        [critical_point_index, epsilon, v, failed_info],
                    )
                end
            end

            if !isempty(sub_failed_info_list)
                push!(failed_info_list, sub_failed_info_list)
            end
        end
    end


    partition = Graphs.connected_components(graph)
    partition_critical_point_indices = Vector{Int}[]
    for par in partition
        push!(partition_critical_point_indices, @view(critical_points_indices[par]))
    end
    code = isempty(failed_info_list) ? :success : :partial_success

    # The routing function vanishes on the hypersurface and at infinity, so it attains a
    # maximum on every region. A region without one shows that something was missed.
    if any(c -> all(j -> index_list[j] != 0, c), partition_critical_point_indices)
        @warn "A region has no routing point of index 0: routing points or connections are missing."
        code = :partial_success
    end
    return GradientRoadmap(
        _regions_from_components(partition_critical_point_indices, index_list, r, crit_pts),
        r,
        crit_pts,
        index_list,
        failed_info_list,
        code,
    )
end

gradient_roadmap(
    r::RoutingFunction,
    result::RoutingPointsResult,
    args...;
    kwargs...,
) = gradient_roadmap(r, routing_points(result), args...; kwargs...)


### Adapted from the membership test in
### https://github.com/JuliaAlgebra/HypersurfaceRegions.jl/blob/main/src/membership.jl

@doc raw"""
    membership(p, regions::Vector{Region}; reltol = 1e-6, abstol = 1e-9)
    membership(p, R::GradientRoadmap; reltol = 1e-6, abstol = 1e-9)

Determine which [`Region`](@ref) a point `p` in the parameter space belongs to.

The point `p` is flowed by gradient ascent of the routing function until it
reaches a routing point; the region whose routing points contain that limit is
returned. All regions in `regions` are assumed to come from the same roadmap,
i.e. to share a common routing function (the one stored on the first region).

Returns `nothing` if `regions` is empty or if the gradient flow does not converge
to one of the known routing points.

Options:
* `reltol = 1e-6`, `abstol = 1e-9`: parameters for the accuracy of the ODE solver.
"""
function membership(
    p::AbstractVector{<:Real},
    regions::AbstractVector{Region};
    reltol::Float64 = 1e-6,
    abstol::Float64 = 1e-9,
)
    isempty(regions) && return nothing

    r = first(regions).r
    ∇r = RoutingGradient(r)
    ode_log! = set_up_ode(∇r)

    # flatten the routing points of all regions into a single list
    all_routing_points = reduce(vcat, routing_points(C) for C in regions)

    start = Float64.(p)
    routing_point_index, _ = limit_critical_point(
        ode_log!, start, all_routing_points, reltol, abstol, _region_guard(r, start),
    )

    if routing_point_index == -1
        return nothing
    end

    end_routing_point = all_routing_points[routing_point_index]
    for C in regions
        if end_routing_point in routing_points(C)
            return C
        end
    end
    return nothing
end

membership(p::AbstractVector{<:Real}, R::GradientRoadmap; kwargs...) =
    membership(p, regions(R); kwargs...)

# Earlier argument order.
function membership(R::GradientRoadmap, p::AbstractVector{<:Real}; kwargs...)
    Base.depwarn("`membership(roadmap, p)` is deprecated, use `membership(p, roadmap)`.", :membership)
    membership(p, R; kwargs...)
end
function membership(R::AbstractVector{Region}, p::AbstractVector{<:Real}; kwargs...)
    Base.depwarn("`membership(regions, p)` is deprecated, use `membership(p, regions)`.", :membership)
    membership(p, R; kwargs...)
end
