export generate_plot

# The methods are defined in `ext/ProjectedHypersurfacesPlotsExt.jl`, which Julia loads
# together with Plots and ImplicitPlots.
@doc raw"""
    generate_plot(r::RoutingFunction, result::RoutingPointsResult, roadmap::GradientRoadmap; kwargs...)
    generate_plot(r, routing_points, partition, morse_indices; kwargs...)

Plotting requires `using Plots, ImplicitPlots`.

Plot contours of the routing function, the flows leaving the routing points of positive
index, and the routing points. Only two-dimensional parameter spaces are supported; for
other dimensions a warning is shown and `nothing` is returned.

Some keyword arguments:

- `h`: a function `h(x, y)` defining the hypersurface; if given, its zero set is drawn.
- `xlims`, `ylims`: the plotted window (default: around the routing points).
- `plot_contour = true`, `contour_stepsize = 0.01`, `contour_levels = 50`.
- `root_counting_system` or `root_count_fn`: annotate each routing point with a number of
  real solutions.
"""
function generate_plot end

function _plotting_hint(io, exc, args...)
    if exc.f === generate_plot && isnothing(Base.get_extension(@__MODULE__, :ProjectedHypersurfacesPlotsExt))
        print(io, "\nPlotting requires `using Plots, ImplicitPlots`.")
    end
end
