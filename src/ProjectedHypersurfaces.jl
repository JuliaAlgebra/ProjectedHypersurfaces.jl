module ProjectedHypersurfaces
using HomotopyContinuation, LinearAlgebra, ProgressMeter
# `import` rather than `using`: the SciML packages export their own `solve`, which would
# make `solve` ambiguous and hide HomotopyContinuation's from users of this package.
import OrdinaryDiffEq, SciMLBase
import Random
import Graphs

const HC = HomotopyContinuation
const DE = OrdinaryDiffEq

# Extend these instead of defining separate functions of the same name, so that they keep
# working on the types of HomotopyContinuation.
import HomotopyContinuation: decompose, degree, membership, system, trace_test
@static if isdefined(HomotopyContinuation, :track!)
    import HomotopyContinuation: track!
end

import HomotopyContinuation.evaluate!
import HomotopyContinuation.evaluate_and_jacobian!
import HomotopyContinuation.evaluate
import HomotopyContinuation.taylor!
import HomotopyContinuation: InterpretedSystem, TaylorVector
import HomotopyContinuation.ModelKit.evaluate
import HomotopyContinuation.ModelKit.nvariables
import HomotopyContinuation.ModelKit.variables
import HomotopyContinuation.ModelKit.parameters

using Reexport: @reexport
@reexport using HomotopyContinuation

include("compat.jl")
@static HC_V3 || include("restriction_to_line_system.jl")
include("pseudo_witness_sets.jl")
include("gradient_cache.jl")
include("hypersurfaces.jl")
include("interpolation.jl")
include("routing_functions.jl")
include("homotopy.jl")
include("critical_points.jl")
include("threading.jl")
@static HC_V3 && include("routing_solver_v3.jl")
include("ode_solving.jl")
include("regions.jl")
include("plotting.jl")

function __init__()
    Base.Experimental.register_error_hint(_plotting_hint, MethodError)
end



end
