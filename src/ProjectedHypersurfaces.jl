module ProjectedHypersurfaces
using HomotopyContinuation, LinearAlgebra, OrdinaryDiffEq, SciMLBase, ProgressMeter
import Graphs

const HC = HomotopyContinuation
const DE = OrdinaryDiffEq

import HomotopyContinuation.evaluate!
import HomotopyContinuation.evaluate_and_jacobian!
import HomotopyContinuation.evaluate
import HomotopyContinuation.taylor!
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
@static HC_V3 && include("routing_solver_v3.jl")
include("ode_solving.jl")
include("regions.jl")
include("plotting.jl")



end
