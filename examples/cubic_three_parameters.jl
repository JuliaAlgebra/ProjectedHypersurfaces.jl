using Random, Plots, ImplicitPlots, ProjectedHypersurfaces

Random.seed!(0x8b868320)

# The discriminant of x^3 + a * x^2 + b*x + γ is
# 4*a^3*γ - a^2*b^2 - 18*a*b*γ + 4*b^3 + 27*γ^2

# Incidence variety of discriminant
@var a b γ x
f = x^3 + a * x^2 + b * x + γ
F = System([f; differentiate(f, x)], variables=[a, b, γ, x])

# Set up projected hypersurface
projection_variables = [a; b; γ]
k = length(projection_variables)
h = ProjectedHypersurface(F, projection_variables)

# Degree of discriminant
d = degree(h)
println("Degree of discriminant: $d")

# Routing gradient
c = 10 .* randn(k)
r = RoutingFunction(h; c=c)

# Critical points
routing_result = critical_points(r)
pts = routing_points(routing_result)
res = result(routing_result)
mon_res = monodromy_result(routing_result)

# Connecting critical points
roadmap = gradient_roadmap(r, routing_result)
G = partition(roadmap)
idx = morse_indices(roadmap)
failures = failed_info(roadmap)
println("Connected components: $(G)")
println("Indicies: $(idx)")
println("Failed info: $(failures)")
println()

generate_plot(r, routing_result, roadmap;
    root_counting_system=System([x^3 + a * x^2 + b * x + γ], variables=[x], parameters=[a; b; γ])
)
