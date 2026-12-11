using Random, Plots, LinearAlgebra, ProjectedHypersurfaces

mkpath("./results/levins_culver_wg");

Random.seed!(1234)

# Incidence variety of the discriminant
@var y z α β γ δ
steady_state = [β*y*(1-y)-γ*y; δ*z*(1-y-z)-β*y*z-α*z]
F_radical = System([z*β*δ - z*γ*δ;
  y*β^2 - y*β*γ + y*β*δ - y*γ*δ + α*β - α*γ - β*δ + γ*δ;
  y*α*β - y*β*δ - α*β + α*γ + β*δ - γ*δ;
  y*z*β + y*z*δ + z^2*δ + z*α - z*δ;
  y^2*β - y*β + y*γ;
  y*z*δ^2 + z^2*δ^2 + z*α*δ - z*δ^2;
  y*z*α*γ - y*z*γ^2 - z^2*γ*δ - z*α*γ + z*γ*δ;
  z*α^2*β - z*α^2*γ + z*α*β^2 - 2*z*α*β*γ + z*α*γ^2],variables = [α; β; γ; δ; y;z]);


F_sq = System(RandomizedSystem(F_radical, 3)([α; β; γ; δ; y;z]), variables = [α; β; γ; δ; y;z])

Jac = differentiate(steady_state, [y,z]);
F = System([steady_state; det(Jac)], variables = [α; β; γ; δ; y;z]);

# Set up projected hypersurface
h_sq = ProjectedHypersurface(F_sq, [α, β, γ, δ])

sort(log10.(norm.(F.(h_sq.PWS.W)))) |> plot

PWS_new = PseudoWitnessSet(F_sq, 4, filter_condition = (pt -> norm(F(pt)) < 1e-7))

h = ProjectedHypersurface(F, [α; β; γ; δ]; PWS=PWS_new)
d =degree(h)
trace_test(h)
println("Degree of discriminant: $d")

interpolate(h)
r = RoutingFunction(h; c=[0.02,0.2,0.3,0.9], g = [β,γ,α,δ,β-γ,δ-α,β-δ-γ+α,β+δ-γ-α,δ*γ-β*α,β^2-β*γ-δ*γ+β*α,2*β^2-2*β*γ-δ*γ+β*α ])

∇r = RoutingGradient(r);

FP_levins_culver = System(steady_state, variables = [y;z], parameters = [α; β; γ; δ]);

# Certified real root count at a parameter point
lc_root_count_fn = pt -> begin
    solutions = HomotopyContinuation.solve(FP_levins_culver; target_parameters = pt)
    certificate = certify(FP_levins_culver, solutions; target_parameters = pt)
    ndistinct_real_certified(certificate)
end

# Find the complex critical points 
#pts = read_solutions("./results/levins_culver/routing_points.txt") |> real
routing_result = critical_points(r)
pts = routing_points(routing_result)
res = result(routing_result)
mon_res = monodromy_result(routing_result)

write_parameters("./results/levins_culver_wg/monodromy_parameters.txt", parameters(mon_res))
write_solutions("./results/levins_culver_wg/monodromy_result.txt", solutions(mon_res))
write_solutions("./results/levins_culver_wg/result.txt", solutions(res))
write_solutions("./results/levins_culver_wg/routing_points.txt", pts)

# Connect the critical points
roadmap = gradient_roadmap(r, routing_result)
G = partition(roadmap)
idx = morse_indices(roadmap)
failures = failed_info(roadmap)
println("Connected components: $(G)")
println("Indicies: $(idx)")
println("Failed info: $(failures)")
println()

write("./results/levins_culver_wg/connected_components.txt", string(G))

