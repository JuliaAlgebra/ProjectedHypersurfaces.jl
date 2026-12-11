using Oscar

R, (y, z, α, β, γ, δ) = polynomial_ring(QQ, [:y :z :α :β :γ :δ])
steady_state = [β*y*(1-y)-γ*y; δ*z*(1-y-z)-β*y*z-α*z]
Jac = jacobian_matrix(steady_state);
detJac = det(Jac[1:2,:])
I = ideal(R,[steady_state; detJac])
r=rad(I)

pd = primary_decomposition(r)
assoc_primes = [P for (_, P) in pd]
minimal_primes = [
    P for (i, P) in enumerate(assoc_primes)
    if !any(j != i && issubset(assoc_primes[j], P) for j in eachindex(assoc_primes))
]

gen_rad =[z*β*δ - z*γ*δ
  y*β^2 - y*β*γ + y*β*δ - y*γ*δ + α*β - α*γ - β*δ + γ*δ
  y*α*β - y*β*δ - α*β + α*γ + β*δ - γ*δ
  y*z*β + y*z*δ + z^2*δ + z*α - z*δ
  y^2*β - y*β + y*γ
  y*z*δ^2 + z^2*δ^2 + z*α*δ - z*δ^2
  y*z*α*γ - y*z*γ^2 - z^2*γ*δ - z*α*γ + z*γ*δ
  z*α^2*β - z*α^2*γ + z*α*β^2 - 2*z*α*β*γ + z*α*γ^2]

  β^2*α^2 + β^3*α - δ*β^3 - δ^2*γ^2 - γ*β*α^2 - 2*γ*β^2*α + γ^2*β*α - δ*β^2*α + 2*δ*γ*β^2 + δ*γ^2*α - δ*γ^2*β + δ^2*γ*β
