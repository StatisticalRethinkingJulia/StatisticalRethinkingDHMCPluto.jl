### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 30b1b7d6-4d0b-524a-bdda-eed65a3a7aa3
using Pkg

# ╔═╡ 36a3a027-82dd-5c9a-9249-daad42df382e
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 9eb123a6-8391-5e9a-b443-e03a3f64afab
begin
    using CairoMakie
    using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 1b7c0258-fb1d-58aa-b95b-8eab3f3703c4
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 37%)")

# ╔═╡ e45275d5-dab7-5ffc-be33-a916c99a8a86
md" ### 9.3-Hamiltonian Monte Carlo (DynamicHMC)."

# ╔═╡ 5793da4c-0e07-50dd-a4e8-0c6b4d786c13
md" #### Test data (end of Julia code snippet 9.6)"

# ╔═╡ 67451dbd-08c8-510a-aac5-2eab487fc595
begin
    # test data
    Random.seed!(1)
    y = zscore(rand(Normal(), 50))
    x = zscore(rand(Normal(), 50))
    
    current_q = [-0.1, 0.2]
    pr = 0.5
    eps = 0.03
    L = 11
    n_samples = 4

end;

# ╔═╡ f169fc92-c027-5840-afda-374dcb20dd72
md" #### Julia code snippet 9.5"

# ╔═╡ 33a81053-0aa8-5295-9c49-c6d4a262ba8c
function u(q, x, y; a=0, b=1, k=0, d=1)
    # muy == q[1]; mux == q[2]
    uval = sum(logpdf.(Normal(q[1], 1), y)) + 
        sum(logpdf.(Normal(q[2], 1), x)) +
        logpdf(Normal(a, b), q[1]) + 
        logpdf(Normal(k, d), q[2])
    -uval
end

# ╔═╡ 73fe8482-1b9f-5aee-b7d5-deff065347e8
u(current_q, x, y)

# ╔═╡ 37ff4a86-f960-573c-adc3-568549f4d0e2
begin
    f = Figure()
    Axis(f[1, 1])
    
    xs = LinRange(-0.5, 0.5, 100)
    ys = LinRange(-0.5, 0.5, 100)
    zs = [u([qx, qy], x, y) for qx in xs, qy in ys]
    
    contourf!(xs, ys, zs)
    
    f
end

# ╔═╡ 30fa0ae0-45ff-584e-bc6a-ec2c45ddaab4
md" #### Julia code snippet 9.6"

# ╔═╡ 30cc2ca8-6762-5694-a0be-69beaf8b5dc7
function ugrad( q, x, y; a=0 , b=1 , k=0 , d=1 )
    # muy = q[1]; mux = q[2]
    g1 = sum( y .- q[1] ) .+ (a - q[1]) / b^2  # dU/dmuy
    g2 = sum( x .- q[2] ) .+ (k - q[2]) / d^2  # dU/dmux
    [-g1 , -g2]                                # negative bc energy is neg-log-prob
end

# ╔═╡ ad4b6709-1508-5c31-bc50-1592df1b46e9
md" #### Julia code snippets 9.8 - 9.10"

# ╔═╡ 02b8fbb8-3ad4-5d2a-84d8-4c5b21f205ef
function hmc(x, y, u, ugrad, eps, L, current_q)
  q = current_q
  p = rand(Normal(0, 1), length(q)) # random flick to momentum
  current_p = p

  # Make a half step for momentum at the beginning
  v = u(q, x, y)
  g = ugrad(q, x, y)
  p -= eps * g / 2

  # Initialize bookkeeping
  qtraj = zeros(L+1, length(q)+3)
  qtraj[1, :] = [q[1], q[2], v, g[1], g[2]]

  ptraj = zeros(L+1, length(q))
  ptraj[1, :] = p
  
  # Alternate full steps for position and momentum
  
  for i in 1:L
    # Full position step
    q += eps * p

    # Full step for momentum,, except for last step
    if i !== L
      v = u(q, x, y)
      g = ugrad(q, x, y)
      p -= eps .* g
      ptraj[i+1, :] = p
    end

    # Bookkeeping
    qtraj[i+1, :] = [q[1], q[2], v, g[1], g[2]]
  end
  
  # Make a halfstep for momentum at the end
  
  v = u(q, x, y)
  g = ugrad(q, x, y)
  p -= eps * g / 2

  ptraj[L+1, :] = p

  # Negate momentum to make proposal symmetric
  p = -p

  # Evaluate potential and kinetic energies at beginning and end
  current_U = u([current_q[1], current_q[2]], x, y)
  current_K = sum(current_p .^ 2) / 2
  proposed_U = u([q[1], q[2]], x, y)
  proposed_K = sum(p .^ 2) / 2
  dH = proposed_U + proposed_K - current_U - current_K
  # Accept or reject the state at the end of trajectory
  # Return either position at the end or initial position
  local accept = 0
  local new_q
  if rand(Uniform(0, 1)) < exp(-dH)
    new_q = q # Accept
    accept = 1
  else
    new_q = current_q # Reject
  end
  
  (q=new_q, ptraj=ptraj, qtraj=qtraj, accept=accept, dh=dH)
end

# ╔═╡ b2c48cf6-f685-54a2-87cf-bdc29ee8fa10
md" #### Julia code snippet 9.7"

# ╔═╡ 234a003a-9398-5a1b-bc75-125e9ebc82c1
begin
    Random.seed!(23)
    res = Vector{NamedTuple}(undef, n_samples)
    local q = current_q
    for i in 1:n_samples
        res[i] = hmc(x, y, u, ugrad, eps, L, q)
        q = res[i].q
    end
    res
end;

# ╔═╡ 2a5fd9ee-4491-504a-9bf3-3ae0a8f5fa29
keys(res[1])

# ╔═╡ 8f95d46e-e361-59da-b38b-dd659c77a2ca
res

# ╔═╡ fbc5aa52-f361-588a-9e90-e05a174b3417
res[1].ptraj

# ╔═╡ e715dd02-f242-51be-a135-27832aca5304
res[2].ptraj[8, :]

# ╔═╡ dd4ff7eb-0fff-5c38-a505-7c37fc14211c
res[1].qtraj[12, 1:2]

# ╔═╡ ecbdd084-219d-5369-a7c1-30d0be59f90f
res[2].qtraj[1, 1:2]

# ╔═╡ fcff3dcd-f5fd-5f89-84f3-3bf9d6f5b14a
let
    f = Figure()
    ax = Axis(f[1, 1]; title="First 4 samples in HMC (11 leapfrog steps)", xlabel="x coordinate", ylabel="y coordinate")
    contour!(xs, ys, zs; color=:lightgrey)
    for i in 1:4
        scatter!(res[i].qtraj[:, 1], res[i].qtraj[:, 2])
        lines!(res[i].qtraj[:, 1], res[i].qtraj[:, 2])
    end
    text!("1.0", position=(-0.105, 0.205), fontsize=15)
    text!("1.3", position=(-0.225, 0.027), fontsize=15)
    text!("1.11=2.0", position=(-0.09, -0.285), fontsize=15)
    text!("2.8", position=(0.0, -0.1), fontsize=15)
    lines!([-0.12, -0.11], [0.175, 0.14]; color=:black, linewidth=0.6)
    text!("p = (-1.30, -1.68)", position=(-0.125, 0.12), fontsize=12)
    lines!([0.021, 0.06], [-0.13, -0.11]; color=:black, linewidth=0.6)
    text!("p = (0.46, 2.13)", position=(0.062, -0.11), fontsize=12)
    current_figure()
end

# ╔═╡ d757e916-bd63-553f-bd2f-37a25cd71436
md" #### Julia code snippet 9.7 with L = 28 (U-turns)"

# ╔═╡ f19abfbf-43e3-5f3a-835a-c94427ee7e53
let
    Random.seed!(1)
    global res28 = Vector{NamedTuple}(undef, n_samples)
    q = [-0.1, 0.2]
    l = 28
    eps = 0.03
    for i in 1:n_samples
        res28[i] = hmc(x, y, u, ugrad, eps, l, q)
        q = res28[i].q
    end
    res28
end;

# ╔═╡ 85201b8f-b2c4-5a97-9149-ce763c44cfdb
res28[1].qtraj[18, 1:2]

# ╔═╡ 5dc21c4d-c10e-56c0-af55-45fc15ae0e4f
res28[2].qtraj[1, 1:2]

# ╔═╡ 81756122-4e9d-54fe-b896-24a6af8fa0a6
let
    f = Figure()
    ax = Axis(f[1, 1]; title="First 4 samples in HMC (28 leapfrog steps)", xlabel="x coordinate", ylabel="y coordinate")
    xlims!(ax, [-0.4, 0.4]) # as vector
    ylims!(ax, -0.4, 0.4) # separate, reversed

    contour!(xs, ys, zs; color=:lightgrey)
    for i in 1:4
        scatter!(res28[i].qtraj[:, 1], res28[i].qtraj[:, 2])
        lines!(res28[i].qtraj[:, 1], res28[i].qtraj[:, 2])
    end
    current_figure()
end

# ╔═╡ Cell order:
# ╠═30b1b7d6-4d0b-524a-bdda-eed65a3a7aa3
# ╠═36a3a027-82dd-5c9a-9249-daad42df382e
# ╠═9eb123a6-8391-5e9a-b443-e03a3f64afab
# ╠═1b7c0258-fb1d-58aa-b95b-8eab3f3703c4
# ╟─e45275d5-dab7-5ffc-be33-a916c99a8a86
# ╟─5793da4c-0e07-50dd-a4e8-0c6b4d786c13
# ╠═67451dbd-08c8-510a-aac5-2eab487fc595
# ╟─f169fc92-c027-5840-afda-374dcb20dd72
# ╠═33a81053-0aa8-5295-9c49-c6d4a262ba8c
# ╠═73fe8482-1b9f-5aee-b7d5-deff065347e8
# ╠═37ff4a86-f960-573c-adc3-568549f4d0e2
# ╟─30fa0ae0-45ff-584e-bc6a-ec2c45ddaab4
# ╠═30cc2ca8-6762-5694-a0be-69beaf8b5dc7
# ╟─ad4b6709-1508-5c31-bc50-1592df1b46e9
# ╠═02b8fbb8-3ad4-5d2a-84d8-4c5b21f205ef
# ╟─b2c48cf6-f685-54a2-87cf-bdc29ee8fa10
# ╠═234a003a-9398-5a1b-bc75-125e9ebc82c1
# ╠═2a5fd9ee-4491-504a-9bf3-3ae0a8f5fa29
# ╠═8f95d46e-e361-59da-b38b-dd659c77a2ca
# ╠═fbc5aa52-f361-588a-9e90-e05a174b3417
# ╠═e715dd02-f242-51be-a135-27832aca5304
# ╠═dd4ff7eb-0fff-5c38-a505-7c37fc14211c
# ╠═ecbdd084-219d-5369-a7c1-30d0be59f90f
# ╠═fcff3dcd-f5fd-5f89-84f3-3bf9d6f5b14a
# ╟─d757e916-bd63-553f-bd2f-37a25cd71436
# ╠═f19abfbf-43e3-5f3a-835a-c94427ee7e53
# ╠═85201b8f-b2c4-5a97-9149-ce763c44cfdb
# ╠═5dc21c4d-c10e-56c0-af55-45fc15ae0e4f
# ╠═81756122-4e9d-54fe-b896-24a6af8fa0a6
