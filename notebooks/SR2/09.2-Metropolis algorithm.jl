### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ c4ee4840-945d-53c1-b580-129f5e4a444a
using Pkg

# ╔═╡ 9d92f578-db74-598a-9f05-0348718566bd
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ a83f6432-9fc4-5d2f-9422-6c3f11a41885
begin
    using CairoMakie
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 0ebf7f48-5ce7-5650-bd47-6c30f62363a0
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 37%)")

# ╔═╡ bbc8f7d5-bbc9-5317-b990-344a688b9aa8
md" ### 9.2-Metropolis algorithm (DynamicHMC)."

# ╔═╡ 9ecf4cbf-1a14-5207-92fd-e049ad8705fb
md" #### Julia code snippet 9.4"

# ╔═╡ f298275f-7cd0-5b78-9fd5-4f366d5344c4
let
    Random.seed!(123)
    rad_dist(y) = √sum(y.^2)
    
    f = Figure()
    
    n = 10
    m = rand(MvNormal(zeros(n), Diagonal(ones(n))), Int(1e3))
    ax = Axis(f[1, 1]; title="First 20 points of lines", xlabel="Point", ylabel="Value")
    for i in 1:2
        lines!(m[i, 1:20])
    end

    colors = [:darkblue, :darkgreen, :grey, :darkred]
    # Or use KDE.jl to compute positions and heights!
    positions = [-0.1, 2, 8, 29]
    heights = [0.77, 0.59, 0.57, 0.59]
    
    ax = Axis(f[1, 2]; title="Density at radial distance",
		xlabel="Radial distance from mode", ylabel="Density")
    for (ind, n) in enumerate([1, 10, 100, 1000])
        m = rand(MvNormal(zeros(n), Diagonal(ones(n))), Int(1e3))
        rd = rad_dist.([m[:, i] for i in 1:1000])
        density!(rad_dist.(rd), color=colors[ind])
        text!("$n", position = (positions[ind], heights[ind]), fontsize=15)
    end
    text!("Dimensions: [1, 10, 100, 1000]", position = (3, 0.8), fontsize=15)
    f
end

# ╔═╡ Cell order:
# ╠═c4ee4840-945d-53c1-b580-129f5e4a444a
# ╠═9d92f578-db74-598a-9f05-0348718566bd
# ╠═a83f6432-9fc4-5d2f-9422-6c3f11a41885
# ╠═0ebf7f48-5ce7-5650-bd47-6c30f62363a0
# ╟─bbc8f7d5-bbc9-5317-b990-344a688b9aa8
# ╟─9ecf4cbf-1a14-5207-92fd-e049ad8705fb
# ╠═f298275f-7cd0-5b78-9fd5-4f366d5344c4
