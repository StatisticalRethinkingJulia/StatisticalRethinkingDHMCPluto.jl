### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 78d63f6e-a3a1-48e6-a26c-ded43443a111
using Pkg

# ╔═╡ c630ff65-7feb-4efa-99a7-bc4e4d2a6649
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ f2367f6a-3e83-4c8f-9ed8-50b5933f7aa4
begin
	# General packages
    using Distributions
    using CSV
    using DataFrames

	# Graphics
	using CairoMakie
    
	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 89e5de50-92fd-4eda-820e-961d241bd102
md" ## Chapter 4.1 -  Why normal distributions are normal."

# ╔═╡ 152630a6-d0e2-43ac-8fc1-f17f6911d7fa
md" ##### Set page layout for notebook."

# ╔═╡ 39ca731e-8ebc-40e7-a57c-30367bc6edb5
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ b98a68a4-9387-4ecf-852c-e56c697c8f9e
md"
!!! note
	This section has no models; the notebook is the same as in StatisticalRethinkingCmdStanPluto.
"

# ╔═╡ 70c6ae36-3667-40ad-8dc4-7032846aa6f9
md" #### Julia code snippet 4.1"

# ╔═╡ 59c1e5a3-14c4-4bcb-bf07-839ffc318dc1
let
	pos = [sum(rand(Uniform(-1, 1), 16)) for i in 1:1000]
end

# ╔═╡ cd4ab880-9aed-40de-8aba-39a1b841b76a
md" #### Fig4.2."

# ╔═╡ 62d096fb-573c-4843-aa09-2dd3919c00c3
begin
	# As Figure 4.2: 100 random walks of 16 steps; row 1 is the start (0 steps)
	noofsteps = 16
	noofwalks = 100
	pos = Array{Float64, 2}(rand(Uniform(-1, 1), noofsteps + 1, noofwalks))
	pos[1, :] = zeros(noofwalks)
	csum = cumsum(pos, dims=1)
end;

# ╔═╡ f882dd36-9583-426b-9109-cb17f1bd00cc
md" ##### Plot and annotate the random walks."

# ╔═╡ 6f836b90-1a51-4ca1-b858-b6c2dcb2ba99
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1:3]; title="$(size(csum, 2)) random walks of $(size(csum, 1) - 1) steps", xticks = ([4, 8, 16], ["step 4", "step 8", "step 16"]))
	for i in 1:size(csum, 2)
		lines!(0:size(csum, 1) - 1, csum[:, i]; color = (:grey, 0.4))
	end
	vlines!([4, 8, 16]; color=:darkblue)
		for (indx, step) in enumerate([4, 8, 16])
		ax = Axis(f[2, indx]; title = "Density after $(step) steps")
		fitl = fit_mle(Normal, csum[step+1, :])
		lx = (fitl.μ-4*fitl.σ):0.01:(fitl.μ+4*fitl.σ)
		density!(rand(Normal(fitl.μ, fitl.σ), 10000); color=(:orange, 0.3),strokecolor=:orange, strokewidth=3)
		density!(f[2, indx], csum[step+1, :]; color=(:lightblue, 0.3),strokecolor=:blue, strokewidth=3)
		xlims!(-6, 6)
		ylims!(0, 0.4)
	end

	f
end

# ╔═╡ 34d46b23-c287-4a46-bc8d-f1cb7d30fbbd
md" ##### Generate 3 plots of densities at 3 different step numbers (4, 8 and 16)."

# ╔═╡ aadf5c85-637f-4892-b626-fd32b22d69bd
md" #### Julia code snippet 4.2"

# ╔═╡ bfa5dcf3-dfaa-4ff2-a7ad-07a0197fe2bd
prod(1 .+ rand(Uniform(0, .1), 12))

# ╔═╡ 12a5cf13-d0f9-4dce-8956-f3341d0a45ae
md" #### Julia code snippet 4.3"

# ╔═╡ 57ac0eef-db7f-4604-a468-daa7f8e99264
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
    u = Uniform(0, .1)
    growth = prod.(eachrow(1 .+ rand(u, 10000, 12)));
    density!(growth; color=(:blue, 0.2),strokecolor=:blue, strokewidth=3)
    # overlay normal distribution
    μ = mean(growth)
    σ = std(growth)
    density!(rand(Normal(μ, σ), 10000); color=(:orange, 0.1),strokecolor=:orange, strokewidth=3)
	f
end

# ╔═╡ d9195b14-7ccd-4ea6-9862-fa0a4a0c4414
md" #### Julia code snippet 4.4 and 4.5"

# ╔═╡ 8ed2fcbc-2b38-41ef-aeed-409f636fefbb
let
	f = Figure(;size=default_figure_resolution)
	
    global big = prod.(eachrow(1 .+ rand(Uniform(0, 0.5), 10000, 12)));
    small = prod.(eachrow(1 .+ rand(Uniform(0, 0.01), 10000, 12)));
	ax = Axis(f[1, 1]; title="Density `big`")
    density!(big; color=(:blue, 0.2),strokecolor=:blue, strokewidth=3)
	ax = Axis(f[2, 1]; title="Density `small`")
    density!(small; color=(:blue, 0.2),strokecolor=:blue, strokewidth=3)
	ax = Axis(f[3, 1]; title="Density `log(big)`")
	density!(log.(big); color=(:blue, 0.2),strokecolor=:blue, strokewidth=3)
	f
end

# ╔═╡ Cell order:
# ╠═78d63f6e-a3a1-48e6-a26c-ded43443a111
# ╠═c630ff65-7feb-4efa-99a7-bc4e4d2a6649
# ╠═f2367f6a-3e83-4c8f-9ed8-50b5933f7aa4
# ╟─89e5de50-92fd-4eda-820e-961d241bd102
# ╟─152630a6-d0e2-43ac-8fc1-f17f6911d7fa
# ╠═39ca731e-8ebc-40e7-a57c-30367bc6edb5
# ╟─b98a68a4-9387-4ecf-852c-e56c697c8f9e
# ╟─70c6ae36-3667-40ad-8dc4-7032846aa6f9
# ╠═59c1e5a3-14c4-4bcb-bf07-839ffc318dc1
# ╟─cd4ab880-9aed-40de-8aba-39a1b841b76a
# ╠═62d096fb-573c-4843-aa09-2dd3919c00c3
# ╟─f882dd36-9583-426b-9109-cb17f1bd00cc
# ╠═6f836b90-1a51-4ca1-b858-b6c2dcb2ba99
# ╟─34d46b23-c287-4a46-bc8d-f1cb7d30fbbd
# ╟─aadf5c85-637f-4892-b626-fd32b22d69bd
# ╠═bfa5dcf3-dfaa-4ff2-a7ad-07a0197fe2bd
# ╟─12a5cf13-d0f9-4dce-8956-f3341d0a45ae
# ╠═57ac0eef-db7f-4604-a468-daa7f8e99264
# ╟─d9195b14-7ccd-4ea6-9862-fa0a4a0c4414
# ╠═8ed2fcbc-2b38-41ef-aeed-409f636fefbb
