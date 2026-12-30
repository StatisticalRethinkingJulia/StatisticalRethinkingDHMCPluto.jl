### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 2597a6fd-b730-5438-b5b3-fa9848649feb
using Pkg

# ╔═╡ 202f541a-17b2-5009-8636-8736354c772b
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ f13763bf-7810-50b8-95a0-88b4b1528acd
begin
	using GLM
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end;

# ╔═╡ ff95fe54-e60f-5d19-8100-10f6e8ba6a47
md" ## Chapter 0 - Preface of Statistical Rethinking (DynamicHMC)."

# ╔═╡ 94bb3f68-a837-5ae7-8cba-8e2c3472c35d
md" ##### Set page layout for notebook."

# ╔═╡ 840a58b2-094c-5348-ab27-1f88f662c3d5
notebook_layout()

# ╔═╡ f2a16f68-e8c8-514d-8f41-3f47b6be22a0
md" #### Julia code snippet 0.5"

# ╔═╡ f9e296e8-a398-50a4-b77f-b3b459ed8c0b
md" Snippet 0.5 installs R's `rethinking` package. Here the packages are loaded in the first cells of the notebook."

# ╔═╡ 11ec91cf-3653-5ac7-9a20-019cec3547b2
md" #### Julia code snippet 0.1"

# ╔═╡ 1275b9fa-e7f4-5258-b68a-45f6fb0dbc5a
"All models are wrong, but some are useful!"

# ╔═╡ 80f946ca-63c9-57dd-ae36-b5dad5e187b4
println("All models are wrong, but some are useful!")

# ╔═╡ 0f5cde9c-8716-5d56-8bce-0feec0194e28
md" #### Julia code snippet 0.2"

# ╔═╡ efea2fe8-b931-5d3e-98c8-2be58323a117
begin
	x = range(1, 2, length=2)
	x = x .* 10 .|> log |> sum |> exp
end

# ╔═╡ dc4bc7a5-e93e-5246-9130-e500c6e00d97
md" #### Julia code snippet 0.3"

# ╔═╡ 5120ffaa-8179-5701-9f62-4321dd26c510
let
	p₁ = log(0.01^200)
	p₂ = 200 * log(0.01)
	[p₁, p₂]
end

# ╔═╡ dc48b155-51fd-5423-9737-56e591b7ed89
md" #### Julia code snippet 0.4"

# ╔═╡ fe0330ae-3f73-55aa-9559-dabf76ec3a16
cars = CSV.read(sr_datadir("cars.csv"), DataFrame)

# ╔═╡ f6c739a7-4613-519d-98d7-23e01330edab
md" ##### Use GLM."

# ╔═╡ 8d7e0382-80fa-5a61-9d01-4b3740a7401b
cars_lm = lm(@formula(dist ~ speed), cars)

# ╔═╡ e25e2ab7-328c-5d8e-a106-49dbcc27ca5b
residuals(cars_lm)

# ╔═╡ a5cc3d61-aab7-5d00-a389-688916ea6a42
mad(residuals(cars_lm))

# ╔═╡ 2a15778f-6f0f-5458-afe6-56e0bd978e53
std(residuals(cars_lm))

# ╔═╡ f157b2ea-3222-531c-bba2-f167484e3e43
coef(cars_lm)

# ╔═╡ cda82eb1-fe00-50b8-8fae-3b98a62c8feb
figure_size = (600, 450)

# ╔═╡ d587c4b1-fac3-5c21-a496-82a9223ed2be
let
	fig = Figure(; size = figure_size)
	xlabel = "Speed"
	ylabel = "Distance"
	let
		title = "Scatterplot of dist on speed."
		ax = Axis(fig[1, 1]; title, xlabel, ylabel)
		for (ind, dist) in enumerate(cars.dist)
			text!("$(dist)"; position=(cars.speed[ind], cars.dist[ind]), fontsize=10)
		end
	end
	let
		x = LinRange(4, 25, 100)
		title = "Linear regression line"
		ax = Axis(fig[1, 2]; title, xlabel, ylabel)
		scatter!(cars.speed, cars.dist)
		lines!(x, coef(cars_lm)[1] .+ coef(cars_lm)[2] .* x; color=:darkred)
		text!("dist = -17.6 + 3.9 * speed"; position=(5, 100))
	end

	fig
end

# ╔═╡ 879eb67b-2907-5404-a760-aaed990ddeda
md"""
##### The same regression as a Bayesian model.

The Stan model of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] dist;
	vector[N] speed;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	// Priors
	a ~ uniform(-20, 20);
	b ~ uniform(1, 10);
	sigma ~ exponential(1);
	// Compute mu
	mu = a + b * speed;
	// LogLikelihood
	dist ~ normal(mu, sigma);
}
```

The DynamicHMC translation. The `data` block becomes the fields of a struct and the `model` block its log density.

`a` and `b` are declared without bounds, but their uniform priors give a log density of minus infinity outside (-20, 20) and (1, 10): Stan's sampler rejects such proposals. In the translation the bounds move into the transformation, `as(Real, -20, 20)` and `as(Real, 1, 10)`, so the sampler never proposes them. The posterior is the same. This matters here: the least squares intercept, -17.6, is close to the bound of -20.
"""

# ╔═╡ a108efcd-3be3-5f36-becc-fd569fd412ac
begin
	struct M0_0
		speed::Vector{Float64}
		dist::Vector{Float64}
	end

	function (m::M0_0)(θ)
		(; a, b, sigma) = θ
		# Priors
		lp = logpdf(Uniform(-20, 20), a) + logpdf(Uniform(1, 10), b) +
			logpdf(Exponential(1), sigma)
		# Log likelihood, with mu = a + b * speed
		lp + sum(i -> logpdf(Normal(a + b * m.speed[i], sigma), m.dist[i]), eachindex(m.dist))
	end

	t0_0 = as((a = as(Real, -20, 20), b = as(Real, 1, 10), sigma = asℝ₊))
end;

# ╔═╡ edaf158f-a885-57a1-a0c9-41cba032216d
begin
	m0_0 = M0_0(cars.speed, cars.dist)
	r0_0 = dhmc_sample(m0_0, t0_0; rng = Xoshiro(1))
	dhmc_summary(r0_0)
end

# ╔═╡ 26ddb2a6-23ff-50e8-a716-01cba2975f6e
tree_summary(r0_0)

# ╔═╡ 47eb9dfd-f224-5271-b1db-c177e643865e
begin
	post0_0 = posterior_df(r0_0)
	ms0_0 = model_summary(post0_0, [:a, :b, :sigma])
end

# ╔═╡ 95ef4e60-9b3c-5a09-b3bc-fa819286a0cd
post0_0

# ╔═╡ 0e196be1-e2f0-53a2-8d32-9da09e6fabf7
md" ##### Extract mean a and b params."

# ╔═╡ 8279d078-d046-56fe-abcc-12672d94b336
mean_a, mean_b, mean_sigma = ms0_0[:, :mean]

# ╔═╡ cef339ed-b241-53c2-9e2d-b0b4f1176682
mean(Array(post0_0); dims=1)

# ╔═╡ fc7bcad5-8738-53c2-83ca-ac27c8c792ab
md" ##### Plot residuals."

# ╔═╡ a712d141-8df5-50b1-ad26-b8131c9226a3
let
	f = Figure(; size = figure_size)
	ax = Axis(f[1, 1]; title = "Speed vs residual of predicted distance", xlabel = "Speed", ylabel = "Model residual")
	resid = cars.dist - (mean_a .+ mean_b * cars.speed)
	scatter!(cars.speed, resid; color=:darkblue)
	hlines!([0.0]; color=:darkred)
	for (ind, dist) in enumerate(cars.dist)
		text!("$(dist)"; position=(cars.speed[ind] + 0.1, resid[ind]), fontsize=12)
	end
	f
end

# ╔═╡ c87f0b30-05ed-5261-be88-34a37284cea9
let
	fig = Figure(; size = figure_size)
	xlabel = "Speed"
	ylabel = "Distance"
	let
		title = "Scatterplot of dist and speed."
		ax = Axis(fig[1, 1]; title, xlabel, ylabel)
		for (ind, dist) in enumerate(cars.dist)
			text!("$(dist)"; position=(cars.speed[ind], cars.dist[ind]), fontsize=10)
		end
	end
	x = LinRange(4, 25, 100)
	median_a, median_b = ms0_0[1:2, :median]    # rows a, b
	title = "Regression line of distance on speed\nDynamicHMC (red), GLM (darkblue)\nand sample regression lines (grey)"
	ax = Axis(fig[1, 2]; title, xlabel, ylabel)
	for i in 1:100
		lines!(x, post0_0.a[i] .+ post0_0.b[i] .* x; color=:lightgrey)
	end
	lines!(x, median_a .+ median_b .* x; color=:darkred)
	lines!(x, coef(cars_lm)[1] .+ coef(cars_lm)[2] .* x; color=:darkblue)
	scatter!(cars.speed, cars.dist)
	text!("DynamicHMC: dist = $(round(median_a; digits=1)) + $(round(median_b; digits=1)) * speed"; position=(5, 100))
	text!("GLM: dist = $(round(coef(cars_lm)[1]; digits=1)) + $(round(coef(cars_lm)[2]; digits=1)) * speed"; position=(5, 105))
	fig
end

# ╔═╡ 97d76c11-ca6c-53e2-86da-350dff5e57b9
md"""
The Bayesian line is flatter than the least squares line: the prior on `a` keeps the intercept above -20, and the `exponential(1)` prior on `sigma` pulls it below the residual standard deviation of about 15.
"""

# ╔═╡ 89eb6cb0-c5ae-533f-921a-07f10cd96e11
md"""
#### m0.0 with CmdStan.jl, for comparison

Stan's NUTS on `stan0_0`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 3a392134-7fff-4d6e-9632-f7ec23f02c9f
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 61a923c9-1996-4bc6-a0d1-15e4a85d8b46
if compare_stan
	using CmdStan
end

# ╔═╡ f4b6ba60-ac46-5856-8565-a11369b4f79e
stan0_0 = "
data {
	int N;
	vector[N] dist;
	vector[N] speed;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	// Priors
	a ~ uniform(-20, 20);
	b ~ uniform(1, 10);
	sigma ~ exponential(1);
	// Compute mu
	mu = a + b * speed;
	// LogLikelihood
	dist ~ normal(mu, sigma);
}";

# ╔═╡ 1616ae71-c3cb-56c5-977b-99ec06bd7f6e
if compare_stan
	begin
		data = (N = length(cars.speed), speed = cars.speed, dist = cars.dist)
		res0_0 = compare_with_stan("m0.0", stan0_0, data, post0_0)
		fit0_0s = res0_0.fit
		post0_0s = posterior_df(fit0_0s)
		res0_0.comparison
	end
end

# ╔═╡ c55f1a99-b088-5697-ac18-9009de10268c
if compare_stan
	let
		f = Figure(; size = (1100, 400))
		for (i, p) in enumerate([:a, :b, :sigma])
			ax = Axis(f[1, i]; title = "Posterior $p", xlabel = string(p))
			density!(ax, post0_0[!, p]; label = "DynamicHMC", color = (:darkblue, 0.4))
			density!(ax, post0_0s[!, p]; label = "Stan", color = (:darkred, 0.4))
			axislegend(ax)
		end
		f
	end
end

# ╔═╡ a64e5412-fac6-5a02-83a1-abdc03a6f37f
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ fa402397-df06-5843-af04-5fa882039920
if compare_stan
	stan_timing = DataFrame([res0_0.timing])
end

# ╔═╡ Cell order:
# ╠═2597a6fd-b730-5438-b5b3-fa9848649feb
# ╠═202f541a-17b2-5009-8636-8736354c772b
# ╠═f13763bf-7810-50b8-95a0-88b4b1528acd
# ╟─ff95fe54-e60f-5d19-8100-10f6e8ba6a47
# ╟─94bb3f68-a837-5ae7-8cba-8e2c3472c35d
# ╠═840a58b2-094c-5348-ab27-1f88f662c3d5
# ╟─f2a16f68-e8c8-514d-8f41-3f47b6be22a0
# ╟─f9e296e8-a398-50a4-b77f-b3b459ed8c0b
# ╟─11ec91cf-3653-5ac7-9a20-019cec3547b2
# ╠═1275b9fa-e7f4-5258-b68a-45f6fb0dbc5a
# ╠═80f946ca-63c9-57dd-ae36-b5dad5e187b4
# ╟─0f5cde9c-8716-5d56-8bce-0feec0194e28
# ╠═efea2fe8-b931-5d3e-98c8-2be58323a117
# ╟─dc4bc7a5-e93e-5246-9130-e500c6e00d97
# ╠═5120ffaa-8179-5701-9f62-4321dd26c510
# ╟─dc48b155-51fd-5423-9737-56e591b7ed89
# ╠═fe0330ae-3f73-55aa-9559-dabf76ec3a16
# ╟─f6c739a7-4613-519d-98d7-23e01330edab
# ╠═8d7e0382-80fa-5a61-9d01-4b3740a7401b
# ╠═e25e2ab7-328c-5d8e-a106-49dbcc27ca5b
# ╠═a5cc3d61-aab7-5d00-a389-688916ea6a42
# ╠═2a15778f-6f0f-5458-afe6-56e0bd978e53
# ╠═f157b2ea-3222-531c-bba2-f167484e3e43
# ╠═cda82eb1-fe00-50b8-8fae-3b98a62c8feb
# ╠═d587c4b1-fac3-5c21-a496-82a9223ed2be
# ╟─879eb67b-2907-5404-a760-aaed990ddeda
# ╠═a108efcd-3be3-5f36-becc-fd569fd412ac
# ╠═edaf158f-a885-57a1-a0c9-41cba032216d
# ╠═26ddb2a6-23ff-50e8-a716-01cba2975f6e
# ╠═47eb9dfd-f224-5271-b1db-c177e643865e
# ╠═95ef4e60-9b3c-5a09-b3bc-fa819286a0cd
# ╟─0e196be1-e2f0-53a2-8d32-9da09e6fabf7
# ╠═8279d078-d046-56fe-abcc-12672d94b336
# ╠═cef339ed-b241-53c2-9e2d-b0b4f1176682
# ╟─fc7bcad5-8738-53c2-83ca-ac27c8c792ab
# ╠═a712d141-8df5-50b1-ad26-b8131c9226a3
# ╠═c87f0b30-05ed-5261-be88-34a37284cea9
# ╟─97d76c11-ca6c-53e2-86da-350dff5e57b9
# ╟─89eb6cb0-c5ae-533f-921a-07f10cd96e11
# ╠═3a392134-7fff-4d6e-9632-f7ec23f02c9f
# ╠═61a923c9-1996-4bc6-a0d1-15e4a85d8b46
# ╠═f4b6ba60-ac46-5856-8565-a11369b4f79e
# ╠═1616ae71-c3cb-56c5-977b-99ec06bd7f6e
# ╠═c55f1a99-b088-5697-ac18-9009de10268c
# ╟─a64e5412-fac6-5a02-83a1-abdc03a6f37f
# ╠═fa402397-df06-5843-af04-5fa882039920
