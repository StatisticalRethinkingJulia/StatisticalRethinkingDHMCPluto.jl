### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ b7976bd4-36db-431b-bab1-2c6c5d96ee32
using Pkg

# ╔═╡ 8887eead-ffee-4369-8b34-47199831de56
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 02977d6f-4db4-40c7-8a37-8f7f5b2ebec7
md" ## 7.1 - The problem with parameters (DynamicHMC)."

# ╔═╡ 8ba9e147-c5c4-48d8-bba5-4732cee5a588
md" ##### Set page layout for notebook."

# ╔═╡ 37429072-4225-48b4-8301-393bbf923237
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 3500px;
    	padding-left: max(10px, 5%);
    	padding-right: max(5px, 20%);
	}
</style>
"""

# ╔═╡ 93f7ddbd-6af6-43a4-9198-4ab8211e315e
begin
	# Notebook specific
	using GLM
	using MonteCarloMeasurements
	
	# Graphics related
	using CairoMakie

	# Causal inference support
	using GraphViz
	using CausalInference

	# Stan specific
	using SplitApplyCombine
	
	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 33640f4e-f66c-4769-a819-7ebffe029883
md" #### Julia code snippet 7.01"

# ╔═╡ 8a43d442-6c12-4d0d-be70-d3207927dde2
begin
	sppnames = [:afarensis, :africanus, :habilis,
		:boisei, :rudolfensis, :ergaster, :sapiens]
	brainvol = [438, 452, 612, 521, 752, 871, 1350]
	masskg = [37, 35.5, 34.5, 41.5, 55.5, 61, 53.5]
	df = DataFrame(species = sppnames, brain = brainvol, mass = masskg)
end

# ╔═╡ a5896612-f5ad-487a-8ab5-428be4d3ebd4
md" #### Julia code snippet 7.02"

# ╔═╡ ee538985-2739-48a2-9523-11cba2a91629
begin
	df[!, :brain_s] = df.brain / maximum(df.brain) 
	scale_df_cols!(df, :mass)
	data = (N = size(df, 1), brain = df.brain_s, mass = df.mass_s)
end

# ╔═╡ 8a1b424c-d6de-4ac2-bae7-bbc8c9b5f2e9
df

# ╔═╡ 89606d0e-db43-46ad-8d1c-972e5509b6eb
begin
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="body mass [kg]", ylabel="brain vol [cc]")
	scatter!(df.mass, df.brain)
	
	for (ind, species) in enumerate(df.species)
		yadj =8
		if species == :afarensis
			yadj = -38
		end
		text!(String(df[ind, :species]); position=(df[ind, :mass] - 0.9, df[ind, :brain] + yadj))
	end
	f
end

# ╔═╡ 0a2a4954-3e6e-4ddc-b303-a736a2623f42
md" #### Julia code snippet 7.03"

# ╔═╡ 91e96df2-4942-47f7-8a3c-994c40fbe53a
md"""
m7.1 is written out: its parameter is `log_sigma`, and the prior of `a` is not centred on zero.

The Stan model `stan7_1` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; 			// Sample size
 vector[N] brain; 				// Outcome
 vector[N] mass; 				// Predictor
}

parameters {
 real a;                        // Intercept
 real bA;                       	// Slope (regression coefficients)
 real log_sigma;                	// log of the error SD
}

model {
  vector[N] mu;               		// mu is a vector
  a ~ normal(0.5, 1);         		//Priors
  bA ~ normal(0, 10);
  log_sigma ~ normal(0, 1);
  mu = a + bA * mass;
  brain ~ normal(mu , exp(log_sigma));   // Likelihood
}
```
"""

# ╔═╡ 949601a2-83b3-4096-842e-caca759a418b
begin
	struct M7_1
		brain::Vector{Float64}
		mass::Vector{Float64}
	end

	function (m::M7_1)(θ)
		(; a, bA, log_sigma) = θ
		lp = logpdf(Normal(0.5, 1), a) + logpdf(Normal(0, 10), bA) + logpdf(Normal(0, 1), log_sigma)
		for i in eachindex(m.brain)
			lp += logpdf(Normal(a + bA * m.mass[i], exp(log_sigma)), m.brain[i])
		end
		lp
	end

	t7_1 = as((a = asℝ, bA = asℝ, log_sigma = asℝ))
end;

# ╔═╡ 8ba6575f-f9f3-4089-a3c9-f1e722ff0fb6
begin
	r7_1 = dhmc_sample(M7_1(df.brain_s, df.mass_s), t7_1; rng = Xoshiro(71))
	dhmc_summary(r7_1)
end

# ╔═╡ 119bf9f3-6722-4c53-b1c0-1b0a78f701b9
begin
	post7_1_df = posterior_df(r7_1)
	ms7_1 = model_summary(post7_1_df, [:a, :bA, :log_sigma])
end

# ╔═╡ 1dc341ac-bc8c-45ef-855c-bbcc87fd95cf
m7_1_ols = lm(@formula(brain_s ~ 1 + mass_s), df)

# ╔═╡ 190d98b9-b671-40ba-8934-3ae957bdc32f
m7_1_fit = fit(Normal, summary_value(ms7_1, "a", "mean") .+ summary_value(ms7_1, "bA", "mean") .* df.mass_s)

# ╔═╡ 0af7e882-d2f4-418c-bd02-13d6c8215f00
describe(post7_1_df)

# ╔═╡ 23700f9a-dced-4486-8708-e884af806e89
exp(mean(post7_1_df.log_sigma))

# ╔═╡ 691905df-9c13-4538-9a22-e68d1a9fc06a
let
	x_s = -1.3:0.1:1.7
	y_s = summary_value(ms7_1, :a, :mean) .+ summary_value(ms7_1, :bA, :mean) .* x_s
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1])
	scatter!(df.mass_s, df.brain_s)
	lines!(x_s, y_s)
	f
end

# ╔═╡ 5417400a-2c71-4f8f-8532-b4e65cf4a64b
md" #### Julia code snippet 7.4"

# ╔═╡ 1e3d9b40-0185-478d-ab0a-51710f217a9e
m1 = lm(@formula(brain_s ~ mass_s), df)

# ╔═╡ 0a514c10-e2f5-4e37-82e7-327d48c63a38
m2 = lm(@formula(brain ~ mass), df)

# ╔═╡ 6b2ed7f8-bd07-4251-a17a-52825eecb630
deviance(m1)

# ╔═╡ c8904a2a-5508-4e72-b7b6-f9dc6d9860a8
deviance(m2)

# ╔═╡ 91d31944-1654-4e63-9356-c22657684b09
md" #### Julia code snippet 7.5"

# ╔═╡ 22b3e587-5ac0-48c5-92cd-cc4abcea9f70
function r2_is_bad(pred, df::DataFrame)
	s = mean(pred, dims=2)
	r = s - df.brain_s
	1 - var(r; corrected=false) / var(df.brain_s; corrected=false)
end

# ╔═╡ f40cabfc-e86a-4e85-8dc4-64ac6f21c4be
md" #### Julia code snippet 7.6"

# ╔═╡ d6d5151e-c67b-459c-b472-2e90fdae3a75
let
	preds = [summary_value(ms7_1, :a, :mean) .+ summary_value(ms7_1, :bA, :mean) .* x for x in df.mass_s]
	r2_is_bad(preds, df)
end

# ╔═╡ c2c87a1c-57b9-4a2b-b1ca-c8705203f661
md" #### Julia code snippet 7.7 - 7.10"

# ╔═╡ d68a91fa-4db9-4c88-8413-2efad461bd97
md"""
The Stan model `stan7_2` of the CmdStan notebook:

```stan
data {
	int < lower = 1 > N; 			// Sample size
	int < lower = 1 > K;			// Degree of polynomial
	int < lower = 1 > L;			// Number of predicted brain values
	vector[N] brain; 				// Outcome
	matrix[N, K] mass; 				// Predictor
	matrix[L, K] mass_steps;        // Predictor steps
}
parameters {
 real a;                            // Intercept
 vector[K] b;                       // K slope(s)
 real log_sigma;    	            // Error
}
transformed parameters {
    vector[N] mu;
	vector[L] brain_pred;
    mu = a + mass * b;
	brain_pred = a + mass_steps * b;
}
model {
  a ~ normal(0.5, 1);         	//Priors
  b ~ normal(0, 10);
  log_sigma ~ normal(0, 1);
  // m7.6 (k = 6) fixes sigma at 0.001, as the book
  brain ~ normal(mu , K == 6 ? 0.001 : exp(log_sigma));   // Likelihood
}
```
"""

# ╔═╡ 7813cd59-7861-4ec8-82c2-dac092ca8ea7
md"""
The DynamicHMC model, for degree `K`. Stan's `transformed parameters` `mu` and `brain_pred` are not part of the draws: below they are computed from the draws of `a` and `b`. The draws then go in a DataFrame with a vector per draw for `b`, `mu` and `brain_pred`, as CmdStan.jl's `DataFrame(fit; nested = true)` gives.
"""

# ╔═╡ e3a4b7aa-26e0-4d81-acbb-48df3d03a98b
begin
	struct Polynomial
		brain::Vector{Float64}
		mass::Matrix{Float64}         # N × K: mass, mass^2, ..., mass^K
	end
	Polynomial(brain, mass::Vector, K::Integer) = Polynomial(brain, [x^i for x in mass, i in 1:K])

	function (m::Polynomial)(θ)
		(; a, b, log_sigma) = θ
		K = size(m.mass, 2)
		mu = a .+ m.mass * b
		lp = logpdf(Normal(0.5, 1), a) + sum(bi -> logpdf(Normal(0, 10), bi), b) +
			logpdf(Normal(0, 1), log_sigma)
		# m7.6 (K = 6) fixes sigma at 0.001, as the book
		sigma = K == 6 ? 0.001 : exp(log_sigma)
		for i in eachindex(m.brain)
			lp += logpdf(Normal(mu[i], sigma), m.brain[i])
		end
		lp
	end

	polynomial_transformation(K) = as((a = asℝ, b = as(Vector, K), log_sigma = asℝ))
end;

# ╔═╡ 99bdb5dd-01ee-4133-9723-de2145e6079a
md" #### Julia code snippet for figure 7.3"

# ╔═╡ 8c370496-345b-477d-bb8b-43e20bc5dd8b
md"
!!! note
	As in the book, the models are fitted with `dhmc_quap`, m7.6 (k = 6) has sigma fixed at 0.001, and the band is the 89% interval of mu. R² is computed from the posterior mean of mu.
"

# ╔═╡ a7a86cdf-8e02-4807-bf0b-cf503ff7dbcc
# Figure 7.3 (R: 7.10 for each of m7.1 - m7.6)
let
	f = Figure(; size=default_figure_resolution)
	r2array = Float64[]
	mass_step_range = range(minimum(df.mass_s), maximum(df.mass_s); length=100)
	for k in 1:6
		lr = k > 3 ? 2 : 1
		mc = k > 3 ? k - 3 : k
		mass_steps = [x^i for x in mass_step_range, i in 1:k]
		m = Polynomial(df.brain_s, df.mass_s, k)
		q = dhmc_quap(m, polynomial_transformation(k); init = (a = 0.5, b = zeros(k), log_sigma = 0.0))
		post = posterior_df(q; rng = Xoshiro(1))
		b = [collect(r) for r in eachrow(Matrix(post[:, ["b.$i" for i in 1:k]]))]
		global ndf = DataFrame(a = post.a, b = b, log_sigma = post.log_sigma,
			mu = [a .+ m.mass * bi for (a, bi) in zip(post.a, b)],
			brain_pred = [a .+ mass_steps * bi for (a, bi) in zip(post.a, b)])
		pred = reduce(hcat, ndf.brain_pred)          # 100 x draws
		pi89 = [quantile(r, [0.055, 0.945]) for r in eachrow(pred)]

		r = mean(ndf.mu) - df.brain_s
		append!(r2array, 1 - var(r; corrected=false) / var(df.brain_s; corrected=false))

		ax = Axis(f[lr, mc]; xlabel="body mass (std)", ylabel="brain volume (std)",
			title="m7.$k: R² = $(round(r2array[end]; digits=2))")
		band!(mass_step_range, first.(pi89), last.(pi89); color=(:grey, 0.3))
		lines!(mass_step_range, mean(ndf.brain_pred); color=:black)
		scatter!(df.mass_s, df.brain_s; color=:white, strokecolor=:blue, strokewidth=1)
		k == 6 && ylims!(ax, -0.4, 1.5)    # as the book; m7.6 dips far below 0
	end
	f
end

# ╔═╡ 57f94564-d63b-4c27-a813-039267d53a4c
mean(ndf.mu)

# ╔═╡ 8cdda925-4cbf-4f42-9718-f629d1483a06
mean(ndf.b)

# ╔═╡ 3ef8ef11-3a18-43e6-8ac7-6bc82d06f423
md"""
#### The Stan models with CmdStan.jl, for comparison

m7.1 sampled with Stan against the DynamicHMC draws, and the quadratic approximations of m7.1 - m7.6 against CmdStan.jl's `quap`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ d04a61f3-bcd0-4abe-95d3-0676400140b4
stan7_1 = "
data {
 int < lower = 1 > N; 			// Sample size
 vector[N] brain; 				// Outcome
 vector[N] mass; 				// Predictor
}

parameters {
 real a;                        // Intercept
 real bA;                       	// Slope (regression coefficients)
 real log_sigma;                	// log of the error SD
}

model {
  vector[N] mu;               		// mu is a vector
  a ~ normal(0.5, 1);         		//Priors
  bA ~ normal(0, 10);
  log_sigma ~ normal(0, 1);
  mu = a + bA * mass;
  brain ~ normal(mu , exp(log_sigma));   // Likelihood
}
";

# ╔═╡ 0ab42a15-dc29-4bab-a094-f34e15eb11ac
stan7_2 = "
data {
	int < lower = 1 > N; 			// Sample size
	int < lower = 1 > K;			// Degree of polynomial
	int < lower = 1 > L;			// Number of predicted brain values
	vector[N] brain; 				// Outcome
	matrix[N, K] mass; 				// Predictor
	matrix[L, K] mass_steps;        // Predictor steps
}
parameters {
 real a;                            // Intercept
 vector[K] b;                       // K slope(s)
 real log_sigma;    	            // Error
}
transformed parameters {
    vector[N] mu;
	vector[L] brain_pred;
    mu = a + mass * b;
	brain_pred = a + mass_steps * b;
}
model {
  a ~ normal(0.5, 1);         	//Priors
  b ~ normal(0, 10);
  log_sigma ~ normal(0, 1);
  // m7.6 (k = 6) fixes sigma at 0.001, as the book
  brain ~ normal(mu , K == 6 ? 0.001 : exp(log_sigma));   // Likelihood
}
";

# ╔═╡ 8efb2ed4-bdb6-4f9c-97c9-9ec662317b96
begin
	fit7_1s = stan(StanModel("m7.1s", stan7_1), Sample(); data)
	compare_posteriors(post7_1_df, posterior_df(fit7_1s), [:a, :bA, :log_sigma])
end

# ╔═╡ 0d203fe5-f874-4078-81ec-e9ef4721159a
quap_comparison = let
	sm = StanModel("m7_2", stan7_2)
	mass_step_range = range(minimum(df.mass_s), maximum(df.mass_s); length=100)
	mapreduce(vcat, 1:6) do k
		mass = [x^i for x in df.mass_s, i in 1:k]
		mass_steps = [x^i for x in mass_step_range, i in 1:k]
		data = (N = nrow(df), K = k, L = length(mass_step_range), brain = df.brain_s, mass, mass_steps)
		init = (a = 0.5, b = zeros(k), log_sigma = 0.0)
		qs = quap(sm; data, init, seed = 1)
		q = dhmc_quap(Polynomial(df.brain_s, df.mass_s, k), polynomial_transformation(k); init)
		names_k = ["a"; ["b.$i" for i in 1:k]]
		DataFrame(model = "m7.$k", parameter = names_k,
			mode_dhmc_quap = [q.mode[findfirst(==(p), q.names)] for p in names_k],
			mode_stan_quap = [qs.mode[findfirst(==(p), qs.names)] for p in names_k])
	end
end

# ╔═╡ 6a0c5cea-3a27-44ba-a752-98a4b8e8e5e5
md" The largest difference between the `dhmc_quap` and the Stan `quap` modes:"

# ╔═╡ c800d812-a743-49db-b7df-c26beb435247
maximum(abs, quap_comparison.mode_dhmc_quap - quap_comparison.mode_stan_quap)

# ╔═╡ Cell order:
# ╠═b7976bd4-36db-431b-bab1-2c6c5d96ee32
# ╠═8887eead-ffee-4369-8b34-47199831de56
# ╟─02977d6f-4db4-40c7-8a37-8f7f5b2ebec7
# ╟─8ba9e147-c5c4-48d8-bba5-4732cee5a588
# ╠═37429072-4225-48b4-8301-393bbf923237
# ╠═93f7ddbd-6af6-43a4-9198-4ab8211e315e
# ╟─33640f4e-f66c-4769-a819-7ebffe029883
# ╠═8a43d442-6c12-4d0d-be70-d3207927dde2
# ╟─a5896612-f5ad-487a-8ab5-428be4d3ebd4
# ╠═ee538985-2739-48a2-9523-11cba2a91629
# ╠═8a1b424c-d6de-4ac2-bae7-bbc8c9b5f2e9
# ╠═89606d0e-db43-46ad-8d1c-972e5509b6eb
# ╟─0a2a4954-3e6e-4ddc-b303-a736a2623f42
# ╟─91e96df2-4942-47f7-8a3c-994c40fbe53a
# ╠═949601a2-83b3-4096-842e-caca759a418b
# ╠═8ba6575f-f9f3-4089-a3c9-f1e722ff0fb6
# ╠═119bf9f3-6722-4c53-b1c0-1b0a78f701b9
# ╠═1dc341ac-bc8c-45ef-855c-bbcc87fd95cf
# ╠═190d98b9-b671-40ba-8934-3ae957bdc32f
# ╠═0af7e882-d2f4-418c-bd02-13d6c8215f00
# ╠═23700f9a-dced-4486-8708-e884af806e89
# ╠═691905df-9c13-4538-9a22-e68d1a9fc06a
# ╟─5417400a-2c71-4f8f-8532-b4e65cf4a64b
# ╠═1e3d9b40-0185-478d-ab0a-51710f217a9e
# ╠═0a514c10-e2f5-4e37-82e7-327d48c63a38
# ╠═6b2ed7f8-bd07-4251-a17a-52825eecb630
# ╠═c8904a2a-5508-4e72-b7b6-f9dc6d9860a8
# ╟─91d31944-1654-4e63-9356-c22657684b09
# ╠═22b3e587-5ac0-48c5-92cd-cc4abcea9f70
# ╟─f40cabfc-e86a-4e85-8dc4-64ac6f21c4be
# ╠═d6d5151e-c67b-459c-b472-2e90fdae3a75
# ╟─c2c87a1c-57b9-4a2b-b1ca-c8705203f661
# ╟─d68a91fa-4db9-4c88-8413-2efad461bd97
# ╟─7813cd59-7861-4ec8-82c2-dac092ca8ea7
# ╠═e3a4b7aa-26e0-4d81-acbb-48df3d03a98b
# ╟─99bdb5dd-01ee-4133-9723-de2145e6079a
# ╟─8c370496-345b-477d-bb8b-43e20bc5dd8b
# ╠═a7a86cdf-8e02-4807-bf0b-cf503ff7dbcc
# ╠═57f94564-d63b-4c27-a813-039267d53a4c
# ╠═8cdda925-4cbf-4f42-9718-f629d1483a06
# ╟─3ef8ef11-3a18-43e6-8ac7-6bc82d06f423
# ╠═d04a61f3-bcd0-4abe-95d3-0676400140b4
# ╠═0ab42a15-dc29-4bab-a094-f34e15eb11ac
# ╠═8efb2ed4-bdb6-4f9c-97c9-9ec662317b96
# ╠═0d203fe5-f874-4078-81ec-e9ef4721159a
# ╟─6a0c5cea-3a27-44ba-a752-98a4b8e8e5e5
# ╠═c800d812-a743-49db-b7df-c26beb435247
