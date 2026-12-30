### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 5f9535dd-7d20-5f17-ac05-62543b9edc89
using Pkg

# ╔═╡ e6a57312-f97e-54f6-82e1-7c3e4495aea5
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 8f76b858-c0ae-5f2c-8798-d14e1a6718d1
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
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 2efe6bf9-460c-506e-81f0-eb968a98e4e6
md" ## 7.1 - The problem with parameters (DynamicHMC)."

# ╔═╡ 249565bc-2435-543a-a057-1bc821a6ca20
md" ##### Set page layout for notebook."

# ╔═╡ 72f841e3-3ce1-5840-a198-eaf6876f66e1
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

# ╔═╡ 743a8348-2bdc-54eb-ba6f-5c53c029b9e4
md" #### Julia code snippet 7.01"

# ╔═╡ 63d9eca1-c9b9-535d-b307-751465447628
begin
	sppnames = [:afarensis, :africanus, :habilis,
		:boisei, :rudolfensis, :ergaster, :sapiens]
	brainvol = [438, 452, 612, 521, 752, 871, 1350]
	masskg = [37, 35.5, 34.5, 41.5, 55.5, 61, 53.5]
	df = DataFrame(species = sppnames, brain = brainvol, mass = masskg)
end

# ╔═╡ f40c9b55-56f0-53d4-a536-c3daa885d04d
md" #### Julia code snippet 7.02"

# ╔═╡ 20357878-f6da-5419-82ef-a67a69251406
begin
	df[!, :brain_s] = df.brain / maximum(df.brain) 
	scale_df_cols!(df, :mass)
	data = (N = size(df, 1), brain = df.brain_s, mass = df.mass_s)
end

# ╔═╡ e05d2a2f-2a78-5a43-92d8-566213079165
df

# ╔═╡ fd8ca5bd-a29f-5dde-ad65-f402bdf8747e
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

# ╔═╡ 0ff0b61c-a23e-5060-bda1-18980c21a9b5
md" #### Julia code snippet 7.03"

# ╔═╡ d6565d43-6945-5fd1-b872-a4109ffacec1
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

# ╔═╡ 05dc6e1a-0956-5089-8711-879e14a5dced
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

# ╔═╡ 28091942-111b-585e-8cb8-28e9610cf6ef
begin
	r7_1 = dhmc_sample(M7_1(df.brain_s, df.mass_s), t7_1; rng = Xoshiro(71))
	dhmc_summary(r7_1)
end

# ╔═╡ 83e28c1d-9a91-5343-aa71-7d5193eddb7e
begin
	post7_1_df = posterior_df(r7_1)
	ms7_1 = model_summary(post7_1_df, [:a, :bA, :log_sigma])
end

# ╔═╡ ef1264cf-802f-5f56-b9cd-cd8c6e77f416
m7_1_ols = lm(@formula(brain_s ~ 1 + mass_s), df)

# ╔═╡ aac06195-68b4-5957-901c-cb47e405c0a9
m7_1_fit = fit(Normal, summary_value(ms7_1, "a", "mean") .+ summary_value(ms7_1, "bA", "mean") .* df.mass_s)

# ╔═╡ 272d76b7-e81a-5540-8479-c2eb537c454b
describe(post7_1_df)

# ╔═╡ 3257df87-fead-5b8e-b5bf-7b9701ddeee7
exp(mean(post7_1_df.log_sigma))

# ╔═╡ 64c336e4-a42e-5bab-a386-76d61633f54a
let
	x_s = -1.3:0.1:1.7
	y_s = summary_value(ms7_1, :a, :mean) .+ summary_value(ms7_1, :bA, :mean) .* x_s
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1])
	scatter!(df.mass_s, df.brain_s)
	lines!(x_s, y_s)
	f
end

# ╔═╡ 50212cb8-1e33-57aa-92b4-f04b835852b0
md" #### Julia code snippet 7.4"

# ╔═╡ f087a8df-fc94-54ae-ae65-552b97a09127
m1 = lm(@formula(brain_s ~ mass_s), df)

# ╔═╡ 69a79fa9-7e83-5517-9e16-e53112d8faa9
m2 = lm(@formula(brain ~ mass), df)

# ╔═╡ d320db92-cf1b-5306-b34c-e8dcd8987900
deviance(m1)

# ╔═╡ 33a1004e-fcad-594d-8599-c5c4f9587155
deviance(m2)

# ╔═╡ f16a0007-03d0-5267-bd63-b87379c3f4f2
md" #### Julia code snippet 7.5"

# ╔═╡ 9033a4f8-1235-5dc8-a0fe-6254491b5e56
function r2_is_bad(pred, df::DataFrame)
	s = mean(pred, dims=2)
	r = s - df.brain_s
	1 - var(r; corrected=false) / var(df.brain_s; corrected=false)
end

# ╔═╡ 9ab09323-ba1c-5482-a8a1-1b8b5f5af6a5
md" #### Julia code snippet 7.6"

# ╔═╡ acb118fa-8bdd-515f-b3a5-79831e367845
let
	preds = [summary_value(ms7_1, :a, :mean) .+ summary_value(ms7_1, :bA, :mean) .* x for x in df.mass_s]
	r2_is_bad(preds, df)
end

# ╔═╡ 47beea97-90a7-5b71-a054-c21911c7354f
md" #### Julia code snippet 7.7 - 7.10"

# ╔═╡ 03153821-fe58-539d-9dee-103a2da032ce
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

# ╔═╡ 2819ea50-4445-5873-8b90-6567e592681c
md"""
The DynamicHMC model, for degree `K`. Stan's `transformed parameters` `mu` and `brain_pred` are not part of the draws: below they are computed from the draws of `a` and `b`. The draws then go in a DataFrame with a vector per draw for `b`, `mu` and `brain_pred`, as CmdStan.jl's `DataFrame(fit; nested = true)` gives.
"""

# ╔═╡ a8cd25ec-d8f6-59c2-b4b9-9c0333cb6107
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

# ╔═╡ 78d755f3-b82a-5eeb-8625-ac544c85cd30
md" #### Julia code snippet for figure 7.3"

# ╔═╡ 2cb8dcf3-d7aa-50f4-b4cd-09d1e4edc385
md"
!!! note
	As in the book, the models are fitted with `dhmc_quap`, m7.6 (k = 6) has sigma fixed at 0.001, and the band is the 89% interval of mu. R² is computed from the posterior mean of mu.
"

# ╔═╡ c86d7b23-3394-5a42-b95b-0d6d04eec29d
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

# ╔═╡ 6f466163-41a3-514a-8fd9-3b31575474d7
mean(ndf.mu)

# ╔═╡ 423433c5-34f7-5762-8b2c-db818274739a
mean(ndf.b)

# ╔═╡ d0daccb5-2550-5db9-b933-40b9f3d0d3d5
md"""
#### The Stan models with CmdStan.jl, for comparison

m7.1 sampled with Stan against the DynamicHMC draws, and the quadratic approximations of m7.1 - m7.6 against CmdStan.jl's `quap`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ d6d9d460-69f7-430a-a13d-01b5527cbc9a
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 97658e46-ecd7-43af-83ca-a47b302bf891
if compare_stan
	using CmdStan
end

# ╔═╡ dd355838-bf5c-5a24-a23f-eb360939eeb2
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

# ╔═╡ 6e97dd9e-e1fa-524e-9f28-1929d675860e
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

# ╔═╡ d17c9e4b-98fc-55cf-834a-f826a8eeccd6
if compare_stan
	begin
		res7_1 = compare_with_stan("m7.1", stan7_1, data, post7_1_df)
		res7_1.comparison
	end
end

# ╔═╡ db6bd0d2-b01f-52bf-ba3a-8eb1c5529115
if compare_stan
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
end

# ╔═╡ f67cee9b-0118-504a-83ee-53ca130d32a2
md" The largest difference between the `dhmc_quap` and the Stan `quap` modes:"

# ╔═╡ eae0e05d-4719-5ab4-a12b-b7802c067c57
if compare_stan
	maximum(abs, quap_comparison.mode_dhmc_quap - quap_comparison.mode_stan_quap)
end

# ╔═╡ 3081c7ea-4c9e-555f-b4b1-1f5fb2557f02
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 88c7392b-5703-5bce-aac9-8a22c2a32e56
if compare_stan
	stan_timing = DataFrame([res7_1.timing])
end

# ╔═╡ Cell order:
# ╠═5f9535dd-7d20-5f17-ac05-62543b9edc89
# ╠═e6a57312-f97e-54f6-82e1-7c3e4495aea5
# ╟─2efe6bf9-460c-506e-81f0-eb968a98e4e6
# ╟─249565bc-2435-543a-a057-1bc821a6ca20
# ╠═72f841e3-3ce1-5840-a198-eaf6876f66e1
# ╠═8f76b858-c0ae-5f2c-8798-d14e1a6718d1
# ╟─743a8348-2bdc-54eb-ba6f-5c53c029b9e4
# ╠═63d9eca1-c9b9-535d-b307-751465447628
# ╟─f40c9b55-56f0-53d4-a536-c3daa885d04d
# ╠═20357878-f6da-5419-82ef-a67a69251406
# ╠═e05d2a2f-2a78-5a43-92d8-566213079165
# ╠═fd8ca5bd-a29f-5dde-ad65-f402bdf8747e
# ╟─0ff0b61c-a23e-5060-bda1-18980c21a9b5
# ╟─d6565d43-6945-5fd1-b872-a4109ffacec1
# ╠═05dc6e1a-0956-5089-8711-879e14a5dced
# ╠═28091942-111b-585e-8cb8-28e9610cf6ef
# ╠═83e28c1d-9a91-5343-aa71-7d5193eddb7e
# ╠═ef1264cf-802f-5f56-b9cd-cd8c6e77f416
# ╠═aac06195-68b4-5957-901c-cb47e405c0a9
# ╠═272d76b7-e81a-5540-8479-c2eb537c454b
# ╠═3257df87-fead-5b8e-b5bf-7b9701ddeee7
# ╠═64c336e4-a42e-5bab-a386-76d61633f54a
# ╟─50212cb8-1e33-57aa-92b4-f04b835852b0
# ╠═f087a8df-fc94-54ae-ae65-552b97a09127
# ╠═69a79fa9-7e83-5517-9e16-e53112d8faa9
# ╠═d320db92-cf1b-5306-b34c-e8dcd8987900
# ╠═33a1004e-fcad-594d-8599-c5c4f9587155
# ╟─f16a0007-03d0-5267-bd63-b87379c3f4f2
# ╠═9033a4f8-1235-5dc8-a0fe-6254491b5e56
# ╟─9ab09323-ba1c-5482-a8a1-1b8b5f5af6a5
# ╠═acb118fa-8bdd-515f-b3a5-79831e367845
# ╟─47beea97-90a7-5b71-a054-c21911c7354f
# ╟─03153821-fe58-539d-9dee-103a2da032ce
# ╟─2819ea50-4445-5873-8b90-6567e592681c
# ╠═a8cd25ec-d8f6-59c2-b4b9-9c0333cb6107
# ╟─78d755f3-b82a-5eeb-8625-ac544c85cd30
# ╟─2cb8dcf3-d7aa-50f4-b4cd-09d1e4edc385
# ╠═c86d7b23-3394-5a42-b95b-0d6d04eec29d
# ╠═6f466163-41a3-514a-8fd9-3b31575474d7
# ╠═423433c5-34f7-5762-8b2c-db818274739a
# ╟─d0daccb5-2550-5db9-b933-40b9f3d0d3d5
# ╠═d6d9d460-69f7-430a-a13d-01b5527cbc9a
# ╠═97658e46-ecd7-43af-83ca-a47b302bf891
# ╠═dd355838-bf5c-5a24-a23f-eb360939eeb2
# ╠═6e97dd9e-e1fa-524e-9f28-1929d675860e
# ╠═d17c9e4b-98fc-55cf-834a-f826a8eeccd6
# ╠═db6bd0d2-b01f-52bf-ba3a-8eb1c5529115
# ╟─f67cee9b-0118-504a-83ee-53ca130d32a2
# ╠═eae0e05d-4719-5ab4-a12b-b7802c067c57
# ╟─3081c7ea-4c9e-555f-b4b1-1f5fb2557f02
# ╠═88c7392b-5703-5bce-aac9-8a22c2a32e56
