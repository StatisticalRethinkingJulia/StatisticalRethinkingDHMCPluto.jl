### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 2a7276e4-a213-5451-ab85-70546474ad99
using Pkg

# ╔═╡ 2cd5bd0b-621d-50d2-8996-91ff2cfb7393
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ abd541c8-c68d-5c9c-a857-a9012a75a0ee
begin
	# Graphics related
	using CairoMakie

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 1dc9b966-9a23-54a8-a689-0b4fc347f36d
md" ## 8 - Conditional manatees (DynamicHMC)."

# ╔═╡ 0d03e04e-3f93-503b-8d62-197703aab717
md" ##### Set page layout for notebook."

# ╔═╡ d0a365ef-b50e-5e19-8a20-43edba06971c
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ dd1a003b-aebe-5541-9cc3-ace43eaef68a
md"
!!! note
	The R snippets in this chapter use `quap()`. Here each Stan model of the CmdStan notebook is followed by its DynamicHMC model, fitted with `dhmc_quap()`, so the estimates can be compared with R's. At the end the models are also sampled with NUTS and compared with Stan. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ f92525ef-d6a7-5c95-9dad-c51f1e34e8cf
md" ## 8.1 - Building an interaction."

# ╔═╡ 2b5c8609-d29a-5783-803b-5c27783d97fd
md" #### Julia code snippet 8.1"

# ╔═╡ 82ac1730-d2c5-5636-a667-8a6e69edd3ef
begin
	rugged = CSV.read(sr_datadir("rugged.csv"), DataFrame)

	# Keep the countries with GDP data
	dd = dropmissing(rugged, :rgdppc_2000)

	# Log of the outcome, rescale variables
	dd.log_gdp = log.(dd.rgdppc_2000)
	dd.log_gdp_s = dd.log_gdp / mean(dd.log_gdp)
	dd.rugged_s = dd.rugged / maximum(dd.rugged)
	describe(dd[:, [:rgdppc_2000, :log_gdp, :log_gdp_s, :rugged, :rugged_s]])
end

# ╔═╡ 2642b114-5430-56ac-91e3-22ee42e9ec5c
md" The mean of `rugged_s` is about 0.215, the value the models use to center ruggedness."

# ╔═╡ 6990a5aa-d720-58d9-823d-323a7d9ffccf
r̄ = 0.215

# ╔═╡ 2895759c-9237-5fd4-816e-15b3ecaadb2b
mean(dd.rugged_s)

# ╔═╡ 6c3c92e2-e7a3-5480-9f5e-73abfd4c84e9
md" #### Julia code snippet 8.2"

# ╔═╡ 26498745-fc1e-5f95-aa9b-971c56f7b0c6
md" The widths of the priors on `a` and `b` are passed in as data, so the same Stan model can be used for snippets 8.2 and 8.5."

# ╔═╡ 468ecfef-0f17-5778-bf6c-b0efe7f2c6c3
md"""
The DynamicHMC model below has the prior widths as fields. Each model has a method `loglik_terms(m, θ)`: the log likelihood of each observation, as `log_lik` in `generated quantities`.

The Stan model `stan8_1` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	vector[N] G;				// Log GDP, as proportion of the mean
	vector[N] R;				// Ruggedness, as proportion of the maximum
	real r_bar;
	real<lower=0> sd_a;			// Widths of the priors
	real<lower=0> sd_b;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + b * (R - r_bar);
}
model {
	a ~ normal(1, sd_a);
	b ~ normal(0, sd_b);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
```
"""

# ╔═╡ 46f49d52-ec34-56bd-acdd-7c3a002956d0
begin
	struct M8_1
		G::Vector{Float64}       # Log GDP, as proportion of the mean
		R::Vector{Float64}       # Ruggedness, as proportion of the maximum
		r_bar::Float64
		sd_a::Float64            # Widths of the priors
		sd_b::Float64
	end

	loglik_terms(m::M8_1, θ) = logpdf.(Normal.(θ.a .+ θ.b .* (m.R .- m.r_bar), θ.sigma), m.G)

	(m::M8_1)(θ) = logpdf(Normal(1, m.sd_a), θ.a) + logpdf(Normal(0, m.sd_b), θ.b) +
		logpdf(Exponential(1), θ.sigma) + sum(loglik_terms(m, θ))

	t8_1 = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ adc5bd7a-5c59-5251-8714-8756ce4dc8b6
begin
	data8_1a = (N = nrow(dd), G = dd.log_gdp_s, R = dd.rugged_s, r_bar = r̄,
		sd_a = 1, sd_b = 1)
	m8_1a = M8_1(dd.log_gdp_s, dd.rugged_s, r̄, 1, 1)
	q8_1a = dhmc_quap(m8_1a, t8_1; init = (a = 1.0, b = 0.0, sigma = 0.2))
end

# ╔═╡ b399fe29-de26-5d4c-b2ad-cfe01d7e58e1
md" #### Julia code snippet 8.3"

# ╔═╡ 4cea2738-bb73-5c65-ba24-8de41c6fb24e
begin
	Random.seed!(7)
	prior8_1a = DataFrame(a = rand(Normal(1, 1), 10_000), b = rand(Normal(0, 1), 10_000))
	prior8_1b = DataFrame(a = rand(Normal(1, 0.1), 10_000), b = rand(Normal(0, 0.3), 10_000))
end;

# ╔═╡ a157bae6-3a72-54cc-8486-38dcc7724f52
let
	xs = range(-0.1, 1.1; length = 30)
	f = Figure(; size = default_figure_resolution)
	for (i, (prior, title)) in enumerate([
			(prior8_1a, "a ~ Normal(1, 1), b ~ Normal(0, 1)"),
			(prior8_1b, "a ~ Normal(1, 0.1), b ~ Normal(0, 0.3)")])
		ax = Axis(f[1, i]; title, xlabel = "ruggedness", ylabel = "log GDP (prop. of mean)",
			limits = (0, 1, 0.5, 1.5))
		for r in eachrow(prior[1:50, :])
			lines!(ax, xs, r.a .+ r.b .* (xs .- r̄); color = (:black, 0.3))
		end
		hlines!(ax, collect(extrema(dd.log_gdp_s)); color = :darkred, linestyle = :dash)
	end
	f
end

# ╔═╡ e227df9f-b82d-5f34-a49f-d2f40c7613b8
md" The dashed lines are the smallest and largest observed values. Many of the lines from the first pair of priors (left) are impossible: they leave the range of the data, even close to the mean ruggedness. The second pair (right, snippet 8.5) is more reasonable."

# ╔═╡ 3c1d002f-1467-5026-9d0a-c0b71728f124
md" #### Julia code snippet 8.4"

# ╔═╡ 7afd4d8a-9b4f-5833-9018-e2a60a4b8a20
md" A line from the minimum to the maximum observed log GDP has a slope of about 0.6. The proportion of the prior slopes steeper than that:"

# ╔═╡ 61f87d31-6ea9-53b4-ad5d-e88d6ceac307
mean(abs.(prior8_1a.b) .> 0.6)

# ╔═╡ 22dccc89-1660-5811-ac64-c51339fa65a5
md" The same proportion for the second prior:"

# ╔═╡ 7fe5e291-6782-55ca-927d-9f061e824851
mean(abs.(prior8_1b.b) .> 0.6)

# ╔═╡ 78ad271b-3573-5657-b92a-d1f6f94d4bd2
md" #### Julia code snippet 8.5"

# ╔═╡ 7b92703e-5aa7-59a7-bc3a-1f1d026b1901
begin
	data8_1 = merge(data8_1a, (sd_a = 0.1, sd_b = 0.3))
	m8_1 = M8_1(dd.log_gdp_s, dd.rugged_s, r̄, 0.1, 0.3)
	q8_1 = dhmc_quap(m8_1, t8_1; init = (a = 1.0, b = 0.0, sigma = 0.2))
end

# ╔═╡ 1572003c-e1e9-50b1-a91f-8c45d1537934
md" #### Julia code snippet 8.6"

# ╔═╡ 14bbd081-d26f-5ac1-b542-af91761cf296
post8_1 = posterior_df(q8_1; rng = Xoshiro(81));

# ╔═╡ 0d2681e4-b66a-5837-92ab-ff016cde7b54
model_summary(post8_1, [:a, :b, :sigma])

# ╔═╡ a1a1d8d5-3999-5a05-a2c5-cd8fb570fcdb
md" R (mean, sd): `a` 1.00, 0.01; `b` 0.00, 0.05; `sigma` 0.14, 0.01."

# ╔═╡ 40595bdd-746f-5ec0-ab42-11140353691b
md" ### 8.1.2 - Adding an indicator variable isn't enough."

# ╔═╡ 99722735-ecee-5e07-bdad-2ecd84205ca2
md" #### Julia code snippet 8.7"

# ╔═╡ c224f5a7-2f03-51a5-853f-a5fea2d5227f
md" `cid` is 1 for African nations, 2 for all others."

# ╔═╡ 478eb7d9-55e2-56d9-8a64-ed91acd9aa72
begin
	dd.cid = ifelse.(dd.cont_africa .== 1, 1, 2)
	data8_2 = (N = nrow(dd), K = 2, G = dd.log_gdp_s, R = dd.rugged_s, r_bar = r̄, cid = dd.cid)
end;

# ╔═╡ 0a0278b7-4979-5c53-b65c-3a1a42e49fa4
md" #### Julia code snippet 8.8"

# ╔═╡ 3621df25-5ae1-52e0-8f0a-24392600808a
md"""
The Stan model `stan8_2` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	int<lower=1> K;
	vector[N] G;
	vector[N] R;
	real r_bar;
	array[N] int<lower=1, upper=K> cid;
}
parameters {
	vector[K] a;
	real b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a[cid] + b * (R - r_bar);
}
model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
```
"""

# ╔═╡ 78ed74ed-1e2b-5a06-aeaa-eb22e8019c57
begin
	struct M8_2
		G::Vector{Float64}
		R::Vector{Float64}
		r_bar::Float64
		cid::Vector{Int}
	end

	loglik_terms(m::M8_2, θ) = logpdf.(Normal.(θ.a[m.cid] .+ θ.b .* (m.R .- m.r_bar), θ.sigma), m.G)

	(m::M8_2)(θ) = sum(logpdf.(Normal(1, 0.1), θ.a)) + logpdf(Normal(0, 0.3), θ.b) +
		logpdf(Exponential(1), θ.sigma) + sum(loglik_terms(m, θ))

	t8_2 = as((a = as(Vector, 2), b = asℝ, sigma = asℝ₊))
	m8_2 = M8_2(dd.log_gdp_s, dd.rugged_s, r̄, dd.cid)
end;

# ╔═╡ 5b5153ff-9a29-583d-ae6b-a2043d766cfc
q8_2 = dhmc_quap(m8_2, t8_2; init = (a = [1.0, 1.0], b = 0.0, sigma = 0.2))

# ╔═╡ e8abb93f-531c-55b0-9b8e-5dbc19f4a3b7
md" #### Julia code snippet 8.9"

# ╔═╡ df9af35d-ca38-532b-baa4-e985edd2d2d5
md" R: WAIC is -252.3 for `m8.2` and -188.8 for `m8.1`, a difference of 63.5 (standard error 15.1)."

# ╔═╡ 7b9d0e35-034c-53fb-be49-52caf88006b2
md" #### Julia code snippet 8.10"

# ╔═╡ c5248759-74c0-5d4c-88ea-b64a051a0912
post8_2 = posterior_df(q8_2; rng = Xoshiro(82));

# ╔═╡ 049c2cd5-6543-5526-a7b6-d296f87382c3
model_summary(post8_2, ["a.1", "a.2", "b", "sigma"])

# ╔═╡ eb438cb2-5393-5051-aa9a-88cc274ced89
md" R (mean, sd): `a[1]` 0.88, 0.02; `a[2]` 1.05, 0.01; `b` -0.05, 0.05; `sigma` 0.11, 0.01."

# ╔═╡ a3dc7fd6-8f12-537b-9468-a3332cb51c8c
md" #### Julia code snippet 8.11"

# ╔═╡ 581d1b78-c4e6-5f17-bb73-c098a8019428
let
	diff_a1_a2 = post8_2[:, "a.1"] .- post8_2[:, "a.2"]
	PI(diff_a1_a2)
end

# ╔═╡ 56d5e9a2-6ada-5464-8cd5-254f992c475a
md" R: -0.199, -0.138."

# ╔═╡ bc19c1c7-f6ee-583d-b341-dd3de881042c
md" #### Julia code snippet 8.12"

# ╔═╡ fe82a3cc-9149-530c-b73e-9512dca4e9a5
# Draw the mean and the 97% interval of `mu` (draws × x values)
function mean_band!(ax, xs, mu; color = :black, perc_prob = 0.97)
	bounds = [PI(c; perc_prob) for c in eachcol(mu)]
	band!(ax, xs, first.(bounds), last.(bounds); color = (color, 0.2))
	lines!(ax, xs, vec(mean(mu; dims = 1)); color, linewidth = 2)
end

# ╔═╡ eaddbd79-f527-5ca4-a5e2-3c211dbef8db
let
	xs = range(-0.1, 1.1; length = 30)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "m8.2", xlabel = "ruggedness (standardized)",
		ylabel = "log GDP (as proportion of mean)", limits = (-0.05, 1.05, nothing, nothing))
	for (cid, label, color) in [(2, "Not Africa", :black), (1, "Africa", :darkblue)]
		mu = post8_2[:, "a.$cid"] .+ post8_2.b .* (xs' .- r̄)
		mean_band!(ax, xs, mu; color)
		dc = dd[dd.cid .== cid, :]
		scatter!(ax, dc.rugged_s, dc.log_gdp_s; color, label,
			marker = cid == 1 ? :circle : :utriangle)
	end
	axislegend(ax)
	f
end

# ╔═╡ a413669e-5192-5f41-a8f3-ff254f238061
md" The indicator variable moves the line for Africa down, but both groups still get the same slope."

# ╔═╡ 22a7f4e9-7a5a-5046-b876-e68bf6631f6f
md" ### 8.1.3 - Adding an interaction does work."

# ╔═╡ 95c83a1c-175c-5d94-87b7-8d08cf87ac09
md" #### Julia code snippet 8.13"

# ╔═╡ 217c47f5-fd2e-52b8-bfed-9f1ec85722b1
md"""
The Stan model `stan8_3` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	int<lower=1> K;
	vector[N] G;
	vector[N] R;
	real r_bar;
	array[N] int<lower=1, upper=K> cid;
}
parameters {
	vector[K] a;
	vector[K] b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a[cid] + b[cid] .* (R - r_bar);
}
model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
```
"""

# ╔═╡ ab107312-6574-56ef-b53e-f8e6d6152070
begin
	struct M8_3
		G::Vector{Float64}
		R::Vector{Float64}
		r_bar::Float64
		cid::Vector{Int}
	end

	loglik_terms(m::M8_3, θ) =
		logpdf.(Normal.(θ.a[m.cid] .+ θ.b[m.cid] .* (m.R .- m.r_bar), θ.sigma), m.G)

	(m::M8_3)(θ) = sum(logpdf.(Normal(1, 0.1), θ.a)) + sum(logpdf.(Normal(0, 0.3), θ.b)) +
		logpdf(Exponential(1), θ.sigma) + sum(loglik_terms(m, θ))

	t8_3 = as((a = as(Vector, 2), b = as(Vector, 2), sigma = asℝ₊))
	m8_3 = M8_3(dd.log_gdp_s, dd.rugged_s, r̄, dd.cid)
end;

# ╔═╡ a303a531-fae0-5ea9-87a7-4033537f58b0
begin
	# Pointwise log likelihoods (draws × observations) for 4000 draws of each quadratic approximation
	ll8_1 = pointwise_loglik(θ -> loglik_terms(m8_1, θ), q8_1; rng = Xoshiro(81))
	ll8_2 = pointwise_loglik(θ -> loglik_terms(m8_2, θ), q8_2; rng = Xoshiro(82))
	compare_models("m8.1" => ll8_1, "m8.2" => ll8_2)
end

# ╔═╡ 9662d7ba-5625-54ed-8b27-5f0ba4293ccb
q8_3 = dhmc_quap(m8_3, t8_3; init = (a = [1.0, 1.0], b = [0.0, 0.0], sigma = 0.2))

# ╔═╡ 77911073-446f-5682-8491-cd35881af2a3
md" #### Julia code snippet 8.14"

# ╔═╡ c89808d6-4ded-5867-9757-a1b756d881b2
post8_3 = posterior_df(q8_3; rng = Xoshiro(83));

# ╔═╡ 48ea3349-b57d-51e9-b044-85ba61fb935e
model_summary(post8_3, ["a.1", "a.2", "b.1", "b.2", "sigma"])

# ╔═╡ 3fb3b136-5712-51ee-942c-574c47bbbbcb
md" R (mean, sd): `a[1]` 0.89, 0.02; `a[2]` 1.05, 0.01; `b[1]` 0.13, 0.07; `b[2]` -0.14, 0.05; `sigma` 0.11, 0.01.

The R snippet says `precis(m8.5, depth=2)`, but means `m8.3`."

# ╔═╡ 8f4a5862-6f95-540c-97c2-20250e80b66c
md" #### Julia code snippet 8.15"

# ╔═╡ 46089da2-7d48-5a6b-891a-cc1c47228ad9
begin
	ll8_3 = pointwise_loglik(θ -> loglik_terms(m8_3, θ), q8_3; rng = Xoshiro(83))
	compare_models("m8.1" => ll8_1, "m8.2" => ll8_2, "m8.3" => ll8_3; criterion = :PSIS)
end

# ╔═╡ 1fcdd612-2436-5568-a0bf-84a6cab48e3a
md" R: PSIS is -258.4 for `m8.3`, -252.1 for `m8.2` (difference 6.4, standard error 6.8) and -188.9 for `m8.1`."

# ╔═╡ 00025d8f-23a8-5a2d-b835-2cfd0fffd923
md" #### Julia code snippet 8.16"

# ╔═╡ a2aa03e8-12ea-516f-a4f4-a0a4777e6b48
pk8_3 = psisloo(ll8_3)[3];

# ╔═╡ 9e2ca94b-1874-59eb-8109-da343afff813
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "PSIS diagnostic plot for m8.3", xlabel = "Observed datapoint",
		ylabel = "Pareto shape k")
	scatter!(ax, pk8_3)
	hlines!(ax, [0.5, 0.7]; color = [:orange, :darkred], linestyle = :dash)
	for i in partialsortperm(pk8_3, 1:3; rev = true)
		text!(ax, i, pk8_3[i]; text = dd.country[i], offset = (6, 0), align = (:left, :center))
	end
	f
end

# ╔═╡ 488ffb61-28e1-594d-81ff-be8e506a84fb
pk_qualify(pk8_3)

# ╔═╡ 30a05bf3-5e47-5646-b7ab-c4f18f4abc2a
md" The largest values depend on the draws. R's `PSIS()` uses 1000 draws by default and typically puts Lesotho between 0.4 and 0.6, so a warning may or may not appear."

# ╔═╡ 481a6df7-f5ad-520c-891a-bae981a81ced
md" ### 8.1.4 - Plotting the interaction."

# ╔═╡ faba3a51-03ce-5241-a70e-c292399a34d0
md" #### Julia code snippet 8.17"

# ╔═╡ 6c33ef1a-bf99-53c6-b021-30062e883480
let
	xs = range(-0.1, 1.1; length = 30)
	f = Figure(; size = default_figure_resolution)
	axs = map([(1, "African nations", :darkblue), (2, "Non-African nations", :black)]) do (cid, title, color)
		ax = Axis(f[1, cid]; title, xlabel = "ruggedness (standardized)",
			ylabel = "log GDP (as proportion of mean)", limits = (-0.05, 1.05, nothing, nothing))
		mu = post8_3[:, "a.$cid"] .+ post8_3[:, "b.$cid"] .* (xs' .- r̄)
		mean_band!(ax, xs, mu; color)
		dc = dd[dd.cid .== cid, :]
		scatter!(ax, dc.rugged_s, dc.log_gdp_s; color)
		# Label the three most rugged countries
		for r in eachrow(first(sort(dc, :rugged_s; rev = true), 3))
			text!(ax, r.rugged_s, r.log_gdp_s; text = r.country, offset = (0, 6),
				align = (r.rugged_s > 0.9 ? :right : :center, :bottom), fontsize = 12)
		end
		ax
	end
	linkyaxes!(axs...)
	f
end

# ╔═╡ dd6e73be-b5dc-5ebc-857e-d25c8f932949
md" ## 8.2 - Symmetry of interactions."

# ╔═╡ 4b3ccd2d-ae80-574d-be58-abc825f5e577
md" #### Julia code snippet 8.18"

# ╔═╡ a7fbb3d9-6d70-5c06-b55d-aad8729422a5
let
	xs = range(-0.2, 1.2; length = 30)
	muA = post8_3[:, "a.1"] .+ post8_3[:, "b.1"] .* (xs' .- r̄)
	muN = post8_3[:, "a.2"] .+ post8_3[:, "b.2"] .* (xs' .- r̄)
	delta = muA .- muN

	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Expected difference in log GDP, Africa - not Africa",
		xlabel = "ruggedness (standardized)", ylabel = "expected difference log GDP",
		limits = (-0.2, 1.2, -0.35, 0.25))
	mean_band!(ax, xs, delta)
	hlines!(ax, [0]; color = :black, linestyle = :dash)
	text!(ax, -0.15, 0.01; text = "Africa higher GDP", align = (:left, :bottom))
	text!(ax, -0.15, -0.01; text = "Africa lower GDP", align = (:left, :top))
	f
end

# ╔═╡ b1467170-1254-5d1b-99df-c247a62ee87c
md" This is the same interaction seen from the other side: instead of how the effect of ruggedness depends on the continent, it shows how the effect of the continent depends on ruggedness."

# ╔═╡ 917cbe68-64ff-57e4-ad3b-5a96ec5ee1a6
md" ## 8.3 - Continuous interactions."

# ╔═╡ 5cf88716-c983-58d3-9c96-7dc88900b180
md" #### Julia code snippet 8.19"

# ╔═╡ 26d326a6-8f7d-5efa-b430-551b9075492f
tulips = CSV.read(sr_datadir("tulips.csv"), DataFrame);

# ╔═╡ 56969e25-8049-5e56-90d6-d05a7d4040d6
describe(tulips)

# ╔═╡ e191d894-9cee-5597-9e9c-cda78f598faa
md" #### Julia code snippet 8.20"

# ╔═╡ f94e491c-0fed-5f6a-b3ba-35b153509b5e
begin
	tulips.blooms_s = tulips.blooms / maximum(tulips.blooms)
	tulips.water_c = tulips.water .- mean(tulips.water)
	tulips.shade_c = tulips.shade .- mean(tulips.shade)
	data8_4 = (N = nrow(tulips), blooms = tulips.blooms_s, water = tulips.water_c,
		shade = tulips.shade_c)
	tulips
end

# ╔═╡ 29632769-1513-5edc-8c8d-ce1667f82f31
md" #### Julia code snippet 8.21"

# ╔═╡ 02a4df25-851d-5da6-b851-52199390f0e5
md" The proportion of the prior on `a` that is outside the possible range of `blooms_s`, 0 to 1:"

# ╔═╡ b32e9ab6-a818-54d8-a370-e204ae2c1dd5
let
	a = rand(Normal(0.5, 1), 10_000)
	mean((a .< 0) .| (a .> 1))
end

# ╔═╡ 8dfe9e0c-70db-5d94-8dc5-ee0700b9b24a
md" #### Julia code snippet 8.22"

# ╔═╡ 9652d2ec-97bc-52f6-90dc-64d3ab7be66b
let
	a = rand(Normal(0.5, 0.25), 10_000)
	mean((a .< 0) .| (a .> 1))
end

# ╔═╡ c8567bac-2167-56a4-9f03-60c472e90536
md" #### Julia code snippet 8.23"

# ╔═╡ 5f69f063-ebee-579f-9926-30a9f823af75
md"""
The Stan model `stan8_4` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	vector[N] blooms;
	vector[N] water;
	vector[N] shade;
}
parameters {
	real a;
	real bw;
	real bs;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + bw * water + bs * shade;
}
model {
	a ~ normal(0.5, 0.25);
	bw ~ normal(0, 0.25);
	bs ~ normal(0, 0.25);
	sigma ~ exponential(1);
	blooms ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 02529a31-bbf1-5943-ab63-441c44104dfe
begin
	struct M8_4
		blooms::Vector{Float64}
		water::Vector{Float64}
		shade::Vector{Float64}
	end

	function (m::M8_4)(θ)
		(; a, bw, bs, sigma) = θ
		lp = logpdf(Normal(0.5, 0.25), a) + logpdf(Normal(0, 0.25), bw) + logpdf(Normal(0, 0.25), bs) +
			logpdf(Exponential(1), sigma)
		lp + sum(logpdf.(Normal.(a .+ bw .* m.water .+ bs .* m.shade, sigma), m.blooms))
	end

	t8_4 = as((a = asℝ, bw = asℝ, bs = asℝ, sigma = asℝ₊))
	m8_4 = M8_4(tulips.blooms_s, tulips.water_c, tulips.shade_c)
end;

# ╔═╡ 13af8353-981b-56d0-8aaa-f49083ec8889
q8_4 = dhmc_quap(m8_4, t8_4; init = (a = 0.5, bw = 0.0, bs = 0.0, sigma = 0.2))

# ╔═╡ 90f96cdd-b5fb-5cdf-9577-52bd89c75230
post8_4 = posterior_df(q8_4; rng = Xoshiro(84));

# ╔═╡ 4b6f7b47-71e7-5f6a-8cdb-e7e2d23daa60
model_summary(post8_4, [:a, :bw, :bs, :sigma])

# ╔═╡ c17843fd-bb04-5ebc-a8f1-98381dae33be
md" R (mean, sd): `a` 0.36, 0.03; `bw` 0.21, 0.04; `bs` -0.11, 0.04; `sigma` 0.16, 0.02."

# ╔═╡ 4730dc61-b135-5004-bc73-d115cfc07bf0
md" #### Julia code snippet 8.24"

# ╔═╡ 92e7e1c3-c6cb-5e8b-8960-add6e147c3d6
md"""
The Stan model `stan8_5` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	vector[N] blooms;
	vector[N] water;
	vector[N] shade;
}
parameters {
	real a;
	real bw;
	real bs;
	real bws;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + bw * water + bs * shade + bws * water .* shade;
}
model {
	a ~ normal(0.5, 0.25);
	bw ~ normal(0, 0.25);
	bs ~ normal(0, 0.25);
	bws ~ normal(0, 0.25);
	sigma ~ exponential(1);
	blooms ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 64f588d6-5729-5050-91f5-b3fa2fd077d8
begin
	struct M8_5
		blooms::Vector{Float64}
		water::Vector{Float64}
		shade::Vector{Float64}
	end

	function (m::M8_5)(θ)
		(; a, bw, bs, bws, sigma) = θ
		lp = logpdf(Normal(0.5, 0.25), a) + logpdf(Normal(0, 0.25), bw) + logpdf(Normal(0, 0.25), bs) +
			logpdf(Normal(0, 0.25), bws) + logpdf(Exponential(1), sigma)
		mu = a .+ bw .* m.water .+ bs .* m.shade .+ bws .* m.water .* m.shade
		lp + sum(logpdf.(Normal.(mu, sigma), m.blooms))
	end

	t8_5 = as((a = asℝ, bw = asℝ, bs = asℝ, bws = asℝ, sigma = asℝ₊))
	m8_5 = M8_5(tulips.blooms_s, tulips.water_c, tulips.shade_c)
end;

# ╔═╡ c5426892-9a5c-5ffc-9d28-9e7ff1ab46f6
q8_5 = dhmc_quap(m8_5, t8_5; init = (a = 0.5, bw = 0.0, bs = 0.0, bws = 0.0, sigma = 0.2))

# ╔═╡ ef4a6141-1030-5ae3-ab02-88e732c6b0d7
post8_5 = posterior_df(q8_5; rng = Xoshiro(85));

# ╔═╡ 27d00125-e793-568f-b971-021a3a72629d
model_summary(post8_5, [:a, :bw, :bs, :bws, :sigma])

# ╔═╡ f24e9eb4-b1dd-54ae-aee6-a6a8e7df1c45
md" R (mean, sd): `a` 0.36, 0.02; `bw` 0.21, 0.03; `bs` -0.11, 0.03; `bws` -0.14, 0.04; `sigma` 0.12, 0.02."

# ╔═╡ 7e83b2e6-9df4-54cf-94aa-79367eeea8bc
md" ### 8.3.4 - Plotting posterior predictions."

# ╔═╡ 288044ed-c48f-513e-bfa0-20a0645b3187
md" #### Julia code snippet 8.25"

# ╔═╡ dc08c276-1f2f-5fdb-a4b3-1280cbc3a298
begin
	mu8_4(r, w, s) = r.a + r.bw * w + r.bs * s
	mu8_5(r, w, s) = r.a + r.bw * w + r.bs * s + r.bws * w * s
end;

# ╔═╡ e5f4969b-4d93-5761-9b81-a3cd9eecfe68
# One row of three panels (shade -1, 0 and 1) with the lines for 20 rows of `df`
function triptych!(f, row, df, mu, name; limits = (-1.1, 1.1, -0.1, 1.1), points = true,
		highlight = false)
	ws = -1:1
	for (col, s) in enumerate(-1:1)
		ax = Axis(f[row, col]; title = "$name, shade = $s", xlabel = "water (centered)",
			ylabel = "blooms", xticks = -1:1, limits)
		for (i, r) in enumerate(eachrow(df[1:20, :]))
			strong = highlight && i == 1
			lines!(ax, ws, mu.((r,), ws, s); color = strong ? :black : (:black, 0.3),
				linewidth = strong ? 3 : 1)
		end
		if points
			idx = tulips.shade_c .== s
			scatter!(ax, tulips.water_c[idx], tulips.blooms_s[idx]; color = :darkblue)
		else
			hlines!(ax, [0, 1]; color = :darkred, linestyle = :dash)
		end
	end
	f
end

# ╔═╡ 906473dc-b86f-5dd3-9048-fbe76c30f807
let
	f = Figure(; size = (1100, 700))
	triptych!(f, 1, post8_4, mu8_4, "m8.4")
	triptych!(f, 2, post8_5, mu8_5, "m8.5")
end

# ╔═╡ ecb76c32-2a06-5e72-9746-08947ce6476a
md" Top: without the interaction the slopes are the same in all three panels. Bottom: with the interaction, the effect of water becomes smaller as shade increases."

# ╔═╡ 7cbc1986-788a-570f-8712-0f26a1129ca0
md" ### 8.3.5 - Plotting prior predictions."

# ╔═╡ d6d23cc3-ea11-5804-954e-8d6b3b52f325
md" #### Julia code snippet 8.26"

# ╔═╡ 60baa6d2-8591-5a40-bc80-8b46cb8b16c9
begin
	Random.seed!(7)
	prior8_5 = DataFrame(a = rand(Normal(0.5, 0.25), 20), bw = rand(Normal(0, 0.25), 20),
		bs = rand(Normal(0, 0.25), 20), bws = rand(Normal(0, 0.25), 20))
end;

# ╔═╡ 3679dcc2-2736-59e4-b276-41f94374b31c
let
	f = Figure(; size = (1100, 700))
	limits = (-1.1, 1.1, -0.5, 1.5)
	triptych!(f, 1, prior8_5, mu8_4, "m8.4 prior"; limits, points = false, highlight = true)
	triptych!(f, 2, prior8_5, mu8_5, "m8.5 prior"; limits, points = false, highlight = true)
end

# ╔═╡ 7cbba975-1432-5db6-8c7f-e99f52d02cfa
md" The thick line is the same draw from the prior in every panel. The dashed lines mark the possible range of `blooms_s`."

# ╔═╡ 35198cf5-f6b5-56e9-94fb-8f6d5e51357b
md" ## Practice"

# ╔═╡ 4df0837b-5e7d-5bf5-9c97-2aba26a61c5e
md" #### Julia code snippet 8.27"

# ╔═╡ 8bc9bb2d-3bb9-5a7f-8627-a53b7d81da39
md" The data for the last practice problem on language diversity."

# ╔═╡ e301b04d-676a-5467-9659-7051d5c3c84f
begin
	nettle = CSV.read(sr_datadir("nettle.csv"), DataFrame)
	nettle.lang_per_cap = nettle[:, "num.lang"] ./ nettle[:, "k.pop"]
	nettle
end

# ╔═╡ ed075513-2255-5d63-8c9f-272952a14986
md"""
#### The Stan models with CmdStan.jl, for comparison

The models above are fitted with the quadratic approximation, as in the book. Here each DynamicHMC model is also sampled with NUTS and compared with Stan's NUTS draws, and the `dhmc_quap` modes with those of CmdStan.jl's `quap`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ dab5174d-206b-4862-9214-1b9f862e1e0e
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ a545bbbe-e838-43dd-bc20-46ff8fb0c3d2
if compare_stan
	using CmdStan
end

# ╔═╡ 4ba88240-4651-5efb-86dc-94aa97c4188c
stan8_1 = "
data {
	int<lower=1> N;
	vector[N] G;				// Log GDP, as proportion of the mean
	vector[N] R;				// Ruggedness, as proportion of the maximum
	real r_bar;
	real<lower=0> sd_a;			// Widths of the priors
	real<lower=0> sd_b;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + b * (R - r_bar);
}
model {
	a ~ normal(1, sd_a);
	b ~ normal(0, sd_b);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
";

# ╔═╡ f40c8289-3d1d-530c-9093-4aceee8adf3b
stan8_2 = "
data {
	int<lower=1> N;
	int<lower=1> K;
	vector[N] G;
	vector[N] R;
	real r_bar;
	array[N] int<lower=1, upper=K> cid;
}
parameters {
	vector[K] a;
	real b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a[cid] + b * (R - r_bar);
}
model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
";

# ╔═╡ fb704b5e-477a-529c-82f3-a2f7e6967c52
stan8_3 = "
data {
	int<lower=1> N;
	int<lower=1> K;
	vector[N] G;
	vector[N] R;
	real r_bar;
	array[N] int<lower=1, upper=K> cid;
}
parameters {
	vector[K] a;
	vector[K] b;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a[cid] + b[cid] .* (R - r_bar);
}
model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(G[i] | mu[i], sigma);
}
";

# ╔═╡ 2e9214b1-92fc-54b1-a0d8-1aada88bbaf9
stan8_4 = "
data {
	int<lower=1> N;
	vector[N] blooms;
	vector[N] water;
	vector[N] shade;
}
parameters {
	real a;
	real bw;
	real bs;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + bw * water + bs * shade;
}
model {
	a ~ normal(0.5, 0.25);
	bw ~ normal(0, 0.25);
	bs ~ normal(0, 0.25);
	sigma ~ exponential(1);
	blooms ~ normal(mu, sigma);
}
";

# ╔═╡ 7586ebc2-a2e8-53ea-a179-c289e273f820
stan8_5 = "
data {
	int<lower=1> N;
	vector[N] blooms;
	vector[N] water;
	vector[N] shade;
}
parameters {
	real a;
	real bw;
	real bs;
	real bws;
	real<lower=0> sigma;
}
transformed parameters {
	vector[N] mu = a + bw * water + bs * shade + bws * water .* shade;
}
model {
	a ~ normal(0.5, 0.25);
	bw ~ normal(0, 0.25);
	bs ~ normal(0, 0.25);
	bws ~ normal(0, 0.25);
	sigma ~ exponential(1);
	blooms ~ normal(mu, sigma);
}
";

# ╔═╡ 98b55f62-bf24-5acf-a36b-e98a9af14830
if compare_stan
	stan_models = [
		("m8.1", stan8_1, data8_1, m8_1, t8_1),
		("m8.2", stan8_2, data8_2, m8_2, t8_2),
		("m8.3", stan8_3, data8_2, m8_3, t8_3),
		("m8.4", stan8_4, data8_4, m8_4, t8_4),
		("m8.5", stan8_5, data8_4, m8_5, t8_5),
	]
end;

# ╔═╡ 01c6c807-f4ab-5934-b268-fe674aa6c379
if compare_stan
	stan_results = map(enumerate(stan_models)) do (i, (name, prog, data, m, t))
		post = posterior_df(dhmc_sample(m, t; rng = Xoshiro(800 + i)))
		compare_with_stan(name, prog, data, post)
	end
end;

# ╔═╡ 42c1b105-ebd0-55b9-a406-64761d57e51c
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 45f50462-56b6-5673-a8f0-46faa149b35e
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ df49a79f-abef-5306-9015-4bf7910c2769
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ bf00562f-969a-5c25-9647-66563d200c70
if compare_stan
	quap_comparison = mapreduce(vcat, stan_results) do r
		name = r.timing.model
		(_, _, data, m, t) = stan_models[findfirst(s -> s[1] == name, stan_models)]
		q = dhmc_quap(m, t)
		qs = quap(r.model; data, seed = 1)
		DataFrame(model = name, parameter = q.names, mode_dhmc_quap = q.mode,
			mode_stan_quap = [qs.mode[findfirst(==(p), qs.names)] for p in q.names])
	end
end

# ╔═╡ b56aa1d5-830d-5bd8-a1ac-d2b34f948f73
md" The largest difference between the `dhmc_quap` and the Stan `quap` modes:"

# ╔═╡ 2d9fae81-7c1a-5fe7-b4fe-956d0dcf480b
if compare_stan
	maximum(abs, quap_comparison.mode_dhmc_quap - quap_comparison.mode_stan_quap)
end

# ╔═╡ 864c84c8-ef60-54ec-ab9f-86fc38d8dda7
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ f565a568-bcf8-5508-b98e-5d04cb6e6461
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╟─1dc9b966-9a23-54a8-a689-0b4fc347f36d
# ╟─0d03e04e-3f93-503b-8d62-197703aab717
# ╠═2a7276e4-a213-5451-ab85-70546474ad99
# ╠═2cd5bd0b-621d-50d2-8996-91ff2cfb7393
# ╠═abd541c8-c68d-5c9c-a857-a9012a75a0ee
# ╠═d0a365ef-b50e-5e19-8a20-43edba06971c
# ╟─dd1a003b-aebe-5541-9cc3-ace43eaef68a
# ╟─f92525ef-d6a7-5c95-9dad-c51f1e34e8cf
# ╟─2b5c8609-d29a-5783-803b-5c27783d97fd
# ╠═82ac1730-d2c5-5636-a667-8a6e69edd3ef
# ╟─2642b114-5430-56ac-91e3-22ee42e9ec5c
# ╠═6990a5aa-d720-58d9-823d-323a7d9ffccf
# ╠═2895759c-9237-5fd4-816e-15b3ecaadb2b
# ╟─6c3c92e2-e7a3-5480-9f5e-73abfd4c84e9
# ╟─26498745-fc1e-5f95-aa9b-971c56f7b0c6
# ╟─468ecfef-0f17-5778-bf6c-b0efe7f2c6c3
# ╠═46f49d52-ec34-56bd-acdd-7c3a002956d0
# ╠═adc5bd7a-5c59-5251-8714-8756ce4dc8b6
# ╟─b399fe29-de26-5d4c-b2ad-cfe01d7e58e1
# ╠═4cea2738-bb73-5c65-ba24-8de41c6fb24e
# ╠═a157bae6-3a72-54cc-8486-38dcc7724f52
# ╟─e227df9f-b82d-5f34-a49f-d2f40c7613b8
# ╟─3c1d002f-1467-5026-9d0a-c0b71728f124
# ╟─7afd4d8a-9b4f-5833-9018-e2a60a4b8a20
# ╠═61f87d31-6ea9-53b4-ad5d-e88d6ceac307
# ╟─22dccc89-1660-5811-ac64-c51339fa65a5
# ╠═7fe5e291-6782-55ca-927d-9f061e824851
# ╟─78ad271b-3573-5657-b92a-d1f6f94d4bd2
# ╠═7b92703e-5aa7-59a7-bc3a-1f1d026b1901
# ╟─1572003c-e1e9-50b1-a91f-8c45d1537934
# ╠═14bbd081-d26f-5ac1-b542-af91761cf296
# ╠═0d2681e4-b66a-5837-92ab-ff016cde7b54
# ╟─a1a1d8d5-3999-5a05-a2c5-cd8fb570fcdb
# ╟─40595bdd-746f-5ec0-ab42-11140353691b
# ╟─99722735-ecee-5e07-bdad-2ecd84205ca2
# ╟─c224f5a7-2f03-51a5-853f-a5fea2d5227f
# ╠═478eb7d9-55e2-56d9-8a64-ed91acd9aa72
# ╟─0a0278b7-4979-5c53-b65c-3a1a42e49fa4
# ╟─3621df25-5ae1-52e0-8f0a-24392600808a
# ╠═78ed74ed-1e2b-5a06-aeaa-eb22e8019c57
# ╠═5b5153ff-9a29-583d-ae6b-a2043d766cfc
# ╟─e8abb93f-531c-55b0-9b8e-5dbc19f4a3b7
# ╠═a303a531-fae0-5ea9-87a7-4033537f58b0
# ╟─df9af35d-ca38-532b-baa4-e985edd2d2d5
# ╟─7b9d0e35-034c-53fb-be49-52caf88006b2
# ╠═c5248759-74c0-5d4c-88ea-b64a051a0912
# ╠═049c2cd5-6543-5526-a7b6-d296f87382c3
# ╟─eb438cb2-5393-5051-aa9a-88cc274ced89
# ╟─a3dc7fd6-8f12-537b-9468-a3332cb51c8c
# ╠═581d1b78-c4e6-5f17-bb73-c098a8019428
# ╟─56d5e9a2-6ada-5464-8cd5-254f992c475a
# ╟─bc19c1c7-f6ee-583d-b341-dd3de881042c
# ╠═fe82a3cc-9149-530c-b73e-9512dca4e9a5
# ╠═eaddbd79-f527-5ca4-a5e2-3c211dbef8db
# ╟─a413669e-5192-5f41-a8f3-ff254f238061
# ╟─22a7f4e9-7a5a-5046-b876-e68bf6631f6f
# ╟─95c83a1c-175c-5d94-87b7-8d08cf87ac09
# ╟─217c47f5-fd2e-52b8-bfed-9f1ec85722b1
# ╠═ab107312-6574-56ef-b53e-f8e6d6152070
# ╠═9662d7ba-5625-54ed-8b27-5f0ba4293ccb
# ╟─77911073-446f-5682-8491-cd35881af2a3
# ╠═c89808d6-4ded-5867-9757-a1b756d881b2
# ╠═48ea3349-b57d-51e9-b044-85ba61fb935e
# ╟─3fb3b136-5712-51ee-942c-574c47bbbbcb
# ╟─8f4a5862-6f95-540c-97c2-20250e80b66c
# ╠═46089da2-7d48-5a6b-891a-cc1c47228ad9
# ╟─1fcdd612-2436-5568-a0bf-84a6cab48e3a
# ╟─00025d8f-23a8-5a2d-b835-2cfd0fffd923
# ╠═a2aa03e8-12ea-516f-a4f4-a0a4777e6b48
# ╠═9e2ca94b-1874-59eb-8109-da343afff813
# ╠═488ffb61-28e1-594d-81ff-be8e506a84fb
# ╟─30a05bf3-5e47-5646-b7ab-c4f18f4abc2a
# ╟─481a6df7-f5ad-520c-891a-bae981a81ced
# ╟─faba3a51-03ce-5241-a70e-c292399a34d0
# ╠═6c33ef1a-bf99-53c6-b021-30062e883480
# ╟─dd6e73be-b5dc-5ebc-857e-d25c8f932949
# ╟─4b3ccd2d-ae80-574d-be58-abc825f5e577
# ╠═a7fbb3d9-6d70-5c06-b55d-aad8729422a5
# ╟─b1467170-1254-5d1b-99df-c247a62ee87c
# ╟─917cbe68-64ff-57e4-ad3b-5a96ec5ee1a6
# ╟─5cf88716-c983-58d3-9c96-7dc88900b180
# ╠═26d326a6-8f7d-5efa-b430-551b9075492f
# ╠═56969e25-8049-5e56-90d6-d05a7d4040d6
# ╟─e191d894-9cee-5597-9e9c-cda78f598faa
# ╠═f94e491c-0fed-5f6a-b3ba-35b153509b5e
# ╟─29632769-1513-5edc-8c8d-ce1667f82f31
# ╟─02a4df25-851d-5da6-b851-52199390f0e5
# ╠═b32e9ab6-a818-54d8-a370-e204ae2c1dd5
# ╟─8dfe9e0c-70db-5d94-8dc5-ee0700b9b24a
# ╠═9652d2ec-97bc-52f6-90dc-64d3ab7be66b
# ╟─c8567bac-2167-56a4-9f03-60c472e90536
# ╟─5f69f063-ebee-579f-9926-30a9f823af75
# ╠═02529a31-bbf1-5943-ab63-441c44104dfe
# ╠═13af8353-981b-56d0-8aaa-f49083ec8889
# ╠═90f96cdd-b5fb-5cdf-9577-52bd89c75230
# ╠═4b6f7b47-71e7-5f6a-8cdb-e7e2d23daa60
# ╟─c17843fd-bb04-5ebc-a8f1-98381dae33be
# ╟─4730dc61-b135-5004-bc73-d115cfc07bf0
# ╟─92e7e1c3-c6cb-5e8b-8960-add6e147c3d6
# ╠═64f588d6-5729-5050-91f5-b3fa2fd077d8
# ╠═c5426892-9a5c-5ffc-9d28-9e7ff1ab46f6
# ╠═ef4a6141-1030-5ae3-ab02-88e732c6b0d7
# ╠═27d00125-e793-568f-b971-021a3a72629d
# ╟─f24e9eb4-b1dd-54ae-aee6-a6a8e7df1c45
# ╟─7e83b2e6-9df4-54cf-94aa-79367eeea8bc
# ╟─288044ed-c48f-513e-bfa0-20a0645b3187
# ╠═dc08c276-1f2f-5fdb-a4b3-1280cbc3a298
# ╠═e5f4969b-4d93-5761-9b81-a3cd9eecfe68
# ╠═906473dc-b86f-5dd3-9048-fbe76c30f807
# ╟─ecb76c32-2a06-5e72-9746-08947ce6476a
# ╟─7cbc1986-788a-570f-8712-0f26a1129ca0
# ╟─d6d23cc3-ea11-5804-954e-8d6b3b52f325
# ╠═60baa6d2-8591-5a40-bc80-8b46cb8b16c9
# ╠═3679dcc2-2736-59e4-b276-41f94374b31c
# ╟─7cbba975-1432-5db6-8c7f-e99f52d02cfa
# ╟─35198cf5-f6b5-56e9-94fb-8f6d5e51357b
# ╟─4df0837b-5e7d-5bf5-9c97-2aba26a61c5e
# ╟─8bc9bb2d-3bb9-5a7f-8627-a53b7d81da39
# ╠═e301b04d-676a-5467-9659-7051d5c3c84f
# ╟─ed075513-2255-5d63-8c9f-272952a14986
# ╠═dab5174d-206b-4862-9214-1b9f862e1e0e
# ╠═a545bbbe-e838-43dd-bc20-46ff8fb0c3d2
# ╠═4ba88240-4651-5efb-86dc-94aa97c4188c
# ╠═f40c8289-3d1d-530c-9093-4aceee8adf3b
# ╠═fb704b5e-477a-529c-82f3-a2f7e6967c52
# ╠═2e9214b1-92fc-54b1-a0d8-1aada88bbaf9
# ╠═7586ebc2-a2e8-53ea-a179-c289e273f820
# ╠═98b55f62-bf24-5acf-a36b-e98a9af14830
# ╠═01c6c807-f4ab-5934-b268-fe674aa6c379
# ╠═42c1b105-ebd0-55b9-a406-64761d57e51c
# ╟─45f50462-56b6-5673-a8f0-46faa149b35e
# ╠═df49a79f-abef-5306-9015-4bf7910c2769
# ╠═bf00562f-969a-5c25-9647-66563d200c70
# ╟─b56aa1d5-830d-5bd8-a1ac-d2b34f948f73
# ╠═2d9fae81-7c1a-5fe7-b4fe-956d0dcf480b
# ╟─864c84c8-ef60-54ec-ab9f-86fc38d8dda7
# ╠═f565a568-bcf8-5508-b98e-5d04cb6e6461
