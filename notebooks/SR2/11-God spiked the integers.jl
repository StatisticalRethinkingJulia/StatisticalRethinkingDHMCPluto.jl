### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ b752707a-f278-4f66-8ee3-d14986417aef
using Pkg

# ╔═╡ ff6694e9-9a8a-4ba7-9064-a677d0a4b1b3
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 93a9379f-7b9a-4910-aa5f-8fd8d1e7a01a
begin
	using Random
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, CmdStan.jl, support functions and data
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 19d232ba-a149-4bf6-8521-1d0256fd6ced
md" ## 11 - God spiked the integers (DynamicHMC, selected models)"

# ╔═╡ a01c873c-84f2-4251-ac43-59e4783e5bfb
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 483fbb9d-1ee5-41bc-95a0-237f2c0f33da
md"""
Chapter 10 introduces generalized linear models but fits none; chapter 11 fits them. This notebook translates seven of its Stan models to DynamicHMC:

| Model | Likelihood | What makes it harder than chapter 4 |
|:------|:-----------|:------------------------------------|
| m11.4 | Bernoulli, logit link | parameter vectors indexed by actor and treatment |
| m11.8 | Binomial, logit link | strongly correlated parameters |
| m11.9, m11.10 | Poisson, log link | PSIS model comparison, which needs pointwise log likelihoods |
| m11.11 | Poisson, log link | a nonlinear \"scientific\" model, positive vectors |
| m11.13 | Categorical (softmax) | a pivot category, a parameter against its bound |
| m11.14 | Categorical (softmax) | a predictor per observation |

At the end all seven are fitted with Stan as well and compared. Lines starting with `R:` show the values R's `rethinking` package gives.

Two things recur in the translations:

* Stan's `x ~ bernoulli_logit(eta)` is `logpdf(BernoulliLogit(eta), x)`.
* Distributions.jl has no binomial or Poisson distribution on the scale of the linear predictor. `logpdf(Binomial(n, logistic(eta)), k)` fails when `logistic(eta)` rounds to 1, which happens during warmup. StatisticalRethinkingDHMCPlutoSupport therefore has Stan's `binomial_logit_lpmf(k, n, eta)`, `poisson_log_lpmf(k, eta)` and `categorical_logit_lpmf(k, s)` (`s[k] - logsumexp(s)`).
"""

# ╔═╡ 5a693d31-9d85-4f5f-b1aa-09a628249fa9
# Mean and 89% interval of each column of `df`, as R's `plot(precis())` does
function interval_plot(df; labels = names(df), title = "", xlabel = "", vline = nothing,
		limits = (nothing, nothing), size = (800, 60 + 45 * ncol(df)))
	m, l, u = estimparam(df)
	ys = ncol(df):-1:1
	f = Figure(; size)
	ax = Axis(f[1, 1]; title, xlabel, yticks = (ys, labels),
		limits = (limits, (0.5, ncol(df) + 0.5)))
	isnothing(vline) || vlines!(ax, [vline]; color = :grey, linestyle = :dash)
	rangebars!(ax, ys, l, u; direction = :x, color = :black)
	scatter!(ax, m, ys; color = :darkblue)
	f
end

# ╔═╡ e8821bc8-7342-48d5-a6d9-35981794596c
md" ## 11.1 - Binomial regression."

# ╔═╡ 6d923dae-4e87-4f13-a6ce-fe5d550f46ae
md" ### 11.1.1 - Logistic regression: Prosocial chimpanzees (m11.4)."

# ╔═╡ cfc991b8-216a-4307-9457-00ccde927710
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	first(chimpanzees, 5)
end

# ╔═╡ fa3d2334-85e9-4a7a-8192-e835b76e98b2
md"""
#### Julia code snippet 11.11

```stan
data {
	int<lower=1> N;
	int<lower=1> n_actors;
	int<lower=1> n_treatments;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=n_actors> actor;
	array[N] int<lower=1, upper=n_treatments> treatment;
}
parameters {
	vector[n_actors] a;
	vector[n_treatments] b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 0.5);
	pulled_left ~ bernoulli_logit(a[actor] + b[treatment]);
}
```

`vector[n_actors] a` becomes `as(Vector, n_actors)`; the indexing `a[actor]` is written out per observation.
"""

# ╔═╡ 711b18af-2075-4d7d-a32f-a2815076e2f3
begin
	struct M11_4
		pulled_left::Vector{Int}
		actor::Vector{Int}
		treatment::Vector{Int}
	end

	function (m::M11_4)(θ)
		(; a, b) = θ
		lp = sum(x -> logpdf(Normal(0, 1.5), x), a) + sum(x -> logpdf(Normal(0, 0.5), x), b)
		for i in eachindex(m.pulled_left)
			lp += logpdf(BernoulliLogit(a[m.actor[i]] + b[m.treatment[i]]), m.pulled_left[i])
		end
		lp
	end

	t11_4 = as((a = as(Vector, 7), b = as(Vector, 4)))
	r11_4 = dhmc_sample(M11_4(chimpanzees.pulled_left, chimpanzees.actor, chimpanzees.treatment),
		t11_4; rng = Xoshiro(114))
	dhmc_summary(r11_4)
end

# ╔═╡ 225a0b8f-0f4d-4fbf-8929-be9c940c0d33
md" R (mean, sd): `a` -0.46, 0.33; 3.94, 0.76; -0.76, 0.34; -0.76, 0.33; -0.46, 0.33; 0.46, 0.34; 1.94, 0.42; `b` -0.03, 0.29; 0.49, 0.28; -0.38, 0.29; 0.38, 0.28."

# ╔═╡ a13100af-6196-4d36-ae68-d922fc79c71e
md" #### Julia code snippets 11.12 - 11.14"

# ╔═╡ c6e543fe-4a0f-4a76-a459-ea312f54f27e
post11_4 = posterior_df(r11_4);

# ╔═╡ b07a01fb-6f0c-40c8-9033-7db2bbf1f386
interval_plot(logistic.(select(post11_4, r"^a\.")); labels = ["actor $i" for i in 1:7],
	title = "Tendency to pull the left lever", xlabel = "probability", vline = 0.5, limits = (0, 1))

# ╔═╡ e03ab8bb-0773-4b1f-b734-bd0113f0ebd4
begin
	treatment_labels = ["R/N", "L/N", "R/P", "L/P"]
	interval_plot(select(post11_4, r"^b\."); labels = treatment_labels,
		title = "Treatment effects", xlabel = "log-odds", vline = 0)
end

# ╔═╡ 2f01312a-a550-4bce-b72f-2d181c6f2a29
interval_plot(DataFrame(db13 = post11_4[:, "b.1"] .- post11_4[:, "b.3"],
		db24 = post11_4[:, "b.2"] .- post11_4[:, "b.4"]);
	title = "No partner - partner", xlabel = "difference in log-odds", vline = 0, size = (800, 180))

# ╔═╡ 71ee6ee9-ca54-4767-9774-2c9903ca393e
md" ### 11.1.3 - Aggregated admissions: Graduate school admissions (m11.8)."

# ╔═╡ 838b7c66-74be-4eba-bac3-522795db336a
begin
	ucb = CSV.read(sr_datadir("UCBadmit.csv"), DataFrame)
	ucb.gid = ifelse.(ucb[:, "applicant.gender"] .== "male", 1, 2)
	ucb.dept_id = repeat(1:6; inner = 2)
	ucb
end

# ╔═╡ e44c6226-33e6-4004-bbfd-260e060bdcc7
md"""
#### Julia code snippet 11.32

```stan
parameters {
	vector[2] a;
	vector[6] delta;
}
model {
	a ~ normal(0, 1.5);
	delta ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a[gid] + delta[dept_id]);
}
```

Only the sums `a[gid] + delta[dept_id]` are identified by the data, so `a` and `delta` are strongly correlated. The CmdStan notebook runs 2000 warmup iterations; DynamicHMC's default warmup is enough here.
"""

# ╔═╡ f249f54d-7eab-48ff-8948-fcf7bf1ab87b
begin
	struct M11_8
		admit::Vector{Int}
		applications::Vector{Int}
		gid::Vector{Int}
		dept_id::Vector{Int}
	end

	function (m::M11_8)(θ)
		(; a, delta) = θ
		lp = sum(x -> logpdf(Normal(0, 1.5), x), a) + sum(x -> logpdf(Normal(0, 1.5), x), delta)
		for i in eachindex(m.admit)
			lp += binomial_logit_lpmf(m.admit[i], m.applications[i], a[m.gid[i]] + delta[m.dept_id[i]])
		end
		lp
	end

	t11_8 = as((a = as(Vector, 2), delta = as(Vector, 6)))
	r11_8 = dhmc_sample(M11_8(ucb.admit, ucb.applications, ucb.gid, ucb.dept_id), t11_8;
		rng = Xoshiro(118))
	dhmc_summary(r11_8)
end

# ╔═╡ 0c5c16f6-3e95-4c0f-99fc-85c6784299bb
md" R (mean, sd): `a` -0.51, 0.52; -0.42, 0.52; `delta` 1.09, 0.53; 1.05, 0.53; -0.17, 0.52; -0.20, 0.52; -0.64, 0.53; -2.20, 0.54."

# ╔═╡ 56c44d50-971c-4cb7-8254-b595c57c0508
md" #### Julia code snippet 11.33"

# ╔═╡ 48c71eb0-46e5-493a-8100-8fee400f0a1f
begin
	post11_8 = posterior_df(r11_8)
	gender_contrast(post) = DataFrame(diff_a = post[:, "a.1"] .- post[:, "a.2"],
		diff_p = logistic.(post[:, "a.1"]) .- logistic.(post[:, "a.2"]))
	model_summary(gender_contrast(post11_8), [:diff_a, :diff_p])
end

# ╔═╡ 802e7696-85d0-487b-8798-afccf9daf848
md" R (mean, sd): `diff_a` -0.10, 0.08; `diff_p` -0.02, 0.02."

# ╔═╡ f787d968-d18b-4c99-a8e0-1fa1dd192371
let
	a = Matrix(select(post11_8, r"^a\."))[:, ucb.gid]
	delta = Matrix(select(post11_8, r"^delta\."))[:, ucb.dept_id]
	p = logistic.(a .+ delta)

	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Posterior check m11.8", xlabel = "case", ylabel = "admit",
		xticks = 1:12, limits = (0.5, 12.5, 0, 1))
	m, l, u = estimparam(DataFrame(p, :auto))
	rangebars!(ax, 1:12, l, u; color = :black)
	scatter!(ax, 1:12, m; color = :white, strokecolor = :black, strokewidth = 1.5, markersize = 10)
	obs = ucb.admit ./ ucb.applications
	for i in 1:6
		x = 2i - 1
		lines!(ax, [x, x + 1], obs[[x, x + 1]]; color = :darkblue, linewidth = 2)
		text!(ax, x + 0.5, mean(obs[[x, x + 1]]) + 0.03; text = ucb.dept[x], color = :darkblue,
			align = (:center, :bottom))
	end
	scatter!(ax, 1:12, obs; color = :darkblue, markersize = 12)
	f
end

# ╔═╡ 5ee9eee8-879b-437e-bf23-05bbc7fbfa4f
md" Blue: observed admission rates (male left, female right in each department). Open points: posterior mean and 89% interval of the admission probability."

# ╔═╡ f82051b9-2beb-4e13-b29e-cbcab82c9945
md" ## 11.2 - Poisson regression: Oceanic tool complexity (m11.9 - m11.11)."

# ╔═╡ 9aba9dd3-ce6f-4ee1-9c93-1db30c71377e
md" `contact_id`: low 1, high 2. `P` is the standardized log population."

# ╔═╡ 0a674b28-8d6f-490f-960b-9eedc330bcf1
begin
	kline = CSV.read(sr_datadir("Kline.csv"), DataFrame)
	log_pop_mean = mean(log.(kline.population))
	log_pop_sd = std(log.(kline.population))
	kline.P = (log.(kline.population) .- log_pop_mean) ./ log_pop_sd
	kline.contact_id = ifelse.(kline.contact .== "high", 2, 1)
	kline
end

# ╔═╡ 5bc957ef-98c8-4bef-a8e1-4ccca819fe91
md"""
#### Pointwise log likelihoods

PSIS and WAIC need the log likelihood of each observation at each draw. A Stan program computes these in `generated quantities`:

```stan
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = poisson_log_lpmf(tools[i] | a[cid[i]] + b[cid[i]] * P[i]);
}
```

In Julia, each model gets a `loglik_terms(m, θ)` method that returns that vector. The model's log density is its log prior plus `sum(loglik_terms(m, θ))`, so the likelihood is written only once. After sampling, `pointwise_loglik` evaluates `loglik_terms` at every draw.
"""

# ╔═╡ 63e348a7-5c9e-46f3-aeab-267ec7b2fcd1
"""
    loglik_terms(m, θ)

The log likelihood of each observation of model `m` at parameters `θ`: the
`log_lik` vector of the Stan program.
"""
function loglik_terms end

# ╔═╡ d687b898-52eb-425e-aaf6-bec5a6bc66b7
md"""
#### Julia code snippet 11.45

```stan
parameters {
	real a;
}
model {
	a ~ normal(3, 0.5);
	tools ~ poisson_log(a);
}
```

```stan
parameters {
	vector[2] a;
	vector[2] b;
}
model {
	a ~ normal(3, 0.5);
	b ~ normal(0, 0.2);
	tools ~ poisson_log(a[cid] + b[cid] .* P);
}
```
"""

# ╔═╡ 1ec84b70-5087-4ba2-9746-737ee00a5be1
begin
	struct M11_9
		tools::Vector{Int}
	end

	loglik_terms(m::M11_9, θ) = [poisson_log_lpmf(k, θ.a) for k in m.tools]
	(m::M11_9)(θ) = logpdf(Normal(3, 0.5), θ.a) + sum(loglik_terms(m, θ))

	m11_9 = M11_9(kline.total_tools)
	r11_9 = dhmc_sample(m11_9, as((a = asℝ,)); rng = Xoshiro(119))
	dhmc_summary(r11_9)
end

# ╔═╡ 85db93b6-a391-45c1-acb2-b405d54539f2
begin
	struct M11_10
		tools::Vector{Int}
		P::Vector{Float64}
		cid::Vector{Int}
	end

	loglik_terms(m::M11_10, θ) =
		[poisson_log_lpmf(m.tools[i], θ.a[m.cid[i]] + θ.b[m.cid[i]] * m.P[i]) for i in eachindex(m.tools)]
	(m::M11_10)(θ) = sum(x -> logpdf(Normal(3, 0.5), x), θ.a) +
		sum(x -> logpdf(Normal(0, 0.2), x), θ.b) + sum(loglik_terms(m, θ))

	m11_10 = M11_10(kline.total_tools, kline.P, kline.contact_id)
	r11_10 = dhmc_sample(m11_10, as((a = as(Vector, 2), b = as(Vector, 2))); rng = Xoshiro(1110))
	dhmc_summary(r11_10)
end

# ╔═╡ d3ef4028-b6e3-4ef2-8d18-427309ddc57e
md" R (mean, sd): `a` 3.32, 0.09; 3.61, 0.07; `b` 0.38, 0.05; 0.19, 0.16."

# ╔═╡ 0f58fece-a7b1-472f-9f18-e6802fcd79f3
md" #### Julia code snippet 11.46"

# ╔═╡ 91db8a86-c497-448c-a1d9-e8c3b9251962
md" R: PSIS is 85.8 for `m11.10` and 141.3 for `m11.9`. With only 10 societies, one of them very influential (Hawaii), these values vary from run to run."

# ╔═╡ 8881dc7f-9d50-4d02-8b27-4549a2a54f38
md" #### Julia code snippets 11.47 and 11.48"

# ╔═╡ abb6ad93-b576-4de3-8ea9-9c67e5c7fb9f
# Draw the mean and 89% interval of `lambda` (draws × x values)
function lambda_band!(ax, xs, lambda; color, linestyle = :solid)
	ci = PI.(eachcol(lambda))
	band!(ax, xs, first.(ci), last.(ci); color = (color, 0.2))
	lines!(ax, xs, vec(mean(lambda; dims = 1)); color, linestyle, linewidth = 2)
end

# ╔═╡ 28572b38-ddbb-4b3d-838d-619bd211467e
# The societies: filled points for high contact, size shows the Pareto k value
function societies!(ax, xs, k; label = k .> 0)
	size = 10 .+ 20 .* (k .- minimum(k)) ./ (maximum(k) - minimum(k))
	scatter!(ax, xs, kline.total_tools; markersize = size, strokecolor = :darkblue, strokewidth = 2,
		color = [c == 2 ? :darkblue : :white for c in kline.contact_id])
	middle = sum(extrema(xs)) / 2
	for i in findall(label)
		left = xs[i] > middle				# Which side of the point to put the label
		text!(ax, xs[i], kline.total_tools[i]; text = kline.culture[i], fontsize = 12,
			offset = (left ? -16 : 16, 0), align = (left ? :right : :left, :center))
	end
end

# ╔═╡ b9032efd-dc5a-4d45-9f52-4c8ac65590af
md" Filled points and solid lines: high contact. Open points and dashed lines: low contact. The size of the points shows the Pareto k values; the four largest are labeled."

# ╔═╡ 850c2d86-5789-4cc5-9df3-ce87f6e6c68b
md"""
#### Julia code snippet 11.49

The scientific model: tools are invented at a rate that depends on population, and lost at a rate `g`.

```stan
parameters {
	vector[2] a;
	vector<lower=0>[2] b;
	real<lower=0> g;
}
model {
	a ~ normal(1, 1);
	b ~ exponential(1);
	g ~ exponential(1);
	tools ~ poisson_log(a[cid] + b[cid] .* log(population) - log(g));
}
```

`vector<lower=0>[2] b` becomes `as(Vector, asℝ₊, 2)`. Stan's `exponential(rate)` is `Exponential(1 / rate)` in Distributions.jl; with rate 1 they are the same.
"""

# ╔═╡ 6952606a-5948-43ea-b9c4-89c184649bdd
begin
	struct M11_11
		tools::Vector{Int}
		log_population::Vector{Float64}
		cid::Vector{Int}
	end

	loglik_terms(m::M11_11, θ) =
		[poisson_log_lpmf(m.tools[i], θ.a[m.cid[i]] + θ.b[m.cid[i]] * m.log_population[i] - log(θ.g))
		 for i in eachindex(m.tools)]
	(m::M11_11)(θ) = sum(x -> logpdf(Normal(1, 1), x), θ.a) +
		sum(x -> logpdf(Exponential(1), x), θ.b) + logpdf(Exponential(1), θ.g) +
		sum(loglik_terms(m, θ))

	m11_11 = M11_11(kline.total_tools, log.(kline.population), kline.contact_id)
	t11_11 = as((a = as(Vector, 2), b = as(Vector, asℝ₊, 2), g = asℝ₊))
	r11_11 = dhmc_sample(m11_11, t11_11; rng = Xoshiro(1111))
	dhmc_summary(r11_11)
end

# ╔═╡ 4beb4892-07be-45bc-b574-53c53325296b
begin
	ll11_9 = pointwise_loglik(θ -> loglik_terms(m11_9, θ), r11_9)
	ll11_10 = pointwise_loglik(θ -> loglik_terms(m11_10, θ), r11_10)
	size(ll11_10)
end

# ╔═╡ 53c26a62-4869-4344-a24b-7f1bf09f22df
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10; criterion = :PSIS)

# ╔═╡ 9b693315-7ed8-48ed-8595-c61b5601096e
begin
	pk11_10 = psisloo(ll11_10)[3]
	DataFrame(culture = kline.culture, k = round.(pk11_10; digits = 2))
end

# ╔═╡ a54b8d57-044f-41c7-8aeb-f39193ea66bd
let
	post = posterior_df(r11_10)
	f = Figure(; size = default_figure_resolution)
	top = partialsortperm(pk11_10, 1:4; rev = true)
	label = [i in top for i in 1:nrow(kline)]

	ax1 = Axis(f[1, 1]; title = "m11.10", xlabel = "log population (std)", ylabel = "total tools",
		limits = (-1.5, 3, 0, 75))
	Ps = range(-1.5, 3; length = 100)
	ax2 = Axis(f[1, 2]; title = "m11.10", xlabel = "population", ylabel = "total tools",
		limits = (-10_000, 310_000, 0, 75), xtickformat = "{:d}")
	Ps2 = range(-5, 3; length = 100)
	for (cid, linestyle) in [(1, :dash), (2, :solid)]
		lambda(P) = exp.(post[:, "a.$cid"] .+ post[:, "b.$cid"] .* P')
		color = cid == 1 ? :black : :darkblue
		lambda_band!(ax1, Ps, lambda(Ps); color, linestyle)
		lambda_band!(ax2, exp.(Ps2 .* log_pop_sd .+ log_pop_mean), lambda(Ps2); color, linestyle)
	end
	societies!(ax1, kline.P, pk11_10; label)
	societies!(ax2, kline.population, pk11_10; label)
	f
end

# ╔═╡ bffea244-1bba-4a78-9ffe-da9923928c1c
md" R (mean, sd): `a` 0.88, 0.69; 0.90, 0.86; `b` 0.26, 0.03; 0.29, 0.11; `g` 1.13, 0.77."

# ╔═╡ 82062bf3-80ec-4315-bcd8-8f1b51e80d06
tree_summary(r11_11)

# ╔═╡ 5c95b3e5-38b6-4bdd-aa36-1c0bf55917c6
ll11_11 = pointwise_loglik(θ -> loglik_terms(m11_11, θ), r11_11);

# ╔═╡ 6343f044-bc1f-4ffd-9d09-6aed635aecf3
let
	post = posterior_df(r11_11)
	k = psisloo(ll11_11)[3]
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "m11.11", xlabel = "population", ylabel = "total tools",
		limits = (-10_000, 310_000, 0, 75), xtickformat = "{:d}")
	pops = range(0, 300_000; length = 200)
	for (cid, linestyle) in [(1, :dash), (2, :solid)]
		lambda = exp.(post[:, "a.$cid"]) .* pops' .^ post[:, "b.$cid"] ./ post.g
		lambda_band!(ax, pops, lambda; color = cid == 1 ? :black : :darkblue, linestyle)
	end
	societies!(ax, kline.population, k; label = kline.population .> 15_000)
	f
end

# ╔═╡ 6b1aefd4-0af7-4ab5-a67a-e8b1d8e9d382
md" Both curves pass through the origin, as a scientific model of tool counts should."

# ╔═╡ f1916753-de15-4e4d-b1aa-ed6fa1e1d844
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10, "m11.11" => ll11_11; criterion = :PSIS)

# ╔═╡ dbe7c2c6-e0b3-46fe-9760-a0202fb39aec
md" The scientific model m11.11 predicts about as well as the linear model m11.10, with fewer effective parameters (`pPSIS`)."

# ╔═╡ 95742de8-b6af-4fba-9ad0-9ade3cc6f3d1
md" ## 11.3 - Multinomial and categorical models."

# ╔═╡ 0796d211-047f-44fd-8509-d56e2b2b87e1
md" ### 11.3.1 - Predictors matched to outcomes (m11.13)."

# ╔═╡ d967c715-7d50-443f-ab1b-9531efdd831d
begin
	income = [1, 2, 5]						# Expected income of each career
	# The careers of R's 11.55 (set.seed(34302)), so the estimates can be compared with the book
	career = parse.(Int, collect(
		"3333333333133333113131333333333132213333333313322233323313233323323223233333332322333333113333311323" *
		"3331332323333333323331113333323333123333333323233313123333323333333332133313313323333333321333233333" *
		"3322323333332331333333333333333233323323123333333232232333333332333333333233133312332113331333322332" *
		"3333331313113323323333233331323323333233333333333333332323333333323333333333333333323333323323323331" *
		"2333333332333333233333321333331323333311312133332333323323321123232233333333333123133323322313333333"))
	counts(career, 1:3)
end

# ╔═╡ 30f20801-b7ef-4525-8b72-61dc1c1a96e1
md"""
#### Julia code snippet 11.56

```stan
parameters {
	vector[K - 1] a;						// Intercepts
	real<lower=0> b;						// Association of income with choice
}
model {
	vector[K] s;
	a ~ normal(0, 1);
	b ~ normal(0, 0.5);
	s[1:(K - 1)] = a + b * career_income[1:(K - 1)];
	s[K] = 0;								// Pivot
	career ~ categorical_logit(s);
}
```

The scores `s` are the same for everyone, so the likelihood only needs the number of people in each career: `sum(n[k] * categorical_logit_lpmf(k, s))`. This is much cheaper than a loop over the 500 observations.
"""

# ╔═╡ 5bd10db5-2169-4165-914d-52d5f64c77ce
begin
	struct M11_13
		n::Vector{Int}					# Number of people in each career
		income::Vector{Float64}
	end

	function (m::M11_13)(θ)
		(; a, b) = θ
		s = (a[1] + b * m.income[1], a[2] + b * m.income[2], zero(b))
		sum(x -> logpdf(Normal(0, 1), x), a) + logpdf(Normal(0, 0.5), b) +
			sum(k -> m.n[k] * categorical_logit_lpmf(k, s), 1:3)
	end

	t11_13 = as((a = as(Vector, 2), b = asℝ₊))
end;

# ╔═╡ 2378d8aa-65e0-4139-b676-e5eb60088ad0
md"""
#### Julia code snippet 11.57

The CmdStan notebook samples this model with `delta = 0.99`: `b` is pushed against its lower bound of 0, where the posterior is hard to explore. DynamicHMC's equivalent is the target acceptance rate `δ` of the step size adaptation.
"""

# ╔═╡ 69fe93af-ffcd-430a-891f-65f3f45962b4
begin
	warmup11_13 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99))
	r11_13 = dhmc_sample(M11_13(counts(career, 1:3), income), t11_13;
		rng = Xoshiro(1113), warmup_stages = warmup11_13)
	dhmc_summary(r11_13)
end

# ╔═╡ ba2a9d38-60da-4d8d-b3a1-dced00de4575
tree_summary(r11_13)

# ╔═╡ 7bedb172-01fa-4f30-9ca9-0d5cf40ab589
md" #### Julia code snippet 11.58"

# ╔═╡ 6ed3dc78-5728-4902-a98b-e14582dd2659
md" The change in the probability of choosing career 2 if its income doubles:"

# ╔═╡ 90b291c5-bb2b-481a-b90d-01da381524e7
let
	post = posterior_df(r11_13)
	p_diff = map(eachrow(post)) do r
		s1 = r["a.1"] + r.b * income[1]
		s2_orig = r["a.2"] + r.b * income[2]
		s2_new = r["a.2"] + r.b * income[2] * 2
		softmax([s1, s2_new, 0])[2] - softmax([s1, s2_orig, 0])[2]
	end
	model_summary(DataFrame(; p_diff), [:p_diff])
end

# ╔═╡ 78e3aeec-9375-492d-bd07-422b6937d0e8
md" ### 11.3.2 - Predictors matched to observations (m11.14)."

# ╔═╡ c20a7a4c-d8b2-4bda-860c-c0443a4688b3
begin
	Random.seed!(1159)
	family_income = rand(500)
	b_career = [-2, 0, 2]					# A coefficient for each type of event
	career2 = [rand(Distributions.Categorical(softmax(0.5 .* (1:3) .+ b_career .* fi))) for fi in family_income]
	counts(career2, 1:3)
end

# ╔═╡ b4eea94c-bf3a-44c0-8b01-cd8baae4a73e
md"""
```stan
parameters {
	vector[K - 1] a;						// Intercepts
	vector[K - 1] b;						// Coefficients on family income
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 1);
	for (i in 1:N) {
		vector[K] s;
		s[1:(K - 1)] = a + b * family_income[i];
		s[K] = 0;							// Pivot
		career[i] ~ categorical_logit(s);
	}
}
```

Now the scores differ per person, so the loop stays. A tuple for `s` avoids allocating a vector for each observation.
"""

# ╔═╡ 82cbc6c6-eef1-4e60-a6a0-5a244a49866d
begin
	struct M11_14
		career::Vector{Int}
		family_income::Vector{Float64}
	end

	function (m::M11_14)(θ)
		(; a, b) = θ
		lp = sum(x -> logpdf(Normal(0, 1.5), x), a) + sum(x -> logpdf(Normal(0, 1), x), b)
		for i in eachindex(m.career)
			fi = m.family_income[i]
			s = (a[1] + b[1] * fi, a[2] + b[2] * fi, zero(fi))
			lp += categorical_logit_lpmf(m.career[i], s)
		end
		lp
	end

	t11_14 = as((a = as(Vector, 2), b = as(Vector, 2)))
	r11_14 = dhmc_sample(M11_14(career2, family_income), t11_14; rng = Xoshiro(1114))
	dhmc_summary(r11_14)
end

# ╔═╡ ba86d684-5ef5-4bc2-801b-6f875bb4991b
md" Relative to the pivot (event 3), the data were simulated with `a` = -1, -0.5 and `b` = -4, -2. The priors pull the estimates of `b` towards 0."

# ╔═╡ 87b00114-5c19-47b8-8545-8da114f34d44
md"""
## The same models with CmdStan.jl

The Stan models of the CmdStan notebook, sampled with Stan's NUTS (needs a CmdStan installation). `z` is the difference between the DynamicHMC and the Stan posterior mean, in units of Stan's posterior standard deviation; with 4000 draws each, values below about 0.1 are sampling noise.
"""

# ╔═╡ 6c482bd9-f5f4-42a9-8143-af94d695828d
begin
	stan11_4 = "
	data {
		int<lower=1> N;
		array[N] int<lower=0, upper=1> pulled_left;
		array[N] int<lower=1, upper=7> actor;
		array[N] int<lower=1, upper=4> treatment;
	}
	parameters {
		vector[7] a;
		vector[4] b;
	}
	model {
		a ~ normal(0, 1.5);
		b ~ normal(0, 0.5);
		pulled_left ~ bernoulli_logit(a[actor] + b[treatment]);
	}
	"
	fit11_4 = stan(StanModel("m11.4s", stan11_4), Sample(); seed = 1,
		data = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
			actor = chimpanzees.actor, treatment = chimpanzees.treatment))
	compare_posteriors(post11_4, posterior_df(fit11_4))
end

# ╔═╡ 9f1f1227-5d72-4bc2-bd1d-22baa995209f
begin
	stan11_8 = "
	data {
		int<lower=1> N;
		array[N] int<lower=0> admit;
		array[N] int<lower=1> applications;
		array[N] int<lower=1, upper=2> gid;
		array[N] int<lower=1, upper=6> dept_id;
	}
	parameters {
		vector[2] a;
		vector[6] delta;
	}
	model {
		a ~ normal(0, 1.5);
		delta ~ normal(0, 1.5);
		admit ~ binomial_logit(applications, a[gid] + delta[dept_id]);
	}
	"
	fit11_8 = stan(StanModel("m11.8s", stan11_8), Sample(num_warmup = 2000, num_samples = 2000);
		seed = 1, data = (N = nrow(ucb), admit = ucb.admit, applications = ucb.applications,
			gid = ucb.gid, dept_id = ucb.dept_id))
	compare_posteriors(post11_8, posterior_df(fit11_8))
end

# ╔═╡ 81a12c6b-2ab7-41af-a5c7-a05eb0c0b7b2
md"""
The three Poisson models, with Stan's `log_lik` in `generated quantities`, so the PSIS comparison can be repeated with Stan's draws.
"""

# ╔═╡ 6fa5a3df-55fb-4641-8154-e4f6190898cc
begin
	stan11_9 = "
	data {
		int<lower=1> N;
		array[N] int<lower=0> tools;
	}
	parameters {
		real a;
	}
	model {
		a ~ normal(3, 0.5);
		tools ~ poisson_log(a);
	}
	generated quantities {
		vector[N] log_lik;
		for (i in 1:N)
			log_lik[i] = poisson_log_lpmf(tools[i] | a);
	}
	"
	stan11_10 = "
	data {
		int<lower=1> N;
		array[N] int<lower=0> tools;
		vector[N] P;
		array[N] int<lower=1, upper=2> cid;
	}
	parameters {
		vector[2] a;
		vector[2] b;
	}
	model {
		a ~ normal(3, 0.5);
		b ~ normal(0, 0.2);
		tools ~ poisson_log(a[cid] + b[cid] .* P);
	}
	generated quantities {
		vector[N] log_lik;
		for (i in 1:N)
			log_lik[i] = poisson_log_lpmf(tools[i] | a[cid[i]] + b[cid[i]] * P[i]);
	}
	"
	stan11_11 = "
	data {
		int<lower=1> N;
		array[N] int<lower=0> tools;
		vector<lower=0>[N] population;
		array[N] int<lower=1, upper=2> cid;
	}
	parameters {
		vector[2] a;
		vector<lower=0>[2] b;
		real<lower=0> g;
	}
	model {
		a ~ normal(1, 1);
		b ~ exponential(1);
		g ~ exponential(1);
		tools ~ poisson_log(a[cid] + b[cid] .* log(population) - log(g));
	}
	generated quantities {
		vector[N] log_lik;
		for (i in 1:N)
			log_lik[i] = poisson_log_lpmf(tools[i] |
				a[cid[i]] + b[cid[i]] * log(population[i]) - log(g));
	}
	"
	data11_9 = (N = nrow(kline), tools = kline.total_tools, P = kline.P,
		population = Float64.(kline.population), cid = kline.contact_id)
	fit11_9 = stan(StanModel("m11.9s", stan11_9), Sample(); data = data11_9, seed = 1)
	fit11_10 = stan(StanModel("m11.10s", stan11_10), Sample(); data = data11_9, seed = 1)
	fit11_11 = stan(StanModel("m11.11s", stan11_11), Sample(); data = data11_9, seed = 1)
end;

# ╔═╡ a0bd07b6-d79b-44b5-96b8-6e697cdc3203
compare_posteriors(posterior_df(r11_10), posterior_df(fit11_10), [:a, :b])

# ╔═╡ fa39d2ca-4501-46e5-a201-293604f8155c
compare_posteriors(posterior_df(r11_11), posterior_df(fit11_11), [:a, :b, :g])

# ╔═╡ f9cf9520-a207-4958-a59c-f9f09254a7c5
md" The PSIS comparison with Stan's draws, and with the DynamicHMC draws (as above):"

# ╔═╡ 0d99f13c-f29a-4d9b-a221-0bf62d14ecf0
compare_models("m11.9" => fit11_9, "m11.10" => fit11_10, "m11.11" => fit11_11; criterion = :PSIS)

# ╔═╡ aaa7c59c-f191-4271-bd0d-30f38064b0e4
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10, "m11.11" => ll11_11; criterion = :PSIS)

# ╔═╡ 627e0f51-96c2-4e50-8400-ac98dcf8ab28
md" The Pareto k values of m11.10 and m11.11 from both samplers. Values above 0.7 mean PSIS is unreliable for that society; with so few societies they vary between runs."

# ╔═╡ 93049ec1-748a-4510-8a3b-6120c174a22b
DataFrame(culture = kline.culture,
	k11_10_dhmc = round.(psisloo(ll11_10)[3]; digits = 2),
	k11_10_stan = round.(psisloo(loglik(fit11_10))[3]; digits = 2),
	k11_11_dhmc = round.(psisloo(ll11_11)[3]; digits = 2),
	k11_11_stan = round.(psisloo(loglik(fit11_11))[3]; digits = 2))

# ╔═╡ e8f9ba69-9876-4368-b2ea-7c110e5faac7
begin
	stan11_13 = "
	data {
		int<lower=1> N;
		int<lower=1> K;
		array[N] int<lower=1, upper=K> career;
		vector[K] career_income;
	}
	parameters {
		vector[K - 1] a;
		real<lower=0> b;
	}
	model {
		vector[K] s;
		a ~ normal(0, 1);
		b ~ normal(0, 0.5);
		s[1:(K - 1)] = a + b * career_income[1:(K - 1)];
		s[K] = 0;
		career ~ categorical_logit(s);
	}
	"
	fit11_13 = stan(StanModel("m11.13s", stan11_13), Sample(delta = 0.99); seed = 1,
		data = (N = length(career), K = 3, career, career_income = income))
	compare_posteriors(posterior_df(r11_13), posterior_df(fit11_13))
end

# ╔═╡ 9ad93e05-2c3a-4108-b94e-8843a889f3e0
begin
	stan11_14 = "
	data {
		int<lower=1> N;
		int<lower=1> K;
		array[N] int<lower=1, upper=K> career;
		vector[N] family_income;
	}
	parameters {
		vector[K - 1] a;
		vector[K - 1] b;
	}
	model {
		a ~ normal(0, 1.5);
		b ~ normal(0, 1);
		for (i in 1:N) {
			vector[K] s;
			s[1:(K - 1)] = a + b * family_income[i];
			s[K] = 0;
			career[i] ~ categorical_logit(s);
		}
	}
	"
	fit11_14 = stan(StanModel("m11.14s", stan11_14), Sample(); seed = 1,
		data = (N = length(career2), K = 3, career = career2, family_income))
	compare_posteriors(posterior_df(r11_14), posterior_df(fit11_14))
end

# ╔═╡ Cell order:
# ╠═b752707a-f278-4f66-8ee3-d14986417aef
# ╠═ff6694e9-9a8a-4ba7-9064-a677d0a4b1b3
# ╠═93a9379f-7b9a-4910-aa5f-8fd8d1e7a01a
# ╟─19d232ba-a149-4bf6-8521-1d0256fd6ced
# ╠═a01c873c-84f2-4251-ac43-59e4783e5bfb
# ╟─483fbb9d-1ee5-41bc-95a0-237f2c0f33da
# ╠═5a693d31-9d85-4f5f-b1aa-09a628249fa9
# ╟─e8821bc8-7342-48d5-a6d9-35981794596c
# ╟─6d923dae-4e87-4f13-a6ce-fe5d550f46ae
# ╠═cfc991b8-216a-4307-9457-00ccde927710
# ╟─fa3d2334-85e9-4a7a-8192-e835b76e98b2
# ╠═711b18af-2075-4d7d-a32f-a2815076e2f3
# ╟─225a0b8f-0f4d-4fbf-8929-be9c940c0d33
# ╟─a13100af-6196-4d36-ae68-d922fc79c71e
# ╠═c6e543fe-4a0f-4a76-a459-ea312f54f27e
# ╠═b07a01fb-6f0c-40c8-9033-7db2bbf1f386
# ╠═e03ab8bb-0773-4b1f-b734-bd0113f0ebd4
# ╠═2f01312a-a550-4bce-b72f-2d181c6f2a29
# ╟─71ee6ee9-ca54-4767-9774-2c9903ca393e
# ╠═838b7c66-74be-4eba-bac3-522795db336a
# ╟─e44c6226-33e6-4004-bbfd-260e060bdcc7
# ╠═f249f54d-7eab-48ff-8948-fcf7bf1ab87b
# ╟─0c5c16f6-3e95-4c0f-99fc-85c6784299bb
# ╟─56c44d50-971c-4cb7-8254-b595c57c0508
# ╠═48c71eb0-46e5-493a-8100-8fee400f0a1f
# ╟─802e7696-85d0-487b-8798-afccf9daf848
# ╠═f787d968-d18b-4c99-a8e0-1fa1dd192371
# ╟─5ee9eee8-879b-437e-bf23-05bbc7fbfa4f
# ╟─f82051b9-2beb-4e13-b29e-cbcab82c9945
# ╟─9aba9dd3-ce6f-4ee1-9c93-1db30c71377e
# ╠═0a674b28-8d6f-490f-960b-9eedc330bcf1
# ╟─5bc957ef-98c8-4bef-a8e1-4ccca819fe91
# ╠═63e348a7-5c9e-46f3-aeab-267ec7b2fcd1
# ╟─d687b898-52eb-425e-aaf6-bec5a6bc66b7
# ╠═1ec84b70-5087-4ba2-9746-737ee00a5be1
# ╠═85db93b6-a391-45c1-acb2-b405d54539f2
# ╟─d3ef4028-b6e3-4ef2-8d18-427309ddc57e
# ╟─0f58fece-a7b1-472f-9f18-e6802fcd79f3
# ╠═4beb4892-07be-45bc-b574-53c53325296b
# ╠═53c26a62-4869-4344-a24b-7f1bf09f22df
# ╟─91db8a86-c497-448c-a1d9-e8c3b9251962
# ╟─8881dc7f-9d50-4d02-8b27-4549a2a54f38
# ╠═9b693315-7ed8-48ed-8595-c61b5601096e
# ╠═abb6ad93-b576-4de3-8ea9-9c67e5c7fb9f
# ╠═28572b38-ddbb-4b3d-838d-619bd211467e
# ╠═a54b8d57-044f-41c7-8aeb-f39193ea66bd
# ╟─b9032efd-dc5a-4d45-9f52-4c8ac65590af
# ╟─850c2d86-5789-4cc5-9df3-ce87f6e6c68b
# ╠═6952606a-5948-43ea-b9c4-89c184649bdd
# ╟─bffea244-1bba-4a78-9ffe-da9923928c1c
# ╠═82062bf3-80ec-4315-bcd8-8f1b51e80d06
# ╠═5c95b3e5-38b6-4bdd-aa36-1c0bf55917c6
# ╠═6343f044-bc1f-4ffd-9d09-6aed635aecf3
# ╟─6b1aefd4-0af7-4ab5-a67a-e8b1d8e9d382
# ╠═f1916753-de15-4e4d-b1aa-ed6fa1e1d844
# ╟─dbe7c2c6-e0b3-46fe-9760-a0202fb39aec
# ╟─95742de8-b6af-4fba-9ad0-9ade3cc6f3d1
# ╟─0796d211-047f-44fd-8509-d56e2b2b87e1
# ╠═d967c715-7d50-443f-ab1b-9531efdd831d
# ╟─30f20801-b7ef-4525-8b72-61dc1c1a96e1
# ╠═5bd10db5-2169-4165-914d-52d5f64c77ce
# ╟─2378d8aa-65e0-4139-b676-e5eb60088ad0
# ╠═69fe93af-ffcd-430a-891f-65f3f45962b4
# ╠═ba2a9d38-60da-4d8d-b3a1-dced00de4575
# ╟─7bedb172-01fa-4f30-9ca9-0d5cf40ab589
# ╟─6ed3dc78-5728-4902-a98b-e14582dd2659
# ╠═90b291c5-bb2b-481a-b90d-01da381524e7
# ╟─78e3aeec-9375-492d-bd07-422b6937d0e8
# ╠═c20a7a4c-d8b2-4bda-860c-c0443a4688b3
# ╟─b4eea94c-bf3a-44c0-8b01-cd8baae4a73e
# ╠═82cbc6c6-eef1-4e60-a6a0-5a244a49866d
# ╟─ba86d684-5ef5-4bc2-801b-6f875bb4991b
# ╟─87b00114-5c19-47b8-8545-8da114f34d44
# ╠═6c482bd9-f5f4-42a9-8143-af94d695828d
# ╠═9f1f1227-5d72-4bc2-bd1d-22baa995209f
# ╟─81a12c6b-2ab7-41af-a5c7-a05eb0c0b7b2
# ╠═6fa5a3df-55fb-4641-8154-e4f6190898cc
# ╠═a0bd07b6-d79b-44b5-96b8-6e697cdc3203
# ╠═fa39d2ca-4501-46e5-a201-293604f8155c
# ╟─f9cf9520-a207-4958-a59c-f9f09254a7c5
# ╠═0d99f13c-f29a-4d9b-a221-0bf62d14ecf0
# ╠═aaa7c59c-f191-4271-bd0d-30f38064b0e4
# ╟─627e0f51-96c2-4e50-8400-ac98dcf8ab28
# ╠═93049ec1-748a-4510-8a3b-6120c174a22b
# ╠═e8f9ba69-9876-4368-b2ea-7c110e5faac7
# ╠═9ad93e05-2c3a-4108-b94e-8843a889f3e0
