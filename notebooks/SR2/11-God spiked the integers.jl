### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 9c185490-c43e-5021-82f8-fb3f0cb01d77
using Pkg

# ╔═╡ e7506c9d-07af-5d5c-9a9b-3b4c47893e29
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 73cb33f1-6bb5-5801-9913-03610ecca3d3
begin
	using Random
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, CmdStan.jl, support functions and data
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 8d878118-0600-5455-8c17-66be4b37774a
md" ## 11 - God spiked the integers (DynamicHMC, selected models)"

# ╔═╡ 06977a79-42d9-52be-b993-00876bad22e2
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 57b84031-8721-5bc6-ac45-484dbee32360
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

# ╔═╡ 93c281f5-f9c4-5034-b61b-26f3738f1667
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

# ╔═╡ 6baa8883-025d-5b87-b0ac-6b2b7f72a9c9
md" ## 11.1 - Binomial regression."

# ╔═╡ a4fdf694-37d8-550c-833f-604e1673be91
md" ### 11.1.1 - Logistic regression: Prosocial chimpanzees (m11.4)."

# ╔═╡ e35da204-2930-5c15-b16a-14a4d47261af
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	first(chimpanzees, 5)
end

# ╔═╡ 5fd31538-69d9-5174-9097-ab3b0a002ec6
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

# ╔═╡ 97e60a85-1e1a-541f-81ea-64be9c22b259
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

# ╔═╡ 45659bc9-67e8-59d6-99f3-f203751c520d
md" R (mean, sd): `a` -0.46, 0.33; 3.94, 0.76; -0.76, 0.34; -0.76, 0.33; -0.46, 0.33; 0.46, 0.34; 1.94, 0.42; `b` -0.03, 0.29; 0.49, 0.28; -0.38, 0.29; 0.38, 0.28."

# ╔═╡ cdd0539e-2caf-5405-930d-e487b1d9a02d
md" #### Julia code snippets 11.12 - 11.14"

# ╔═╡ 0e1c2987-946f-5cb6-963a-31d75406ea72
post11_4 = posterior_df(r11_4);

# ╔═╡ eca0713e-add6-575e-9d38-490edbdb7924
interval_plot(logistic.(select(post11_4, r"^a\.")); labels = ["actor $i" for i in 1:7],
	title = "Tendency to pull the left lever", xlabel = "probability", vline = 0.5, limits = (0, 1))

# ╔═╡ d194813f-1921-5400-8b1e-f1830c7e2080
begin
	treatment_labels = ["R/N", "L/N", "R/P", "L/P"]
	interval_plot(select(post11_4, r"^b\."); labels = treatment_labels,
		title = "Treatment effects", xlabel = "log-odds", vline = 0)
end

# ╔═╡ 1382c204-3e2d-5b36-923a-4adb2aa87793
interval_plot(DataFrame(db13 = post11_4[:, "b.1"] .- post11_4[:, "b.3"],
		db24 = post11_4[:, "b.2"] .- post11_4[:, "b.4"]);
	title = "No partner - partner", xlabel = "difference in log-odds", vline = 0, size = (800, 180))

# ╔═╡ 8da1c1ca-f6c5-5513-a4c5-2031c2dc194b
md" ### 11.1.3 - Aggregated admissions: Graduate school admissions (m11.8)."

# ╔═╡ d5c0cdc5-c018-5bff-9749-678a20e36cc3
begin
	ucb = CSV.read(sr_datadir("UCBadmit.csv"), DataFrame)
	ucb.gid = ifelse.(ucb[:, "applicant.gender"] .== "male", 1, 2)
	ucb.dept_id = repeat(1:6; inner = 2)
	ucb
end

# ╔═╡ 28129e02-577a-5d4e-82e7-fcf99d82782e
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

# ╔═╡ 404248b1-8e78-5d24-806d-b182aace2809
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

# ╔═╡ f571fa21-13ac-5db7-889d-65d2ec552b24
md" R (mean, sd): `a` -0.51, 0.52; -0.42, 0.52; `delta` 1.09, 0.53; 1.05, 0.53; -0.17, 0.52; -0.20, 0.52; -0.64, 0.53; -2.20, 0.54."

# ╔═╡ e2f03dee-c44b-59bd-a496-3d2d1ad9af54
md" #### Julia code snippet 11.33"

# ╔═╡ d24c1898-f84b-52a6-bf0f-d8a6b18222fd
begin
	post11_8 = posterior_df(r11_8)
	gender_contrast(post) = DataFrame(diff_a = post[:, "a.1"] .- post[:, "a.2"],
		diff_p = logistic.(post[:, "a.1"]) .- logistic.(post[:, "a.2"]))
	model_summary(gender_contrast(post11_8), [:diff_a, :diff_p])
end

# ╔═╡ 51d17c29-bc4b-5874-9f54-cb0a3f5b819e
md" R (mean, sd): `diff_a` -0.10, 0.08; `diff_p` -0.02, 0.02."

# ╔═╡ a476e829-860f-5b6f-9a33-438f112a0e4c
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

# ╔═╡ e8d86163-5e8a-5c15-b7e0-774ea325c5e6
md" Blue: observed admission rates (male left, female right in each department). Open points: posterior mean and 89% interval of the admission probability."

# ╔═╡ cf06de32-15e0-5a7b-9fa6-6e2569da7862
md" ## 11.2 - Poisson regression: Oceanic tool complexity (m11.9 - m11.11)."

# ╔═╡ 3db003c8-6a07-50b7-af6f-7d7dea94f9dd
md" `contact_id`: low 1, high 2. `P` is the standardized log population."

# ╔═╡ 357219d8-4398-53c8-bb30-245da74d4167
begin
	kline = CSV.read(sr_datadir("Kline.csv"), DataFrame)
	log_pop_mean = mean(log.(kline.population))
	log_pop_sd = std(log.(kline.population))
	kline.P = (log.(kline.population) .- log_pop_mean) ./ log_pop_sd
	kline.contact_id = ifelse.(kline.contact .== "high", 2, 1)
	kline
end

# ╔═╡ 93409201-92a9-54ca-9093-8856502dcd7d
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

# ╔═╡ 8c49c40e-5373-50aa-a232-da8b88919d90
"""
    loglik_terms(m, θ)

The log likelihood of each observation of model `m` at parameters `θ`: the
`log_lik` vector of the Stan program.
"""
function loglik_terms end

# ╔═╡ fb0ce5c2-8136-54a2-81fa-17cc0e8952d9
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

# ╔═╡ 55bc7532-e58d-5925-8f42-ac8b206b70fa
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

# ╔═╡ 0651bd2b-efb1-595e-b845-d54a0e74e52a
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

# ╔═╡ 5b8db337-1935-5e52-8819-1e769d6b3722
md" R (mean, sd): `a` 3.32, 0.09; 3.61, 0.07; `b` 0.38, 0.05; 0.19, 0.16."

# ╔═╡ 98f8e799-9fbb-5c10-ac86-186760b320ad
md" #### Julia code snippet 11.46"

# ╔═╡ 24d177a5-e6ad-5ee6-87a6-632dd2d95627
begin
	ll11_9 = pointwise_loglik(θ -> loglik_terms(m11_9, θ), r11_9)
	ll11_10 = pointwise_loglik(θ -> loglik_terms(m11_10, θ), r11_10)
	size(ll11_10)
end

# ╔═╡ 8ff17da8-ae95-53c8-9a48-2adf5c0f6d2d
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10; criterion = :PSIS)

# ╔═╡ baad4c2b-6e04-56fe-99f7-fcc75498cb76
md" R: PSIS is 85.8 for `m11.10` and 141.3 for `m11.9`. With only 10 societies, one of them very influential (Hawaii), these values vary from run to run."

# ╔═╡ bab33d29-7e77-558e-afa6-a4bf0017e9c0
md" #### Julia code snippets 11.47 and 11.48"

# ╔═╡ 9e285866-e762-5dc4-8cab-221884773e95
begin
	pk11_10 = psisloo(ll11_10)[3]
	DataFrame(culture = kline.culture, k = round.(pk11_10; digits = 2))
end

# ╔═╡ 64d379af-084b-58ad-8d0d-5aa25268d550
# Draw the mean and 89% interval of `lambda` (draws × x values)
function lambda_band!(ax, xs, lambda; color, linestyle = :solid)
	ci = PI.(eachcol(lambda))
	band!(ax, xs, first.(ci), last.(ci); color = (color, 0.2))
	lines!(ax, xs, vec(mean(lambda; dims = 1)); color, linestyle, linewidth = 2)
end

# ╔═╡ b432626b-4474-55ac-b7cf-3fc11a09d011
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

# ╔═╡ 7d272807-d775-5252-a428-a789736042bc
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

# ╔═╡ 710fae5e-c085-5e77-8c14-4785bc2f1f82
md" Filled points and solid lines: high contact. Open points and dashed lines: low contact. The size of the points shows the Pareto k values; the four largest are labeled."

# ╔═╡ 46c830fb-5754-5333-bc34-d806a999e464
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

# ╔═╡ 32b06e14-60f1-5dd6-b821-91329b49dcb6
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

# ╔═╡ 110cef7a-2076-5e38-933c-41d666a4d8e2
md" R (mean, sd): `a` 0.88, 0.69; 0.90, 0.86; `b` 0.26, 0.03; 0.29, 0.11; `g` 1.13, 0.77."

# ╔═╡ dff46fae-2429-52c9-8be1-46376258139e
tree_summary(r11_11)

# ╔═╡ 73344168-4528-52ee-9568-36831e062aec
ll11_11 = pointwise_loglik(θ -> loglik_terms(m11_11, θ), r11_11);

# ╔═╡ 9838f88c-d6e9-5633-aa63-59a73d38711a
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

# ╔═╡ 81401fb6-db56-50a7-8f06-595e6c5058fa
md" Both curves pass through the origin, as a scientific model of tool counts should."

# ╔═╡ dee830cd-3b8a-5112-807f-609de29772ec
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10, "m11.11" => ll11_11; criterion = :PSIS)

# ╔═╡ 6ee7f5fc-706a-5f75-b3dc-71005ecc2139
md" The scientific model m11.11 predicts about as well as the linear model m11.10, with fewer effective parameters (`pPSIS`)."

# ╔═╡ 579756e9-3930-5099-8cd0-794a97a247f8
md" ## 11.3 - Multinomial and categorical models."

# ╔═╡ df80c595-ee21-5264-be76-eb48e49633e4
md" ### 11.3.1 - Predictors matched to outcomes (m11.13)."

# ╔═╡ 16116f74-a586-5869-bb94-add48956409a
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

# ╔═╡ 9379ae2c-c839-5bed-8c07-83deb1dfe095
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

# ╔═╡ da7bd0ab-4e58-5a54-b1f6-19c79be7bd5b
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

# ╔═╡ 1516644f-d675-5997-8ece-180e5414a9d8
md"""
#### Julia code snippet 11.57

The CmdStan notebook samples this model with `delta = 0.99`: `b` is pushed against its lower bound of 0, where the posterior is hard to explore. DynamicHMC's equivalent is the target acceptance rate `δ` of the step size adaptation.
"""

# ╔═╡ 74a6c8a0-c195-5ea0-9308-4218e93852fd
begin
	warmup11_13 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99))
	r11_13 = dhmc_sample(M11_13(counts(career, 1:3), income), t11_13;
		rng = Xoshiro(1113), warmup_stages = warmup11_13)
	dhmc_summary(r11_13)
end

# ╔═╡ 1e216abf-c8bd-5328-af6e-971ca1b29a44
tree_summary(r11_13)

# ╔═╡ a4a6fc7c-8470-5be5-b691-1b696701c268
md" #### Julia code snippet 11.58"

# ╔═╡ 584b96d7-11a4-5a55-bb7f-2b07bb5d58b9
md" The change in the probability of choosing career 2 if its income doubles:"

# ╔═╡ e6055e21-7b91-5690-aae3-dd0006d7443a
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

# ╔═╡ 75c74c35-83c5-5d5b-844f-83f2cd308f36
md" ### 11.3.2 - Predictors matched to observations (m11.14)."

# ╔═╡ d6c68a74-3c40-5e41-bb01-f672208c5025
begin
	Random.seed!(1159)
	family_income = rand(500)
	b_career = [-2, 0, 2]					# A coefficient for each type of event
	career2 = [rand(Distributions.Categorical(softmax(0.5 .* (1:3) .+ b_career .* fi))) for fi in family_income]
	counts(career2, 1:3)
end

# ╔═╡ e6a25fdc-bd97-56f5-9dbd-1591dcf07986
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

# ╔═╡ 8c58d63c-4451-5cc0-9244-b6d86146127f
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

# ╔═╡ 2f7eaabe-972b-522f-bff5-19b6bc976266
md" Relative to the pivot (event 3), the data were simulated with `a` = -1, -0.5 and `b` = -4, -2. The priors pull the estimates of `b` towards 0."

# ╔═╡ 53891d88-b860-5766-8c24-65f82641aaa6
md"""
## The same models with CmdStan.jl

The Stan models of the CmdStan notebook, sampled with Stan's NUTS (needs a CmdStan installation). `z` is the difference between the DynamicHMC and the Stan posterior mean, in units of Stan's posterior standard deviation; with 4000 draws each, values below about 0.1 are sampling noise.
"""

# ╔═╡ a91ea35d-2fa4-5543-a08e-b7f95508838d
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
	res11_4 = compare_with_stan("m11.4", stan11_4,
		(N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
			actor = chimpanzees.actor, treatment = chimpanzees.treatment), post11_4; seed = 1)
	res11_4.comparison
end

# ╔═╡ 0a10f473-6def-5c80-930b-e94730e148ca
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
	res11_8 = compare_with_stan("m11.8", stan11_8,
		(N = nrow(ucb), admit = ucb.admit, applications = ucb.applications,
			gid = ucb.gid, dept_id = ucb.dept_id), post11_8;
		method = Sample(num_warmup = 2000, num_samples = 2000), seed = 1)
	res11_8.comparison
end

# ╔═╡ d94ba981-e678-57cc-9b3f-d1721ec76f3c
md"""
The three Poisson models, with Stan's `log_lik` in `generated quantities`, so the PSIS comparison can be repeated with Stan's draws.
"""

# ╔═╡ ec896b27-9a3e-5ce6-a414-55e9f345146f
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
	res11_9 = compare_with_stan("m11.9", stan11_9, data11_9, posterior_df(r11_9); seed = 1)
	res11_10 = compare_with_stan("m11.10", stan11_10, data11_9, posterior_df(r11_10); seed = 1)
	res11_11 = compare_with_stan("m11.11", stan11_11, data11_9, posterior_df(r11_11); seed = 1)
	fit11_9, fit11_10, fit11_11 = res11_9.fit, res11_10.fit, res11_11.fit
end;

# ╔═╡ 5594b728-fa5c-5bf0-b08e-cd2e93a99a9c
res11_10.comparison

# ╔═╡ 0020866e-3f23-53b7-90f1-74a2780c47fa
res11_11.comparison

# ╔═╡ 837291e5-13ca-50e6-acf6-7be0a5f7b677
md" The PSIS comparison with Stan's draws, and with the DynamicHMC draws (as above):"

# ╔═╡ ebc9e3cb-58e5-5bef-bd95-a59b4dec4db1
compare_models("m11.9" => fit11_9, "m11.10" => fit11_10, "m11.11" => fit11_11; criterion = :PSIS)

# ╔═╡ 1800af2b-44f9-5c3a-93b3-6cacf5c4c75d
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10, "m11.11" => ll11_11; criterion = :PSIS)

# ╔═╡ 5b9a2290-4d23-5fef-89a3-9db9d4142d89
md" The Pareto k values of m11.10 and m11.11 from both samplers. Values above 0.7 mean PSIS is unreliable for that society; with so few societies they vary between runs."

# ╔═╡ bbbc05a0-f02d-57d5-9512-2ecb88632b8b
DataFrame(culture = kline.culture,
	k11_10_dhmc = round.(psisloo(ll11_10)[3]; digits = 2),
	k11_10_stan = round.(psisloo(loglik(fit11_10))[3]; digits = 2),
	k11_11_dhmc = round.(psisloo(ll11_11)[3]; digits = 2),
	k11_11_stan = round.(psisloo(loglik(fit11_11))[3]; digits = 2))

# ╔═╡ d0e01031-5a31-591b-afa9-6a953aa379e3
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
	res11_13 = compare_with_stan("m11.13", stan11_13,
		(N = length(career), K = 3, career, career_income = income), posterior_df(r11_13);
		method = Sample(delta = 0.99), seed = 1)
	res11_13.comparison
end

# ╔═╡ 9a90687a-3809-5c72-a0b0-079f69a0ea46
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
	res11_14 = compare_with_stan("m11.14", stan11_14,
		(N = length(career2), K = 3, career = career2, family_income), posterior_df(r11_14); seed = 1)
	res11_14.comparison
end

# ╔═╡ a69a5385-beed-5bf2-9648-c5d647087a7a
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 6dfae444-7d58-56da-a577-f16cd30d8bf5
stan_timing = DataFrame([res11_4.timing, res11_8.timing, res11_9.timing, res11_10.timing, res11_11.timing, res11_13.timing, res11_14.timing])

# ╔═╡ Cell order:
# ╠═9c185490-c43e-5021-82f8-fb3f0cb01d77
# ╠═e7506c9d-07af-5d5c-9a9b-3b4c47893e29
# ╠═73cb33f1-6bb5-5801-9913-03610ecca3d3
# ╟─8d878118-0600-5455-8c17-66be4b37774a
# ╠═06977a79-42d9-52be-b993-00876bad22e2
# ╟─57b84031-8721-5bc6-ac45-484dbee32360
# ╠═93c281f5-f9c4-5034-b61b-26f3738f1667
# ╟─6baa8883-025d-5b87-b0ac-6b2b7f72a9c9
# ╟─a4fdf694-37d8-550c-833f-604e1673be91
# ╠═e35da204-2930-5c15-b16a-14a4d47261af
# ╟─5fd31538-69d9-5174-9097-ab3b0a002ec6
# ╠═97e60a85-1e1a-541f-81ea-64be9c22b259
# ╟─45659bc9-67e8-59d6-99f3-f203751c520d
# ╟─cdd0539e-2caf-5405-930d-e487b1d9a02d
# ╠═0e1c2987-946f-5cb6-963a-31d75406ea72
# ╠═eca0713e-add6-575e-9d38-490edbdb7924
# ╠═d194813f-1921-5400-8b1e-f1830c7e2080
# ╠═1382c204-3e2d-5b36-923a-4adb2aa87793
# ╟─8da1c1ca-f6c5-5513-a4c5-2031c2dc194b
# ╠═d5c0cdc5-c018-5bff-9749-678a20e36cc3
# ╟─28129e02-577a-5d4e-82e7-fcf99d82782e
# ╠═404248b1-8e78-5d24-806d-b182aace2809
# ╟─f571fa21-13ac-5db7-889d-65d2ec552b24
# ╟─e2f03dee-c44b-59bd-a496-3d2d1ad9af54
# ╠═d24c1898-f84b-52a6-bf0f-d8a6b18222fd
# ╟─51d17c29-bc4b-5874-9f54-cb0a3f5b819e
# ╠═a476e829-860f-5b6f-9a33-438f112a0e4c
# ╟─e8d86163-5e8a-5c15-b7e0-774ea325c5e6
# ╟─cf06de32-15e0-5a7b-9fa6-6e2569da7862
# ╟─3db003c8-6a07-50b7-af6f-7d7dea94f9dd
# ╠═357219d8-4398-53c8-bb30-245da74d4167
# ╟─93409201-92a9-54ca-9093-8856502dcd7d
# ╠═8c49c40e-5373-50aa-a232-da8b88919d90
# ╟─fb0ce5c2-8136-54a2-81fa-17cc0e8952d9
# ╠═55bc7532-e58d-5925-8f42-ac8b206b70fa
# ╠═0651bd2b-efb1-595e-b845-d54a0e74e52a
# ╟─5b8db337-1935-5e52-8819-1e769d6b3722
# ╟─98f8e799-9fbb-5c10-ac86-186760b320ad
# ╠═24d177a5-e6ad-5ee6-87a6-632dd2d95627
# ╠═8ff17da8-ae95-53c8-9a48-2adf5c0f6d2d
# ╟─baad4c2b-6e04-56fe-99f7-fcc75498cb76
# ╟─bab33d29-7e77-558e-afa6-a4bf0017e9c0
# ╠═9e285866-e762-5dc4-8cab-221884773e95
# ╠═64d379af-084b-58ad-8d0d-5aa25268d550
# ╠═b432626b-4474-55ac-b7cf-3fc11a09d011
# ╠═7d272807-d775-5252-a428-a789736042bc
# ╟─710fae5e-c085-5e77-8c14-4785bc2f1f82
# ╟─46c830fb-5754-5333-bc34-d806a999e464
# ╠═32b06e14-60f1-5dd6-b821-91329b49dcb6
# ╟─110cef7a-2076-5e38-933c-41d666a4d8e2
# ╠═dff46fae-2429-52c9-8be1-46376258139e
# ╠═73344168-4528-52ee-9568-36831e062aec
# ╠═9838f88c-d6e9-5633-aa63-59a73d38711a
# ╟─81401fb6-db56-50a7-8f06-595e6c5058fa
# ╠═dee830cd-3b8a-5112-807f-609de29772ec
# ╟─6ee7f5fc-706a-5f75-b3dc-71005ecc2139
# ╟─579756e9-3930-5099-8cd0-794a97a247f8
# ╟─df80c595-ee21-5264-be76-eb48e49633e4
# ╠═16116f74-a586-5869-bb94-add48956409a
# ╟─9379ae2c-c839-5bed-8c07-83deb1dfe095
# ╠═da7bd0ab-4e58-5a54-b1f6-19c79be7bd5b
# ╟─1516644f-d675-5997-8ece-180e5414a9d8
# ╠═74a6c8a0-c195-5ea0-9308-4218e93852fd
# ╠═1e216abf-c8bd-5328-af6e-971ca1b29a44
# ╟─a4a6fc7c-8470-5be5-b691-1b696701c268
# ╟─584b96d7-11a4-5a55-bb7f-2b07bb5d58b9
# ╠═e6055e21-7b91-5690-aae3-dd0006d7443a
# ╟─75c74c35-83c5-5d5b-844f-83f2cd308f36
# ╠═d6c68a74-3c40-5e41-bb01-f672208c5025
# ╟─e6a25fdc-bd97-56f5-9dbd-1591dcf07986
# ╠═8c58d63c-4451-5cc0-9244-b6d86146127f
# ╟─2f7eaabe-972b-522f-bff5-19b6bc976266
# ╟─53891d88-b860-5766-8c24-65f82641aaa6
# ╠═a91ea35d-2fa4-5543-a08e-b7f95508838d
# ╠═0a10f473-6def-5c80-930b-e94730e148ca
# ╟─d94ba981-e678-57cc-9b3f-d1721ec76f3c
# ╠═ec896b27-9a3e-5ce6-a414-55e9f345146f
# ╠═5594b728-fa5c-5bf0-b08e-cd2e93a99a9c
# ╠═0020866e-3f23-53b7-90f1-74a2780c47fa
# ╟─837291e5-13ca-50e6-acf6-7be0a5f7b677
# ╠═ebc9e3cb-58e5-5bef-bd95-a59b4dec4db1
# ╠═1800af2b-44f9-5c3a-93b3-6cacf5c4c75d
# ╟─5b9a2290-4d23-5fef-89a3-9db9d4142d89
# ╠═bbbc05a0-f02d-57d5-9512-2ecb88632b8b
# ╠═d0e01031-5a31-591b-afa9-6a953aa379e3
# ╠═9a90687a-3809-5c72-a0b0-079f69a0ea46
# ╟─a69a5385-beed-5bf2-9648-c5d647087a7a
# ╠═6dfae444-7d58-56da-a577-f16cd30d8bf5
