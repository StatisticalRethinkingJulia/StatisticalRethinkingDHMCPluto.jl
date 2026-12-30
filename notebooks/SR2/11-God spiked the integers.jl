### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 9c185490-c43e-5021-82f8-fb3f0cb01d77
using Pkg

# ╔═╡ e7506c9d-07af-5d5c-9a9b-3b4c47893e29
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ d834fc3e-8762-5400-ad10-3fba38082fda
begin
	# Graphics related
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, support functions and data
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ eae0b2e0-3b77-5010-91f6-1449da3c23ec
md" ## 11 - God spiked the integers (DynamicHMC)."

# ╔═╡ d3319bcb-35df-5f88-a1da-ed4fac312de0
md" ##### Set page layout for notebook."

# ╔═╡ a37e7df4-c99d-5af7-bed5-2d0d3873155b
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 347c71bb-c49a-5ea4-9b05-d4f17e5bf272
md"""
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with DynamicHMC's NUTS (`dhmc_sample`). Where they use `quap()`, `dhmc_quap()` is used. Each Stan model of the CmdStan notebook is shown, followed by its DynamicHMC model. At the end all models are fitted with Stan as well and compared. Lines starting with `R:` show the values R's `rethinking` package gives.

Two things recur in the translations:

* Stan's `x ~ bernoulli_logit(eta)` is `logpdf(BernoulliLogit(eta), x)`.
* Distributions.jl has no binomial or Poisson distribution on the scale of the linear predictor. `logpdf(Binomial(n, logistic(eta)), k)` fails when `logistic(eta)` rounds to 1, which happens during warmup. StatisticalRethinking.jl therefore has Stan's `binomial_logit_lpmf(k, n, eta)`, `poisson_log_lpmf(k, eta)` and `categorical_logit_lpmf(k, s)` (`s[k] - logsumexp(s)`).
"""

# ╔═╡ a14880f4-12f9-5a36-84e4-af37cb675a2c
md" ##### Functions used in several sections."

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

# ╔═╡ 254a603d-9bfc-50f6-8d58-f5a8c73f7a74
md"""
PSIS and WAIC need the log likelihood of each observation at each draw. A Stan program computes these in `generated quantities` (the `log_lik` vector). In Julia, the models used in a comparison get a `loglik_terms(m, θ)` method that returns that vector. The model's log density is its log prior plus `sum(loglik_terms(m, θ))`, so the likelihood is written only once. After sampling, `pointwise_loglik` evaluates `loglik_terms` at every draw.
"""

# ╔═╡ 8c49c40e-5373-50aa-a232-da8b88919d90
"""
    loglik_terms(m, θ)

The log likelihood of each observation of model `m` at parameters `θ`: the
`log_lik` vector of the Stan program.
"""
function loglik_terms end

# ╔═╡ 6baa8883-025d-5b87-b0ac-6b2b7f72a9c9
md" ## 11.1 - Binomial regression."

# ╔═╡ a189e3cf-b100-5070-aec2-cbed74bc5c3e
md" ### 11.1.1 - Logistic regression: Prosocial chimpanzees."

# ╔═╡ 5b4735a8-d972-5601-a659-650760a00f9a
md" #### Julia code snippets 11.1 and 11.2"

# ╔═╡ e2660bb8-4d10-5337-8e28-b437e91a27ac
md"
Treatments, as seen by the chimpanzee pulling a lever:

1. R/N: two food items on the right, no partner
2. L/N: two food items on the left, no partner
3. R/P: two food items on the right, partner present
4. L/P: two food items on the left, partner present
"

# ╔═╡ e35da204-2930-5c15-b16a-14a4d47261af
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	first(chimpanzees, 5)
end

# ╔═╡ f2b6b0f4-b72b-5a26-b068-cda467ea6c45
md" #### Julia code snippet 11.3"

# ╔═╡ 3ae7134c-0b76-5271-9939-22ddb9ef5faf
combine(groupby(chimpanzees, [:treatment, :prosoc_left, :condition]; sort = true), nrow => :n)

# ╔═╡ 07e744fa-c016-5c6a-a5cd-0f776facdedb
md" #### Julia code snippet 11.4"

# ╔═╡ 7d1e15fd-9266-571c-81d5-cb5d3ce2fce5
md"""
The Stan model `stan11_1` of the CmdStan notebook. The width of the prior on `a` is passed in as data:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	real<lower=0> sd_a;
}
parameters {
	real a;
}
model {
	a ~ normal(0, sd_a);
	pulled_left ~ bernoulli_logit(a);
}
```

In the DynamicHMC model the width is a field of the model.
"""

# ╔═╡ 19f7b351-951b-5a17-ad31-187ea0bb31eb
begin
	struct M11_1
		pulled_left::Vector{Int}
		sd_a::Float64
	end

	(m::M11_1)(θ) = logpdf(Normal(0, m.sd_a), θ.a) +
		sum(y -> logpdf(BernoulliLogit(θ.a), y), m.pulled_left)

	t11_1 = as((a = asℝ,))
end;

# ╔═╡ 9a7a6221-acf2-5bac-a72a-7b1c2f8860c2
q11_1 = dhmc_quap(M11_1(chimpanzees.pulled_left, 10), t11_1; init = (a = 0.0,))

# ╔═╡ 0e2ad358-8ef1-581d-a17a-3903a7196b7b
md" #### Julia code snippets 11.5 and 11.6"

# ╔═╡ bf4464ae-c6f8-5c98-a3d0-49be6666ea28
let
	Random.seed!(1999)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Prior probability of pulling the left lever",
		xlabel = "p", ylabel = "Density", limits = (0, 1, 0, nothing))
	for (sd, color) in [(10, :black), (1.5, :darkblue)]
		p = logistic.(rand(Normal(0, sd), 10_000))
		stephist!(ax, p; bins = range(0, 1; length = 51), normalization = :pdf, color,
			linewidth = 2, label = "a ~ Normal(0, $sd)")
	end
	axislegend(ax; position = :ct)
	f
end

# ╔═╡ 0e08839c-f88e-59cc-b7f7-a3fecbfec519
md" With the flat looking Normal(0, 10) prior, the model expects the chimpanzees to either always or never pull the left lever. Normal(0, 1.5) is almost flat on the probability scale."

# ╔═╡ 256bec42-2752-5b37-adde-4318704c2fcc
md" #### Julia code snippet 11.7"

# ╔═╡ cc32968d-042e-5fca-90e2-2575137232d6
md"""
The Stan model `stan11_3` of the CmdStan notebook, used for m11.2 (`sd_b = 10`) and m11.3 (`sd_b = 0.5`):

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=4> treatment;
	real<lower=0> sd_b;
}
parameters {
	real a;
	vector[4] b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, sd_b);
	pulled_left ~ bernoulli_logit(a + b[treatment]);
}
```
"""

# ╔═╡ a59f53be-44c8-5ee0-b8db-2ccb0343e771
begin
	struct M11_3
		pulled_left::Vector{Int}
		treatment::Vector{Int}
		sd_b::Float64
	end

	function (m::M11_3)(θ)
		(; a, b) = θ
		lp = logpdf(Normal(0, 1.5), a) + sum(x -> logpdf(Normal(0, m.sd_b), x), b)
		for i in eachindex(m.pulled_left)
			lp += logpdf(BernoulliLogit(a + b[m.treatment[i]]), m.pulled_left[i])
		end
		lp
	end

	t11_3 = as((a = asℝ, b = as(Vector, 4)))
end;

# ╔═╡ f4d3f807-189e-542c-b3f8-cdd6777b8ba3
begin
	data11_2 = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
		treatment = chimpanzees.treatment, sd_b = 10)
	q11_2 = dhmc_quap(M11_3(chimpanzees.pulled_left, chimpanzees.treatment, 10), t11_3;
		init = (a = 0.0, b = zeros(4)))
end

# ╔═╡ dd143faf-9b02-5c8f-91b8-54c2f0c2146f
# Prior probabilities of pulling left (draws × treatments)
function prior_p(sd_b; n = 10_000)
	a = rand(Normal(0, 1.5), n)
	b = rand(Normal(0, sd_b), n, 4)
	logistic.(a .+ b)
end

# ╔═╡ b6f0baa2-bbf9-5d12-b99c-ad666340cbeb
md" #### Julia code snippet 11.8"

# ╔═╡ 065db5d4-5f0b-5b89-9aaa-577d6cd1eeba
begin
	Random.seed!(1999)
	p11_2 = prior_p(10)
	p11_3 = prior_p(0.5)
end;

# ╔═╡ 0a4e5562-7ec8-519e-9c85-0ebfa4936953
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Prior difference between treatments 1 and 2",
		xlabel = "absolute difference in p", ylabel = "Density", limits = (0, 1, 0, nothing))
	for (p, sd, color) in [(p11_2, 10, :black), (p11_3, 0.5, :darkblue)]
		stephist!(ax, abs.(p[:, 1] .- p[:, 2]); bins = range(0, 1; length = 51),
			normalization = :pdf, color, linewidth = 2, label = "b ~ Normal(0, $sd)")
	end
	axislegend(ax; position = :ct)
	f
end

# ╔═╡ 6e708ae7-c4f3-53b3-be8f-750d9c66aea5
md" #### Julia code snippet 11.9"

# ╔═╡ 1e137e44-a245-5222-bd1c-888498deabaf
q11_3 = dhmc_quap(M11_3(chimpanzees.pulled_left, chimpanzees.treatment, 0.5), t11_3;
	init = (a = 0.0, b = zeros(4)))

# ╔═╡ 6c300598-a3bd-55b7-adf7-6b5841702683
mean(abs.(p11_3[:, 1] .- p11_3[:, 2]))

# ╔═╡ e9baa814-11ce-5d21-a20b-9740d9b3c0c0
md" R: 0.098."

# ╔═╡ dc650896-d560-5455-a2d9-3d292dd3669b
md" #### Julia code snippet 11.10"

# ╔═╡ b88d2ad4-db4d-598d-ba91-53f8c6ca7554
data11_4 = (N = nrow(chimpanzees), n_actors = 7, n_treatments = 4,
	pulled_left = chimpanzees.pulled_left, actor = chimpanzees.actor,
	treatment = chimpanzees.treatment);

# ╔═╡ 7b93007a-11f5-5faa-87ba-49590ede588d
md" #### Julia code snippet 11.11"

# ╔═╡ ba5b7102-de6e-59f8-a46a-8f621bbf8bf4
md"""
The Stan model `stan11_4` of the CmdStan notebook:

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
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] | a[actor[i]] + b[treatment[i]]);
}
```

`vector[n_actors] a` becomes `as(Vector, n_actors)`; the indexing `a[actor]` is written out per observation. `generated quantities` becomes `loglik_terms`.
"""

# ╔═╡ 13c1a991-5916-545b-ad0e-0100f1cae435
begin
	struct M11_4
		pulled_left::Vector{Int}
		actor::Vector{Int}
		treatment::Vector{Int}
	end

	loglik_terms(m::M11_4, θ) = [logpdf(BernoulliLogit(θ.a[m.actor[i]] + θ.b[m.treatment[i]]),
		m.pulled_left[i]) for i in eachindex(m.pulled_left)]
	(m::M11_4)(θ) = sum(x -> logpdf(Normal(0, 1.5), x), θ.a) +
		sum(x -> logpdf(Normal(0, 0.5), x), θ.b) + sum(loglik_terms(m, θ))

	m11_4 = M11_4(chimpanzees.pulled_left, chimpanzees.actor, chimpanzees.treatment)
	t11_4 = as((a = as(Vector, 7), b = as(Vector, 4)))
end;

# ╔═╡ 3a4e668c-46d9-575c-817f-e723acea81bc
r11_4 = dhmc_sample(m11_4, t11_4; rng = Xoshiro(114));

# ╔═╡ 9b262877-a185-5130-87c4-32188405dd70
dhmc_summary(r11_4)

# ╔═╡ 45659bc9-67e8-59d6-99f3-f203751c520d
md" R (mean, sd): `a` -0.46, 0.33; 3.94, 0.76; -0.76, 0.34; -0.76, 0.33; -0.46, 0.33; 0.46, 0.34; 1.94, 0.42; `b` -0.03, 0.29; 0.49, 0.28; -0.38, 0.29; 0.38, 0.28."

# ╔═╡ f908e892-d84f-5d19-a7f4-bb51d0588a25
md" #### Julia code snippet 11.12"

# ╔═╡ 0e1c2987-946f-5cb6-963a-31d75406ea72
post11_4 = posterior_df(r11_4);

# ╔═╡ eca0713e-add6-575e-9d38-490edbdb7924
interval_plot(logistic.(select(post11_4, r"^a\.")); labels = ["actor $i" for i in 1:7],
	title = "Tendency to pull the left lever", xlabel = "probability", vline = 0.5, limits = (0, 1))

# ╔═╡ 2f633275-f267-5c36-9cb4-e27385df1b6e
md" #### Julia code snippet 11.13"

# ╔═╡ d194813f-1921-5400-8b1e-f1830c7e2080
begin
	treatment_labels = ["R/N", "L/N", "R/P", "L/P"]
	interval_plot(select(post11_4, r"^b\."); labels = treatment_labels,
		title = "Treatment effects", xlabel = "log-odds", vline = 0)
end

# ╔═╡ 9d77a5b3-8705-5744-b7ed-1c04cf94e817
md" #### Julia code snippet 11.14"

# ╔═╡ 34fb16ff-37af-5988-ac62-f3920c0a4d4b
diffs11_4 = DataFrame(db13 = post11_4[:, "b.1"] .- post11_4[:, "b.3"],
	db24 = post11_4[:, "b.2"] .- post11_4[:, "b.4"]);

# ╔═╡ a96bf9c4-e4d5-5fc5-8fdb-1227aaa9af5d
interval_plot(diffs11_4; title = "No partner - partner", xlabel = "difference in log-odds",
	vline = 0, size = (800, 180))

# ╔═╡ ff2911f3-7ba8-53b5-a5bf-ee749fb5e1ed
md" If the chimpanzees were prosocial, `db13` would be clearly positive and `db24` clearly negative. Neither is."

# ╔═╡ c7ffd7a0-a2f5-5362-81a5-c80618fc797a
md" #### Julia code snippet 11.15"

# ╔═╡ 15be0d39-ed0e-58ab-be81-9b0049865a07
# Observed proportions of left pulls (actors × treatments)
pl = [mean(chimpanzees.pulled_left[(chimpanzees.actor .== j) .& (chimpanzees.treatment .== k)])
	for j in 1:7, k in 1:4];

# ╔═╡ 38e463ab-3449-5afd-be82-cf2653808a04
pl[1, :]

# ╔═╡ 7d530165-3f1c-5086-9a11-8fd6690b9c8b
md" R: 0.333, 0.500, 0.278, 0.556."

# ╔═╡ 9f59e7ae-4c74-55b4-89d1-54ed720be550
md" #### Julia code snippets 11.16 and 11.17"

# ╔═╡ db12f769-e357-5eff-b077-4fff4435368c
# Draws of p for every actor and treatment, then mean and 89% interval
begin
	p11_4 = [logistic.(post11_4[:, "a.$j"] .+ post11_4[:, "b.$k"]) for j in 1:7, k in 1:4]
	p11_4_mean = mean.(p11_4)
	p11_4_ci = PI.(p11_4)
end;

# ╔═╡ 06de35de-3bb2-5474-8f60-6a2a149363f1
# Proportions for each actor and treatment (7 × 4), with optional intervals
function actor_plot!(ax, p; ci = nothing, color = :darkblue, labels = false)
	x(j, k) = 4(j - 1) + k
	hlines!(ax, [0.5]; color = :grey, linestyle = :dash)
	vlines!(ax, 4 .* (1:6) .+ 0.5; color = :lightgrey)
	for j in 1:7
		text!(ax, 4(j - 1) + 2.5, 1.06; text = "actor $j", align = (:center, :bottom))
		for ks in ([1, 3], [2, 4])
			lines!(ax, x.(j, ks), p[j, ks]; color, linewidth = 2)
		end
		for k in 1:4
			isnothing(ci) || rangebars!(ax, [x(j, k)], [ci[j, k][1]], [ci[j, k][2]]; color)
			scatter!(ax, [x(j, k)], [p[j, k]]; markersize = 12, strokecolor = color,
				strokewidth = 2, color = k <= 2 ? :white : color)
		end
	end
	if labels
		for k in 1:4
			text!(ax, x(1, k), p[1, k]; text = treatment_labels[k], fontsize = 12,
				offset = (0, isodd(k) ? -9 : 9), align = (:center, isodd(k) ? :top : :bottom))
		end
	end
end

# ╔═╡ 95e11cdf-2371-5db3-b55b-9dba1a0da67a
let
	f = Figure(; size = (1100, 800))
	for (row, title) in enumerate(["Observed proportions", "Posterior predictions (89% interval)"])
		ax = Axis(f[row, 1]; title, ylabel = "proportion left lever", yticks = [0, 0.5, 1],
			limits = (0.5, 28.5, -0.05, 1.18))
		hidexdecorations!(ax)
		hideydecorations!(ax; ticks = false, ticklabels = false, label = false)
		row == 1 ? actor_plot!(ax, pl; labels = true) :
			actor_plot!(ax, p11_4_mean; ci = p11_4_ci, color = :black)
	end
	f
end

# ╔═╡ a0c4dfe5-fd19-535d-ba7d-300308aac85f
md" Filled points: partner present. Open points: no partner."

# ╔═╡ 4220de38-57be-5300-81ca-9174a6fe948a
md" #### Julia code snippets 11.18 and 11.19"

# ╔═╡ e8f635bd-66c2-590b-b7ca-5bc4e446a270
md" `side`: right 1, left 2. `cond`: no partner 1, partner 2."

# ╔═╡ 904f6415-8bcb-5f0b-86f3-84cfb01301ce
data11_5 = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
	actor = chimpanzees.actor, side = chimpanzees.prosoc_left .+ 1,
	cond = chimpanzees.condition .+ 1);

# ╔═╡ 42647d49-ea87-595b-8a4e-f9a2e7484c1b
md"""
The Stan model `stan11_5` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=2> side;
	array[N] int<lower=1, upper=2> cond;
}
parameters {
	vector[7] a;
	vector[2] bs;
	vector[2] bc;
}
model {
	a ~ normal(0, 1.5);
	bs ~ normal(0, 0.5);
	bc ~ normal(0, 0.5);
	pulled_left ~ bernoulli_logit(a[actor] + bs[side] + bc[cond]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] |
			a[actor[i]] + bs[side[i]] + bc[cond[i]]);
}
```
"""

# ╔═╡ ee48f5f8-fde8-5950-ac5f-5248b01d52df
begin
	struct M11_5
		pulled_left::Vector{Int}
		actor::Vector{Int}
		side::Vector{Int}
		cond::Vector{Int}
	end

	loglik_terms(m::M11_5, θ) = [logpdf(BernoulliLogit(θ.a[m.actor[i]] + θ.bs[m.side[i]] +
		θ.bc[m.cond[i]]), m.pulled_left[i]) for i in eachindex(m.pulled_left)]
	(m::M11_5)(θ) = sum(x -> logpdf(Normal(0, 1.5), x), θ.a) +
		sum(x -> logpdf(Normal(0, 0.5), x), θ.bs) + sum(x -> logpdf(Normal(0, 0.5), x), θ.bc) +
		sum(loglik_terms(m, θ))

	m11_5 = M11_5(data11_5.pulled_left, data11_5.actor, data11_5.side, data11_5.cond)
	t11_5 = as((a = as(Vector, 7), bs = as(Vector, 2), bc = as(Vector, 2)))
end;

# ╔═╡ 1307a37c-1b90-5864-b766-903f47df055a
begin
	r11_5 = dhmc_sample(m11_5, t11_5; rng = Xoshiro(115))
	post11_5 = posterior_df(r11_5)
	dhmc_summary(r11_5)
end

# ╔═╡ 34e2bc5a-da89-586f-aded-ce2482ef85cb
md" #### Julia code snippet 11.20"

# ╔═╡ b9afd894-7f97-5d6c-a308-f189450a8f2a
md" R: PSIS is 530.3 for `m11.5` and 532.0 for `m11.4`."

# ╔═╡ 64ac58ed-2315-5eb1-ac81-4436543c64a8
md" #### Julia code snippet 11.21"

# ╔═╡ ea54e67d-c2b9-5111-8845-788f87ac7dc7
md" The log density of each draw is in the tree statistics of the chains (Stan's `lp__`). The first 5 draws of chain 1:"

# ╔═╡ d4844e4a-081c-511e-983f-dcaf746e35be
[ts.π for ts in r11_4.chains[1].tree_statistics[1:5]]

# ╔═╡ 69f31392-de0a-5c40-9ad2-2348ba0ebcb1
md" #### Julia code snippet 11.22"

# ╔═╡ ce6bd6a5-3949-5266-b438-81dd677d34f5
md" This snippet extracts the Stan code R's `ulam()` writes. Here each Stan model is shown above its DynamicHMC model."

# ╔═╡ 77a5463e-c6b4-5b0c-b4e7-14e936b1521d
md" ### 11.1.2 - Relative shark and absolute deer."

# ╔═╡ 24653320-e461-5f77-8aeb-5a227601c49c
md" #### Julia code snippet 11.23"

# ╔═╡ f2254cba-11d6-5769-bed3-40f4c6b665b2
mean(exp.(post11_4[:, "b.4"] .- post11_4[:, "b.2"]))

# ╔═╡ a1ca764f-95a6-53d9-852c-430fadec6200
md" R: 0.93. The proportional odds of adding a partner (switching from treatment 2 to 4)."

# ╔═╡ c047dbc3-ff7b-5620-a15c-132b29e30b4f
md" ### 11.1.3 - Aggregated binomial: Chimpanzees again, condensed."

# ╔═╡ b1085988-7dac-5424-a400-979bef2eab4f
md" #### Julia code snippet 11.24"

# ╔═╡ aef01d5c-334b-57c2-82df-ae91263889e2
chimpanzees_agg = combine(groupby(chimpanzees, [:treatment, :actor]; sort = true),
	:pulled_left => sum => :left_pulls, nrow => :n)

# ╔═╡ 3be27ede-22c1-5a9b-9acf-a0ef51aafe6a
md" #### Julia code snippet 11.25"

# ╔═╡ ea50d0de-2569-5db2-87fc-adb4b5d76bc5
md"""
The Stan model `stan11_6` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> left_pulls;
	array[N] int<lower=1> n;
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
	left_pulls ~ binomial_logit(n, a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = binomial_logit_lpmf(left_pulls[i] | n[i],
			a[actor[i]] + b[treatment[i]]);
}
```
"""

# ╔═╡ 18c13df8-0fab-5f61-aa4b-212a91c32b1c
begin
	struct M11_6
		left_pulls::Vector{Int}
		n::Vector{Int}
		actor::Vector{Int}
		treatment::Vector{Int}
	end

	loglik_terms(m::M11_6, θ) = [binomial_logit_lpmf(m.left_pulls[i], m.n[i],
		θ.a[m.actor[i]] + θ.b[m.treatment[i]]) for i in eachindex(m.left_pulls)]
	(m::M11_6)(θ) = sum(x -> logpdf(Normal(0, 1.5), x), θ.a) +
		sum(x -> logpdf(Normal(0, 0.5), x), θ.b) + sum(loglik_terms(m, θ))

	data11_6 = (N = nrow(chimpanzees_agg), left_pulls = chimpanzees_agg.left_pulls,
		n = chimpanzees_agg.n, actor = chimpanzees_agg.actor, treatment = chimpanzees_agg.treatment)
	m11_6 = M11_6(data11_6.left_pulls, data11_6.n, data11_6.actor, data11_6.treatment)
end;

# ╔═╡ 186d20b6-5fbe-55ec-b0d6-725f974ee17b
begin
	r11_6 = dhmc_sample(m11_6, t11_4; rng = Xoshiro(116))
	post11_6 = posterior_df(r11_6)
	dhmc_summary(r11_6)
end

# ╔═╡ 4e675aea-37a9-5f2c-a1bf-f33f2d3c3954
md" #### Julia code snippet 11.26"

# ╔═╡ 080eb243-c885-53f3-8953-af92a6f04de7
md"
R: PSIS is 113.6 for `m11.6` and 532.0 for `m11.4`.

!!! warning
	These two models can't be compared. They have the same posterior, but `m11.6` has 28 observations and `m11.4` has 504, and the aggregated likelihood counts all the orders in which the pulls could have happened.
"

# ╔═╡ eb9fb223-3d14-5559-99c4-d2fae6629a8d
md" #### Julia code snippet 11.27"

# ╔═╡ 6eca9311-cfbc-5c0c-843c-a004dd4a75c5
# Deviance of 6 in 9, aggregated
-2logpdf(Binomial(9, 0.2), 6)

# ╔═╡ 8b2348be-f952-51d9-a92b-e79ffd8f477a
# Deviance of the same data, not aggregated
-2sum(logpdf.(Bernoulli(0.2), [1, 1, 1, 1, 1, 1, 0, 0, 0]))

# ╔═╡ 8df89f51-0d67-5108-8c82-bac93a36ea88
md" ### 11.1.4 - Aggregated binomial: Graduate school admissions."

# ╔═╡ 0df22d91-21ec-5962-8ecf-be1f2088f3ba
md" #### Julia code snippet 11.28"

# ╔═╡ e4eb9a5d-a51c-5dfb-92a3-e2ae10ef8391
ucb = CSV.read(sr_datadir("UCBadmit.csv"), DataFrame)

# ╔═╡ ed0ea301-3ef2-5f2a-b331-3f419dab3d36
md" #### Julia code snippet 11.29"

# ╔═╡ aa522a28-f0a9-54ce-aaec-d84db663589e
md" `gid`: male 1, female 2."

# ╔═╡ 087092c8-62c3-54a0-9e70-1e2d217af2d6
data11_7 = (N = nrow(ucb), admit = ucb.admit, applications = ucb.applications,
	gid = ifelse.(ucb[:, "applicant.gender"] .== "male", 1, 2));

# ╔═╡ 85810ce7-81ea-54a1-954e-6f1332bfd202
md"""
The Stan model `stan11_7` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
}
parameters {
	vector[2] a;
}
model {
	a ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a[gid]);
}
```
"""

# ╔═╡ d12a0700-f56f-5088-8803-28214f89b21b
begin
	struct M11_7
		admit::Vector{Int}
		applications::Vector{Int}
		gid::Vector{Int}
	end

	(m::M11_7)(θ) = sum(x -> logpdf(Normal(0, 1.5), x), θ.a) +
		sum(binomial_logit_lpmf(m.admit[i], m.applications[i], θ.a[m.gid[i]]) for i in eachindex(m.admit))

	m11_7 = M11_7(data11_7.admit, data11_7.applications, data11_7.gid)
	t11_7 = as((a = as(Vector, 2),))
end;

# ╔═╡ 5d50a1eb-d7f8-5f75-b9c0-b3fe1ff17782
r11_7 = dhmc_sample(m11_7, t11_7; rng = Xoshiro(117));

# ╔═╡ 4259acaa-97f9-5437-9f5b-8d4a314cb0d7
dhmc_summary(r11_7)

# ╔═╡ 51657499-7c9d-5318-a2e5-d87291072e34
md" R (mean, sd): `a[1]` -0.22, 0.04; `a[2]` -0.83, 0.05."

# ╔═╡ 36a001ba-c099-528d-b4a3-50806e11bd42
md" #### Julia code snippet 11.30"

# ╔═╡ cdc4884f-4283-5199-af83-5cc1173c4a76
post11_7 = posterior_df(r11_7);

# ╔═╡ 4b9ecbad-4862-53e0-a21b-1b19b4088d42
# Male - female contrasts on the log-odds and the probability scale
gender_contrast(post) = DataFrame(diff_a = post[:, "a.1"] .- post[:, "a.2"],
	diff_p = logistic.(post[:, "a.1"]) .- logistic.(post[:, "a.2"]))

# ╔═╡ 7dc650cf-e667-5155-836e-a86b8a9c7b78
model_summary(gender_contrast(post11_7), [:diff_a, :diff_p])

# ╔═╡ deb20775-f39f-5a55-a4ee-a5ba2ec3333c
md" R (mean, sd): `diff_a` 0.61, 0.06; `diff_p` 0.14, 0.01."

# ╔═╡ 2f3343d6-1387-5e56-90ed-9fefac04edda
md" #### Julia code snippet 11.31"

# ╔═╡ d4ad95b0-b362-513d-8536-a6735891fc7d
# Posterior check. `p` holds the draws of the admission probability (draws × cases).
function admit_plot(p; title = "")
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title, xlabel = "case", ylabel = "admit", xticks = 1:12,
		limits = (0.5, 12.5, 0, 1))
	m, l, u = estimparam(DataFrame(p, :auto))
	sims = [PI(rand.(Binomial.(ucb.applications[i], p[:, i])) ./ ucb.applications[i]) for i in 1:12]
	scatter!(ax, 1:12, first.(sims); marker = :cross, color = :black)
	scatter!(ax, 1:12, last.(sims); marker = :cross, color = :black)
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

# ╔═╡ e842d3bb-85a8-5cf1-85c8-df372d4f3c1b
admit_plot(logistic.(Matrix(select(post11_7, r"^a\."))[:, data11_7.gid]); title = "Posterior check m11.7")

# ╔═╡ 1a2f14eb-1ac7-5aec-980f-30b31d366452
md" Blue: observed (male on the left, female on the right for each department). Open points: posterior mean and 89% interval of the probability. Crosses: 89% interval of simulated admission rates. The model does badly: it only knows the overall rates."

# ╔═╡ 16710d6f-5178-52b0-806a-37693c1d8940
md" #### Julia code snippet 11.32"

# ╔═╡ 2cfd52ad-96c2-59b0-87b9-3a5093566282
data11_8 = merge(data11_7, (dept_id = repeat(1:6; inner = 2),));

# ╔═╡ 7c795f6a-7503-595d-b993-bf00306fd402
md"""
The Stan model `stan11_8` of the CmdStan notebook:

```stan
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
```

Only the sums `a[gid] + delta[dept_id]` are identified by the data, so `a` and `delta` are strongly correlated. The CmdStan notebook runs 2000 warmup iterations; DynamicHMC's default warmup is enough here.
"""

# ╔═╡ 9c3a7ca6-e00a-5a10-84ca-94d424518f17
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

	m11_8 = M11_8(data11_8.admit, data11_8.applications, data11_8.gid, data11_8.dept_id)
	t11_8 = as((a = as(Vector, 2), delta = as(Vector, 6)))
end;

# ╔═╡ d83e7ad1-1f04-5177-aa31-d9084bf7c4d1
r11_8 = dhmc_sample(m11_8, t11_8; rng = Xoshiro(118));

# ╔═╡ 4e7206a6-ba84-5d43-afa8-04e4bde8d7fd
dhmc_summary(r11_8)

# ╔═╡ 6f6ac8ee-a097-58a3-84b5-116f4cfd20fc
md" R (mean, sd): `a` -0.51, 0.52; -0.42, 0.52; `delta` 1.09, 0.53; 1.05, 0.53; -0.17, 0.52; -0.20, 0.52; -0.64, 0.53; -2.20, 0.54. These are strongly correlated, so expect differences of a few hundredths between runs."

# ╔═╡ e2f03dee-c44b-59bd-a496-3d2d1ad9af54
md" #### Julia code snippet 11.33"

# ╔═╡ fa1ca2e1-d628-569f-8083-c4c67ae8bbdb
post11_8 = posterior_df(r11_8);

# ╔═╡ 233d2fed-2d5f-5135-8e07-8ab77411e9ae
model_summary(gender_contrast(post11_8), [:diff_a, :diff_p])

# ╔═╡ 51d17c29-bc4b-5874-9f54-cb0a3f5b819e
md" R (mean, sd): `diff_a` -0.10, 0.08; `diff_p` -0.02, 0.02."

# ╔═╡ d8fc8d25-04e9-5892-9a4c-e072eca8e259
let
	a = Matrix(select(post11_8, r"^a\."))[:, data11_8.gid]
	delta = Matrix(select(post11_8, r"^delta\."))[:, data11_8.dept_id]
	admit_plot(logistic.(a .+ delta); title = "Posterior check m11.8")
end

# ╔═╡ e1f8ae3a-f424-55da-ba65-dfc1f1d97075
md" #### Julia code snippet 11.34"

# ╔═╡ 7f9de0f5-e385-536e-98d1-d5b57f84b9e8
md" Proportion of the applications in each department by gender:"

# ╔═╡ 8dd6f8f0-0d19-5aaa-bfba-b3ed6cf8ea06
let
	pg = round.(reshape(ucb.applications, 2, 6) ./ sum(reshape(ucb.applications, 2, 6); dims = 1); digits = 2)
	NamedArray(pg, (["male", "female"], unique(ucb.dept)), ("gender", "dept"))
end

# ╔═╡ 3ff2fee3-5469-57eb-a844-f9e4b5b82685
md" ## 11.2 - Poisson regression."

# ╔═╡ fbc44d66-7cc9-5dd8-ada1-8058e96847c9
md" #### Julia code snippet 11.35"

# ╔═╡ 2efdc587-dc2f-537b-980b-fd330b525a3d
let
	y = rand(Binomial(1000, 1 / 1000), 100_000)
	(mean = mean(y), var = var(y))
end

# ╔═╡ fcd26967-4d6f-5fd6-add0-04a6e7816420
md" ### 11.2.1 - Example: Oceanic tool complexity."

# ╔═╡ 9538323d-0dbb-5a65-8f69-892cb8b3e58c
md" #### Julia code snippets 11.36 and 11.37"

# ╔═╡ ba7bc92c-4c39-58fd-8bb1-2e3c8b5a8f7a
md" `contact_id`: low 1, high 2."

# ╔═╡ 5928105f-521d-5e47-8996-d4b52d319713
begin
	kline = CSV.read(sr_datadir("Kline.csv"), DataFrame)
	log_pop_mean = mean(log.(kline.population))
	log_pop_sd = std(log.(kline.population))
	kline.P = (log.(kline.population) .- log_pop_mean) ./ log_pop_sd
	kline.contact_id = ifelse.(kline.contact .== "high", 2, 1)
	data11_9 = (N = nrow(kline), tools = kline.total_tools, P = kline.P,
		population = Float64.(kline.population), cid = kline.contact_id)
	kline
end

# ╔═╡ 0cdff04d-a655-5384-8cac-a59fc5419853
md" #### Julia code snippets 11.38 and 11.40"

# ╔═╡ 415aae29-e686-57a6-b961-bdb5cd86c69a
let
	xs = range(0.01, 100; length = 1000)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Prior for the mean number of tools", xlabel = "mean number of tools",
		ylabel = "Density", limits = (0, 100, 0, 0.08))
	lines!(ax, xs, pdf.(LogNormal(0, 10), xs); color = :black, label = "a ~ Normal(0, 10)")
	lines!(ax, xs, pdf.(LogNormal(3, 0.5), xs); color = :darkblue, label = "a ~ Normal(3, 0.5)")
	axislegend(ax)
	f
end

# ╔═╡ afc09c7f-dcad-55ab-96f6-170812654f84
md" #### Julia code snippet 11.39"

# ╔═╡ a9396eea-afc8-54ca-9c6f-81265fb1c657
mean(exp.(rand(Normal(0, 10), 10_000)))

# ╔═╡ e1b5ff6c-ce9f-57b2-aa21-842a48da8df9
md" #### Julia code snippets 11.41 - 11.44"

# ╔═╡ ac7f7cf8-0d04-57a5-abaf-f270686c96e3
begin
	Random.seed!(10)
	prior11_10a = DataFrame(a = rand(Normal(3, 0.5), 100), b = rand(Normal(0, 10), 100))
	prior11_10b = DataFrame(a = rand(Normal(3, 0.5), 100), b = rand(Normal(0, 0.2), 100))
end;

# ╔═╡ 7506b9fc-3f59-5453-946b-9a4055aab1ed
let
	f = Figure(; size = (1100, 900))
	xs = range(-2, 2; length = 200)
	for (col, (prior, title)) in enumerate([(prior11_10a, "b ~ Normal(0, 10)"),
			(prior11_10b, "b ~ Normal(0, 0.2)")])
		ax = Axis(f[1, col]; title, xlabel = "log population (std)", ylabel = "total tools",
			limits = (-2, 2, 0, 100))
		for r in eachrow(prior)
			lines!(ax, xs, exp.(r.a .+ r.b .* xs); color = (:black, 0.3))
		end
	end

	# As in the book, these two use the second prior on the unstandardized log population
	lpop = range(log(100), log(200_000); length = 100)
	ax3 = Axis(f[2, 1]; title = "b ~ Normal(0, 0.2)", xlabel = "log population",
		ylabel = "total tools", limits = (extrema(lpop)..., 0, 500))
	ax4 = Axis(f[2, 2]; title = "b ~ Normal(0, 0.2)", xlabel = "population",
		ylabel = "total tools", limits = (0, 210_000, 0, 500), xtickformat = "{:d}")
	for r in eachrow(prior11_10b)
		lambda = exp.(r.a .+ r.b .* lpop)
		lines!(ax3, lpop, lambda; color = (:black, 0.3))
		lines!(ax4, exp.(lpop), lambda; color = (:black, 0.3))
	end
	f
end

# ╔═╡ 02a986fd-579f-5cd8-82ff-f64ab004ce58
md" #### Julia code snippet 11.45"

# ╔═╡ 3480ff01-72b1-53d8-b3d4-7d1df78e54ff
md"""
The Stan model `stan11_9` of the CmdStan notebook:

```stan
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
```
"""

# ╔═╡ ad85033c-8169-536d-adbf-cc40e979ca99
begin
	struct M11_9
		tools::Vector{Int}
	end

	loglik_terms(m::M11_9, θ) = [poisson_log_lpmf(k, θ.a) for k in m.tools]
	(m::M11_9)(θ) = logpdf(Normal(3, 0.5), θ.a) + sum(loglik_terms(m, θ))

	m11_9 = M11_9(kline.total_tools)
	t11_9 = as((a = asℝ,))
end;

# ╔═╡ 2a79c72c-4313-5941-a047-df1459b53de3
md"""
The Stan model `stan11_10` of the CmdStan notebook:

```stan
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
```
"""

# ╔═╡ 5afb2994-e52c-58c4-9b74-9ccc83d16ba1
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
	t11_10 = as((a = as(Vector, 2), b = as(Vector, 2)))
end;

# ╔═╡ a5f663c7-1504-5f1b-8e8b-97873f4a4213
begin
	r11_9 = dhmc_sample(m11_9, t11_9; rng = Xoshiro(119))
	r11_10 = dhmc_sample(m11_10, t11_10; rng = Xoshiro(1110))
end;

# ╔═╡ abc6610d-a6a5-5076-9159-b1bd85f1fcb7
dhmc_summary(r11_10)

# ╔═╡ 5b8db337-1935-5e52-8819-1e769d6b3722
md" R (mean, sd): `a` 3.32, 0.09; 3.61, 0.07; `b` 0.38, 0.05; 0.19, 0.16."

# ╔═╡ 98f8e799-9fbb-5c10-ac86-186760b320ad
md" #### Julia code snippet 11.46"

# ╔═╡ baad4c2b-6e04-56fe-99f7-fcc75498cb76
md" R: PSIS is 85.8 for `m11.10` and 141.3 for `m11.9`. With only 10 societies, one of them very influential (Hawaii), these values vary from run to run."

# ╔═╡ bab33d29-7e77-558e-afa6-a4bf0017e9c0
md" #### Julia code snippets 11.47 and 11.48"

# ╔═╡ 247a22de-2242-5faa-9ba1-9393270c6158
post11_10 = posterior_df(r11_10);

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

# ╔═╡ 710fae5e-c085-5e77-8c14-4785bc2f1f82
md" Filled points and solid lines: high contact. Open points and dashed lines: low contact. The size of the points shows the Pareto k values; the four largest are labeled."

# ╔═╡ e5598efe-1726-58b0-a75e-5a046e51390b
md" #### Julia code snippet 11.49"

# ╔═╡ d9eb7c34-b2d5-514c-81aa-78dc3467bd65
md"""
The scientific model: tools are invented at a rate that depends on population, and lost at a rate `g`. The Stan model `stan11_11` of the CmdStan notebook:

```stan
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
```

`vector<lower=0>[2] b` becomes `as(Vector, asℝ₊, 2)`. Stan's `exponential(rate)` is `Exponential(1 / rate)` in Distributions.jl; with rate 1 they are the same.
"""

# ╔═╡ 002b1d47-fdc1-5d9a-8d4b-77c8d0b2badd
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
end;

# ╔═╡ 5524c3fe-a788-5f86-925d-b18b967fc424
begin
	ll11_4 = pointwise_loglik(θ -> loglik_terms(m11_4, θ), r11_4)
	ll11_5 = pointwise_loglik(θ -> loglik_terms(m11_5, θ), r11_5)
	compare_models("m11.5" => ll11_5, "m11.4" => ll11_4; criterion = :PSIS)
end

# ╔═╡ 7ead9ee8-a9d0-52ba-97d3-2b7f3734169b
begin
	ll11_6 = pointwise_loglik(θ -> loglik_terms(m11_6, θ), r11_6)
	compare_models("m11.6" => ll11_6, "m11.4" => ll11_4; criterion = :PSIS)
end

# ╔═╡ d1558b11-2908-55c4-b223-259e53fcd2ad
begin
	ll11_9 = pointwise_loglik(θ -> loglik_terms(m11_9, θ), r11_9)
	ll11_10 = pointwise_loglik(θ -> loglik_terms(m11_10, θ), r11_10)
	compare_models("m11.9" => ll11_9, "m11.10" => ll11_10; criterion = :PSIS)
end

# ╔═╡ 9e285866-e762-5dc4-8cab-221884773e95
begin
	pk11_10 = psisloo(ll11_10)[3]
	DataFrame(culture = kline.culture, k = round.(pk11_10; digits = 2))
end

# ╔═╡ 823e451d-c1e7-5099-a26b-c037bc89b276
let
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
		lambda(P) = exp.(post11_10[:, "a.$cid"] .+ post11_10[:, "b.$cid"] .* P')
		color = cid == 1 ? :black : :darkblue
		lambda_band!(ax1, Ps, lambda(Ps); color, linestyle)
		lambda_band!(ax2, exp.(Ps2 .* log_pop_sd .+ log_pop_mean), lambda(Ps2); color, linestyle)
	end
	societies!(ax1, kline.P, pk11_10; label)
	societies!(ax2, kline.population, pk11_10; label)
	f
end

# ╔═╡ 6ca36efc-c372-5078-831f-21dcb92a1f37
r11_11 = dhmc_sample(m11_11, t11_11; rng = Xoshiro(1111));

# ╔═╡ da4d0158-8376-59ff-b842-2b9ddb5ab6d2
dhmc_summary(r11_11)

# ╔═╡ 110cef7a-2076-5e38-933c-41d666a4d8e2
md" R (mean, sd): `a` 0.88, 0.69; 0.90, 0.86; `b` 0.26, 0.03; 0.29, 0.11; `g` 1.13, 0.77."

# ╔═╡ 17f3c5c6-ded9-5827-9243-84b304ecebf1
begin
	post11_11 = posterior_df(r11_11)
	ll11_11 = pointwise_loglik(θ -> loglik_terms(m11_11, θ), r11_11)
end;

# ╔═╡ 3fbb9a2b-c16c-5491-bdec-8078a449cd2c
let
	k = psisloo(ll11_11)[3]
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; title = "m11.11", xlabel = "population", ylabel = "total tools",
		limits = (-10_000, 310_000, 0, 75), xtickformat = "{:d}")
	pops = range(0, 300_000; length = 200)
	for (cid, linestyle) in [(1, :dash), (2, :solid)]
		lambda = exp.(post11_11[:, "a.$cid"]) .* pops' .^ post11_11[:, "b.$cid"] ./ post11_11.g
		lambda_band!(ax, pops, lambda; color = cid == 1 ? :black : :darkblue, linestyle)
	end
	societies!(ax, kline.population, k; label = kline.population .> 15_000)
	f
end

# ╔═╡ dee830cd-3b8a-5112-807f-609de29772ec
compare_models("m11.9" => ll11_9, "m11.10" => ll11_10, "m11.11" => ll11_11; criterion = :PSIS)

# ╔═╡ fa22328a-378c-570d-b2a8-c26b7b2e38d2
md" ### 11.2.3 - Example: Exposure and the offset."

# ╔═╡ caf57bf6-0819-53c4-85dc-1408895a5fb4
md" #### Julia code snippets 11.50 - 11.52"

# ╔═╡ b8106b61-afaa-5a2a-8f18-529dd0f8f909
md" The first monastery counts manuscripts daily (rate 1.5 per day), the second one weekly (rate 0.5 per day)."

# ╔═╡ 3d673f64-cac2-528a-8331-a2b808a84389
begin
	Random.seed!(11)
	num_days = 30
	num_weeks = 4
	manuscripts = DataFrame(
		y = [rand(Poisson(1.5), num_days); rand(Poisson(0.5 * 7), num_weeks)],
		days = [fill(1, num_days); fill(7, num_weeks)],
		monastery = [fill(0, num_days); fill(1, num_weeks)])
	last(manuscripts, 6)
end

# ╔═╡ 25c37c8f-3ccd-5440-a7a3-52d91737d933
md" #### Julia code snippet 11.53"

# ╔═╡ 4f6d3451-e232-555f-8cfd-6ab603ef8b77
md"""
The Stan model `stan11_12` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
	vector[N] log_days;
	vector[N] monastery;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1);
	b ~ normal(0, 1);
	y ~ poisson_log(log_days + a + b * monastery);
}
```

The exposure `log_days` is an offset: added to the linear model, without a parameter.
"""

# ╔═╡ 5626db12-be69-5768-8839-be4b7afb6ff5
begin
	struct M11_12
		y::Vector{Int}
		log_days::Vector{Float64}
		monastery::Vector{Float64}
	end

	(m::M11_12)(θ) = logpdf(Normal(0, 1), θ.a) + logpdf(Normal(0, 1), θ.b) +
		sum(poisson_log_lpmf(m.y[i], m.log_days[i] + θ.a + θ.b * m.monastery[i]) for i in eachindex(m.y))

	data11_12 = (N = nrow(manuscripts), y = manuscripts.y,
		log_days = log.(manuscripts.days), monastery = manuscripts.monastery)
	m11_12 = M11_12(data11_12.y, data11_12.log_days, data11_12.monastery)
	t11_12 = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 1749f732-33d9-50f7-b249-6ea68142519f
q11_12 = dhmc_quap(m11_12, t11_12; init = (a = 0.0, b = 0.0))

# ╔═╡ b009d6e9-ad05-58c9-bd41-9f69e402417c
md" #### Julia code snippet 11.54"

# ╔═╡ f5544596-210d-5693-a819-8cc90d4ec626
let
	post = posterior_df(q11_12; rng = Xoshiro(1154))
	model_summary(DataFrame(lambda_old = exp.(post.a), lambda_new = exp.(post.a .+ post.b)),
		[:lambda_old, :lambda_new])
end

# ╔═╡ 3f94907e-c8ba-5027-b9c8-12976c1bfec2
md" The data were simulated with rates of 1.5 and 0.5 per day."

# ╔═╡ 579756e9-3930-5099-8cd0-794a97a247f8
md" ## 11.3 - Multinomial and categorical models."

# ╔═╡ 318c556f-3158-5302-a043-ff1b24634dfa
md" ### 11.3.1 - Predictors matched to outcomes."

# ╔═╡ a0e951e0-bf2f-5d40-a1b8-5cd709c1a57d
md" #### Julia code snippet 11.55"

# ╔═╡ 2ffd4cfb-19d1-5a0d-8db6-4310673a1a50
md" `softmax` comes with StatisticalRethinking.jl (from StatsFuns.jl)."

# ╔═╡ f1280d36-19b3-5662-9eda-7dba0171b435
begin
	income = [1, 2, 5]						# Expected income of each career
	# The careers of R's 11.55 (set.seed(34302)), so the estimates can be compared with the book;
	# in Julia: career = rand(Distributions.Categorical(softmax(0.5 .* income)), 500)
	career = parse.(Int, collect(
		"3333333333133333113131333333333132213333333313322233323313233323323223233333332322333333113333311323" *
		"3331332323333333323331113333323333123333333323233313123333323333333332133313313323333333321333233333" *
		"3322323333332331333333333333333233323323123333333232232333333332333333333233133312332113331333322332" *
		"3333331313113323323333233331323323333233333333333333332323333333323333333333333333323333323323323331" *
		"2333333332333333233333321333331323333311312133332333323323321123232233333333333123133323322313333333"))
	counts(career, 1:3)
end

# ╔═╡ 22312d1d-5d89-5bf6-90d3-be8ca72e7497
md" #### Julia code snippet 11.56"

# ╔═╡ 4f3b3f78-b141-520f-819d-81e431f48bae
md"""
The Stan model `stan11_13` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;							// Number of individuals
	int<lower=1> K;							// Number of possible careers
	array[N] int<lower=1, upper=K> career;	// Outcome
	vector[K] career_income;
}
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

# ╔═╡ e627bd8f-6129-52ef-87ed-6c928a87a74a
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

	m11_13 = M11_13(counts(career, 1:3), income)
	t11_13 = as((a = as(Vector, 2), b = asℝ₊))
end;

# ╔═╡ f71fe49b-0225-57d2-a3be-56aab9907fde
md" #### Julia code snippet 11.57"

# ╔═╡ b35957a3-9b24-50d6-9389-3b59eccc0cc8
md" The CmdStan notebook samples this model with `delta = 0.99`. DynamicHMC's equivalent is the target acceptance rate `δ` of the step size adaptation."

# ╔═╡ 7b1948d0-304c-55a8-aa1f-222fda61c8b9
begin
	warmup11_13 = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99))
	r11_13 = dhmc_sample(m11_13, t11_13; rng = Xoshiro(1113), warmup_stages = warmup11_13)
end;

# ╔═╡ 6fd8343e-b822-5534-9746-4bfd6be2ffeb
md" The income of each career is the same for everyone, so `a` and `b` are hard to tell apart and `b` is pushed against its lower bound of 0. A larger `δ` helps the sampler."

# ╔═╡ 3ecf810b-c70d-5d30-a037-3afd710f6cb1
dhmc_summary(r11_13)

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

# ╔═╡ 80d3ee70-edf3-5950-a340-9efa5a570b0b
md" ### 11.3.2 - Predictors matched to observations."

# ╔═╡ 975f40e7-3d08-535b-bb2b-934744ab27c8
md" #### Julia code snippet 11.59"

# ╔═╡ d6c68a74-3c40-5e41-bb01-f672208c5025
begin
	Random.seed!(1159)
	family_income = rand(500)
	b_career = [-2, 0, 2]					# A coefficient for each type of event
	career2 = [rand(Distributions.Categorical(softmax(0.5 .* (1:3) .+ b_career .* fi))) for fi in family_income]
	counts(career2, 1:3)
end

# ╔═╡ 0d1e5203-3dc2-5105-a0ec-bb385fc65ea8
md"""
The Stan model `stan11_14` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;							// Number of observations
	int<lower=1> K;							// Number of outcome values
	array[N] int<lower=1, upper=K> career;	// Outcome
	vector[N] family_income;
}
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

# ╔═╡ 27fd2c85-a4e7-5323-8a67-01d65957a329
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

	m11_14 = M11_14(career2, family_income)
	t11_14 = as((a = as(Vector, 2), b = as(Vector, 2)))
end;

# ╔═╡ 82cbf4db-5933-50c5-9d43-43b3d22de9a1
r11_14 = dhmc_sample(m11_14, t11_14; rng = Xoshiro(1114));

# ╔═╡ 9f7b769e-0a27-560a-b6a9-983b58b5a260
dhmc_summary(r11_14)

# ╔═╡ 2f7eaabe-972b-522f-bff5-19b6bc976266
md" Relative to the pivot (event 3), the data were simulated with `a` = -1, -0.5 and `b` = -4, -2. The priors pull the estimates of `b` towards 0."

# ╔═╡ 1b1e81bb-8a0d-53fb-81dd-57c5896e4302
md" ### 11.3.3 - Multinomial in disguise as Poisson."

# ╔═╡ be559b4c-c4a1-5911-b735-0375d7eda7e2
md" #### Julia code snippets 11.60 and 11.61"

# ╔═╡ 1baa1e55-12d9-5881-9f7a-387b0698e457
md"""
The Stan model `stan11_binom` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
}
parameters {
	real a;
}
model {
	a ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a);
}
```
"""

# ╔═╡ 67ad4e75-bce5-5170-b2b8-47e855be317c
begin
	struct MBinom
		admit::Vector{Int}
		applications::Vector{Int}
	end

	(m::MBinom)(θ) = logpdf(Normal(0, 1.5), θ.a) +
		sum(binomial_logit_lpmf(m.admit[i], m.applications[i], θ.a) for i in eachindex(m.admit))

	m_binom = MBinom(ucb.admit, ucb.applications)
	t_binom = as((a = asℝ,))
end;

# ╔═╡ f2dfce5c-ed46-51aa-9bd1-a6f6168a882b
md"""
The Stan model `stan11_pois` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=0> rej;				// reject is a reserved word in Stan
}
parameters {
	real a1;
	real a2;
}
model {
	a1 ~ normal(0, 1.5);
	a2 ~ normal(0, 1.5);
	admit ~ poisson_log(a1);
	rej ~ poisson_log(a2);
}
```
"""

# ╔═╡ ff523f39-eff5-5567-b26a-d252ea28f4a1
begin
	struct MPois
		admit::Vector{Int}
		rej::Vector{Int}
	end

	(m::MPois)(θ) = logpdf(Normal(0, 1.5), θ.a1) + logpdf(Normal(0, 1.5), θ.a2) +
		sum(k -> poisson_log_lpmf(k, θ.a1), m.admit) + sum(k -> poisson_log_lpmf(k, θ.a2), m.rej)

	data_pois = (N = nrow(ucb), admit = ucb.admit, rej = ucb.reject)
	m_pois = MPois(data_pois.admit, data_pois.rej)
	t_pois = as((a1 = asℝ, a2 = asℝ))
end;

# ╔═╡ 4def2f03-07b9-58d6-8647-6f2f16f6da27
begin
	q_binom = dhmc_quap(m_binom, t_binom; init = (a = 0.0,))
	r_pois = dhmc_sample(m_pois, t_pois; rng = Xoshiro(1161))
	post_pois = posterior_df(r_pois)
end;

# ╔═╡ 0ff04444-5c27-5842-8aa4-3ed8d86b9cb4
md" #### Julia code snippet 11.62"

# ╔═╡ 8b0f8ef0-814e-5286-8a98-51cc32860f74
logistic(q_binom.mode[1])

# ╔═╡ 13670ceb-f48c-5ce1-a8a4-4c5b31683ce9
md" R: 0.388."

# ╔═╡ 0da0b353-dc9e-54b4-bc18-8c859dfd398f
md" #### Julia code snippet 11.63"

# ╔═╡ 9982ca1c-a767-5848-81e7-bc99ef0c6b23
let
	a1, a2 = mean(post_pois.a1), mean(post_pois.a2)
	exp(a1) / (exp(a1) + exp(a2))
end

# ╔═╡ 846d5ca2-41c8-531d-b292-d1dfa0840d83
md" R: 0.388."

# ╔═╡ ec974bd6-7271-5547-835e-1dbd76d442b0
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook against the DynamicHMC results. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 3d3812bf-7268-4d8b-8e19-8f990d4adb90
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ a1a5f1a6-bf0c-4e3a-a8e3-865cf1894668
if compare_stan
	using CmdStan
end

# ╔═╡ a5e17498-73eb-5f1d-8fb1-5b328f723070
stan11_1 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	real<lower=0> sd_a;
}
parameters {
	real a;
}
model {
	a ~ normal(0, sd_a);
	pulled_left ~ bernoulli_logit(a);
}
";

# ╔═╡ c3020d88-6203-55f3-a15c-4d1cf9cd8c7e
stan11_3 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=4> treatment;
	real<lower=0> sd_b;
}
parameters {
	real a;
	vector[4] b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, sd_b);
	pulled_left ~ bernoulli_logit(a + b[treatment]);
}
";

# ╔═╡ d23b13fe-ea73-53f9-b437-8a46b073744e
stan11_4 = "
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
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] | a[actor[i]] + b[treatment[i]]);
}
";

# ╔═╡ a4e01fe1-e330-5a8f-b6b0-4e780d68f651
stan11_5 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=2> side;
	array[N] int<lower=1, upper=2> cond;
}
parameters {
	vector[7] a;
	vector[2] bs;
	vector[2] bc;
}
model {
	a ~ normal(0, 1.5);
	bs ~ normal(0, 0.5);
	bc ~ normal(0, 0.5);
	pulled_left ~ bernoulli_logit(a[actor] + bs[side] + bc[cond]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] |
			a[actor[i]] + bs[side[i]] + bc[cond[i]]);
}
";

# ╔═╡ a192711a-da6b-58b6-8095-95061bfc84d6
stan11_6 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> left_pulls;
	array[N] int<lower=1> n;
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
	left_pulls ~ binomial_logit(n, a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = binomial_logit_lpmf(left_pulls[i] | n[i],
			a[actor[i]] + b[treatment[i]]);
}
";

# ╔═╡ 878026df-38e8-5d97-8184-6b3d3696ee9d
stan11_7 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
}
parameters {
	vector[2] a;
}
model {
	a ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a[gid]);
}
";

# ╔═╡ 197a3557-3cd0-513f-9d6b-d42914253638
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
";

# ╔═╡ 1aa1ab4f-b1ce-599c-80eb-782bfa425fcf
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
";

# ╔═╡ 7dac05d9-245b-5388-9695-e0fb626d14dc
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
";

# ╔═╡ 60c3a80b-dea0-54cd-b3af-7d0822f1fbc1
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
";

# ╔═╡ 673d7330-1e80-59f9-91a9-c86de50f1993
stan11_12 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
	vector[N] log_days;
	vector[N] monastery;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1);
	b ~ normal(0, 1);
	y ~ poisson_log(log_days + a + b * monastery);
}
";

# ╔═╡ a2cdb20a-2288-5637-9c7c-1c88df3486d0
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
";

# ╔═╡ fe807342-d29e-5c26-821b-9c31b50ba370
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
";

# ╔═╡ 18f3a5eb-ae8e-5836-96dd-0c18fc8c7ac7
stan11_binom = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
}
parameters {
	real a;
}
model {
	a ~ normal(0, 1.5);
	admit ~ binomial_logit(applications, a);
}
";

# ╔═╡ 6eb1ca3e-1e98-53dd-93c8-3e64aae560bc
stan11_pois = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=0> rej;
}
parameters {
	real a1;
	real a2;
}
model {
	a1 ~ normal(0, 1.5);
	a2 ~ normal(0, 1.5);
	admit ~ poisson_log(a1);
	rej ~ poisson_log(a2);
}
";

# ╔═╡ b0a3188d-79fb-5a1d-b129-9e0dbe096af5
md" The models sampled with NUTS: `(name, Stan program, data, DynamicHMC draws, extra arguments for Stan)`."

# ╔═╡ dbea0fcf-c0d0-5701-8736-43670c42cbc8
if compare_stan
	stan_models = [
		("m11.4", stan11_4, data11_4, post11_4, (seed = 1,)),
		("m11.5", stan11_5, data11_5, post11_5, (seed = 1,)),
		("m11.6", stan11_6, data11_6, post11_6, (seed = 1,)),
		("m11.7", stan11_7, data11_7, post11_7, (seed = 1,)),
		("m11.8", stan11_8, data11_8, post11_8,
			(method = Sample(num_warmup = 2000, num_samples = 2000), seed = 1)),
		("m11.9", stan11_9, data11_9, posterior_df(r11_9), (seed = 1,)),
		("m11.10", stan11_10, data11_9, post11_10, (seed = 1,)),
		("m11.11", stan11_11, data11_9, post11_11, (seed = 1,)),
		("m11.13", stan11_13, (N = length(career), K = 3, career, career_income = income),
			posterior_df(r11_13), (method = Sample(delta = 0.99), seed = 1)),
		("m11.14", stan11_14, (N = length(career2), K = 3, career = career2, family_income),
			posterior_df(r11_14), (seed = 1,)),
		("m11.pois", stan11_pois, data_pois, post_pois, (seed = 1,)),
	]
end;

# ╔═╡ 339eeb8d-4e60-5e7a-888d-6b8c9bbac53c
if compare_stan
	stan_results = [compare_with_stan(name, prog, data, post; kwargs...)
		for (name, prog, data, post, kwargs) in stan_models]
end;

# ╔═╡ 7a556e43-78af-51db-94cf-de7bc7503458
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ a15844d5-9f31-5313-92f0-ae5c8f5c8f62
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 62206058-6ec3-5477-ba7c-124607abd6b8
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ 1b154289-1532-55bf-b631-07292c0af3c9
md" The PSIS comparison of the three Poisson models with Stan's draws (with the DynamicHMC draws above):"

# ╔═╡ b0528e73-d36d-5ce3-9c99-7d320e431df1
if compare_stan
	let
		fit(name) = stan_results[findfirst(r -> r.timing.model == name, stan_results)].fit
		compare_models("m11.9" => fit("m11.9"), "m11.10" => fit("m11.10"), "m11.11" => fit("m11.11");
			criterion = :PSIS)
	end
end

# ╔═╡ d5fe28e5-b39d-541d-ba22-abcaff2ed5fa
md" The models fitted with `quap()`: the `dhmc_quap` modes against CmdStan.jl's `quap` modes."

# ╔═╡ a0127e42-a979-5735-8818-e6626af067ad
if compare_stan
	quap_models = [
		("m11.1", stan11_1, (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left, sd_a = 10),
			q11_1, (a = 0.0,)),
		("m11.2", stan11_3, data11_2, q11_2, (a = 0.0, b = zeros(4))),
		("m11.3", stan11_3, merge(data11_2, (sd_b = 0.5,)), q11_3, (a = 0.0, b = zeros(4))),
		("m11.12", stan11_12, data11_12, q11_12, (a = 0.0, b = 0.0)),
		("m11.binom", stan11_binom, data11_7, q_binom, (a = 0.0,)),
	]
end;

# ╔═╡ b35d814d-468a-5d22-9ff5-f97149719bf1
if compare_stan
	quap_comparison = mapreduce(vcat, quap_models) do (name, prog, data, q, init)
		qs = quap(StanModel(replace(name, r"[^A-Za-z0-9]" => "_") * "q", prog); data, init, seed = 1)
		DataFrame(model = name, parameter = q.names, mode_dhmc_quap = q.mode,
			mode_stan_quap = [qs.mode[findfirst(==(p), qs.names)] for p in q.names])
	end
end

# ╔═╡ d6519d06-deb6-5e68-b833-b031b2c5de1a
md" The largest difference between the `dhmc_quap` and the Stan `quap` modes:"

# ╔═╡ c5b91f8b-27a8-56cd-a8e0-42299fdd754e
if compare_stan
	maximum(abs, quap_comparison.mode_dhmc_quap - quap_comparison.mode_stan_quap)
end

# ╔═╡ a69a5385-beed-5bf2-9648-c5d647087a7a
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 96e4e098-0a36-5d07-83bc-dcfbdf9b3a23
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═9c185490-c43e-5021-82f8-fb3f0cb01d77
# ╠═e7506c9d-07af-5d5c-9a9b-3b4c47893e29
# ╠═d834fc3e-8762-5400-ad10-3fba38082fda
# ╟─eae0b2e0-3b77-5010-91f6-1449da3c23ec
# ╟─d3319bcb-35df-5f88-a1da-ed4fac312de0
# ╠═a37e7df4-c99d-5af7-bed5-2d0d3873155b
# ╟─347c71bb-c49a-5ea4-9b05-d4f17e5bf272
# ╟─a14880f4-12f9-5a36-84e4-af37cb675a2c
# ╠═93c281f5-f9c4-5034-b61b-26f3738f1667
# ╟─254a603d-9bfc-50f6-8d58-f5a8c73f7a74
# ╠═8c49c40e-5373-50aa-a232-da8b88919d90
# ╟─6baa8883-025d-5b87-b0ac-6b2b7f72a9c9
# ╟─a189e3cf-b100-5070-aec2-cbed74bc5c3e
# ╟─5b4735a8-d972-5601-a659-650760a00f9a
# ╟─e2660bb8-4d10-5337-8e28-b437e91a27ac
# ╠═e35da204-2930-5c15-b16a-14a4d47261af
# ╟─f2b6b0f4-b72b-5a26-b068-cda467ea6c45
# ╠═3ae7134c-0b76-5271-9939-22ddb9ef5faf
# ╟─07e744fa-c016-5c6a-a5cd-0f776facdedb
# ╟─7d1e15fd-9266-571c-81d5-cb5d3ce2fce5
# ╠═19f7b351-951b-5a17-ad31-187ea0bb31eb
# ╠═9a7a6221-acf2-5bac-a72a-7b1c2f8860c2
# ╟─0e2ad358-8ef1-581d-a17a-3903a7196b7b
# ╠═bf4464ae-c6f8-5c98-a3d0-49be6666ea28
# ╟─0e08839c-f88e-59cc-b7f7-a3fecbfec519
# ╟─256bec42-2752-5b37-adde-4318704c2fcc
# ╟─cc32968d-042e-5fca-90e2-2575137232d6
# ╠═a59f53be-44c8-5ee0-b8db-2ccb0343e771
# ╠═f4d3f807-189e-542c-b3f8-cdd6777b8ba3
# ╠═dd143faf-9b02-5c8f-91b8-54c2f0c2146f
# ╟─b6f0baa2-bbf9-5d12-b99c-ad666340cbeb
# ╠═065db5d4-5f0b-5b89-9aaa-577d6cd1eeba
# ╠═0a4e5562-7ec8-519e-9c85-0ebfa4936953
# ╟─6e708ae7-c4f3-53b3-be8f-750d9c66aea5
# ╠═1e137e44-a245-5222-bd1c-888498deabaf
# ╠═6c300598-a3bd-55b7-adf7-6b5841702683
# ╟─e9baa814-11ce-5d21-a20b-9740d9b3c0c0
# ╟─dc650896-d560-5455-a2d9-3d292dd3669b
# ╠═b88d2ad4-db4d-598d-ba91-53f8c6ca7554
# ╟─7b93007a-11f5-5faa-87ba-49590ede588d
# ╟─ba5b7102-de6e-59f8-a46a-8f621bbf8bf4
# ╠═13c1a991-5916-545b-ad0e-0100f1cae435
# ╠═3a4e668c-46d9-575c-817f-e723acea81bc
# ╠═9b262877-a185-5130-87c4-32188405dd70
# ╟─45659bc9-67e8-59d6-99f3-f203751c520d
# ╟─f908e892-d84f-5d19-a7f4-bb51d0588a25
# ╠═0e1c2987-946f-5cb6-963a-31d75406ea72
# ╠═eca0713e-add6-575e-9d38-490edbdb7924
# ╟─2f633275-f267-5c36-9cb4-e27385df1b6e
# ╠═d194813f-1921-5400-8b1e-f1830c7e2080
# ╟─9d77a5b3-8705-5744-b7ed-1c04cf94e817
# ╠═34fb16ff-37af-5988-ac62-f3920c0a4d4b
# ╠═a96bf9c4-e4d5-5fc5-8fdb-1227aaa9af5d
# ╟─ff2911f3-7ba8-53b5-a5bf-ee749fb5e1ed
# ╟─c7ffd7a0-a2f5-5362-81a5-c80618fc797a
# ╠═15be0d39-ed0e-58ab-be81-9b0049865a07
# ╠═38e463ab-3449-5afd-be82-cf2653808a04
# ╟─7d530165-3f1c-5086-9a11-8fd6690b9c8b
# ╟─9f59e7ae-4c74-55b4-89d1-54ed720be550
# ╠═db12f769-e357-5eff-b077-4fff4435368c
# ╠═06de35de-3bb2-5474-8f60-6a2a149363f1
# ╠═95e11cdf-2371-5db3-b55b-9dba1a0da67a
# ╟─a0c4dfe5-fd19-535d-ba7d-300308aac85f
# ╟─4220de38-57be-5300-81ca-9174a6fe948a
# ╟─e8f635bd-66c2-590b-b7ca-5bc4e446a270
# ╠═904f6415-8bcb-5f0b-86f3-84cfb01301ce
# ╟─42647d49-ea87-595b-8a4e-f9a2e7484c1b
# ╠═ee48f5f8-fde8-5950-ac5f-5248b01d52df
# ╠═1307a37c-1b90-5864-b766-903f47df055a
# ╟─34e2bc5a-da89-586f-aded-ce2482ef85cb
# ╠═5524c3fe-a788-5f86-925d-b18b967fc424
# ╟─b9afd894-7f97-5d6c-a308-f189450a8f2a
# ╟─64ac58ed-2315-5eb1-ac81-4436543c64a8
# ╟─ea54e67d-c2b9-5111-8845-788f87ac7dc7
# ╠═d4844e4a-081c-511e-983f-dcaf746e35be
# ╟─69f31392-de0a-5c40-9ad2-2348ba0ebcb1
# ╟─ce6bd6a5-3949-5266-b438-81dd677d34f5
# ╟─77a5463e-c6b4-5b0c-b4e7-14e936b1521d
# ╟─24653320-e461-5f77-8aeb-5a227601c49c
# ╠═f2254cba-11d6-5769-bed3-40f4c6b665b2
# ╟─a1ca764f-95a6-53d9-852c-430fadec6200
# ╟─c047dbc3-ff7b-5620-a15c-132b29e30b4f
# ╟─b1085988-7dac-5424-a400-979bef2eab4f
# ╠═aef01d5c-334b-57c2-82df-ae91263889e2
# ╟─3be27ede-22c1-5a9b-9acf-a0ef51aafe6a
# ╟─ea50d0de-2569-5db2-87fc-adb4b5d76bc5
# ╠═18c13df8-0fab-5f61-aa4b-212a91c32b1c
# ╠═186d20b6-5fbe-55ec-b0d6-725f974ee17b
# ╟─4e675aea-37a9-5f2c-a1bf-f33f2d3c3954
# ╠═7ead9ee8-a9d0-52ba-97d3-2b7f3734169b
# ╟─080eb243-c885-53f3-8953-af92a6f04de7
# ╟─eb9fb223-3d14-5559-99c4-d2fae6629a8d
# ╠═6eca9311-cfbc-5c0c-843c-a004dd4a75c5
# ╠═8b2348be-f952-51d9-a92b-e79ffd8f477a
# ╟─8df89f51-0d67-5108-8c82-bac93a36ea88
# ╟─0df22d91-21ec-5962-8ecf-be1f2088f3ba
# ╠═e4eb9a5d-a51c-5dfb-92a3-e2ae10ef8391
# ╟─ed0ea301-3ef2-5f2a-b331-3f419dab3d36
# ╟─aa522a28-f0a9-54ce-aaec-d84db663589e
# ╠═087092c8-62c3-54a0-9e70-1e2d217af2d6
# ╟─85810ce7-81ea-54a1-954e-6f1332bfd202
# ╠═d12a0700-f56f-5088-8803-28214f89b21b
# ╠═5d50a1eb-d7f8-5f75-b9c0-b3fe1ff17782
# ╠═4259acaa-97f9-5437-9f5b-8d4a314cb0d7
# ╟─51657499-7c9d-5318-a2e5-d87291072e34
# ╟─36a001ba-c099-528d-b4a3-50806e11bd42
# ╠═cdc4884f-4283-5199-af83-5cc1173c4a76
# ╠═4b9ecbad-4862-53e0-a21b-1b19b4088d42
# ╠═7dc650cf-e667-5155-836e-a86b8a9c7b78
# ╟─deb20775-f39f-5a55-a4ee-a5ba2ec3333c
# ╟─2f3343d6-1387-5e56-90ed-9fefac04edda
# ╠═d4ad95b0-b362-513d-8536-a6735891fc7d
# ╠═e842d3bb-85a8-5cf1-85c8-df372d4f3c1b
# ╟─1a2f14eb-1ac7-5aec-980f-30b31d366452
# ╟─16710d6f-5178-52b0-806a-37693c1d8940
# ╠═2cfd52ad-96c2-59b0-87b9-3a5093566282
# ╟─7c795f6a-7503-595d-b993-bf00306fd402
# ╠═9c3a7ca6-e00a-5a10-84ca-94d424518f17
# ╠═d83e7ad1-1f04-5177-aa31-d9084bf7c4d1
# ╠═4e7206a6-ba84-5d43-afa8-04e4bde8d7fd
# ╟─6f6ac8ee-a097-58a3-84b5-116f4cfd20fc
# ╟─e2f03dee-c44b-59bd-a496-3d2d1ad9af54
# ╠═fa1ca2e1-d628-569f-8083-c4c67ae8bbdb
# ╠═233d2fed-2d5f-5135-8e07-8ab77411e9ae
# ╟─51d17c29-bc4b-5874-9f54-cb0a3f5b819e
# ╠═d8fc8d25-04e9-5892-9a4c-e072eca8e259
# ╟─e1f8ae3a-f424-55da-ba65-dfc1f1d97075
# ╟─7f9de0f5-e385-536e-98d1-d5b57f84b9e8
# ╠═8dd6f8f0-0d19-5aaa-bfba-b3ed6cf8ea06
# ╟─3ff2fee3-5469-57eb-a844-f9e4b5b82685
# ╟─fbc44d66-7cc9-5dd8-ada1-8058e96847c9
# ╠═2efdc587-dc2f-537b-980b-fd330b525a3d
# ╟─fcd26967-4d6f-5fd6-add0-04a6e7816420
# ╟─9538323d-0dbb-5a65-8f69-892cb8b3e58c
# ╟─ba7bc92c-4c39-58fd-8bb1-2e3c8b5a8f7a
# ╠═5928105f-521d-5e47-8996-d4b52d319713
# ╟─0cdff04d-a655-5384-8cac-a59fc5419853
# ╠═415aae29-e686-57a6-b961-bdb5cd86c69a
# ╟─afc09c7f-dcad-55ab-96f6-170812654f84
# ╠═a9396eea-afc8-54ca-9c6f-81265fb1c657
# ╟─e1b5ff6c-ce9f-57b2-aa21-842a48da8df9
# ╠═ac7f7cf8-0d04-57a5-abaf-f270686c96e3
# ╠═7506b9fc-3f59-5453-946b-9a4055aab1ed
# ╟─02a986fd-579f-5cd8-82ff-f64ab004ce58
# ╟─3480ff01-72b1-53d8-b3d4-7d1df78e54ff
# ╠═ad85033c-8169-536d-adbf-cc40e979ca99
# ╟─2a79c72c-4313-5941-a047-df1459b53de3
# ╠═5afb2994-e52c-58c4-9b74-9ccc83d16ba1
# ╠═a5f663c7-1504-5f1b-8e8b-97873f4a4213
# ╠═abc6610d-a6a5-5076-9159-b1bd85f1fcb7
# ╟─5b8db337-1935-5e52-8819-1e769d6b3722
# ╟─98f8e799-9fbb-5c10-ac86-186760b320ad
# ╠═d1558b11-2908-55c4-b223-259e53fcd2ad
# ╟─baad4c2b-6e04-56fe-99f7-fcc75498cb76
# ╟─bab33d29-7e77-558e-afa6-a4bf0017e9c0
# ╠═9e285866-e762-5dc4-8cab-221884773e95
# ╠═247a22de-2242-5faa-9ba1-9393270c6158
# ╠═64d379af-084b-58ad-8d0d-5aa25268d550
# ╠═b432626b-4474-55ac-b7cf-3fc11a09d011
# ╠═823e451d-c1e7-5099-a26b-c037bc89b276
# ╟─710fae5e-c085-5e77-8c14-4785bc2f1f82
# ╟─e5598efe-1726-58b0-a75e-5a046e51390b
# ╟─d9eb7c34-b2d5-514c-81aa-78dc3467bd65
# ╠═002b1d47-fdc1-5d9a-8d4b-77c8d0b2badd
# ╠═6ca36efc-c372-5078-831f-21dcb92a1f37
# ╠═da4d0158-8376-59ff-b842-2b9ddb5ab6d2
# ╟─110cef7a-2076-5e38-933c-41d666a4d8e2
# ╠═17f3c5c6-ded9-5827-9243-84b304ecebf1
# ╠═3fbb9a2b-c16c-5491-bdec-8078a449cd2c
# ╠═dee830cd-3b8a-5112-807f-609de29772ec
# ╟─fa22328a-378c-570d-b2a8-c26b7b2e38d2
# ╟─caf57bf6-0819-53c4-85dc-1408895a5fb4
# ╟─b8106b61-afaa-5a2a-8f18-529dd0f8f909
# ╠═3d673f64-cac2-528a-8331-a2b808a84389
# ╟─25c37c8f-3ccd-5440-a7a3-52d91737d933
# ╟─4f6d3451-e232-555f-8cfd-6ab603ef8b77
# ╠═5626db12-be69-5768-8839-be4b7afb6ff5
# ╠═1749f732-33d9-50f7-b249-6ea68142519f
# ╟─b009d6e9-ad05-58c9-bd41-9f69e402417c
# ╠═f5544596-210d-5693-a819-8cc90d4ec626
# ╟─3f94907e-c8ba-5027-b9c8-12976c1bfec2
# ╟─579756e9-3930-5099-8cd0-794a97a247f8
# ╟─318c556f-3158-5302-a043-ff1b24634dfa
# ╟─a0e951e0-bf2f-5d40-a1b8-5cd709c1a57d
# ╟─2ffd4cfb-19d1-5a0d-8db6-4310673a1a50
# ╠═f1280d36-19b3-5662-9eda-7dba0171b435
# ╟─22312d1d-5d89-5bf6-90d3-be8ca72e7497
# ╟─4f3b3f78-b141-520f-819d-81e431f48bae
# ╠═e627bd8f-6129-52ef-87ed-6c928a87a74a
# ╟─f71fe49b-0225-57d2-a3be-56aab9907fde
# ╟─b35957a3-9b24-50d6-9389-3b59eccc0cc8
# ╠═7b1948d0-304c-55a8-aa1f-222fda61c8b9
# ╟─6fd8343e-b822-5534-9746-4bfd6be2ffeb
# ╠═3ecf810b-c70d-5d30-a037-3afd710f6cb1
# ╠═1e216abf-c8bd-5328-af6e-971ca1b29a44
# ╟─a4a6fc7c-8470-5be5-b691-1b696701c268
# ╟─584b96d7-11a4-5a55-bb7f-2b07bb5d58b9
# ╠═e6055e21-7b91-5690-aae3-dd0006d7443a
# ╟─80d3ee70-edf3-5950-a340-9efa5a570b0b
# ╟─975f40e7-3d08-535b-bb2b-934744ab27c8
# ╠═d6c68a74-3c40-5e41-bb01-f672208c5025
# ╟─0d1e5203-3dc2-5105-a0ec-bb385fc65ea8
# ╠═27fd2c85-a4e7-5323-8a67-01d65957a329
# ╠═82cbf4db-5933-50c5-9d43-43b3d22de9a1
# ╠═9f7b769e-0a27-560a-b6a9-983b58b5a260
# ╟─2f7eaabe-972b-522f-bff5-19b6bc976266
# ╟─1b1e81bb-8a0d-53fb-81dd-57c5896e4302
# ╟─be559b4c-c4a1-5911-b735-0375d7eda7e2
# ╟─1baa1e55-12d9-5881-9f7a-387b0698e457
# ╠═67ad4e75-bce5-5170-b2b8-47e855be317c
# ╟─f2dfce5c-ed46-51aa-9bd1-a6f6168a882b
# ╠═ff523f39-eff5-5567-b26a-d252ea28f4a1
# ╠═4def2f03-07b9-58d6-8647-6f2f16f6da27
# ╟─0ff04444-5c27-5842-8aa4-3ed8d86b9cb4
# ╠═8b0f8ef0-814e-5286-8a98-51cc32860f74
# ╟─13670ceb-f48c-5ce1-a8a4-4c5b31683ce9
# ╟─0da0b353-dc9e-54b4-bc18-8c859dfd398f
# ╠═9982ca1c-a767-5848-81e7-bc99ef0c6b23
# ╟─846d5ca2-41c8-531d-b292-d1dfa0840d83
# ╟─ec974bd6-7271-5547-835e-1dbd76d442b0
# ╠═3d3812bf-7268-4d8b-8e19-8f990d4adb90
# ╠═a1a5f1a6-bf0c-4e3a-a8e3-865cf1894668
# ╠═a5e17498-73eb-5f1d-8fb1-5b328f723070
# ╠═c3020d88-6203-55f3-a15c-4d1cf9cd8c7e
# ╠═d23b13fe-ea73-53f9-b437-8a46b073744e
# ╠═a4e01fe1-e330-5a8f-b6b0-4e780d68f651
# ╠═a192711a-da6b-58b6-8095-95061bfc84d6
# ╠═878026df-38e8-5d97-8184-6b3d3696ee9d
# ╠═197a3557-3cd0-513f-9d6b-d42914253638
# ╠═1aa1ab4f-b1ce-599c-80eb-782bfa425fcf
# ╠═7dac05d9-245b-5388-9695-e0fb626d14dc
# ╠═60c3a80b-dea0-54cd-b3af-7d0822f1fbc1
# ╠═673d7330-1e80-59f9-91a9-c86de50f1993
# ╠═a2cdb20a-2288-5637-9c7c-1c88df3486d0
# ╠═fe807342-d29e-5c26-821b-9c31b50ba370
# ╠═18f3a5eb-ae8e-5836-96dd-0c18fc8c7ac7
# ╠═6eb1ca3e-1e98-53dd-93c8-3e64aae560bc
# ╟─b0a3188d-79fb-5a1d-b129-9e0dbe096af5
# ╠═dbea0fcf-c0d0-5701-8736-43670c42cbc8
# ╠═339eeb8d-4e60-5e7a-888d-6b8c9bbac53c
# ╠═7a556e43-78af-51db-94cf-de7bc7503458
# ╟─a15844d5-9f31-5313-92f0-ae5c8f5c8f62
# ╠═62206058-6ec3-5477-ba7c-124607abd6b8
# ╟─1b154289-1532-55bf-b631-07292c0af3c9
# ╠═b0528e73-d36d-5ce3-9c99-7d320e431df1
# ╟─d5fe28e5-b39d-541d-ba22-abcaff2ed5fa
# ╠═a0127e42-a979-5735-8818-e6626af067ad
# ╠═b35d814d-468a-5d22-9ff5-f97149719bf1
# ╟─d6519d06-deb6-5e68-b833-b031b2c5de1a
# ╠═c5b91f8b-27a8-56cd-a8e0-42299fdd754e
# ╟─a69a5385-beed-5bf2-9648-c5d647087a7a
# ╠═96e4e098-0a36-5d07-83bc-dcfbdf9b3a23
