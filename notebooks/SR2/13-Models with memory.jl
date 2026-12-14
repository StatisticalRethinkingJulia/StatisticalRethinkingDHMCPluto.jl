### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ f2570752-9ab9-5078-b31f-7ce919023ca9
using Pkg

# ╔═╡ 42aa0f61-5739-5d88-92b4-ab042c74efab
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 2dd42d98-3a59-5bfd-a038-2259be7ad7c5
begin
	# Graphics related
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, support functions and data
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ f96bad5b-113c-54ba-a36e-c25b5677bb58
md" ## 13 - Models with memory (DynamicHMC)."

# ╔═╡ 9ffceba9-6e19-5b89-b0b8-e9b91e772e1a
md" ##### Set page layout for notebook."

# ╔═╡ a14b0d6f-6d9a-54d3-a5bc-ee41a3d1dc62
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ e1ed3c06-89ad-5a77-aa69-3f49d023d280
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with DynamicHMC's NUTS (`dhmc_sample`). Each Stan model of the CmdStan notebook is shown, followed by its DynamicHMC model. At the end all models are fitted with Stan as well and compared. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ e326b0fc-6af0-533a-b3dd-617877b16779
md" ##### Functions used in several sections."

# ╔═╡ f6408a6f-fe9e-5826-9058-28e581323583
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

# ╔═╡ 91798067-21ef-555b-97e2-8b24d09a84bf
"""
    loglik_terms(m, θ)

The log likelihood of each observation of model `m` at parameters `θ`: the
`log_lik` vector of the Stan program. `pointwise_loglik` evaluates it at every draw.
"""
function loglik_terms end

# ╔═╡ a257464e-61b2-555e-bb7e-b09b1f893966
# The number of divergent transitions
divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
	reduce(vcat, [c.tree_statistics for c in r.chains]))

# ╔═╡ a66271cd-c075-5006-b8ae-821352eacd6a
md" ## 13.1 - Example: Multilevel tadpoles."

# ╔═╡ d78dc640-bb3b-5935-b375-b87974fa2bdf
md" #### Julia code snippet 13.1"

# ╔═╡ 9ef60b34-f198-50cd-a228-dc5c7211987d
reedfrogs = CSV.read(sr_datadir("reedfrogs.csv"), DataFrame)

# ╔═╡ 7f98fcc8-aeb9-563c-b04e-6cb1c0d22039
md" #### Julia code snippet 13.2"

# ╔═╡ 8f3d025e-d369-52c8-a86e-5997f7857e98
# Each row is a tank
data13_1 = (T = nrow(reedfrogs), S = reedfrogs.surv, N = reedfrogs.density);

# ╔═╡ 2ba23228-11da-59d2-862d-1c72e1ab12aa
md"""
The Stan model `stan13_1` of the CmdStan notebook:

```stan
data {
	int<lower=1> T;
	array[T] int<lower=0> S;
	array[T] int<lower=1> N;
}
parameters {
	vector[T] a;
}
model {
	a ~ normal(0, 1.5);
	S ~ binomial_logit(N, a);
}
generated quantities {
	vector[T] log_lik;
	for (t in 1:T)
		log_lik[t] = binomial_logit_lpmf(S[t] | N[t], a[t]);
}
```
"""

# ╔═╡ b434e705-f9d4-50d5-8d85-d37ab4c59298
begin
	struct M13_1
		S::Vector{Int}
		N::Vector{Int}
	end

	loglik_terms(m::M13_1, θ) = [binomial_logit_lpmf(m.S[t], m.N[t], θ.a[t]) for t in eachindex(m.S)]
	(m::M13_1)(θ) = sum(x -> logpdf(Normal(0, 1.5), x), θ.a) + sum(loglik_terms(m, θ))

	m13_1 = M13_1(data13_1.S, data13_1.N)
	t13_1 = as((a = as(Vector, data13_1.T),))
end;

# ╔═╡ 4dd37880-df36-5b3f-b22f-3aedb1b96ab7
r13_1 = dhmc_sample(m13_1, t13_1; rng = Xoshiro(131));

# ╔═╡ baf1bf23-c954-5420-a251-438e89191e35
dhmc_summary(r13_1)

# ╔═╡ 8f4f9225-ed35-5918-b822-5a0a783625c9
md" #### Julia code snippet 13.3"

# ╔═╡ ddfe5107-dfbf-536b-9110-5748bdb4eae0
md"""
The Stan model `stan13_2` of the CmdStan notebook. The adaptive prior `a ~ normal(a_bar, sigma)` is a term of the log density like any other prior:

```stan
data {
	int<lower=1> T;
	array[T] int<lower=0> S;
	array[T] int<lower=1> N;
}
parameters {
	vector[T] a;
	real a_bar;
	real<lower=0> sigma;
}
model {
	a_bar ~ normal(0, 1.5);
	sigma ~ exponential(1);
	a ~ normal(a_bar, sigma);
	S ~ binomial_logit(N, a);
}
generated quantities {
	vector[T] log_lik;
	for (t in 1:T)
		log_lik[t] = binomial_logit_lpmf(S[t] | N[t], a[t]);
}
```
"""

# ╔═╡ f0aabbc1-66e5-5b90-bce8-0d5325bf40cf
begin
	struct M13_2
		S::Vector{Int}
		N::Vector{Int}
	end

	loglik_terms(m::M13_2, θ) = [binomial_logit_lpmf(m.S[t], m.N[t], θ.a[t]) for t in eachindex(m.S)]
	(m::M13_2)(θ) = logpdf(Normal(0, 1.5), θ.a_bar) + logpdf(Exponential(1), θ.sigma) +
		sum(x -> logpdf(Normal(θ.a_bar, θ.sigma), x), θ.a) + sum(loglik_terms(m, θ))

	m13_2 = M13_2(data13_1.S, data13_1.N)
	t13_2 = as((a = as(Vector, data13_1.T), a_bar = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 3f3e7eb9-87a1-5eaa-bac4-810445d3b5e6
r13_2 = dhmc_sample(m13_2, t13_2; rng = Xoshiro(132));

# ╔═╡ c296005f-092e-517f-a5c9-89bd26e03c16
filter(r -> r.parameters in ("a_bar", "sigma"), dhmc_summary(r13_2))

# ╔═╡ c80e357f-de00-5359-9268-2a6c3a33bf3c
md" R (mean, sd): `a_bar` 1.36, 0.26; `sigma` 1.63, 0.22."

# ╔═╡ 3fb9614c-35e3-546d-8b1d-a4e3030e979c
md" #### Julia code snippet 13.4"

# ╔═╡ bf09c0b4-150b-5027-b62b-8a9a5207e213
begin
	ll13_1 = pointwise_loglik(θ -> loglik_terms(m13_1, θ), r13_1)
	ll13_2 = pointwise_loglik(θ -> loglik_terms(m13_2, θ), r13_2)
	compare_models("m13.1" => ll13_1, "m13.2" => ll13_2; criterion = :WAIC)
end

# ╔═╡ 1eec6edd-2328-5dd8-818b-5e7e31a3b101
md" R: WAIC is 201.3 for `m13.2` and 214.0 for `m13.1` (pWAIC 21.4 and 25.2)."

# ╔═╡ 3d6cd34b-79fc-5592-8fbd-94d5898eb1d1
md" The multilevel model has more parameters, but fewer effective parameters: the adaptive prior makes it less flexible."

# ╔═╡ 314a9b5a-54dc-50cb-b5b4-259f33a5f7f6
md" #### Julia code snippet 13.5"

# ╔═╡ 393bdc32-fb99-5bd7-a6ac-e6d06a194d7e
post13_2 = posterior_df(r13_2);

# ╔═╡ 13cb3c2b-4226-524e-aa07-8ec5be379d7b
md" Filled points: observed proportions. Open points: posterior means. Dashed line: the mean survival probability in all tanks."

# ╔═╡ 1332a4fa-c14c-577e-9e41-814a83f7fe5d
let
	propsurv_est = logistic.(mean.(eachcol(select(post13_2, r"^a\."))))
	f = Figure(size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "tank", ylabel = "proportion survival", xticks = [1, 16, 32, 48],
		limits = (0, 49, -0.02, 1.02), xgridvisible = false)
	vlines!(ax, [16.5, 32.5]; color = :black, linewidth = 0.5)
	hlines!(ax, [mean(logistic.(post13_2.a_bar))]; color = :black, linestyle = :dash)
	scatter!(ax, reedfrogs.propsurv; color = :darkblue)
	scatter!(ax, propsurv_est; color = :white, strokecolor = :black, strokewidth = 1.5)
	text!(ax, [8.5, 24.5, 40.5], zeros(3); text = ["small tanks", "medium tanks", "large tanks"],
		align = (:center, :bottom))
	f
end

# ╔═╡ 97e7fe7c-c62a-5d86-a644-eecbebfec7f1
md" #### Julia code snippet 13.6"

# ╔═╡ 2200c009-fb02-5521-81d1-0f8cd9bd12b5
md" Left: the populations of tanks in 100 draws from the posterior. Right: the survival probabilities of 8000 imaginary tanks."

# ╔═╡ 9d1f550d-c36e-5bf6-a0bf-8fe34ce0bf00
let
	Random.seed!(13)
	f = Figure(size = (1000, 400))
	ax1 = Axis(f[1, 1]; xlabel = "log-odds survive", ylabel = "Density", limits = (-3, 4, 0, 0.36))
	xs = range(-3, 4; length = 200)
	for i in round.(Int, range(1, nrow(post13_2); length = 100))
		lines!(ax1, xs, pdf.(Normal(post13_2.a_bar[i], post13_2.sigma[i]), xs); color = (:black, 0.2))
	end
	rows = rand(1:nrow(post13_2), 8000)
	sim_tanks = rand.(Normal.(post13_2.a_bar[rows], post13_2.sigma[rows]))
	ax2 = Axis(f[1, 2]; xlabel = "probability survive", ylabel = "Density", limits = (0, 1, 0, nothing))
	density!(ax2, logistic.(sim_tanks); bandwidth = 0.01,
		color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ f6408a74-c2c8-5cab-a7c0-63ddc27b86ba
md" ## 13.2 - Varying effects and the underfitting/overfitting trade-off."

# ╔═╡ 139aa59c-c445-5fcd-a814-fdf1d436f242
md" ### 13.2.2 - Assign values to the parameters."

# ╔═╡ f4d8196e-d493-5461-ad39-95418bd9dc31
md" #### Julia code snippet 13.7"

# ╔═╡ 1521bfec-c6ba-556d-8dae-53d2e1e90598
begin
	sim_a_bar = 1.5
	sim_sigma = 1.5
	nponds = 60
	Ni = repeat([5, 10, 25, 35]; inner = 15)
end;

# ╔═╡ 96191acc-d871-5e24-985d-ad4d23937279
md" #### Julia code snippets 13.8 and 13.9"

# ╔═╡ 205336a5-9d1a-5345-b60c-084053b07e64
ponds_true = let
	# The ponds of R's 13.8 (set.seed(5005)), so the estimates can be compared with the book.
	# In Julia: a_pond = rand(Normal(sim_a_bar, sim_sigma), nponds)
	a_pond = [
		0.566731, 1.990023, -0.137757, 1.856767, 3.912088, 1.954149, 1.489638, 2.524072, 2.178280, 2.047766,
		2.745646, -0.637223, 3.039483, 1.907337, 3.541194, 0.651657, -1.169440, 0.595690, 0.385302, 1.029612,
		0.070340, 1.349370, 2.457303, -0.052513, 2.206774, 1.829187, 1.339971, 1.572331, 1.254674, 0.826633,
		2.658343, 2.082412, 1.507589, 0.862659, 0.227217, 4.615689, -1.751444, -1.033060, 0.238177, 5.358412,
		3.845725, 1.816288, -0.342676, 0.761116, -1.559797, -0.084561, 4.378821, 2.325976, 1.781441, 1.869909,
		1.581965, 0.155606, 1.503459, 4.496546, 0.565182, 2.558061, 0.567427, 2.746064, 1.504223, 2.497380
	]
	DataFrame(pond = 1:nponds, Ni = Ni, true_a = a_pond)
end

# ╔═╡ 75523784-9884-5419-a45c-690b2f0dc60d
md" #### Julia code snippet 13.10"

# ╔═╡ decc2bde-46f7-5513-bfb8-370f282118d8
typeof(1:3), typeof([1, 2, 3]), typeof([1.0, 2.0, 3.0])

# ╔═╡ 19a9b2ab-76dc-5f1f-9e07-5809442303bf
md" ### 13.2.3 - Simulate survivors."

# ╔═╡ c0d1afe0-b69a-581f-b9a3-e0c8de026919
md" #### Julia code snippet 13.11"

# ╔═╡ 0efde48a-e1cb-5bb9-8b47-9e55513b19bd
Si = let
	# The survivors of R's 13.11 (which continues the random numbers of 13.8).
	# In Julia: rand.(Binomial.(ponds_true.Ni, logistic.(ponds_true.true_a)))
	[
		4, 5, 1, 5, 5, 5, 2, 5, 4, 4, 5, 2, 5, 5, 5,
		8, 1, 7, 2, 8, 4, 9, 10, 6, 10, 9, 7, 9, 8, 7,
		23, 22, 21, 19, 16, 25, 6, 5, 16, 25, 25, 23, 11, 16, 5,
		17, 35, 31, 30, 33, 32, 20, 31, 35, 26, 33, 23, 35, 29, 32
	]
end;

# ╔═╡ 1a3b03f4-ac03-5aad-812d-6430ed203eed
md" ### 13.2.4 - Compute the no-pooling estimates."

# ╔═╡ 48eddb1f-05bd-58e1-a349-4aa515e4cdea
md" #### Julia code snippet 13.12"

# ╔═╡ eacfa88c-399e-5f5d-8ebb-8cbf7d866ca4
p_nopool = Si ./ ponds_true.Ni;

# ╔═╡ c007bd19-6cba-5c49-834f-c026feaf06b6
md" ### 13.2.5 - Compute the partial-pooling estimates."

# ╔═╡ 4d96e48e-a0bc-59f6-a86d-20154a79c6ba
md" #### Julia code snippet 13.13"

# ╔═╡ eb6c11c9-6796-572b-8a04-240721c0db61
md"""
The Stan model `stan13_3` of the CmdStan notebook:

```stan
data {
	int<lower=1> nponds;
	array[nponds] int<lower=0> Si;
	array[nponds] int<lower=1> Ni;
}
parameters {
	vector[nponds] a_pond;
	real a_bar;
	real<lower=0> sigma;
}
model {
	a_bar ~ normal(0, 1.5);
	sigma ~ exponential(1);
	a_pond ~ normal(a_bar, sigma);
	Si ~ binomial_logit(Ni, a_pond);
}
```
"""

# ╔═╡ 14ba2296-e749-5ff0-8900-f8bafcffa674
begin
	struct M13_3
		Si::Vector{Int}
		Ni::Vector{Int}
	end

	(m::M13_3)(θ) = logpdf(Normal(0, 1.5), θ.a_bar) + logpdf(Exponential(1), θ.sigma) +
		sum(x -> logpdf(Normal(θ.a_bar, θ.sigma), x), θ.a_pond) +
		sum(binomial_logit_lpmf(m.Si[i], m.Ni[i], θ.a_pond[i]) for i in eachindex(m.Si))

	t13_3 = as((a_pond = as(Vector, nponds), a_bar = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 6ecc38cd-0283-5bf4-87eb-76524a7148a3
r13_3 = dhmc_sample(M13_3(Si, Ni), t13_3; rng = Xoshiro(133));

# ╔═╡ f8ccbf76-14dc-5c30-ab31-00749a678c67
md" #### Julia code snippet 13.14"

# ╔═╡ f5cc9763-2fb6-59d9-877f-e8f8e16022a9
dhmc_summary(r13_3)

# ╔═╡ 61957478-9225-5ccd-b79c-7d3aab91002d
md" The values used in the simulation are 1.5 for both `a_bar` and `sigma`. The numbers differ from those in the book, as Julia's random numbers are different."

# ╔═╡ 5add4310-2b7d-5631-a74c-2432ba29ee16
md" #### Julia code snippets 13.15 and 13.16"

# ╔═╡ 7f1d9131-8907-5cdb-8f4e-0a95a5415b66
begin
	p_partpool = [mean(logistic.(a)) for a in eachcol(select(posterior_df(r13_3), r"^a_pond"))]
	p_true = logistic.(ponds_true.true_a)
	ponds = hcat(ponds_true, DataFrame(; Si, p_nopool, p_partpool, p_true))
end

# ╔═╡ 83fae5a1-93d8-5feb-bb5b-244b6efe7ab7
md" #### Julia code snippet 13.17"

# ╔═╡ 91cd325a-d4c5-5a00-9a75-9326d66f42c8
begin
	nopool_error = abs.(p_nopool .- p_true)
	partpool_error = abs.(p_partpool .- p_true)
end;

# ╔═╡ ef73051b-989c-52fb-a2ba-81c8e19ffb68
md" #### Julia code snippet 13.18"

# ╔═╡ aa0ab1d1-b1a2-51c9-a34d-f4eb04c1e8e7
# Absolute error of both estimates. The lines are the averages for each size of pond.
function pond_error_plot(nopool_error, partpool_error; title = "")
	f = Figure(size = default_figure_resolution)
	top = 1.08 * maximum([nopool_error; partpool_error])
	ax = Axis(f[1, 1]; title, xlabel = "pond", ylabel = "absolute error", xticks = [1; 10:10:60],
		limits = (0, 61, -0.02 * top, 1.1 * top), xgridvisible = false)
	vlines!(ax, [15.5, 30.5, 45.5]; color = :black, linewidth = 0.5)
	for (k, name) in enumerate(["tiny (5)", "small (10)", "medium (25)", "large (35)"])
		r = (15 * k - 14):(15 * k)
		lines!(ax, [first(r), last(r)], fill(mean(nopool_error[r]), 2); color = :darkblue)
		lines!(ax, [first(r), last(r)], fill(mean(partpool_error[r]), 2); color = :black, linestyle = :dash)
		text!(ax, mean(r), 1.09 * top; text = name, align = (:center, :top))
	end
	scatter!(ax, 1:60, nopool_error; color = :darkblue, label = "no pooling")
	scatter!(ax, 1:60, partpool_error; color = :white, strokecolor = :black, strokewidth = 1.5,
		label = "partial pooling")
	Legend(f[1, 2], ax)
	f
end

# ╔═╡ de7f49aa-bdf4-56e0-b345-677addfea656
pond_error_plot(nopool_error, partpool_error)

# ╔═╡ fa3e2c4e-1434-5358-8040-b8c613890613
md" #### Julia code snippet 13.19"

# ╔═╡ 41373793-1448-505f-9df8-7c52883ebb23
combine(groupby(DataFrame(; Ni, nopool_error, partpool_error), :Ni),
	[:nopool_error, :partpool_error] .=> mean; renamecols = false)

# ╔═╡ 04e6aab0-e121-503d-8bbe-8a81903c9a5d
md" #### Julia code snippet 13.20"

# ╔═╡ a90f533b-e276-53b3-a113-93721329bc27
md" Repeat the simulation with new ponds: the same model with new data. Change the seed to see other ponds."

# ╔═╡ c23828f0-3c8d-58af-b7b4-d51d0da2d69c
let
	Random.seed!(1320)
	a_pond = rand(Normal(sim_a_bar, sim_sigma), nponds)
	Si = rand.(Binomial.(Ni, logistic.(a_pond)))
	r = dhmc_sample(M13_3(Si, Ni), t13_3; rng = Xoshiro(1320))
	p_partpool = [mean(logistic.(a)) for a in eachcol(select(posterior_df(r), r"^a_pond"))]
	p_true = logistic.(a_pond)
	pond_error_plot(abs.(Si ./ Ni .- p_true), abs.(p_partpool .- p_true); title = "New ponds")
end

# ╔═╡ 1ed5f02d-da2d-5bc8-aa32-4d0fe7ff5113
md" ## 13.3 - More than one type of cluster."

# ╔═╡ 3982bd63-c8c3-5aed-8aff-66a81973e21a
md" ### 13.3.1 - Multilevel chimpanzees."

# ╔═╡ 44a59593-dd9f-56bf-a8b6-50113468976b
md" #### Julia code snippet 13.21"

# ╔═╡ 2b90d4dd-7933-5ae7-9fc6-e24d1bde85a2
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	data13_4 = (N = nrow(chimpanzees), pulled_left = chimpanzees.pulled_left,
		actor = chimpanzees.actor, block_id = chimpanzees.block, treatment = chimpanzees.treatment)
end;

# ╔═╡ 2105fd77-e5ed-507c-836e-95f4cb7be8ed
md"""
The Stan model `stan13_4` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	vector[6] g;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
}
model {
	b ~ normal(0, 0.5);
	// adaptive priors
	a ~ normal(a_bar, sigma_a);
	g ~ normal(0, sigma_g);
	// hyper-priors
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] |
			a[actor[i]] + g[block_id[i]] + b[treatment[i]]);
}
```
"""

# ╔═╡ badfd0a1-5ff1-5f8e-b52d-f756c58c7325
begin
	struct M13_4
		pulled_left::Vector{Int}
		actor::Vector{Int}
		block_id::Vector{Int}
		treatment::Vector{Int}
	end

	loglik_terms(m::M13_4, θ) = [logpdf(BernoulliLogit(θ.a[m.actor[i]] + θ.g[m.block_id[i]] +
		θ.b[m.treatment[i]]), m.pulled_left[i]) for i in eachindex(m.pulled_left)]
	(m::M13_4)(θ) = sum(x -> logpdf(Normal(0, 0.5), x), θ.b) +
		sum(x -> logpdf(Normal(θ.a_bar, θ.sigma_a), x), θ.a) +
		sum(x -> logpdf(Normal(0, θ.sigma_g), x), θ.g) +
		logpdf(Normal(0, 1.5), θ.a_bar) + logpdf(Exponential(1), θ.sigma_a) +
		logpdf(Exponential(1), θ.sigma_g) + sum(loglik_terms(m, θ))

	m13_4 = M13_4(data13_4.pulled_left, data13_4.actor, data13_4.block_id, data13_4.treatment)
	t13_4 = as((b = as(Vector, 4), a = as(Vector, 7), g = as(Vector, 6), a_bar = asℝ,
		sigma_a = asℝ₊, sigma_g = asℝ₊))
end;

# ╔═╡ 5cd816ad-b2bc-5966-b95d-8b9a14051b84
r13_4 = dhmc_sample(m13_4, t13_4; rng = Xoshiro(134));

# ╔═╡ dfa94252-ec6e-5dca-91db-820ba5e142af
divergences(r13_4)

# ╔═╡ 7bd952b3-5feb-50bc-90d2-65d60942d0e0
md" Stan and R have divergent transitions here; DynamicHMC may have a few as well. Section 13.4 deals with them."

# ╔═╡ 42a9562f-c809-5f51-b39d-629e696a0395
md" #### Julia code snippet 13.22"

# ╔═╡ 3161777e-c03d-5a38-8e5e-311a9002f806
dhmc_summary(r13_4)

# ╔═╡ e7e16421-be6a-5bb1-acc6-e8ff5bdfc2e1
md" R (mean): `b` -0.13, 0.39, -0.48, 0.27; `a` -0.36, 4.69, -0.66, -0.66, -0.36, 0.58, 2.12; `g` -0.16, 0.04, 0.06, 0.01, -0.02, 0.11; `a_bar` 0.58; `sigma_a` 2.03; `sigma_g` 0.21."

# ╔═╡ b0b0dcf3-892b-5a13-a9d1-28a91e48f56f
post13_4 = posterior_df(r13_4);

# ╔═╡ a99b1eca-130d-5799-ae4c-fc286add88d4
interval_plot(select(post13_4, r"^[bag]\.", [:a_bar, :sigma_a, :sigma_g]); xlabel = "value",
	vline = 0, size = (800, 600))

# ╔═╡ c6926fe2-8533-57a4-9d8b-6d7ec0ee6286
md" The chimpanzees differ a lot more than the blocks:"

# ╔═╡ 4beb74ce-048c-527c-a3ff-9b7c8b7bfff6
let
	f = Figure(size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "standard deviation", ylabel = "Density", limits = (0, 4, 0, nothing))
	density!(ax, post13_4.sigma_g; color = (:black, 0.1), strokecolor = :black,
		strokewidth = 2, label = "block (sigma_g)")
	density!(ax, post13_4.sigma_a; color = (:darkblue, 0.2), strokecolor = :darkblue,
		strokewidth = 2, label = "actor (sigma_a)")
	axislegend(ax)
	f
end

# ╔═╡ e5347fd0-eded-5962-8127-17b9c53c4aca
md" #### Julia code snippet 13.23"

# ╔═╡ cc248704-c15e-527f-a526-4b868a83e7e6
md"""
The Stan model `stan13_5` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	real a_bar;
	real<lower=0> sigma_a;
}
model {
	b ~ normal(0, 0.5);
	a ~ normal(a_bar, sigma_a);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] | a[actor[i]] + b[treatment[i]]);
}
```
"""

# ╔═╡ 28c578dc-e7fd-5762-859c-53c50d9f8d4a
begin
	struct M13_5
		pulled_left::Vector{Int}
		actor::Vector{Int}
		treatment::Vector{Int}
	end

	loglik_terms(m::M13_5, θ) = [logpdf(BernoulliLogit(θ.a[m.actor[i]] + θ.b[m.treatment[i]]),
		m.pulled_left[i]) for i in eachindex(m.pulled_left)]
	(m::M13_5)(θ) = sum(x -> logpdf(Normal(0, 0.5), x), θ.b) +
		sum(x -> logpdf(Normal(θ.a_bar, θ.sigma_a), x), θ.a) +
		logpdf(Normal(0, 1.5), θ.a_bar) + logpdf(Exponential(1), θ.sigma_a) + sum(loglik_terms(m, θ))

	m13_5 = M13_5(data13_4.pulled_left, data13_4.actor, data13_4.treatment)
	t13_5 = as((b = as(Vector, 4), a = as(Vector, 7), a_bar = asℝ, sigma_a = asℝ₊))
end;

# ╔═╡ cc19bc44-8420-5b4d-b967-b869c1611153
r13_5 = dhmc_sample(m13_5, t13_5; rng = Xoshiro(135));

# ╔═╡ 0402136f-ccb7-5efb-8816-d4450d1a2fbd
md" #### Julia code snippet 13.24"

# ╔═╡ 1ede843d-782c-56a2-9f16-bfc685f47540
begin
	ll13_4 = pointwise_loglik(θ -> loglik_terms(m13_4, θ), r13_4)
	ll13_5 = pointwise_loglik(θ -> loglik_terms(m13_5, θ), r13_5)
	compare_models("m13.4" => ll13_4, "m13.5" => ll13_5; criterion = :WAIC)
end

# ╔═╡ e711438a-094c-5065-b950-a7f7f069798d
md" R: WAIC is 531.4 for `m13.5` and 531.9 for `m13.4`. The blocks add parameters, but hardly change the predictions."

# ╔═╡ 3e5590ed-8e87-543e-b828-cf6e9749bf8f
md" ### 13.3.2 - Even more clusters."

# ╔═╡ 984f3e61-0c77-5609-bb5e-5b815d9f0003
md" #### Julia code snippet 13.25"

# ╔═╡ 6b3cca7d-87be-5aa5-86aa-8b482ad4e08d
md"""
The Stan model `stan13_6` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	vector[6] g;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
	real<lower=0> sigma_b;
}
model {
	b ~ normal(0, sigma_b);
	a ~ normal(a_bar, sigma_a);
	g ~ normal(0, sigma_g);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	sigma_b ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
```
"""

# ╔═╡ 2a9e61e3-ec57-5a33-91ac-cc38a79569c1
begin
	struct M13_6
		pulled_left::Vector{Int}
		actor::Vector{Int}
		block_id::Vector{Int}
		treatment::Vector{Int}
	end

	function (m::M13_6)(θ)
		(; b, a, g, a_bar, sigma_a, sigma_g, sigma_b) = θ
		lp = sum(x -> logpdf(Normal(0, sigma_b), x), b) + sum(x -> logpdf(Normal(a_bar, sigma_a), x), a) +
			sum(x -> logpdf(Normal(0, sigma_g), x), g) + logpdf(Normal(0, 1.5), a_bar) +
			logpdf(Exponential(1), sigma_a) + logpdf(Exponential(1), sigma_g) + logpdf(Exponential(1), sigma_b)
		for i in eachindex(m.pulled_left)
			lp += logpdf(BernoulliLogit(a[m.actor[i]] + g[m.block_id[i]] + b[m.treatment[i]]), m.pulled_left[i])
		end
		lp
	end

	m13_6 = M13_6(data13_4.pulled_left, data13_4.actor, data13_4.block_id, data13_4.treatment)
	t13_6 = as((b = as(Vector, 4), a = as(Vector, 7), g = as(Vector, 6), a_bar = asℝ,
		sigma_a = asℝ₊, sigma_g = asℝ₊, sigma_b = asℝ₊))
end;

# ╔═╡ 1bf6dab5-c154-5e15-ac9e-f115b20cfe10
r13_6 = dhmc_sample(m13_6, t13_6; rng = Xoshiro(136));

# ╔═╡ 5f096402-8159-5c91-846d-0e9bdd757cf6
# As R's `coeftab()`: posterior means (sd)
let
	coefs(post) = [n => "$(round(mean(post[:, n]); digits = 2)) ($(round(std(post[:, n]); digits = 2)))"
		for n in names(post)]
	m4, m6 = Dict(coefs(post13_4)), coefs(posterior_df(r13_6))
	DataFrame("parameter" => first.(m6), "m13.4" => [get(m4, n, "") for n in first.(m6)],
		"m13.6" => last.(m6))
end

# ╔═╡ b2d40fd6-84be-5da8-a136-03af78b364bf
md" R (mean) for `m13.6`: `b` -0.10, 0.40, -0.42, 0.29; `sigma_a` 2.04; `sigma_g` 0.23; `sigma_b` 0.57."

# ╔═╡ 1dfa8f02-5a75-506b-bf1c-3cddc5377300
md" ## 13.4 - Divergent transitions and non-centered priors."

# ╔═╡ e0060a29-12fb-5ed8-8c3e-0a96ad25e592
md" ### 13.4.1 - The Devil's Funnel."

# ╔═╡ 1aa420d4-ae3b-5df4-89ea-2eba96464c6f
md" #### Julia code snippet 13.26"

# ╔═╡ bfa08ae3-fd51-5b97-b54d-02093c8defd9
md"""
The Stan model `stan13_7` of the CmdStan notebook. The model has no data, so it is a plain function:

```stan
parameters {
	real v;
	real x;
}
model {
	v ~ normal(0, 3);
	x ~ normal(0, exp(v));
}
```
"""

# ╔═╡ a8135918-513d-519e-810e-02b56ec83c4e
begin
	m13_7(θ) = logpdf(Normal(0, 3), θ.v) + logpdf(Normal(0, exp(θ.v)), θ.x)
	t13_7 = as((v = asℝ, x = asℝ))
end;

# ╔═╡ 236656c3-1115-5e2a-9b59-cb728eb80b21
r13_7 = dhmc_sample(m13_7, t13_7; rng = Xoshiro(137));

# ╔═╡ 756150dd-b72d-5db6-997a-c7462670efcd
dhmc_summary(r13_7)

# ╔═╡ 241b7171-e6bf-584c-94e3-2eccf6acd41e
divergences(r13_7)

# ╔═╡ 0ee8d8e7-c197-5ee1-83ae-c6d9ad286c70
md" As in R and Stan, the chains don't work: there are many divergent transitions and the effective sample size of `x` and `v` is very small."

# ╔═╡ 7e9cea7d-f602-5e58-aee9-f0132d0b5b07
md" #### Julia code snippet 13.27"

# ╔═╡ 9fafcce5-1e2d-587b-98d6-e71c8ad7ce0a
md"""
The Stan model `stan13_7nc` of the CmdStan notebook. `x` is a generated quantity: it is computed from the draws afterwards:

```stan
parameters {
	real v;
	real z;
}
model {
	v ~ normal(0, 3);
	z ~ normal(0, 1);
}
generated quantities {
	real x = z * exp(v);
}
```
"""

# ╔═╡ 3134ce93-2913-5dd1-b35f-ce5b066c3f41
begin
	m13_7nc(θ) = logpdf(Normal(0, 3), θ.v) + logpdf(Normal(0, 1), θ.z)
	t13_7nc = as((v = asℝ, z = asℝ))
end;

# ╔═╡ 7a3892bb-6c9d-512b-b267-5a64f8b02f3b
begin
	r13_7nc = dhmc_sample(m13_7nc, t13_7nc; rng = Xoshiro(1371))
	post13_7nc = posterior_df(r13_7nc)
	post13_7nc.x = post13_7nc.z .* exp.(post13_7nc.v)		# generated quantities
end;

# ╔═╡ d113ab3d-ba71-527e-bf8f-c3bd14fbbc96
dhmc_summary(r13_7nc)

# ╔═╡ 0b7eed96-2973-5c32-913d-57fb7139e09a
divergences(r13_7nc)

# ╔═╡ 92690568-bc6d-53fd-ac74-83a4f676a377
md" The draws of both versions. The centered version can't get into the narrow part of the funnel, the non-centered one samples a simple bell and transforms it to the funnel."

# ╔═╡ 413cfd7d-2a55-5a16-a177-cc5fb7f9e69f
let
	f = Figure(size = (1000, 380))
	c, nc = posterior_df(r13_7), post13_7nc
	for (col, (title, xlabel, x, v)) in enumerate([
			("centered", "x", c.x, c.v),
			("non-centered: sampled", "z", nc.z, nc.v),
			("non-centered: transformed", "x", nc.x, nc.v)])
		ax = Axis(f[1, col]; title, xlabel, ylabel = "v", limits = (xlabel == "x" ? (-30, 30) : (-4, 4), (-10, 10)))
		scatter!(ax, x, v; markersize = 3, color = (:darkblue, 0.3))
	end
	f
end

# ╔═╡ a62719e2-fc5b-553f-ac96-3b90c1e0bdc2
md" ### 13.4.2 - Non-centered chimpanzees."

# ╔═╡ 4376b357-ca40-5ccb-aacf-5119db56cff5
md" #### Julia code snippet 13.28"

# ╔═╡ dcd1c619-e3eb-5fb0-82fd-537c18e07a0d
begin
	# Stan's `delta` is the target acceptance rate `δ` of DynamicHMC's step size adaptation
	warmup13_4b = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.99))
	r13_4b = dhmc_sample(m13_4, t13_4; rng = Xoshiro(134), warmup_stages = warmup13_4b)
end;

# ╔═╡ 209db2af-0ef5-5c22-a542-4ef5babb4f98
divergences(r13_4b)

# ╔═╡ 2f83d925-ce25-5f5c-8869-ad13f6c3d19d
md" A larger `δ` gives fewer divergent transitions, but may not remove them all."

# ╔═╡ e0e6d948-6529-55db-8b8e-c6857e4de852
md" #### Julia code snippet 13.29"

# ╔═╡ e6de5989-04b9-51dc-befb-e3623f01132b
md"""
The Stan model `stan13_4nc` of the CmdStan notebook. The transformed parameters `a` and `g` are computed in the model, and added to the draws afterwards:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] z;
	vector[6] x;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
}
transformed parameters {
	vector[7] a = a_bar + z * sigma_a;		// actor intercepts
	vector[6] g = x * sigma_g;				// block intercepts
}
model {
	b ~ normal(0, 0.5);
	z ~ normal(0, 1);
	x ~ normal(0, 1);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
```
"""

# ╔═╡ eff6adac-cd66-5aca-8711-556132f79837
begin
	function (m::M13_4)(θ, ::Val{:noncentered})
		(; b, z, x, a_bar, sigma_a, sigma_g) = θ
		a = a_bar .+ z .* sigma_a				# actor intercepts
		g = x .* sigma_g						# block intercepts
		lp = sum(x -> logpdf(Normal(0, 0.5), x), b) + sum(x -> logpdf(Normal(0, 1), x), z) +
			sum(x -> logpdf(Normal(0, 1), x), x) + logpdf(Normal(0, 1.5), a_bar) +
			logpdf(Exponential(1), sigma_a) + logpdf(Exponential(1), sigma_g)
		for i in eachindex(m.pulled_left)
			lp += logpdf(BernoulliLogit(a[m.actor[i]] + g[m.block_id[i]] + b[m.treatment[i]]), m.pulled_left[i])
		end
		lp
	end

	# The same data as m13_4; `Val(:noncentered)` selects the non-centered log density
	m13_4nc = θ -> m13_4(θ, Val(:noncentered))
	t13_4nc = as((b = as(Vector, 4), z = as(Vector, 7), x = as(Vector, 6), a_bar = asℝ,
		sigma_a = asℝ₊, sigma_g = asℝ₊))
end;

# ╔═╡ 41dda927-a955-5616-bb09-b9c2f86305f7
begin
	r13_4nc = dhmc_sample(m13_4nc, t13_4nc; rng = Xoshiro(1342))
	post13_4nc = posterior_df(r13_4nc)
	# transformed parameters
	for j in 1:7
		post13_4nc[!, "a.$j"] = post13_4nc.a_bar .+ post13_4nc[:, "z.$j"] .* post13_4nc.sigma_a
	end
	for j in 1:6
		post13_4nc[!, "g.$j"] = post13_4nc[:, "x.$j"] .* post13_4nc.sigma_g
	end
end;

# ╔═╡ ec6fa574-3d35-5a1a-8890-39514222c992
divergences(r13_4nc)

# ╔═╡ d8f2b293-ffe7-5a4a-aa54-d56ba3c772bc
md" #### Julia code snippet 13.30"

# ╔═╡ 7447c039-b0d2-5b9c-a76f-38c78c367829
let
	# ESS of all parameters, including the non-centered `a` and `g` computed from the draws
	pars = r"^[bag]\.|^a_bar$|^sigma"
	c = rename(dhmc_summary(select(post13_4, pars))[:, [:parameters, :ess]], [:name, :ESS_bulk])
	nc = rename(dhmc_summary(select(post13_4nc, pars))[:, [:parameters, :ess]], [:name, :ESS_bulk])
	ess = innerjoin(c, nc; on = :name, makeunique = true)
	top = 1.05 * maximum([ess.ESS_bulk; ess.ESS_bulk_1])
	f = Figure(size = (650, 600))
	ax = Axis(f[1, 1]; xlabel = "effective sample size (centered)",
		ylabel = "effective sample size (non-centered)", limits = (0, top, 0, top))
	lines!(ax, [0, top], [0, top]; color = :grey, linestyle = :dash)
	for (pattern, color, label) in [(r"^a\.", :darkblue, "a"), (r"^g\.", :darkorange, "g"),
			(r"^b\.", :grey, "b"), (r"^(a_bar|sigma)", :black, "a_bar, sigma")]
		r = occursin.(pattern, ess.name)
		scatter!(ax, ess.ESS_bulk[r], ess.ESS_bulk_1[r]; color, label, markersize = 11)
	end
	axislegend(ax; position = :rb)
	f
end

# ╔═╡ 16dc585e-8ec5-5aa9-b413-4c7300123602
md" Points above the line are sampled better by the non-centered model, points below it by the centered model."

# ╔═╡ 28a3332e-c2f6-5b11-93b2-93445f376911
md" ## 13.5 - Multilevel posterior predictions."

# ╔═╡ a90fcf44-5092-5b8d-93ab-970ed6dd477e
md" ### 13.5.1 - Posterior prediction for same clusters."

# ╔═╡ 045d156a-ea86-5760-9e98-a7eb1fd67c24
md" #### Julia code snippet 13.31"

# ╔═╡ c0259218-1bba-5c76-b167-ed632d85a0f7
# Mean and 89% interval of each column
mean_ci(p) = DataFrame(treatment = ["R/N", "L/N", "R/P", "L/P"], mean = vec(mean(p; dims = 1)),
	lower = [PI(c)[1] for c in eachcol(p)], upper = [PI(c)[2] for c in eachcol(p)])

# ╔═╡ 019dbdb0-a941-5123-9c83-4c1515f48e74
let chimp = 2
	p = [logistic(r["a.$chimp"] + r["g.1"] + r["b.$t"]) for r in eachrow(post13_4), t in 1:4]
	mean_ci(p)
end

# ╔═╡ 9e99c775-9ab5-584b-a4ae-f2efc24fcccb
md" R (mean): 0.979, 0.987, 0.971, 0.986."

# ╔═╡ 612df2ff-e478-5a12-ac09-e1ad7357f79f
md" #### Julia code snippet 13.32"

# ╔═╡ 1f708b02-7324-5f4c-a27d-10ec97149114
first(post13_4, 5)

# ╔═╡ 1fc5f065-8a8c-5d63-b12c-92e4bce39308
md" #### Julia code snippet 13.33"

# ╔═╡ 439ef7d6-6eab-55b1-bc0f-475a8a9e5a41
let
	f = Figure(size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "a[5]", ylabel = "Density")
	density!(ax, post13_4[:, "a.5"]; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ 074bc96d-8212-5b23-a2cc-0de03853c7d3
md" #### Julia code snippet 13.34"

# ╔═╡ 21f942a7-8525-5ff6-b7dc-459cc09b706a
p_link(treatment; actor = 1, block_id = 1) =
	logistic.(post13_4[:, "a.$actor"] .+ post13_4[:, "g.$block_id"] .+ post13_4[:, "b.$treatment"])

# ╔═╡ 40a45e7f-b02c-5717-88fa-99efad0c3e76
md" #### Julia code snippet 13.35"

# ╔═╡ 307d1bb6-3fe5-52b7-a2cf-a676298b6cb8
mean_ci(reduce(hcat, [p_link(t; actor = 2, block_id = 1) for t in 1:4]))

# ╔═╡ 7f990f0f-d8b6-583c-a342-f595998aa6d6
md" ### 13.5.2 - Posterior prediction for new clusters."

# ╔═╡ b10c5893-94be-5f8a-b299-9a0f0d3558a9
md" #### Julia code snippet 13.36"

# ╔═╡ 8ace25e8-3152-5669-a0ac-86b3f9725d88
p_link_abar(treatment) = logistic.(post13_4.a_bar .+ post13_4[:, "b.$treatment"])

# ╔═╡ 45c254d0-d84c-52cb-b93d-640f78d4bb8c
md" #### Julia code snippet 13.37"

# ╔═╡ 4c8cc147-c7fa-5cec-ab0b-9445857c4f2f
begin
	p_abar = reduce(hcat, p_link_abar.(1:4))
	mean_ci(p_abar)
end

# ╔═╡ b16f8944-e3c1-5599-98da-368916044d85
md" R (mean): 0.60, 0.71, 0.52, 0.68."

# ╔═╡ ef3558df-c463-5933-a7fe-7c77b0fa4208
md" #### Julia code snippet 13.38"

# ╔═╡ e4b6c912-c480-5091-82d4-b4639eeb9ee6
begin
	Random.seed!(13)
	a_sim = rand.(Normal.(post13_4.a_bar, post13_4.sigma_a))
	p_link_asim(treatment) = logistic.(a_sim .+ post13_4[:, "b.$treatment"])
	p_asim = reduce(hcat, p_link_asim.(1:4))
	mean_ci(p_asim)
end

# ╔═╡ 02c927cb-c18a-5632-9b26-c0b6e46847a1
md" #### Julia code snippet 13.39"

# ╔═╡ 2187dde6-a8ab-55d8-9fa6-2d18d9934507
md" Left: an average chimpanzee. Middle: the interval also shows how much chimpanzees differ. Right: 100 simulated chimpanzees."

# ╔═╡ 6ce29e69-80cd-590b-8622-5bef187d9205
let
	f = Figure(size = (1100, 400))
	ax(col, title) = Axis(f[1, col]; title, xlabel = "treatment", ylabel = "proportion pulled left",
		xticks = (1:4, ["R/N", "L/N", "R/P", "L/P"]), limits = (1, 4, 0, 1))
	for (col, title, p) in [(1, "average actor", p_abar), (2, "marginal of actor", p_asim)]
		s = mean_ci(p)
		axp = ax(col, title)
		band!(axp, 1:4, s.lower, s.upper; color = (:darkblue, 0.2))
		lines!(axp, 1:4, s.mean; color = :darkblue, linewidth = 2)
	end
	ax3 = ax(3, "simulated actors")
	for i in round.(Int, range(1, size(p_asim, 1); length = 100))
		lines!(ax3, 1:4, p_asim[i, :]; color = (:black, 0.25), linewidth = 2)
	end
	colgap!(f.layout, 30)
	f
end

# ╔═╡ c974314a-b516-5845-b1f9-fb71f1269da9
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook against the DynamicHMC draws. Needs a CmdStan installation (see the README). m13.4b is m13.4 sampled with `delta = 0.99` (DynamicHMC: `δ = 0.99`).
"""

# ╔═╡ cec75f78-669f-56b2-b052-672de07b498d
stan13_1 = "
data {
	int<lower=1> T;
	array[T] int<lower=0> S;
	array[T] int<lower=1> N;
}
parameters {
	vector[T] a;
}
model {
	a ~ normal(0, 1.5);
	S ~ binomial_logit(N, a);
}
generated quantities {
	vector[T] log_lik;
	for (t in 1:T)
		log_lik[t] = binomial_logit_lpmf(S[t] | N[t], a[t]);
}
";

# ╔═╡ 1d977aed-c04a-5c8e-ab21-d5bfd3c2feb0
stan13_2 = "
data {
	int<lower=1> T;
	array[T] int<lower=0> S;
	array[T] int<lower=1> N;
}
parameters {
	vector[T] a;
	real a_bar;
	real<lower=0> sigma;
}
model {
	a_bar ~ normal(0, 1.5);
	sigma ~ exponential(1);
	a ~ normal(a_bar, sigma);
	S ~ binomial_logit(N, a);
}
generated quantities {
	vector[T] log_lik;
	for (t in 1:T)
		log_lik[t] = binomial_logit_lpmf(S[t] | N[t], a[t]);
}
";

# ╔═╡ 954837c8-5de2-50e7-94c9-44346f014f28
stan13_3 = "
data {
	int<lower=1> nponds;
	array[nponds] int<lower=0> Si;
	array[nponds] int<lower=1> Ni;
}
parameters {
	vector[nponds] a_pond;
	real a_bar;
	real<lower=0> sigma;
}
model {
	a_bar ~ normal(0, 1.5);
	sigma ~ exponential(1);
	a_pond ~ normal(a_bar, sigma);
	Si ~ binomial_logit(Ni, a_pond);
}
";

# ╔═╡ baf956ba-c4d2-5d04-9c84-898c56e8d585
stan13_4 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	vector[6] g;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
}
model {
	b ~ normal(0, 0.5);
	// adaptive priors
	a ~ normal(a_bar, sigma_a);
	g ~ normal(0, sigma_g);
	// hyper-priors
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] |
			a[actor[i]] + g[block_id[i]] + b[treatment[i]]);
}
";

# ╔═╡ 79a28b6f-cc53-5dd0-b17f-50d4fbd2fd10
stan13_5 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	real a_bar;
	real<lower=0> sigma_a;
}
model {
	b ~ normal(0, 0.5);
	a ~ normal(a_bar, sigma_a);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + b[treatment]);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = bernoulli_logit_lpmf(pulled_left[i] | a[actor[i]] + b[treatment[i]]);
}
";

# ╔═╡ f7d4d482-a9ee-57a7-b161-c071cb61a335
stan13_6 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] a;
	vector[6] g;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
	real<lower=0> sigma_b;
}
model {
	b ~ normal(0, sigma_b);
	a ~ normal(a_bar, sigma_a);
	g ~ normal(0, sigma_g);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	sigma_b ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
";

# ╔═╡ bff9d662-30f1-5e17-8f90-eeacab71ab0f
stan13_7 = "
parameters {
	real v;
	real x;
}
model {
	v ~ normal(0, 3);
	x ~ normal(0, exp(v));
}
";

# ╔═╡ 7199d828-04be-53e5-827e-7bde5f8a69a0
stan13_7nc = "
parameters {
	real v;
	real z;
}
model {
	v ~ normal(0, 3);
	z ~ normal(0, 1);
}
generated quantities {
	real x = z * exp(v);
}
";

# ╔═╡ aad5c22e-fba9-50d7-8ab9-f5d01bc6e21f
stan13_4nc = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> pulled_left;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
	array[N] int<lower=1, upper=4> treatment;
}
parameters {
	vector[4] b;
	vector[7] z;
	vector[6] x;
	real a_bar;
	real<lower=0> sigma_a;
	real<lower=0> sigma_g;
}
transformed parameters {
	vector[7] a = a_bar + z * sigma_a;		// actor intercepts
	vector[6] g = x * sigma_g;				// block intercepts
}
model {
	b ~ normal(0, 0.5);
	z ~ normal(0, 1);
	x ~ normal(0, 1);
	a_bar ~ normal(0, 1.5);
	sigma_a ~ exponential(1);
	sigma_g ~ exponential(1);
	pulled_left ~ bernoulli_logit(a[actor] + g[block_id] + b[treatment]);
}
";

# ╔═╡ fb229699-eeb0-4928-8efb-a8743e42b5dd
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 3d32a23f-47f2-461c-83bb-2af6327c2e63
if compare_stan
	using CmdStan
end

# ╔═╡ 49281fad-62df-533a-9beb-5d6f4f455f90
if compare_stan
	stan_models = [
		("m13.1", stan13_1, data13_1, posterior_df(r13_1), (seed = 1,)),
		("m13.2", stan13_2, data13_1, post13_2, (seed = 1,)),
		("m13.3", stan13_3, (; nponds, Si, Ni), posterior_df(r13_3), (seed = 1,)),
		("m13.4", stan13_4, data13_4, post13_4, (seed = 13,)),
		("m13.5", stan13_5, data13_4, posterior_df(r13_5), (seed = 14,)),
		("m13.6", stan13_6, data13_4, posterior_df(r13_6), (seed = 15,)),
		("m13.7", stan13_7, nothing, posterior_df(r13_7), (seed = 1,)),
		("m13.7nc", stan13_7nc, nothing, post13_7nc, (seed = 1,)),
		("m13.4b", stan13_4, data13_4, posterior_df(r13_4b), (method = Sample(delta = 0.99), seed = 13)),
		("m13.4nc", stan13_4nc, data13_4, post13_4nc, (seed = 13,)),
	]
end;

# ╔═╡ f11abed9-be69-5e35-91be-27b79824b969
if compare_stan
	stan_results = [compare_with_stan(name, prog, data, post; kwargs...)
		for (name, prog, data, post, kwargs) in stan_models]
end;

# ╔═╡ 4b3aebd7-0478-5e3a-9cf1-1e5291ebe600
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 1557655b-c6d7-58db-a27a-7811fbed8cac
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation, without the centered funnel m13.7 (neither sampler can sample it). The centered chimpanzee models m13.4 and m13.6 have divergent transitions with both samplers (table below), so their `sigma_g` and the block effects are sampled less reliably; expect the largest differences there."

# ╔═╡ 620125a8-a8a7-5115-9262-189ef54110d5
if compare_stan
	maximum(abs, filter(r -> r.model != "m13.7", stan_comparison).z)
end

# ╔═╡ bb567bf2-3c70-5cdb-8621-c40316cc7972
md" The number of divergent transitions of both samplers:"

# ╔═╡ 323ad41f-c7cb-545e-8338-acf8af370586
if compare_stan
	DataFrame(model = [r.timing.model for r in stan_results],
		dhmc = [divergences(r) for r in (r13_1, r13_2, r13_3, r13_4, r13_5, r13_6, r13_7, r13_7nc, r13_4b, r13_4nc)],
		stan = [sum(sampler_diagnostics(r.fit).divergent) for r in stan_results])
end

# ╔═╡ 6b118583-1158-57da-a667-6dd7668d316d
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 94060d0d-eabd-5c9d-a12d-be81342171e1
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ dc5dc843-4c61-5028-bc29-3d03aa2159c6
md" ## 13.7 - Practice."

# ╔═╡ e016fab4-e1d7-5118-bb0c-2c37b2e2150d
md" #### Julia code snippet 13.40"

# ╔═╡ 08a236e1-78bc-574a-bc96-93a2cc28c487
md" The fertility survey in Bangladesh. District 54 is missing from the data:"

# ╔═╡ f310d93d-db45-5a43-b49b-dabfc83c2a88
begin
	bangladesh = CSV.read(sr_datadir("bangladesh.csv"), DataFrame)
	sort(unique(bangladesh.district))
end

# ╔═╡ 5b751ca4-d544-52c5-a81c-ca83aa28450c
md" #### Julia code snippet 13.41"

# ╔═╡ 43459a0e-f898-520a-a535-4a032d376f95
# Numbers the districts from 1 to 60, without gaps
district_id = denserank(bangladesh.district)

# ╔═╡ dbf02346-737a-5d7d-8f70-a284a469bccf
extrema(district_id), length(unique(district_id))

# ╔═╡ Cell order:
# ╠═f2570752-9ab9-5078-b31f-7ce919023ca9
# ╠═42aa0f61-5739-5d88-92b4-ab042c74efab
# ╠═2dd42d98-3a59-5bfd-a038-2259be7ad7c5
# ╟─f96bad5b-113c-54ba-a36e-c25b5677bb58
# ╟─9ffceba9-6e19-5b89-b0b8-e9b91e772e1a
# ╠═a14b0d6f-6d9a-54d3-a5bc-ee41a3d1dc62
# ╟─e1ed3c06-89ad-5a77-aa69-3f49d023d280
# ╟─e326b0fc-6af0-533a-b3dd-617877b16779
# ╠═f6408a6f-fe9e-5826-9058-28e581323583
# ╠═91798067-21ef-555b-97e2-8b24d09a84bf
# ╠═a257464e-61b2-555e-bb7e-b09b1f893966
# ╟─a66271cd-c075-5006-b8ae-821352eacd6a
# ╟─d78dc640-bb3b-5935-b375-b87974fa2bdf
# ╠═9ef60b34-f198-50cd-a228-dc5c7211987d
# ╟─7f98fcc8-aeb9-563c-b04e-6cb1c0d22039
# ╠═8f3d025e-d369-52c8-a86e-5997f7857e98
# ╟─2ba23228-11da-59d2-862d-1c72e1ab12aa
# ╠═b434e705-f9d4-50d5-8d85-d37ab4c59298
# ╠═4dd37880-df36-5b3f-b22f-3aedb1b96ab7
# ╠═baf1bf23-c954-5420-a251-438e89191e35
# ╟─8f4f9225-ed35-5918-b822-5a0a783625c9
# ╟─ddfe5107-dfbf-536b-9110-5748bdb4eae0
# ╠═f0aabbc1-66e5-5b90-bce8-0d5325bf40cf
# ╠═3f3e7eb9-87a1-5eaa-bac4-810445d3b5e6
# ╠═c296005f-092e-517f-a5c9-89bd26e03c16
# ╟─c80e357f-de00-5359-9268-2a6c3a33bf3c
# ╟─3fb9614c-35e3-546d-8b1d-a4e3030e979c
# ╠═bf09c0b4-150b-5027-b62b-8a9a5207e213
# ╟─1eec6edd-2328-5dd8-818b-5e7e31a3b101
# ╟─3d6cd34b-79fc-5592-8fbd-94d5898eb1d1
# ╟─314a9b5a-54dc-50cb-b5b4-259f33a5f7f6
# ╠═393bdc32-fb99-5bd7-a6ac-e6d06a194d7e
# ╟─13cb3c2b-4226-524e-aa07-8ec5be379d7b
# ╠═1332a4fa-c14c-577e-9e41-814a83f7fe5d
# ╟─97e7fe7c-c62a-5d86-a644-eecbebfec7f1
# ╟─2200c009-fb02-5521-81d1-0f8cd9bd12b5
# ╠═9d1f550d-c36e-5bf6-a0bf-8fe34ce0bf00
# ╟─f6408a74-c2c8-5cab-a7c0-63ddc27b86ba
# ╟─139aa59c-c445-5fcd-a814-fdf1d436f242
# ╟─f4d8196e-d493-5461-ad39-95418bd9dc31
# ╠═1521bfec-c6ba-556d-8dae-53d2e1e90598
# ╟─96191acc-d871-5e24-985d-ad4d23937279
# ╠═205336a5-9d1a-5345-b60c-084053b07e64
# ╟─75523784-9884-5419-a45c-690b2f0dc60d
# ╠═decc2bde-46f7-5513-bfb8-370f282118d8
# ╟─19a9b2ab-76dc-5f1f-9e07-5809442303bf
# ╟─c0d1afe0-b69a-581f-b9a3-e0c8de026919
# ╠═0efde48a-e1cb-5bb9-8b47-9e55513b19bd
# ╟─1a3b03f4-ac03-5aad-812d-6430ed203eed
# ╟─48eddb1f-05bd-58e1-a349-4aa515e4cdea
# ╠═eacfa88c-399e-5f5d-8ebb-8cbf7d866ca4
# ╟─c007bd19-6cba-5c49-834f-c026feaf06b6
# ╟─4d96e48e-a0bc-59f6-a86d-20154a79c6ba
# ╟─eb6c11c9-6796-572b-8a04-240721c0db61
# ╠═14ba2296-e749-5ff0-8900-f8bafcffa674
# ╠═6ecc38cd-0283-5bf4-87eb-76524a7148a3
# ╟─f8ccbf76-14dc-5c30-ab31-00749a678c67
# ╠═f5cc9763-2fb6-59d9-877f-e8f8e16022a9
# ╟─61957478-9225-5ccd-b79c-7d3aab91002d
# ╟─5add4310-2b7d-5631-a74c-2432ba29ee16
# ╠═7f1d9131-8907-5cdb-8f4e-0a95a5415b66
# ╟─83fae5a1-93d8-5feb-bb5b-244b6efe7ab7
# ╠═91cd325a-d4c5-5a00-9a75-9326d66f42c8
# ╟─ef73051b-989c-52fb-a2ba-81c8e19ffb68
# ╠═aa0ab1d1-b1a2-51c9-a34d-f4eb04c1e8e7
# ╠═de7f49aa-bdf4-56e0-b345-677addfea656
# ╟─fa3e2c4e-1434-5358-8040-b8c613890613
# ╠═41373793-1448-505f-9df8-7c52883ebb23
# ╟─04e6aab0-e121-503d-8bbe-8a81903c9a5d
# ╟─a90f533b-e276-53b3-a113-93721329bc27
# ╠═c23828f0-3c8d-58af-b7b4-d51d0da2d69c
# ╟─1ed5f02d-da2d-5bc8-aa32-4d0fe7ff5113
# ╟─3982bd63-c8c3-5aed-8aff-66a81973e21a
# ╟─44a59593-dd9f-56bf-a8b6-50113468976b
# ╠═2b90d4dd-7933-5ae7-9fc6-e24d1bde85a2
# ╟─2105fd77-e5ed-507c-836e-95f4cb7be8ed
# ╠═badfd0a1-5ff1-5f8e-b52d-f756c58c7325
# ╠═5cd816ad-b2bc-5966-b95d-8b9a14051b84
# ╠═dfa94252-ec6e-5dca-91db-820ba5e142af
# ╟─7bd952b3-5feb-50bc-90d2-65d60942d0e0
# ╟─42a9562f-c809-5f51-b39d-629e696a0395
# ╠═3161777e-c03d-5a38-8e5e-311a9002f806
# ╟─e7e16421-be6a-5bb1-acc6-e8ff5bdfc2e1
# ╠═b0b0dcf3-892b-5a13-a9d1-28a91e48f56f
# ╠═a99b1eca-130d-5799-ae4c-fc286add88d4
# ╟─c6926fe2-8533-57a4-9d8b-6d7ec0ee6286
# ╠═4beb74ce-048c-527c-a3ff-9b7c8b7bfff6
# ╟─e5347fd0-eded-5962-8127-17b9c53c4aca
# ╟─cc248704-c15e-527f-a526-4b868a83e7e6
# ╠═28c578dc-e7fd-5762-859c-53c50d9f8d4a
# ╠═cc19bc44-8420-5b4d-b967-b869c1611153
# ╟─0402136f-ccb7-5efb-8816-d4450d1a2fbd
# ╠═1ede843d-782c-56a2-9f16-bfc685f47540
# ╟─e711438a-094c-5065-b950-a7f7f069798d
# ╟─3e5590ed-8e87-543e-b828-cf6e9749bf8f
# ╟─984f3e61-0c77-5609-bb5e-5b815d9f0003
# ╟─6b3cca7d-87be-5aa5-86aa-8b482ad4e08d
# ╠═2a9e61e3-ec57-5a33-91ac-cc38a79569c1
# ╠═1bf6dab5-c154-5e15-ac9e-f115b20cfe10
# ╠═5f096402-8159-5c91-846d-0e9bdd757cf6
# ╟─b2d40fd6-84be-5da8-a136-03af78b364bf
# ╟─1dfa8f02-5a75-506b-bf1c-3cddc5377300
# ╟─e0060a29-12fb-5ed8-8c3e-0a96ad25e592
# ╟─1aa420d4-ae3b-5df4-89ea-2eba96464c6f
# ╟─bfa08ae3-fd51-5b97-b54d-02093c8defd9
# ╠═a8135918-513d-519e-810e-02b56ec83c4e
# ╠═236656c3-1115-5e2a-9b59-cb728eb80b21
# ╠═756150dd-b72d-5db6-997a-c7462670efcd
# ╠═241b7171-e6bf-584c-94e3-2eccf6acd41e
# ╟─0ee8d8e7-c197-5ee1-83ae-c6d9ad286c70
# ╟─7e9cea7d-f602-5e58-aee9-f0132d0b5b07
# ╟─9fafcce5-1e2d-587b-98d6-e71c8ad7ce0a
# ╠═3134ce93-2913-5dd1-b35f-ce5b066c3f41
# ╠═7a3892bb-6c9d-512b-b267-5a64f8b02f3b
# ╠═d113ab3d-ba71-527e-bf8f-c3bd14fbbc96
# ╠═0b7eed96-2973-5c32-913d-57fb7139e09a
# ╟─92690568-bc6d-53fd-ac74-83a4f676a377
# ╠═413cfd7d-2a55-5a16-a177-cc5fb7f9e69f
# ╟─a62719e2-fc5b-553f-ac96-3b90c1e0bdc2
# ╟─4376b357-ca40-5ccb-aacf-5119db56cff5
# ╠═dcd1c619-e3eb-5fb0-82fd-537c18e07a0d
# ╠═209db2af-0ef5-5c22-a542-4ef5babb4f98
# ╟─2f83d925-ce25-5f5c-8869-ad13f6c3d19d
# ╟─e0e6d948-6529-55db-8b8e-c6857e4de852
# ╟─e6de5989-04b9-51dc-befb-e3623f01132b
# ╠═eff6adac-cd66-5aca-8711-556132f79837
# ╠═41dda927-a955-5616-bb09-b9c2f86305f7
# ╠═ec6fa574-3d35-5a1a-8890-39514222c992
# ╟─d8f2b293-ffe7-5a4a-aa54-d56ba3c772bc
# ╠═7447c039-b0d2-5b9c-a76f-38c78c367829
# ╟─16dc585e-8ec5-5aa9-b413-4c7300123602
# ╟─28a3332e-c2f6-5b11-93b2-93445f376911
# ╟─a90fcf44-5092-5b8d-93ab-970ed6dd477e
# ╟─045d156a-ea86-5760-9e98-a7eb1fd67c24
# ╠═c0259218-1bba-5c76-b167-ed632d85a0f7
# ╠═019dbdb0-a941-5123-9c83-4c1515f48e74
# ╟─9e99c775-9ab5-584b-a4ae-f2efc24fcccb
# ╟─612df2ff-e478-5a12-ac09-e1ad7357f79f
# ╠═1f708b02-7324-5f4c-a27d-10ec97149114
# ╟─1fc5f065-8a8c-5d63-b12c-92e4bce39308
# ╠═439ef7d6-6eab-55b1-bc0f-475a8a9e5a41
# ╟─074bc96d-8212-5b23-a2cc-0de03853c7d3
# ╠═21f942a7-8525-5ff6-b7dc-459cc09b706a
# ╟─40a45e7f-b02c-5717-88fa-99efad0c3e76
# ╠═307d1bb6-3fe5-52b7-a2cf-a676298b6cb8
# ╟─7f990f0f-d8b6-583c-a342-f595998aa6d6
# ╟─b10c5893-94be-5f8a-b299-9a0f0d3558a9
# ╠═8ace25e8-3152-5669-a0ac-86b3f9725d88
# ╟─45c254d0-d84c-52cb-b93d-640f78d4bb8c
# ╠═4c8cc147-c7fa-5cec-ab0b-9445857c4f2f
# ╟─b16f8944-e3c1-5599-98da-368916044d85
# ╟─ef3558df-c463-5933-a7fe-7c77b0fa4208
# ╠═e4b6c912-c480-5091-82d4-b4639eeb9ee6
# ╟─02c927cb-c18a-5632-9b26-c0b6e46847a1
# ╟─2187dde6-a8ab-55d8-9fa6-2d18d9934507
# ╠═6ce29e69-80cd-590b-8622-5bef187d9205
# ╟─c974314a-b516-5845-b1f9-fb71f1269da9
# ╠═fb229699-eeb0-4928-8efb-a8743e42b5dd
# ╠═3d32a23f-47f2-461c-83bb-2af6327c2e63
# ╠═cec75f78-669f-56b2-b052-672de07b498d
# ╠═1d977aed-c04a-5c8e-ab21-d5bfd3c2feb0
# ╠═954837c8-5de2-50e7-94c9-44346f014f28
# ╠═baf956ba-c4d2-5d04-9c84-898c56e8d585
# ╠═79a28b6f-cc53-5dd0-b17f-50d4fbd2fd10
# ╠═f7d4d482-a9ee-57a7-b161-c071cb61a335
# ╠═bff9d662-30f1-5e17-8f90-eeacab71ab0f
# ╠═7199d828-04be-53e5-827e-7bde5f8a69a0
# ╠═aad5c22e-fba9-50d7-8ab9-f5d01bc6e21f
# ╠═49281fad-62df-533a-9beb-5d6f4f455f90
# ╠═f11abed9-be69-5e35-91be-27b79824b969
# ╠═4b3aebd7-0478-5e3a-9cf1-1e5291ebe600
# ╟─1557655b-c6d7-58db-a27a-7811fbed8cac
# ╠═620125a8-a8a7-5115-9262-189ef54110d5
# ╟─bb567bf2-3c70-5cdb-8621-c40316cc7972
# ╠═323ad41f-c7cb-545e-8338-acf8af370586
# ╟─6b118583-1158-57da-a667-6dd7668d316d
# ╠═94060d0d-eabd-5c9d-a12d-be81342171e1
# ╟─dc5dc843-4c61-5028-bc29-3d03aa2159c6
# ╟─e016fab4-e1d7-5118-bb0c-2c37b2e2150d
# ╟─08a236e1-78bc-574a-bc96-93a2cc28c487
# ╠═f310d93d-db45-5a43-b49b-dabfc83c2a88
# ╟─5b751ca4-d544-52c5-a81c-ca83aa28450c
# ╠═43459a0e-f898-520a-a535-4a032d376f95
# ╠═dbf02346-737a-5d7d-8f70-a284a469bccf
