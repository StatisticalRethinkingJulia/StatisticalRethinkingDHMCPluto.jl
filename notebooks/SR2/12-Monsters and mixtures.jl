### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 8d2edf31-8db7-5035-8bdc-982bf879f4f3
using Pkg

# ╔═╡ 2ba017ea-a3b6-5d18-b354-321a5d9ff9e3
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ d4b8fbf6-e4e6-5ea2-b0ae-7bf16d10b10e
begin
	# Graphics related
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, support functions and data
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ ad2b33bb-0afd-5d68-9ad3-91222f9b832a
md" ## 12 - Monsters and mixtures (DynamicHMC)."

# ╔═╡ 1552182d-d097-5350-ac97-c2853d1b5d17
md" ##### Set page layout for notebook."

# ╔═╡ 2a50a5a4-da5c-519c-867d-730484bb077a
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 1cdc91d3-e854-5b31-88e6-af824f7d5725
md"
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with DynamicHMC's NUTS (`dhmc_sample`). Where they use `quap()`, `dhmc_quap()` is used. Each Stan model of the CmdStan notebook is shown, followed by its DynamicHMC model. At the end all models are fitted with Stan as well and compared. Lines starting with `R:` show the values R's `rethinking` package gives.
"

# ╔═╡ b8abdd53-6c09-57e7-bfb9-455f052c1bc7
md" ##### Functions used in several sections."

# ╔═╡ 60bc92c5-5711-56c9-85a8-538ca4ce3768
"""
    loglik_terms(m, θ)

The log likelihood of each observation of model `m` at parameters `θ`: the
`log_lik` vector of the Stan program. `pointwise_loglik` evaluates it at every draw.
"""
function loglik_terms end

# ╔═╡ 08eea706-1d89-51ae-8abc-f65c445b2b4c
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

# ╔═╡ 07158262-afc9-5b49-8ac2-a12fccf79732
md" ## 12.1 - Over-dispersed counts."

# ╔═╡ 258865ff-d005-5525-96f5-be45f572c928
md" ### 12.1.1 - Beta-binomial."

# ╔═╡ 043a96f2-eb6c-5b7e-bf3a-8981ae6551a0
md" #### Julia code snippet 12.1"

# ╔═╡ bfd5e716-935d-5fcd-8d76-d2b2342a6682
# The beta distribution with mean `pbar` and shape `theta`, R's `dbeta2()`
beta2(pbar, theta) = Beta(pbar * theta, (1 - pbar) * theta)

# ╔═╡ c9a4811d-b11b-5f50-868e-6162ddcfbbfa
let
	xs = range(0, 1; length = 200)
	f = Figure(size = (800, 400))
	ax = Axis(f[1, 1]; xlabel = "probability", ylabel = "Density",
		title = "Beta distribution, pbar = 0.5, theta = 5")
	lines!(ax, xs, pdf.(beta2(0.5, 5), xs); color = :darkblue)
	f
end

# ╔═╡ 5f4b3d6d-4074-5501-a88a-20ecdfc4269a
md" #### Julia code snippet 12.2"

# ╔═╡ 265a25d9-174e-568c-9496-e8e1599451f5
md" `gid`: male 1, female 2."

# ╔═╡ 2c7fd86a-8920-5de3-8b2b-f4c8ab7de5cf
begin
	ucb = CSV.read(sr_datadir("UCBadmit.csv"), DataFrame)
	ucb.gid = ifelse.(ucb[:, "applicant.gender"] .== "male", 1, 2)
	data12_1 = (N = nrow(ucb), admit = ucb.admit, applications = ucb.applications, gid = ucb.gid)
	ucb
end

# ╔═╡ 43a43d62-fce7-5155-b1a1-8c811a1c090b
md"""
The Stan model `stan12_1` of the CmdStan notebook. `theta` is a transformed parameter, so it is computed in the model and added to the draws afterwards:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
}
parameters {
	vector[2] a;
	real<lower=0> phi;
}
transformed parameters {
	real theta = phi + 2;
}
model {
	vector[N] pbar = inv_logit(a[gid]);
	a ~ normal(0, 1.5);
	phi ~ exponential(1);
	admit ~ beta_binomial(applications, pbar * theta, (1 - pbar) * theta);
}
```
"""

# ╔═╡ 25f56b27-b712-5f97-b1ce-52146c273f71
begin
	struct M12_1
		admit::Vector{Int}
		applications::Vector{Int}
		gid::Vector{Int}
	end

	function (m::M12_1)(θ)
		(; a, phi) = θ
		theta = phi + 2
		lp = sum(x -> logpdf(Normal(0, 1.5), x), a) + logpdf(Exponential(1), phi)
		for i in eachindex(m.admit)
			# pbar = logistic(a); 1 - pbar is written as logistic(-a), which does not round to 0
			ai = a[m.gid[i]]
			lp += logpdf(BetaBinomial(m.applications[i], logistic(ai) * theta, logistic(-ai) * theta),
				m.admit[i])
		end
		lp
	end

	m12_1 = M12_1(data12_1.admit, data12_1.applications, data12_1.gid)
	t12_1 = as((a = as(Vector, 2), phi = asℝ₊))
end;

# ╔═╡ e648b921-06a5-5482-9459-3181a0ba1f2a
r12_1 = dhmc_sample(m12_1, t12_1; rng = Xoshiro(121));

# ╔═╡ 191d44dd-b900-562c-84ef-d7fdc194297d
md" #### Julia code snippet 12.3"

# ╔═╡ e1b4790a-de74-51dc-9cc7-47c00f27b6b1
begin
	post12_1 = posterior_df(r12_1)
	post12_1.theta = post12_1.phi .+ 2
	post12_1.da = post12_1[:, "a.1"] .- post12_1[:, "a.2"]
	model_summary(post12_1, ["a.1", "a.2", "phi", "theta", "da"])
end

# ╔═╡ c88a3925-5224-533e-b001-c75c2ae6ae66
md" R (mean, sd): `a` -0.44, 0.41; -0.31, 0.42; `phi` 1.00, 0.80; `theta` 3.00, 0.80; `da` -0.13, 0.58."

# ╔═╡ 66318867-6e3d-5405-bfff-a00fec790c03
md" #### Julia code snippet 12.4"

# ╔═╡ a5918a2f-15d7-5a75-8c05-2c0c066c983d
let
	gid = 2
	xs = range(0, 1; length = 200)
	p = logistic.(post12_1[:, "a.$gid"])
	f = Figure(size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "probability admit", ylabel = "Density",
		title = "Distribution of female admission rates", limits = (0, 1, 0, 3))
	for i in round.(Int, range(1, nrow(post12_1); length = 50))
		lines!(ax, xs, pdf.(beta2(p[i], post12_1.theta[i]), xs); color = (:black, 0.2))
	end
	lines!(ax, xs, pdf.(beta2(mean(p), mean(post12_1.theta)), xs); color = :darkblue, linewidth = 3)
	f
end

# ╔═╡ 0ede6e85-3096-5ad5-b61f-e11c9165bd15
md" #### Julia code snippet 12.5"

# ╔═╡ 8aeeb2cd-468b-5d3d-8c76-9ac1be0e5162
md" Posterior check. Filled points: observed admission rates. Open points and lines: mean and 89% interval of `pbar`. Plus signs: 89% interval of the simulated admission rates."

# ╔═╡ 795efbe3-ac37-57a3-ae50-4700aa61809f
let
	Random.seed!(12)
	f = Figure(size = (1000, 450))
	ax = Axis(f[1, 1]; title = "Posterior validation check", xlabel = "case", ylabel = "A",
		xticks = 1:nrow(ucb), limits = (nothing, (-0.02, 1)))
	for i in 1:nrow(ucb)
		n = ucb.applications[i]
		pbar = logistic.(post12_1[:, "a.$(ucb.gid[i])"])
		d = beta2.(pbar, post12_1.theta)
		sims = [rand(Binomial(n, rand(b))) / n for b in d]
		rangebars!(ax, [i], PI(pbar)...; color = :black)
		scatter!(ax, [i], [mean(pbar)]; color = :white, strokecolor = :black, strokewidth = 1.5)
		scatter!(ax, [i, i], collect(PI(sims)); marker = :cross, color = :black)
	end
	scatter!(ax, 1:nrow(ucb), ucb.admit ./ ucb.applications; color = :darkblue)
	f
end

# ╔═╡ 44b02f6f-bbd8-576d-9979-e248d742c4e5
md" ### 12.1.2 - Negative-binomial or gamma-Poisson."

# ╔═╡ 82b790c7-0f6d-5613-ae44-262a45481203
md" #### Julia code snippet 12.6"

# ╔═╡ c2a36b33-d133-5f35-84ae-327a9c6501d8
md" `contact_id`: low 1, high 2."

# ╔═╡ 411921a1-8144-55bd-9dca-195bc101bae3
begin
	kline = CSV.read(sr_datadir("Kline.csv"), DataFrame)
	kline.contact_id = ifelse.(kline.contact .== "high", 2, 1)
	data12_2 = (N = nrow(kline), tools = kline.total_tools,
		population = Float64.(kline.population), cid = kline.contact_id)
	kline
end

# ╔═╡ 983b0461-a245-5670-a533-00072ae082a5
md"""
The Stan model `stan12_2` of the CmdStan notebook. Stan's `neg_binomial_2_log(eta, phi)` is `neg_binomial_2_log_lpmf(k, eta, phi)` from StatisticalRethinking.jl:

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
	real<lower=0> phi;
}
model {
	a ~ normal(1, 1);
	b ~ exponential(1);
	g ~ exponential(1);
	phi ~ exponential(1);
	tools ~ neg_binomial_2_log(a[cid] + b[cid] .* log(population) - log(g), phi);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = neg_binomial_2_log_lpmf(tools[i] |
			a[cid[i]] + b[cid[i]] * log(population[i]) - log(g), phi);
}
```
"""

# ╔═╡ bb071b5f-163a-5a2d-ae93-425071e742d0
begin
	struct M12_2
		tools::Vector{Int}
		log_population::Vector{Float64}
		cid::Vector{Int}
	end

	loglik_terms(m::M12_2, θ) = [neg_binomial_2_log_lpmf(m.tools[i],
		θ.a[m.cid[i]] + θ.b[m.cid[i]] * m.log_population[i] - log(θ.g), θ.phi) for i in eachindex(m.tools)]
	(m::M12_2)(θ) = sum(x -> logpdf(Normal(1, 1), x), θ.a) + sum(x -> logpdf(Exponential(1), x), θ.b) +
		logpdf(Exponential(1), θ.g) + logpdf(Exponential(1), θ.phi) + sum(loglik_terms(m, θ))

	m12_2 = M12_2(kline.total_tools, log.(kline.population), kline.contact_id)
	t12_2 = as((a = as(Vector, 2), b = as(Vector, asℝ₊, 2), g = asℝ₊, phi = asℝ₊))
end;

# ╔═╡ 78ce8ec2-18be-5ed6-9028-ea3d921c1f74
md" The Poisson model `m11.11` of chapter 11, to compare with:"

# ╔═╡ 9f4ef012-f1f4-58f0-a770-9c28232d154c
md"""
The Stan model `stan11_11` of the CmdStan notebook:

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
"""

# ╔═╡ 73d01c96-e4c1-5d0b-86ac-06d5759bf651
begin
	struct M11_11
		tools::Vector{Int}
		log_population::Vector{Float64}
		cid::Vector{Int}
	end

	loglik_terms(m::M11_11, θ) = [poisson_log_lpmf(m.tools[i],
		θ.a[m.cid[i]] + θ.b[m.cid[i]] * m.log_population[i] - log(θ.g)) for i in eachindex(m.tools)]
	(m::M11_11)(θ) = sum(x -> logpdf(Normal(1, 1), x), θ.a) + sum(x -> logpdf(Exponential(1), x), θ.b) +
		logpdf(Exponential(1), θ.g) + sum(loglik_terms(m, θ))

	m11_11 = M11_11(kline.total_tools, log.(kline.population), kline.contact_id)
	t11_11 = as((a = as(Vector, 2), b = as(Vector, asℝ₊, 2), g = asℝ₊))
end;

# ╔═╡ 4cea3336-fd70-5f59-ab4a-0924d52c8489
begin
	r12_2 = dhmc_sample(m12_2, t12_2; rng = Xoshiro(122))
	r11_11 = dhmc_sample(m11_11, t11_11; rng = Xoshiro(1111))
	post12_2 = posterior_df(r12_2)
	post11_11 = posterior_df(r11_11)
end;

# ╔═╡ 6e3aee56-561e-5065-b193-51ede6423604
dhmc_summary(r12_2)

# ╔═╡ dcd01479-509f-5a73-9fde-bf9e42f5774d
md" R (mean, sd): `a` 0.88, 0.83; 1.02, 0.95; `b` 0.25, 0.10; 0.26, 0.13; `g` 1.05, 0.85; `phi` 3.68, 1.68."

# ╔═╡ 96b8c810-001e-5b46-9fbb-34121de1dd02
begin
	ll11_11 = pointwise_loglik(θ -> loglik_terms(m11_11, θ), r11_11)
	ll12_2 = pointwise_loglik(θ -> loglik_terms(m12_2, θ), r12_2)
	pk11_11 = psisloo(ll11_11)[3]
	pk12_2 = psisloo(ll12_2)[3]
	DataFrame("culture" => kline.culture, "k m11.11" => round.(pk11_11; digits = 2),
		"k m12.2" => round.(pk12_2; digits = 2))
end

# ╔═╡ ff2fb7fc-c455-576f-a28e-4688203b999a
md" In the gamma-Poisson model the Pareto k values are smaller: no single society has much influence. In the plot below, filled points are societies with high contact and the size of a point shows its k value."

# ╔═╡ 658fcacc-881c-5941-b848-557a9878021a
let
	f = Figure(size = default_figure_resolution)
	pops = exp.(range(0, log(310_000); length = 200))
		for (col, (title, post, k)) in enumerate([("Poisson (m11.11)", post11_11, pk11_11),
			("gamma-Poisson (m12.2)", post12_2, pk12_2)])
		ax = Axis(f[1, col]; title, xlabel = "population", ylabel = "total tools",
			limits = (-10_000, 310_000, 0, 80), xticks = [0, 100_000, 200_000, 300_000],
			xtickformat = "{:d}")
		for (cid, color, linestyle) in [(1, :black, :dash), (2, :darkblue, :solid)]
			lambda = exp.(post[:, "a.$cid"] .+ post[:, "b.$cid"] .* log.(pops)') ./ post.g
			ci = PI.(eachcol(lambda))
			band!(ax, pops, first.(ci), last.(ci); color = (color, 0.2))
			lines!(ax, pops, vec(mean(lambda; dims = 1)); color, linestyle, linewidth = 2)
		end
		scatter!(ax, kline.population, kline.total_tools; markersize = 8 .+ 20 .* max.(k, 0),
			strokecolor = :darkblue, strokewidth = 2,
			color = [c == 2 ? :darkblue : :white for c in kline.contact_id])
	end
	f
end

# ╔═╡ 67738986-2ae8-5e2d-8869-30e7951aa057
md" ## 12.2 - Zero-inflated outcomes."

# ╔═╡ a358af17-0fad-5092-8fad-b157a258f3cd
md" ### 12.2.1 - Example: Zero-inflated Poisson."

# ╔═╡ 21c18f5a-9b3e-5c82-b1bc-275b15c2fd90
md" #### Julia code snippet 12.7"

# ╔═╡ b648df76-8639-5ce0-ab8b-3e9918153af5
begin
	Random.seed!(365)
	prob_drink = 0.2					# 20% of days
	rate_work = 1						# average 1 manuscript per day
	N_days = 365						# one year of production

	# The data of R's 12.7 (set.seed(365)), so the estimates can be compared with the book. In Julia:
	#   drink = rand(Bernoulli(prob_drink), N_days)
	#   manuscripts = (1 .- drink) .* rand(Poisson(rate_work), N_days)
	drink = collect(
		"0000000100000011110100100000010000001100000101110000100001000000000000000100000100100010110100000000" *
		"1000001000000000110000000000000010000100010100000000000001000001000100010000000001001000001000000100" *
		"1001000100110000001000000000000000010000100010010110011100010000000010000000001010100000100000011100" *
		"10000000000100001000001000000001000100100000010011100100000000000") .== '1'
	manuscripts = parse.(Int, collect(
		"1010001001011200000020021111000100010010100010000201011110100200112303102010010003011200002040211314" *
		"0202020110021220000010000111121000113012101002101100021210211200001011101100010210110101120301200000" *
		"0110002010001100100030000000312213000402032301301000000001201120202000013002310000021240030200100000" *
		"00100010111002310201120240114210010011013312101000010001100202123"))
end;

# ╔═╡ 26b8ca12-491d-5fb7-8da7-aba43ee3d5d0
md" #### Julia code snippet 12.8"

# ╔═╡ 3e18a2f6-3060-5778-8ca7-c35dcfffc1fe
let
	zeros_work = count((manuscripts .== 0) .& .!drink)
	ks = 0:maximum(manuscripts)
	f = Figure(size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "manuscripts completed", ylabel = "Frequency", xticks = ks)
	barplot!(ax, ks, [count(==(k), manuscripts) for k in ks]; width = 0.3, color = :darkblue,
		label = "days spent drinking")
	barplot!(ax, ks, [k == 0 ? zeros_work : count(==(k), manuscripts) for k in ks]; width = 0.3,
		color = :black, label = "days spent working")
	axislegend(ax)
	f
end

# ╔═╡ ddda5f5c-f419-5ffb-9b5c-62ebeb5da1a2
md" #### Julia code snippet 12.9"

# ╔═╡ 0cda6004-c505-5d50-ba33-36a16d0cee89
md"""
The Stan model `stan12_3` of the CmdStan notebook. Stan's `log_mix(p, 0, poisson_lpmf(0 | lambda))` is `logaddexp(log(p), log(1 - p) - lambda)`. Working with `ap` and `al` directly keeps the logarithms finite: `log(p)` is `-log1pexp(-ap)` and `log(1 - p)` is `-log1pexp(ap)`:

```stan
functions {
	real zipois_lpmf(int y, real p, real lambda) {
		if (y == 0)
			return log_mix(p, 0, poisson_lpmf(0 | lambda));
		return log1m(p) + poisson_lpmf(y | lambda);
	}
}
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
}
parameters {
	real ap;
	real al;
}
model {
	real p = inv_logit(ap);
	real lambda = exp(al);
	ap ~ normal(-1.5, 1);
	al ~ normal(1, 0.5);
	for (i in 1:N)
		y[i] ~ zipois(p, lambda);
}
```
"""

# ╔═╡ 18688e65-841d-5694-88bb-aaa6e2a2f9d8
begin
	struct M12_3
		y::Vector{Int}
	end

	function (m::M12_3)(θ)
		(; ap, al) = θ
		log_p, log1m_p = -log1pexp(-ap), -log1pexp(ap)
		lp = logpdf(Normal(-1.5, 1), ap) + logpdf(Normal(1, 0.5), al)
		for y in m.y
			lp += y == 0 ? logaddexp(log_p, log1m_p - exp(al)) : log1m_p + poisson_log_lpmf(y, al)
		end
		lp
	end

	m12_3 = M12_3(manuscripts)
	t12_3 = as((ap = asℝ, al = asℝ))
end;

# ╔═╡ eff0037e-3ca4-5353-9873-74614fbfdb54
r12_3 = dhmc_sample(m12_3, t12_3; rng = Xoshiro(123));

# ╔═╡ 88011000-80ef-567d-a80c-1847a14be20a
dhmc_summary(r12_3)

# ╔═╡ 41cf1468-6291-52f3-9014-77b00e8ff64e
md" R (mean, sd), for the data its own random numbers give: `ap` -1.28, 0.38; `al` 0.01, 0.09."

# ╔═╡ 1647b36b-b524-5e2d-8e63-94274fceb7d9
md" #### Julia code snippet 12.10"

# ╔═╡ 30fd73bf-2d41-5b56-b42e-2815ea8aa6b5
let
	post = posterior_df(r12_3)
	(p_drink = mean(logistic.(post.ap)), rate_work = mean(exp.(post.al)))
end

# ╔═╡ aa53f9ae-5786-5dcf-8699-ba7014cb39b1
md" R, for its own data: 0.22 and 1.02. The values used in the simulation are 0.2 and 1."

# ╔═╡ 8cece79e-d05e-5eef-b561-28e966bfd821
md" #### Julia code snippet 12.11"

# ╔═╡ 3ab165b1-733c-5706-a416-900398ef2739
md" The same model without a function, adding the two terms to `target` directly."

# ╔═╡ cbe9886e-f196-5ad0-bf05-d41de4e8ac7d
md"""
The Stan model `stan12_3_alt` of the CmdStan notebook. It is the same model, so it needs no new DynamicHMC model: `m12_3` above is written the same way:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
}
parameters {
	real ap;
	real al;
}
model {
	real p = inv_logit(ap);
	real lambda = exp(al);
	ap ~ normal(-1.5, 1);
	al ~ normal(1, 0.5);
	for (i in 1:N) {
		if (y[i] > 0)
			target += log1m(p) + poisson_lpmf(y[i] | lambda);
		if (y[i] == 0)
			target += log_mix(p, 0, poisson_lpmf(0 | lambda));
	}
}
```
"""

# ╔═╡ 29da3efd-85d8-55c4-85e9-2b8da0a8b3e8
md" ## 12.3 - Ordered categorical outcomes."

# ╔═╡ 5e65bc29-dfe4-5b41-bce8-029714bf5296
md" ### 12.3.1 - Example: Moral intuition."

# ╔═╡ 76e3620f-78b1-5b88-8541-3feb2bdce4c0
md" #### Julia code snippet 12.12"

# ╔═╡ 558bb25d-5ce8-5154-89f8-95f6a817bf86
trolley = CSV.read(sr_datadir("Trolley.csv"), DataFrame)

# ╔═╡ 2644a399-726f-5dc4-9ba5-9988758faf55
md" ### 12.3.2 - Describing an ordered distribution with intercepts."

# ╔═╡ 6e20ac6c-4918-5288-b5e1-c2797174f8d0
md" #### Julia code snippets 12.13 - 12.15"

# ╔═╡ 188300b0-699c-5e72-afdc-b2eeec253be1
begin
	# Discrete proportion of each response value
	pr_k = [count(==(k), trolley.response) for k in 1:7] ./ nrow(trolley)

	# Cumulative proportions
	cum_pr_k = cumsum(pr_k)
end

# ╔═╡ 2cb76ba9-b19d-5e88-bdc3-9c83de86b602
begin
	logit(x) = log(x / (1 - x))
	lco = logit.(cum_pr_k[1:6])				# The last one is logit(1), infinity
	round.(lco; digits = 2)
end

# ╔═╡ 0f406cd2-bef2-55ae-a4e5-1fe3a18b2452
md" R: -1.92, -1.27, -0.72, 0.25, 0.89, 1.77."

# ╔═╡ 6904d6d1-5a08-5ac2-9de8-46944a9eb2d1
let
	f = Figure(size = (1100, 380))
	ax1 = Axis(f[1, 1]; xlabel = "response", ylabel = "Frequency", xticks = 1:7)
	barplot!(ax1, 1:7, pr_k .* nrow(trolley); width = 0.3, color = :darkblue)
	ax2 = Axis(f[1, 2]; xlabel = "response", ylabel = "cumulative proportion", xticks = 1:7,
		limits = (nothing, (0, 1.05)))
	scatterlines!(ax2, 1:7, cum_pr_k; color = :darkblue)
	ax3 = Axis(f[1, 3]; xlabel = "response", ylabel = "log-cumulative-odds", xticks = 1:7,
		limits = ((0.7, 7.3), nothing))
	scatterlines!(ax3, 1:6, lco; color = :darkblue)
	f
end

# ╔═╡ d3cd978a-3024-5ae0-a28d-e5b6422061bf
md" #### Julia code snippet 12.16"

# ╔═╡ 63b7ce4f-dddb-56d8-a6b3-3f88c2414a0f
md"
!!! note
	The 9930 responses have only a few different combinations of response and predictors. The models below use each combination once, weighted by the number of times it occurs. This gives the same posterior distribution as the R models, but takes seconds instead of many minutes.
"

# ╔═╡ c0d3d496-2552-5875-ab3c-d933bc1fe148
# The different combinations of `response` and `predictors`, and how often each occurs
trolley_counts(predictors...) =
	combine(groupby(trolley, [:response, predictors...]; sort = true), nrow => :n)

# ╔═╡ f516e2de-65f6-5474-bbbc-82bff8d16d46
trolley_counts()

# ╔═╡ 68baf081-e93e-5378-970a-8d180194b000
md"""
The Stan model `stan12_4` of the CmdStan notebook. Stan's `ordered[6] cutpoints` becomes `OrderedVector(6)` from StatisticalRethinking.jl, and `ordered_logistic_lpmf` is its namesake in StatisticalRethinking.jl:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
}
parameters {
	ordered[6] cutpoints;
}
model {
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | 0, cutpoints);
}
```
"""

# ╔═╡ 035bd044-33a9-5241-a315-ea4a0cfd2fcf
begin
	struct M12_4
		R::Vector{Int}
		n::Vector{Int}
	end

	(m::M12_4)(θ) = sum(x -> logpdf(Normal(0, 1.5), x), θ.cutpoints) +
		sum(m.n[i] * ordered_logistic_lpmf(m.R[i], 0.0, θ.cutpoints) for i in eachindex(m.R))

	t12_4 = as((cutpoints = OrderedVector(6),))
end;

# ╔═╡ 4c2098f1-ebd7-521f-af68-739c5a1e098d
begin
	data12_4 = let d = trolley_counts()
		(N = nrow(d), R = d.response, n = d.n)
	end
	m12_4 = M12_4(data12_4.R, data12_4.n)
	r12_4 = dhmc_sample(m12_4, t12_4; rng = Xoshiro(124))
end;

# ╔═╡ c9a909f5-ac96-549c-a20a-e8cc40458a65
md" #### Julia code snippet 12.17"

# ╔═╡ a538de42-72ee-5c5e-93d8-d54feacb209d
q12_4 = dhmc_quap(m12_4, t12_4; init = (cutpoints = [-2, -1, 0, 1, 2, 2.5],))

# ╔═╡ 5e441341-e475-5780-93f7-0cb5edc5c94d
md" R (mode, sd): -1.92, 0.03; -1.27, 0.02; -0.72, 0.02; 0.25, 0.02; 0.89, 0.02; 1.77, 0.03."

# ╔═╡ 38eee321-efce-5eee-93c2-bdaec6c8e946
md" #### Julia code snippet 12.18"

# ╔═╡ 39be9f33-0bf9-5cf8-85c7-8f080f0530ca
dhmc_summary(r12_4)

# ╔═╡ b3d4b697-9acc-584f-b8fd-66b9b2bd1f3d
md" R (mean, sd): -1.92, 0.03; -1.27, 0.02; -0.72, 0.02; 0.25, 0.02; 0.89, 0.02; 1.77, 0.03."

# ╔═╡ 4cb9ab3d-bdeb-5536-b7eb-498730ed697d
md" #### Julia code snippet 12.19"

# ╔═╡ 5ef32c51-18cc-5386-a4ff-89e003c081ee
begin
	cutpoints12_4 = mean.(eachcol(select(posterior_df(r12_4), r"^cutpoints")))
	round.(logistic.(cutpoints12_4); digits = 3)
end

# ╔═╡ 3781a68b-8b46-5ef4-914e-01d343fab800
md" R: 0.128, 0.220, 0.328, 0.562, 0.709, 0.854."

# ╔═╡ ee6fdc1d-7448-5e5d-8790-25b2905ee08a
md" ### 12.3.3 - Adding predictor variables."

# ╔═╡ 25661515-7575-58cb-89f5-6946e64923fb
md" #### Julia code snippets 12.20 and 12.21"

# ╔═╡ 99224ea7-a5ad-5530-beb9-4cf32fa7ae6d
# Probability of each response, R's `dordlogit()`
dordlogit(phi, cutpoints) = diff([0; logistic.(cutpoints .- phi); 1])

# ╔═╡ 06772783-a03f-5d50-8073-1a8350f1f807
let
	pk = dordlogit(0, cutpoints12_4)
	(pk = round.(pk; digits = 2), mean_response = sum(pk .* (1:7)))
end

# ╔═╡ 451e651e-e399-5bfa-bde2-02d3709d705c
md" R: 0.13, 0.09, 0.11, 0.23, 0.15, 0.15, 0.15; the mean response is 4.20."

# ╔═╡ 534cb234-9738-5f77-939c-e00e3de651a6
md" #### Julia code snippets 12.22 and 12.23"

# ╔═╡ 1955f87e-1f00-5f1a-8c4a-da1cc5f3de1e
md" Subtracting 0.5 from each cutpoint moves probability towards the higher responses:"

# ╔═╡ 6cba0852-624c-5f3a-9bb0-534564e80152
let
	pk = dordlogit(0, cutpoints12_4 .- 0.5)
	(pk = round.(pk; digits = 2), mean_response = sum(pk .* (1:7)))
end

# ╔═╡ e30a1e0d-b84b-5855-9c04-5089a7717824
md" R: 0.08, 0.06, 0.08, 0.21, 0.16, 0.18, 0.22; the mean response is 4.73."

# ╔═╡ 4aee1476-0031-5f14-9eba-3f566968e080
md" #### Julia code snippet 12.24"

# ╔═╡ 713f2f2f-34d4-5ba7-b5ff-c961c166f27c
md"""
The Stan model `stan12_5` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] A;
	vector[N] I;
	vector[N] C;
}
parameters {
	real bA;
	real bI;
	real bC;
	real bIA;
	real bIC;
	ordered[6] cutpoints;
}
model {
	vector[N] BI = bI + bIA * A + bIC * C;
	vector[N] phi = bA * A + bC * C + BI .* I;
	[bA, bI, bC, bIA, bIC] ~ normal(0, 0.5);
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | phi[i], cutpoints);
}
```
"""

# ╔═╡ a61a31b4-36e6-5934-8535-043f8adf1f3e
begin
	struct M12_5
		R::Vector{Int}
		n::Vector{Int}
		A::Vector{Float64}
		I::Vector{Float64}
		C::Vector{Float64}
	end

	function (m::M12_5)(θ)
		(; bA, bI, bC, bIA, bIC, cutpoints) = θ
		lp = sum(x -> logpdf(Normal(0, 0.5), x), (bA, bI, bC, bIA, bIC)) +
			sum(x -> logpdf(Normal(0, 1.5), x), cutpoints)
		for i in eachindex(m.R)
			BI = bI + bIA * m.A[i] + bIC * m.C[i]
			phi = bA * m.A[i] + bC * m.C[i] + BI * m.I[i]
			lp += m.n[i] * ordered_logistic_lpmf(m.R[i], phi, cutpoints)
		end
		lp
	end

	t12_5 = as((bA = asℝ, bI = asℝ, bC = asℝ, bIA = asℝ, bIC = asℝ, cutpoints = OrderedVector(6)))
end;

# ╔═╡ 45871ee8-4cfd-5075-9224-944a716b1fec
begin
	data12_5 = let d = trolley_counts(:action, :intention, :contact)
		(N = nrow(d), R = d.response, n = d.n, A = d.action, I = d.intention, C = d.contact)
	end
	m12_5 = M12_5(data12_5.R, data12_5.n, data12_5.A, data12_5.I, data12_5.C)
	r12_5 = dhmc_sample(m12_5, t12_5; rng = Xoshiro(125))
	post12_5 = posterior_df(r12_5)
end;

# ╔═╡ 1b08a1a9-f27b-5306-8016-3db6bbc35803
dhmc_summary(r12_5)

# ╔═╡ fea6700f-41e9-58a9-8055-5e24a894becf
md" R (mean, sd): `bIC` -1.24, 0.09; `bIA` -0.43, 0.08; `bC` -0.34, 0.07; `bI` -0.29, 0.06; `bA` -0.47, 0.05."

# ╔═╡ 0f4f05df-8a14-5359-a435-ab46b9b53809
md" #### Julia code snippet 12.25"

# ╔═╡ bd81e893-0a03-5c27-90ae-72123bbf8e9b
interval_plot(select(post12_5, [:bIC, :bIA, :bC, :bI, :bA]); xlabel = "value",
	limits = (-1.5, 0.05), vline = 0)

# ╔═╡ 2e740671-ce17-5b00-8f26-18987bfb4e91
md" #### Julia code snippets 12.26 - 12.28"

# ╔═╡ fb691689-a0f7-51b5-862d-e21880a814f0
# The value of phi for each draw
phi12_5(post, A, C, I) = post.bA .* A .+ post.bC .* C .+ (post.bI .+ post.bIA .* A .+ post.bIC .* C) .* I

# ╔═╡ 90152d9a-a3eb-5a54-9219-2462fb6725e1
conditions12_5 = [(A = 0, C = 0), (A = 1, C = 0), (A = 0, C = 1)];

# ╔═╡ 17a42841-5984-5cad-acbb-989112d83d7d
md" #### Julia code snippet 12.29"

# ╔═╡ 1230d555-bc0b-5ea2-a3b7-20eeb7ef728c
md" Top: the probability of a response of at most 1, 2, …, 6 (the lines, from bottom to top) without and with intention, for 50 draws. Bottom: simulated responses."

# ╔═╡ 84663504-fd07-5046-8447-1c783b63d6b8
let
	Random.seed!(12)
	draws50 = round.(Int, range(1, nrow(post12_5); length = 50))
	cuts = Matrix(select(post12_5, r"^cutpoints"))
	f = Figure(size = (1100, 750))
	for (col, (; A, C)) in enumerate(conditions12_5)
		title = "action = $A, contact = $C"
		phi = hcat(phi12_5(post12_5, A, C, 0), phi12_5(post12_5, A, C, 1))

		ax1 = Axis(f[1, col]; title, xlabel = "intention", ylabel = "probability",
			xticks = 0:1, yticks = 0:0.5:1, limits = (0, 1, 0, 1))
		for s in draws50, k in 1:6
			lines!(ax1, 0:1, logistic.(cuts[s, k] .- phi[s, :]); color = (:black, 0.1))
		end

		ax2 = Axis(f[2, col]; title, xlabel = "response", ylabel = "Frequency", xticks = 1:7)
		for (j, color) in enumerate([:black, :darkblue])
			# A response is the number of cutpoints below a logistic variable with mean phi, plus 1
			s = [1 + count(<(phi[i, j] + rand(Logistic())), cuts[i, :]) for i in axes(cuts, 1)]
			barplot!(ax2, (1:7) .+ (j - 1.5) * 0.25, [count(==(k), s) for k in 1:7];
				width = 0.2, color, label = "intention = $(j - 1)")
		end
		col == 1 && axislegend(ax2; position = :lt, labelsize = 12)
	end
	f
end

# ╔═╡ 5b5746aa-a26a-5851-9202-7b8e3e7e32ed
md" R, proportion of each response for action = 0 and contact = 1: without intention 0.08, 0.07, 0.11, 0.23, 0.15, 0.17, 0.18; with intention 0.34, 0.15, 0.13, 0.19, 0.08, 0.06, 0.04."

# ╔═╡ 5978e2b5-3c43-5900-b1c9-e20bde6fa55d
md" ## 12.4 - Ordered categorical predictors."

# ╔═╡ cd752c1a-6a76-5afd-8d0e-cc57f30b97b7
md" #### Julia code snippet 12.30"

# ╔═╡ d7fae015-8ff9-514b-a1ee-81ebb7554817
sort(unique(trolley.edu))

# ╔═╡ 3009107a-c83b-580e-8ccc-47a65d7caa88
md" #### Julia code snippet 12.31"

# ╔═╡ d2c3b46b-be83-56e8-9f77-2fd157990530
begin
	edu_levels = ["Elementary School", "Middle School", "Some High School",
		"High School Graduate", "Some College", "Bachelor's Degree", "Master's Degree",
		"Graduate Degree"]
	trolley.edu_new = [findfirst(==(e), edu_levels) for e in trolley.edu]
	combine(groupby(trolley, [:edu_new, :edu]; sort = true), nrow)
end

# ╔═╡ 54eff849-501f-5e83-8b9e-8e39ae6be336
md" #### Julia code snippet 12.32"

# ╔═╡ 393dd1a2-4212-515b-b3f9-f219fd5a9f4f
begin
	Random.seed!(1805)
	delta_prior = rand(Dirichlet(7, 2), 10)'
end

# ╔═╡ 61b43120-b4c9-563f-8d62-403e64dd2ebc
md" #### Julia code snippet 12.33"

# ╔═╡ b175877e-5886-5c86-bf38-38150283dc99
let
	h = 3
	f = Figure(size = (800, 450))
	ax = Axis(f[1, 1]; xlabel = "index", ylabel = "probability", xticks = 1:7,
		limits = (nothing, (0, nothing)))
	for i in [setdiff(axes(delta_prior, 1), h); h]
		scatterlines!(ax, 1:7, delta_prior[i, :]; color = i == h ? :black : (:black, 0.5),
			linewidth = i == h ? 4 : 1.5, strokewidth = 1.5,
			markercolor = i == h ? :black : :white, strokecolor = i == h ? :black : :grey50)
	end
	f
end

# ╔═╡ fa4e9687-2fd5-5657-8f5a-bdd9b826b10c
md" #### Julia code snippet 12.34"

# ╔═╡ 70a1e483-b008-523f-899e-91df96ffff3f
md"""
The Stan model `stan12_6` of the CmdStan notebook. Stan's `simplex[7] delta` becomes TransformVariables' `UnitSimplex(7)`:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] action;
	vector[N] intention;
	vector[N] contact;
	array[N] int<lower=1, upper=8> E;
	vector<lower=0>[7] alpha;				// delta prior
}
parameters {
	real bA;
	real bI;
	real bC;
	real bE;
	ordered[6] kappa;
	simplex[7] delta;
}
model {
	vector[8] sum_delta = cumulative_sum(append_row(0, delta));
	vector[N] phi = bE * sum_delta[E] + bA * action + bI * intention + bC * contact;
	[bA, bI, bC, bE] ~ normal(0, 1);
	kappa ~ normal(0, 1.5);
	delta ~ dirichlet(alpha);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | phi[i], kappa);
}
```
"""

# ╔═╡ 188b0dfa-4800-5905-afd9-052762df2fd6
begin
	struct M12_6
		R::Vector{Int}
		n::Vector{Int}
		action::Vector{Float64}
		intention::Vector{Float64}
		contact::Vector{Float64}
		E::Vector{Int}
		alpha::Vector{Float64}
	end

	function (m::M12_6)(θ)
		(; bA, bI, bC, bE, kappa, delta) = θ
		sum_delta = cumsum([zero(eltype(delta)); delta])
		lp = sum(x -> logpdf(Normal(0, 1), x), (bA, bI, bC, bE)) +
			sum(x -> logpdf(Normal(0, 1.5), x), kappa) + logpdf(Dirichlet(m.alpha), delta)
		for i in eachindex(m.R)
			phi = bE * sum_delta[m.E[i]] + bA * m.action[i] + bI * m.intention[i] + bC * m.contact[i]
			lp += m.n[i] * ordered_logistic_lpmf(m.R[i], phi, kappa)
		end
		lp
	end

	t12_6 = as((bA = asℝ, bI = asℝ, bC = asℝ, bE = asℝ, kappa = OrderedVector(6), delta = UnitSimplex(7)))
end;

# ╔═╡ be460cab-ba9f-5df1-b92d-56fb2510523f
begin
	data12_6 = let d = trolley_counts(:action, :intention, :contact, :edu_new)
		(N = nrow(d), R = d.response, n = d.n, action = d.action, intention = d.intention,
			contact = d.contact, E = d.edu_new, alpha = fill(2, 7))
	end
	m12_6 = M12_6(data12_6.R, data12_6.n, data12_6.action, data12_6.intention, data12_6.contact,
		data12_6.E, data12_6.alpha)
	r12_6 = dhmc_sample(m12_6, t12_6; rng = Xoshiro(126))
	post12_6 = posterior_df(r12_6)
end;

# ╔═╡ 9293d703-3cbc-54af-9a78-ed9625826cbf
md" #### Julia code snippet 12.35"

# ╔═╡ 04523630-252b-59f2-ae77-327b03fafb21
dhmc_summary(r12_6)

# ╔═╡ ae05181d-d598-5962-9f1e-8f0a194eac19
md" R (mean, sd): `bE` -0.31, 0.16; `bC` -0.96, 0.05; `bI` -0.72, 0.04; `bA` -0.70, 0.04; `delta` 0.22, 0.14; 0.14, 0.09; 0.19, 0.11; 0.17, 0.10; 0.04, 0.06; 0.10, 0.07; 0.13, 0.08."

# ╔═╡ e7fe50cf-d81b-5a3e-84b1-4bbc95604f09
md" #### Julia code snippet 12.36"

# ╔═╡ c588f67e-4910-5f81-b7bf-2a2452c041f1
md" Each `delta` is the step to a level of education from the one below it, so there is none for elementary school. The R snippet starts its labels at elementary school, so they are one level lower: its `SCol` is `Bach` here."

# ╔═╡ fc2a8939-9541-5fd0-a177-55d90e80b370
let
	delta_labels = ["MidSch", "SHS", "HSG", "SCol", "Bach", "Mast", "Grad"]
	delta = Matrix(select(post12_6, r"^delta"))
	rows = 1:8:size(delta, 1)
	f = Figure(size = (1000, 1000))
	for i in 1:7, j in 1:7
		ax = Axis(f[i, j]; limits = i == j ? ((0, 0.6), (0, nothing)) : i > j ? (0, 0.6, 0, 0.6) : (0, 1, 0, 1))
		hidedecorations!(ax)
		if i == j
			density!(ax, delta[:, i]; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 1.5)
			Label(f[i, j], delta_labels[i]; tellwidth = false, tellheight = false,
				valign = :top, halign = :right, padding = (0, 6, 0, 4), font = :bold)
		elseif i > j
			scatter!(ax, delta[rows, j], delta[rows, i]; markersize = 3, color = (:darkblue, 0.3))
		else
			text!(ax, 0.5, 0.5; text = string(round(cor(delta[:, i], delta[:, j]); digits = 2)),
				align = (:center, :center), fontsize = 18)
		end
	end
	colgap!(f.layout, 4)
	rowgap!(f.layout, 4)
	f
end

# ╔═╡ 7ceb77fd-2639-50cd-b899-d8d50f96ba8b
md" #### Julia code snippet 12.37"

# ╔═╡ a3765876-299c-5f86-b5c7-8dc46b1318aa
md"""
The Stan model `stan12_7` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] action;
	vector[N] intention;
	vector[N] contact;
	vector[N] edu_norm;
}
parameters {
	real bA;
	real bI;
	real bC;
	real bE;
	ordered[6] cutpoints;
}
model {
	vector[N] mu = bE * edu_norm + bA * action + bI * intention + bC * contact;
	[bA, bI, bC, bE] ~ normal(0, 1);
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | mu[i], cutpoints);
}
```
"""

# ╔═╡ 3dc0ce8c-3479-572f-ad7f-b2b31c59bfe1
begin
	struct M12_7
		R::Vector{Int}
		n::Vector{Int}
		action::Vector{Float64}
		intention::Vector{Float64}
		contact::Vector{Float64}
		edu_norm::Vector{Float64}
	end

	function (m::M12_7)(θ)
		(; bA, bI, bC, bE, cutpoints) = θ
		lp = sum(x -> logpdf(Normal(0, 1), x), (bA, bI, bC, bE)) +
			sum(x -> logpdf(Normal(0, 1.5), x), cutpoints)
		for i in eachindex(m.R)
			mu = bE * m.edu_norm[i] + bA * m.action[i] + bI * m.intention[i] + bC * m.contact[i]
			lp += m.n[i] * ordered_logistic_lpmf(m.R[i], mu, cutpoints)
		end
		lp
	end

	t12_7 = as((bA = asℝ, bI = asℝ, bC = asℝ, bE = asℝ, cutpoints = OrderedVector(6)))
end;

# ╔═╡ 03d052fa-cd0b-5c4f-9316-74df7b9b0951
begin
	data12_7 = merge(data12_6, (edu_norm = (data12_6.E .- 1) ./ 7,))
	m12_7 = M12_7(data12_7.R, data12_7.n, data12_7.action, data12_7.intention, data12_7.contact,
		data12_7.edu_norm)
	r12_7 = dhmc_sample(m12_7, t12_7; rng = Xoshiro(127))
	post12_7 = posterior_df(r12_7)
end;

# ╔═╡ b6e44796-0104-5951-93a1-5c70118765c2
dhmc_summary(r12_7)

# ╔═╡ 0d38c250-c9f6-53b0-a20a-d8d271c92203
md" R (mean, sd): `bE` -0.10, 0.09; `bC` -0.96, 0.05; `bI` -0.72, 0.04; `bA` -0.70, 0.04."

# ╔═╡ aa7db870-c8f8-5feb-8074-dd48edf64a99
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook against the DynamicHMC draws. Needs a CmdStan installation (see the README). m12.3 and m12.3_alt are both compared with the draws of the DynamicHMC model `m12_3`.
"""

# ╔═╡ 1493ae72-853c-4dbd-80cf-d6c0e525e561
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 2e7b01c4-5900-48df-a91d-884c0bc6f005
if compare_stan
	using CmdStan
end

# ╔═╡ 08bed4c2-aee1-57b4-83a4-aa4a04159749
stan12_1 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> admit;
	array[N] int<lower=1> applications;
	array[N] int<lower=1, upper=2> gid;
}
parameters {
	vector[2] a;
	real<lower=0> phi;
}
transformed parameters {
	real theta = phi + 2;
}
model {
	vector[N] pbar = inv_logit(a[gid]);
	a ~ normal(0, 1.5);
	phi ~ exponential(1);
	admit ~ beta_binomial(applications, pbar * theta, (1 - pbar) * theta);
}
";

# ╔═╡ 0dc482a5-bec8-5b6e-93f4-ce6f1d716616
stan12_2 = "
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
	real<lower=0> phi;
}
model {
	a ~ normal(1, 1);
	b ~ exponential(1);
	g ~ exponential(1);
	phi ~ exponential(1);
	tools ~ neg_binomial_2_log(a[cid] + b[cid] .* log(population) - log(g), phi);
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = neg_binomial_2_log_lpmf(tools[i] |
			a[cid[i]] + b[cid[i]] * log(population[i]) - log(g), phi);
}
";

# ╔═╡ ed153b16-3efd-587b-b802-8785431d6ee1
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

# ╔═╡ dc7c6c0b-4bce-53e6-baee-e811aa1f25c9
stan12_3 = "
functions {
	real zipois_lpmf(int y, real p, real lambda) {
		if (y == 0)
			return log_mix(p, 0, poisson_lpmf(0 | lambda));
		return log1m(p) + poisson_lpmf(y | lambda);
	}
}
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
}
parameters {
	real ap;
	real al;
}
model {
	real p = inv_logit(ap);
	real lambda = exp(al);
	ap ~ normal(-1.5, 1);
	al ~ normal(1, 0.5);
	for (i in 1:N)
		y[i] ~ zipois(p, lambda);
}
";

# ╔═╡ 367335aa-c96e-584b-8f30-b2a1d85ac1f3
stan12_3_alt = "
data {
	int<lower=1> N;
	array[N] int<lower=0> y;
}
parameters {
	real ap;
	real al;
}
model {
	real p = inv_logit(ap);
	real lambda = exp(al);
	ap ~ normal(-1.5, 1);
	al ~ normal(1, 0.5);
	for (i in 1:N) {
		if (y[i] > 0)
			target += log1m(p) + poisson_lpmf(y[i] | lambda);
		if (y[i] == 0)
			target += log_mix(p, 0, poisson_lpmf(0 | lambda));
	}
}
";

# ╔═╡ 12d6c01f-357d-5a82-a7ef-e83f7b7c2f67
stan12_4 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
}
parameters {
	ordered[6] cutpoints;
}
model {
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | 0, cutpoints);
}
";

# ╔═╡ 307e8b19-2d32-5938-a423-d6f29edc60d4
stan12_5 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] A;
	vector[N] I;
	vector[N] C;
}
parameters {
	real bA;
	real bI;
	real bC;
	real bIA;
	real bIC;
	ordered[6] cutpoints;
}
model {
	vector[N] BI = bI + bIA * A + bIC * C;
	vector[N] phi = bA * A + bC * C + BI .* I;
	[bA, bI, bC, bIA, bIC] ~ normal(0, 0.5);
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | phi[i], cutpoints);
}
";

# ╔═╡ 70b45455-f423-5f07-a9af-e9657e59729f
stan12_6 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] action;
	vector[N] intention;
	vector[N] contact;
	array[N] int<lower=1, upper=8> E;
	vector<lower=0>[7] alpha;				// delta prior
}
parameters {
	real bA;
	real bI;
	real bC;
	real bE;
	ordered[6] kappa;
	simplex[7] delta;
}
model {
	vector[8] sum_delta = cumulative_sum(append_row(0, delta));
	vector[N] phi = bE * sum_delta[E] + bA * action + bI * intention + bC * contact;
	[bA, bI, bC, bE] ~ normal(0, 1);
	kappa ~ normal(0, 1.5);
	delta ~ dirichlet(alpha);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | phi[i], kappa);
}
";

# ╔═╡ 4bc2d8d0-ece5-5441-8279-8f78bf4ecbb3
stan12_7 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=7> R;
	array[N] int<lower=1> n;				// how often the row occurs
	vector[N] action;
	vector[N] intention;
	vector[N] contact;
	vector[N] edu_norm;
}
parameters {
	real bA;
	real bI;
	real bC;
	real bE;
	ordered[6] cutpoints;
}
model {
	vector[N] mu = bE * edu_norm + bA * action + bI * intention + bC * contact;
	[bA, bI, bC, bE] ~ normal(0, 1);
	cutpoints ~ normal(0, 1.5);
	for (i in 1:N)
		target += n[i] * ordered_logistic_lpmf(R[i] | mu[i], cutpoints);
}
";

# ╔═╡ 292a5347-7ff9-526e-b361-01aa74158674
if compare_stan
	stan_models = [
		("m12.1", stan12_1, data12_1, post12_1, (params = [Symbol("a.1"), Symbol("a.2"), :phi, :theta], seed = 1)),
		("m12.2", stan12_2, data12_2, post12_2, (method = Sample(delta = 0.95), seed = 1)),
		("m11.11", stan11_11, data12_2, post11_11, (method = Sample(delta = 0.95), seed = 1)),
		("m12.3", stan12_3, (N = N_days, y = manuscripts), posterior_df(r12_3), (seed = 1,)),
		("m12.3_alt", stan12_3_alt, (N = N_days, y = manuscripts), posterior_df(r12_3), (seed = 1,)),
		("m12.4", stan12_4, data12_4, posterior_df(r12_4), (seed = 1,)),
		("m12.5", stan12_5, data12_5, post12_5, (seed = 1,)),
		("m12.6", stan12_6, data12_6, post12_6, (seed = 1,)),
		("m12.7", stan12_7, data12_7, post12_7, (seed = 1,)),
	]
end;

# ╔═╡ 390dce3d-ef05-5a26-8d25-4ca94e881894
if compare_stan
	stan_results = [compare_with_stan(name, prog, data, post; kwargs...)
		for (name, prog, data, post, kwargs) in stan_models]
end;

# ╔═╡ a7f2f9ac-5761-5fcb-aace-9c6c89c79a85
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 54a58d4e-2068-5a32-ac09-34a27da02658
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 5eaed7f6-a38c-5b45-b410-35295918a887
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ 0f495728-89f9-5777-8251-53481552aa06
md" m12.4 fitted with `quap()`: the `dhmc_quap` mode against CmdStan.jl's `quap` mode."

# ╔═╡ 3fbd439b-3fff-5481-90a8-7f5168f9810e
if compare_stan
	let
		qs = quap(stan_results[findfirst(r -> r.timing.model == "m12.4", stan_results)].model;
			data = data12_4, init = (cutpoints = [-2, -1, 0, 1, 2, 2.5],), seed = 1)
		DataFrame(parameter = q12_4.names, mode_dhmc_quap = q12_4.mode,
			mode_stan_quap = [qs.mode[findfirst(==(p), qs.names)] for p in q12_4.names])
	end
end

# ╔═╡ 92ff387e-fbbe-533a-9def-d710d57e26eb
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 0cc361f2-d2cd-5ea0-998d-a45b9b64be67
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ 3740907e-bf80-5021-bf54-bb50da24a918
md" ## 12.6 - Practice."

# ╔═╡ faa56cd2-13b6-5608-8b2f-062d8c1bc618
md" #### Julia code snippet 12.38"

# ╔═╡ 1757f8b2-1289-5de6-a311-25a14cbf1b37
hurricanes = CSV.read(sr_datadir("Hurricanes.csv"), DataFrame)

# ╔═╡ Cell order:
# ╠═8d2edf31-8db7-5035-8bdc-982bf879f4f3
# ╠═2ba017ea-a3b6-5d18-b354-321a5d9ff9e3
# ╠═d4b8fbf6-e4e6-5ea2-b0ae-7bf16d10b10e
# ╟─ad2b33bb-0afd-5d68-9ad3-91222f9b832a
# ╟─1552182d-d097-5350-ac97-c2853d1b5d17
# ╠═2a50a5a4-da5c-519c-867d-730484bb077a
# ╟─1cdc91d3-e854-5b31-88e6-af824f7d5725
# ╟─b8abdd53-6c09-57e7-bfb9-455f052c1bc7
# ╠═60bc92c5-5711-56c9-85a8-538ca4ce3768
# ╠═08eea706-1d89-51ae-8abc-f65c445b2b4c
# ╟─07158262-afc9-5b49-8ac2-a12fccf79732
# ╟─258865ff-d005-5525-96f5-be45f572c928
# ╟─043a96f2-eb6c-5b7e-bf3a-8981ae6551a0
# ╠═bfd5e716-935d-5fcd-8d76-d2b2342a6682
# ╠═c9a4811d-b11b-5f50-868e-6162ddcfbbfa
# ╟─5f4b3d6d-4074-5501-a88a-20ecdfc4269a
# ╟─265a25d9-174e-568c-9496-e8e1599451f5
# ╠═2c7fd86a-8920-5de3-8b2b-f4c8ab7de5cf
# ╟─43a43d62-fce7-5155-b1a1-8c811a1c090b
# ╠═25f56b27-b712-5f97-b1ce-52146c273f71
# ╠═e648b921-06a5-5482-9459-3181a0ba1f2a
# ╟─191d44dd-b900-562c-84ef-d7fdc194297d
# ╠═e1b4790a-de74-51dc-9cc7-47c00f27b6b1
# ╟─c88a3925-5224-533e-b001-c75c2ae6ae66
# ╟─66318867-6e3d-5405-bfff-a00fec790c03
# ╠═a5918a2f-15d7-5a75-8c05-2c0c066c983d
# ╟─0ede6e85-3096-5ad5-b61f-e11c9165bd15
# ╟─8aeeb2cd-468b-5d3d-8c76-9ac1be0e5162
# ╠═795efbe3-ac37-57a3-ae50-4700aa61809f
# ╟─44b02f6f-bbd8-576d-9979-e248d742c4e5
# ╟─82b790c7-0f6d-5613-ae44-262a45481203
# ╟─c2a36b33-d133-5f35-84ae-327a9c6501d8
# ╠═411921a1-8144-55bd-9dca-195bc101bae3
# ╟─983b0461-a245-5670-a533-00072ae082a5
# ╠═bb071b5f-163a-5a2d-ae93-425071e742d0
# ╟─78ce8ec2-18be-5ed6-9028-ea3d921c1f74
# ╟─9f4ef012-f1f4-58f0-a770-9c28232d154c
# ╠═73d01c96-e4c1-5d0b-86ac-06d5759bf651
# ╠═4cea3336-fd70-5f59-ab4a-0924d52c8489
# ╠═6e3aee56-561e-5065-b193-51ede6423604
# ╟─dcd01479-509f-5a73-9fde-bf9e42f5774d
# ╠═96b8c810-001e-5b46-9fbb-34121de1dd02
# ╟─ff2fb7fc-c455-576f-a28e-4688203b999a
# ╠═658fcacc-881c-5941-b848-557a9878021a
# ╟─67738986-2ae8-5e2d-8869-30e7951aa057
# ╟─a358af17-0fad-5092-8fad-b157a258f3cd
# ╟─21c18f5a-9b3e-5c82-b1bc-275b15c2fd90
# ╠═b648df76-8639-5ce0-ab8b-3e9918153af5
# ╟─26b8ca12-491d-5fb7-8da7-aba43ee3d5d0
# ╠═3e18a2f6-3060-5778-8ca7-c35dcfffc1fe
# ╟─ddda5f5c-f419-5ffb-9b5c-62ebeb5da1a2
# ╟─0cda6004-c505-5d50-ba33-36a16d0cee89
# ╠═18688e65-841d-5694-88bb-aaa6e2a2f9d8
# ╠═eff0037e-3ca4-5353-9873-74614fbfdb54
# ╠═88011000-80ef-567d-a80c-1847a14be20a
# ╟─41cf1468-6291-52f3-9014-77b00e8ff64e
# ╟─1647b36b-b524-5e2d-8e63-94274fceb7d9
# ╠═30fd73bf-2d41-5b56-b42e-2815ea8aa6b5
# ╟─aa53f9ae-5786-5dcf-8699-ba7014cb39b1
# ╟─8cece79e-d05e-5eef-b561-28e966bfd821
# ╟─3ab165b1-733c-5706-a416-900398ef2739
# ╟─cbe9886e-f196-5ad0-bf05-d41de4e8ac7d
# ╟─29da3efd-85d8-55c4-85e9-2b8da0a8b3e8
# ╟─5e65bc29-dfe4-5b41-bce8-029714bf5296
# ╟─76e3620f-78b1-5b88-8541-3feb2bdce4c0
# ╠═558bb25d-5ce8-5154-89f8-95f6a817bf86
# ╟─2644a399-726f-5dc4-9ba5-9988758faf55
# ╟─6e20ac6c-4918-5288-b5e1-c2797174f8d0
# ╠═188300b0-699c-5e72-afdc-b2eeec253be1
# ╠═2cb76ba9-b19d-5e88-bdc3-9c83de86b602
# ╟─0f406cd2-bef2-55ae-a4e5-1fe3a18b2452
# ╠═6904d6d1-5a08-5ac2-9de8-46944a9eb2d1
# ╟─d3cd978a-3024-5ae0-a28d-e5b6422061bf
# ╟─63b7ce4f-dddb-56d8-a6b3-3f88c2414a0f
# ╠═c0d3d496-2552-5875-ab3c-d933bc1fe148
# ╠═f516e2de-65f6-5474-bbbc-82bff8d16d46
# ╟─68baf081-e93e-5378-970a-8d180194b000
# ╠═035bd044-33a9-5241-a315-ea4a0cfd2fcf
# ╠═4c2098f1-ebd7-521f-af68-739c5a1e098d
# ╟─c9a909f5-ac96-549c-a20a-e8cc40458a65
# ╠═a538de42-72ee-5c5e-93d8-d54feacb209d
# ╟─5e441341-e475-5780-93f7-0cb5edc5c94d
# ╟─38eee321-efce-5eee-93c2-bdaec6c8e946
# ╠═39be9f33-0bf9-5cf8-85c7-8f080f0530ca
# ╟─b3d4b697-9acc-584f-b8fd-66b9b2bd1f3d
# ╟─4cb9ab3d-bdeb-5536-b7eb-498730ed697d
# ╠═5ef32c51-18cc-5386-a4ff-89e003c081ee
# ╟─3781a68b-8b46-5ef4-914e-01d343fab800
# ╟─ee6fdc1d-7448-5e5d-8790-25b2905ee08a
# ╟─25661515-7575-58cb-89f5-6946e64923fb
# ╠═99224ea7-a5ad-5530-beb9-4cf32fa7ae6d
# ╠═06772783-a03f-5d50-8073-1a8350f1f807
# ╟─451e651e-e399-5bfa-bde2-02d3709d705c
# ╟─534cb234-9738-5f77-939c-e00e3de651a6
# ╟─1955f87e-1f00-5f1a-8c4a-da1cc5f3de1e
# ╠═6cba0852-624c-5f3a-9bb0-534564e80152
# ╟─e30a1e0d-b84b-5855-9c04-5089a7717824
# ╟─4aee1476-0031-5f14-9eba-3f566968e080
# ╟─713f2f2f-34d4-5ba7-b5ff-c961c166f27c
# ╠═a61a31b4-36e6-5934-8535-043f8adf1f3e
# ╠═45871ee8-4cfd-5075-9224-944a716b1fec
# ╠═1b08a1a9-f27b-5306-8016-3db6bbc35803
# ╟─fea6700f-41e9-58a9-8055-5e24a894becf
# ╟─0f4f05df-8a14-5359-a435-ab46b9b53809
# ╠═bd81e893-0a03-5c27-90ae-72123bbf8e9b
# ╟─2e740671-ce17-5b00-8f26-18987bfb4e91
# ╠═fb691689-a0f7-51b5-862d-e21880a814f0
# ╠═90152d9a-a3eb-5a54-9219-2462fb6725e1
# ╟─17a42841-5984-5cad-acbb-989112d83d7d
# ╟─1230d555-bc0b-5ea2-a3b7-20eeb7ef728c
# ╠═84663504-fd07-5046-8447-1c783b63d6b8
# ╟─5b5746aa-a26a-5851-9202-7b8e3e7e32ed
# ╟─5978e2b5-3c43-5900-b1c9-e20bde6fa55d
# ╟─cd752c1a-6a76-5afd-8d0e-cc57f30b97b7
# ╠═d7fae015-8ff9-514b-a1ee-81ebb7554817
# ╟─3009107a-c83b-580e-8ccc-47a65d7caa88
# ╠═d2c3b46b-be83-56e8-9f77-2fd157990530
# ╟─54eff849-501f-5e83-8b9e-8e39ae6be336
# ╠═393dd1a2-4212-515b-b3f9-f219fd5a9f4f
# ╟─61b43120-b4c9-563f-8d62-403e64dd2ebc
# ╠═b175877e-5886-5c86-bf38-38150283dc99
# ╟─fa4e9687-2fd5-5657-8f5a-bdd9b826b10c
# ╟─70a1e483-b008-523f-899e-91df96ffff3f
# ╠═188b0dfa-4800-5905-afd9-052762df2fd6
# ╠═be460cab-ba9f-5df1-b92d-56fb2510523f
# ╟─9293d703-3cbc-54af-9a78-ed9625826cbf
# ╠═04523630-252b-59f2-ae77-327b03fafb21
# ╟─ae05181d-d598-5962-9f1e-8f0a194eac19
# ╟─e7fe50cf-d81b-5a3e-84b1-4bbc95604f09
# ╟─c588f67e-4910-5f81-b7bf-2a2452c041f1
# ╠═fc2a8939-9541-5fd0-a177-55d90e80b370
# ╟─7ceb77fd-2639-50cd-b899-d8d50f96ba8b
# ╟─a3765876-299c-5f86-b5c7-8dc46b1318aa
# ╠═3dc0ce8c-3479-572f-ad7f-b2b31c59bfe1
# ╠═03d052fa-cd0b-5c4f-9316-74df7b9b0951
# ╠═b6e44796-0104-5951-93a1-5c70118765c2
# ╟─0d38c250-c9f6-53b0-a20a-d8d271c92203
# ╟─aa7db870-c8f8-5feb-8074-dd48edf64a99
# ╠═1493ae72-853c-4dbd-80cf-d6c0e525e561
# ╠═2e7b01c4-5900-48df-a91d-884c0bc6f005
# ╠═08bed4c2-aee1-57b4-83a4-aa4a04159749
# ╠═0dc482a5-bec8-5b6e-93f4-ce6f1d716616
# ╠═ed153b16-3efd-587b-b802-8785431d6ee1
# ╠═dc7c6c0b-4bce-53e6-baee-e811aa1f25c9
# ╠═367335aa-c96e-584b-8f30-b2a1d85ac1f3
# ╠═12d6c01f-357d-5a82-a7ef-e83f7b7c2f67
# ╠═307e8b19-2d32-5938-a423-d6f29edc60d4
# ╠═70b45455-f423-5f07-a9af-e9657e59729f
# ╠═4bc2d8d0-ece5-5441-8279-8f78bf4ecbb3
# ╠═292a5347-7ff9-526e-b361-01aa74158674
# ╠═390dce3d-ef05-5a26-8d25-4ca94e881894
# ╠═a7f2f9ac-5761-5fcb-aace-9c6c89c79a85
# ╟─54a58d4e-2068-5a32-ac09-34a27da02658
# ╠═5eaed7f6-a38c-5b45-b410-35295918a887
# ╟─0f495728-89f9-5777-8251-53481552aa06
# ╠═3fbd439b-3fff-5481-90a8-7f5168f9810e
# ╟─92ff387e-fbbe-533a-9def-d710d57e26eb
# ╠═0cc361f2-d2cd-5ea0-998d-a45b9b64be67
# ╟─3740907e-bf80-5021-bf54-bb50da24a918
# ╟─faa56cd2-13b6-5608-8b2f-062d8c1bc618
# ╠═1757f8b2-1289-5de6-a311-25a14cbf1b37
