### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ c30c243b-9e1d-56d9-9a8c-3c8bb2c42485
using Pkg

# ╔═╡ 619d074e-1516-530c-9dc1-1b9b0f8f09b4
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ febabed1-f5e0-5863-889b-daa4ec4eba96
begin
	# Graphics related
	using CairoMakie

	# Project support libraries
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ b8507c89-141e-540d-a921-45e23c5e5edc
md" ## 10 - Big entropy and the generalized linear model (DynamicHMC)."

# ╔═╡ ac2867fb-65e1-564d-8d77-6d3ac488a58e
md" ##### Set page layout for notebook."

# ╔═╡ 2bf82bc1-00ed-54f5-bb7c-4d77def1e3e5
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 6097b201-7bb3-54a3-892a-0078fd330ab6
md"
!!! note
	The book has no models in this chapter. At the end, not in the book, two small generalized linear models are fitted with DynamicHMC and compared with Stan. Lines starting with `R:` show the values the R snippets give.
"

# ╔═╡ af28cd62-ecaa-506a-9575-8ca20ef8b4ea
md" ## 10.1 - Maximum entropy."

# ╔═╡ 6b8fc75e-509c-58b2-aab6-43793ddc15f1
md" #### Julia code snippet 10.1"

# ╔═╡ a4b4352d-548b-5fe5-bb17-54b81837e214
md" Five ways to put 10 pebbles in 5 buckets."

# ╔═╡ 1599743a-2f83-5e91-a543-7112f82f187f
pebbles = (
	A = [0, 0, 10, 0, 0],
	B = [0, 1, 8, 1, 0],
	C = [0, 2, 6, 2, 0],
	D = [1, 2, 4, 2, 1],
	E = [2, 2, 2, 2, 2],
)

# ╔═╡ c75df347-c624-5eab-ad38-c89a48c24b5a
md" #### Julia code snippet 10.2"

# ╔═╡ eb0f0bce-c704-5ba8-97f4-d0d02f187d8b
pebbles_norm = map(q -> q ./ sum(q), pebbles)

# ╔═╡ 67fe1d71-bba1-53cf-bc44-bd5f448b5f47
md" #### Julia code snippet 10.3"

# ╔═╡ 1b21082d-654b-5e0e-9b8b-f91a94480141
# Information entropy. A probability of 0 contributes 0.
info_entropy(p) = sum(x -> x == 0 ? 0.0 : -x * log(x), p)

# ╔═╡ 5db5aae8-2091-5897-ad42-11c90b74d3ce
H_pebbles = map(info_entropy, pebbles_norm)

# ╔═╡ 5ccadba5-705d-5715-a5a1-0b5c9cbddd89
md" R: 0.00, 0.64, 0.95, 1.47, 1.61."

# ╔═╡ a913cbf8-0f4b-5390-9203-01c8e0d9d19d
md" #### Julia code snippet 10.4"

# ╔═╡ bf6fb7f7-7b1e-56c0-95c5-724b84fd957c
md" The number of ways to get each distribution, as a logarithm per pebble."

# ╔═╡ eba67382-0821-5b0a-9756-0ee1ccb631f0
begin
	ways = [1, 90, 1260, 37800, 113400]
	logwayspp = log.(ways) ./ 10
end

# ╔═╡ 4a5304f2-39b4-5a45-8535-395370feabee
md" R: 0.00, 0.45, 0.71, 1.05, 1.16."

# ╔═╡ 665b40f1-60a6-58d7-873d-ce105f54ca01
md" The counts need not be looked up: they are the multinomial coefficients."

# ╔═╡ e756e036-1d75-5b2f-aa9d-36c3a30ed5a3
[factorial(10) ÷ prod(factorial, q) for q in pebbles]

# ╔═╡ 1700a289-a0e5-55bf-8049-969249de394d
md" The distribution that can happen in the most ways is also the one with the largest entropy."

# ╔═╡ ca23bb65-4260-56c1-82de-7b99efafe8b0
let
	f = Figure(size = (900, 600))
	ways_text = string.(ways) .* [" way"; fill(" ways", 4)]
	for (i, name) in enumerate(keys(pebbles))
		row, col = fldmod1(i, 3)
		ax = Axis(f[row, col]; title = "$name: $(ways_text[i])", xlabel = "bucket",
			ylabel = "pebbles", limits = (0.4, 5.6, 0, 10.5), xticks = 1:5)
		barplot!(ax, 1:5, pebbles[name]; color = (:darkblue, 0.6))
	end
	ax = Axis(f[2, 3]; xlabel = "log(ways) per pebble", ylabel = "entropy",
		limits = (-0.1, 1.35, -0.3, 1.8))
	H = collect(values(H_pebbles))
	slope = (logwayspp'logwayspp) \ (logwayspp'H)
	lines!(ax, [0, 1.25], slope .* [0, 1.25]; color = :grey, linestyle = :dash)
	scatter!(ax, logwayspp, H; color = :darkblue)
	text!(ax, logwayspp, H; text = collect(string.(keys(pebbles))),
		offset = (8, -4), align = (:left, :top))
	f
end

# ╔═╡ 8a6b89ee-acfd-5ba5-a7ae-6dd9b8f1d81a
md" ### 10.1.1 - Gaussian."

# ╔═╡ f4ae24a3-d7ae-59ed-a6f2-ca88357c1b74
md" The book has no code here. Its point: among all distributions with the same variance, the Gaussian has the largest entropy. Below, generalized normal distributions with a variance of 1. A shape of 2 is the Gaussian."

# ╔═╡ ba77eddc-24ef-55c9-a8e6-fe5a1e5b531b
let
	# Generalized normal with shape β, scaled to a variance of 1
	gnormal(β) = PGeneralizedGaussian(0, 1 / std(PGeneralizedGaussian(0, 1, β)), β)
	dens(x, β) = pdf(gnormal(β), x)
	H(β) = entropy(gnormal(β))

	f = Figure(size = (900, 380))
	ax1 = Axis(f[1, 1]; xlabel = "value", ylabel = "Density")
	xs = -4:0.01:4
	for (β, color) in zip([1.0, 1.5, 4.0], [:grey75, :grey55, :grey30])
		lines!(ax1, xs, dens.(xs, β); color, label = "shape $β")
	end
	lines!(ax1, xs, dens.(xs, 2); color = :darkblue, linewidth = 3, label = "shape 2.0")
	axislegend(ax1; labelsize = 12)

	ax2 = Axis(f[1, 2]; xlabel = "shape", ylabel = "entropy")
	βs = 1:0.02:4
	lines!(ax2, βs, H.(βs); color = :black)
	vlines!(ax2, [2]; color = :grey, linestyle = :dash)
	scatter!(ax2, [2], [H(2)]; color = :darkblue)
	f
end

# ╔═╡ 9e5409cf-9d1b-5933-a88a-f53b5674a2d9
md" ### 10.1.2 - Binomial."

# ╔═╡ 5dfc66a0-1d7c-59e4-9665-82bf39f727ba
md" #### Julia code snippet 10.5"

# ╔═╡ 68b02754-f78c-52e7-a3d9-8f559a536c58
md" Two draws from a bag of blue and white marbles can come out as ww, bw, wb or bb. Four candidate distributions of these outcomes, all with an expected value of 1 blue marble."

# ╔═╡ 4462fb42-e53c-553b-9de7-b74244bea9d2
begin
	candidates = [
		[1/4, 1/4, 1/4, 1/4],
		[2/6, 1/6, 1/6, 2/6],
		[1/6, 2/6, 2/6, 1/6],
		[1/8, 4/8, 2/8, 1/8],
	]
	[sum(p .* [0, 1, 1, 2]) for p in candidates]
end

# ╔═╡ e8a35e49-3bb2-5313-aacf-1982bfc76366
md" R: 1, 1, 1, 1."

# ╔═╡ dc869bdc-fb07-52ef-8448-ce6029aab6b0
md" #### Julia code snippet 10.6"

# ╔═╡ 91b51f2f-8019-5944-acc8-8e565c7c70f5
info_entropy.(candidates)

# ╔═╡ 84391993-daba-545f-a8e0-687dd7bfc1ff
md" R: 1.386, 1.330, 1.330, 1.213. The first one, the binomial distribution, has the largest entropy."

# ╔═╡ 1166fc0d-ba4f-5d44-b613-840da2a5fb18
md" #### Julia code snippet 10.7"

# ╔═╡ cece60d7-5076-57a2-a8e7-cdc6b97c3ada
# The binomial distribution with an expected value of 1.4 blue marbles in 2 draws
binom_A = let p = 0.7
	[(1 - p)^2, p * (1 - p), (1 - p) * p, p^2]
end

# ╔═╡ 3cba99ea-d0b6-5421-937e-24a6836a90dc
md" R: 0.09, 0.21, 0.21, 0.49."

# ╔═╡ a0bd1bf1-4032-5a94-bfe9-1bb39e83fbd9
md" #### Julia code snippet 10.8"

# ╔═╡ c19a8d21-9d10-57fe-b502-b5d5339e4fce
info_entropy(binom_A)

# ╔═╡ dfe05ca5-7d27-5f9e-8e44-0b3357300d72
md" R: 1.2217."

# ╔═╡ 620d7b87-7485-5622-9a28-debddd915575
md" #### Julia code snippet 10.9"

# ╔═╡ 9b202c06-07f1-5698-973e-3ba3b0bb1fd4
# Simulate a random distribution of the four outcomes with expected value `G`
function sim_p(G = 1.4)
	x1, x2, x3 = rand(3)
	x4 = (G * (x1 + x2 + x3) - x2 - x3) / (2 - G)
	p = [x1, x2, x3, x4] ./ (x1 + x2 + x3 + x4)
	(H = info_entropy(p), p = p)
end

# ╔═╡ 29ed8110-3800-528a-809e-8c60657f76c7
md" #### Julia code snippet 10.10"

# ╔═╡ e80537b8-a62e-597d-90d9-6574ad625d4b
begin
	Random.seed!(10)
	sims = [sim_p(1.4) for _ in 1:100_000]
end;

# ╔═╡ e3c17d5b-1b0c-5f81-a016-b4b2fcd65125
md" #### Julia code snippet 10.11"

# ╔═╡ fdcebea3-1d51-5f0e-95b4-4b5e1fe8dfef
begin
	entropies = [s.H for s in sims]
	distributions = [s.p for s in sims]
end;

# ╔═╡ f6d0314a-b471-561d-adfc-56bcfbbfe48c
md" Left: the entropies of the simulated distributions. Right: the distributions marked on the left."

# ╔═╡ 6e638870-5d37-5b19-b1b9-77bb85fbd158
let
	order = sortperm(entropies)
	# A to D: from the largest entropy to the smallest
	marks = order[round.(Int, [1, 0.5, 0.1, 0] .* (length(order) - 1)) .+ 1]

	f = Figure(size = (950, 420))
	ax = Axis(f[1, 1]; xlabel = "Entropy", ylabel = "Density",
		title = "100,000 distributions with expected value 1.4")
	density!(ax, entropies; bandwidth = 0.004, npoints = 1000, color = (:darkblue, 0.2),
		strokecolor = :darkblue, strokewidth = 1.5)
	vlines!(ax, entropies[marks]; color = :grey, linestyle = :dash)
	text!(ax, entropies[marks], fill(7.3, 4); text = ["A", "B", "C", "D"],
		offset = (-4, 0), align = (:right, :center))
	ylims!(ax, 0, 7.8)

	g = f[1, 2] = GridLayout()
	for (i, m) in enumerate(marks)
		row, col = fldmod1(i, 2)
		axd = Axis(g[row, col]; title = "$("ABCD"[i]): H = $(round(entropies[m]; digits = 3))",
			xticks = (1:4, ["ww", "bw", "wb", "bb"]), limits = (0.6, 4.4, 0, 0.8))
		scatterlines!(axd, 1:4, distributions[m]; color = :darkblue)
	end
	f
end

# ╔═╡ 7c3ccc9e-a22d-58bd-838c-ce82afb8f29f
md" #### Julia code snippet 10.12"

# ╔═╡ 1ae55a3e-551b-59bd-b4cf-6fbe59089f2b
maximum(entropies)

# ╔═╡ ccc77a72-47b1-5766-8d1a-8a1cfc688258
md" R: 1.2217, the entropy of the binomial distribution."

# ╔═╡ b4ac9c44-bba6-5fde-9ace-e70a65d95dbc
md" #### Julia code snippet 10.13"

# ╔═╡ cb28ff0d-5bca-519a-bcd5-38bc22c67444
distributions[argmax(entropies)]

# ╔═╡ 1730fda0-59f2-5f5f-bf1c-dbfaac54ca1f
md" R: 0.09, 0.21, 0.21, 0.49 (approximately, as it is the best of random draws). Nearly the binomial distribution of snippet 10.7."

# ╔═╡ ac54f16f-0a5e-5a5c-8d57-e63b99cdcc6e
md" ## 10.2 - Generalized linear models."

# ╔═╡ 545835c9-e1de-586c-8076-4799727e703c
md"
The rest of the chapter has no code snippets. It replaces the Gaussian likelihood by another member of the exponential family, and uses a link function to connect the likelihood's parameter to a linear model:

| Outcome | Likelihood | Usual link | Chapter |
|:--------|:-----------|:-----------|:--------|
| Real number | Normal | identity | 4 |
| Count with a known maximum | Binomial | logit | 11 |
| Count without a known maximum | Poisson | log | 11 |
| Several unordered categories | Multinomial | softmax | 11 |
| Time until an event | Exponential, Gamma | log | – |
"

# ╔═╡ bea45504-1699-5244-b274-c81f260cbc35
md" The two most common links. On the left a straight line on the log-odds scale becomes a probability between 0 and 1, on the right a straight line on the log scale becomes a positive number."

# ╔═╡ 8be9c9fb-e7c6-59bf-9657-e2ef3a2283d9
let
	xs = -1:0.01:1
	f = Figure(size = (900, 650))
	for (col, name, scale, inverse, eta) in [
			(1, "logit link", "log-odds", logistic, 4 .* xs),
			(2, "log link", "log measurement", exp, 2.3 .* xs)]
		grid = range(extrema(eta)...; length = 9)
		ax1 = Axis(f[1, col]; title = name, xlabel = "x", ylabel = scale)
		hlines!(ax1, grid; color = :grey80)
		lines!(ax1, xs, eta; color = :darkblue, linewidth = 2)
		ax2 = Axis(f[2, col]; xlabel = "x",
			ylabel = col == 1 ? "probability" : "original measurement")
		hlines!(ax2, inverse.(grid); color = :grey80)
		lines!(ax2, xs, inverse.(eta); color = :darkblue, linewidth = 2)
		for ax in (ax1, ax2)
			hidedecorations!(ax; label = false, ticklabels = false, ticks = false)
		end
	end
	f
end

# ╔═╡ cdb1f575-7bca-5e4c-b4e5-43aa135a7cab
md" The horizontal lines are equally spaced on the scale of the linear model (top), but not on the scale of the outcome (bottom). So a change in x does not always cause the same change in the outcome."

# ╔═╡ 2ecab385-d69d-59de-9d3d-375c3e40317d
md" ### Not in the book: two generalized linear models with DynamicHMC."

# ╔═╡ 1ecc7784-be44-500d-9189-7da004a4643f
md"""
Chapter 11 fits these models to real data. Here, to see the two links at work, a binomial model with a logit link and a Poisson model with a log link are fitted to simulated data. Each is shown as a Stan model, followed by its DynamicHMC model. `binomial_logit_lpmf` and `poisson_log_lpmf` from StatisticalRethinking.jl are Stan's `binomial_logit` and `poisson_log`: the likelihood on the scale of the linear model, which avoids rounding a probability to 0 or 1.
"""

# ╔═╡ 634b9b19-5226-552a-9948-c6903c7505ec
begin
	# Simulated data: 50 groups of 10 trials, and 50 counts
	rng10 = Xoshiro(10)
	x10 = randn(rng10, 50)
	n10 = fill(10, 50)
	k10 = [rand(rng10, Binomial(10, logistic(-0.5 + 1.2 * x))) for x in x10]
	y10 = [rand(rng10, Poisson(exp(1.0 + 0.5 * x))) for x in x10]
	data10_1 = (N = 50, n = n10, k = k10, x = x10)
	data10_2 = (N = 50, y = y10, x = x10)
end;

# ╔═╡ 1a217b86-b519-593d-82dd-1e6b99728cda
md"""
A binomial model with a logit link, `logit(p) = a + b * x`. The data were simulated with `a = -0.5`, `b = 1.2`:

```stan
data {
	int N;
	array[N] int n;
	array[N] int k;
	vector[N] x;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 1);
	k ~ binomial_logit(n, a + b * x);
}
```
"""

# ╔═╡ 2aebc10e-b9ca-5078-8ac6-c0f296ce8e6f
begin
	struct M10_1
		n::Vector{Int}
		k::Vector{Int}
		x::Vector{Float64}
	end

	(m::M10_1)(θ) = logpdf(Normal(0, 1.5), θ.a) + logpdf(Normal(0, 1), θ.b) +
		sum(binomial_logit_lpmf(m.k[i], m.n[i], θ.a + θ.b * m.x[i]) for i in eachindex(m.k))

	m10_1 = M10_1(n10, k10, x10)
	t10_1 = as((a = asℝ, b = asℝ))
end;

# ╔═╡ f4827a24-52c7-55cd-b3c2-158d85ebe867
begin
	r10_1 = dhmc_sample(m10_1, t10_1; rng = Xoshiro(101))
	post10_1_df = posterior_df(r10_1)
	dhmc_summary(r10_1)
end

# ╔═╡ 9bea9626-e434-5f8d-8989-705f5517ac7e
md"""
A Poisson model with a log link, `log(lambda) = a + b * x`. The data were simulated with `a = 1`, `b = 0.5`:

```stan
data {
	int N;
	array[N] int y;
	vector[N] x;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 0.5);
	y ~ poisson_log(a + b * x);
}
```
"""

# ╔═╡ 32f862dd-fe96-5a69-a639-954be1bac40d
begin
	struct M10_2
		y::Vector{Int}
		x::Vector{Float64}
	end

	(m::M10_2)(θ) = logpdf(Normal(0, 1.5), θ.a) + logpdf(Normal(0, 0.5), θ.b) +
		sum(poisson_log_lpmf(m.y[i], θ.a + θ.b * m.x[i]) for i in eachindex(m.y))

	m10_2 = M10_2(y10, x10)
	t10_2 = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 44a8941c-1ce9-5eb6-9b84-48b4a9cfeafb
begin
	r10_2 = dhmc_sample(m10_2, t10_2; rng = Xoshiro(102))
	post10_2_df = posterior_df(r10_2)
	dhmc_summary(r10_2)
end

# ╔═╡ c8be0d8b-df12-57d0-a403-dbef47152967
md" The linear models `a + b * x` are straight lines; through the inverse links the expected outcomes are not. The posterior mean and 89% interval of the probability (left) and of the expected count (right), with the data:"

# ╔═╡ 9b260cd5-92d8-5684-a1f7-f57fef5124ba
let
	xs = range(-2.5, 2.5; length = 50)
	f = Figure(size = (900, 400))
	for (col, post, inverse, data, ylabel) in [
			(1, post10_1_df, logistic, k10 ./ n10, "proportion k / n"),
			(2, post10_2_df, exp, y10, "count y")]
		ax = Axis(f[1, col]; xlabel = "x", ylabel,
			title = col == 1 ? "binomial, logit link" : "Poisson, log link")
		mu = inverse.(post.a .+ post.b .* xs')
		bounds = [PI(c) for c in eachcol(mu)]
		band!(ax, xs, first.(bounds), last.(bounds); color = (:darkblue, 0.2))
		lines!(ax, xs, vec(mean(mu; dims = 1)); color = :darkblue, linewidth = 2)
		scatter!(ax, x10, data; color = :black, markersize = 6)
	end
	f
end

# ╔═╡ d7945e5f-954f-5f5c-bf7a-c09c076c702f
md"""
#### The Stan models with CmdStan.jl, for comparison

The two Stan models against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 52f4a31b-7842-48e6-ac0b-7fa4212d4684
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 7d852c73-4287-4d2c-b686-cc828e78bf54
if compare_stan
	using CmdStan
end

# ╔═╡ e0877f8b-2042-56ac-b7f6-98d1a96bc51e
stan10_1 = "
data {
	int N;
	array[N] int n;
	array[N] int k;
	vector[N] x;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 1);
	k ~ binomial_logit(n, a + b * x);
}
";

# ╔═╡ 6690d258-f7ec-59db-90e6-208f1604436d
stan10_2 = "
data {
	int N;
	array[N] int y;
	vector[N] x;
}
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1.5);
	b ~ normal(0, 0.5);
	y ~ poisson_log(a + b * x);
}
";

# ╔═╡ c9486f92-df9f-5e9c-b848-37add01718c3
if compare_stan
	stan_results = [compare_with_stan("m10.1", stan10_1, data10_1, post10_1_df),
		compare_with_stan("m10.2", stan10_2, data10_2, post10_2_df)]
end;

# ╔═╡ 70491698-7325-5f79-ae17-54dcf07e6136
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ b5818ac1-71d1-5666-ba64-c62c72835c8f
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 9ffdf137-4040-56c6-997a-71e1964a1fb2
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ dcc0f73a-e953-57c9-ab5d-75efa8fb7122
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 45a6016c-16ba-5751-baa0-c697921a4758
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═c30c243b-9e1d-56d9-9a8c-3c8bb2c42485
# ╠═619d074e-1516-530c-9dc1-1b9b0f8f09b4
# ╠═febabed1-f5e0-5863-889b-daa4ec4eba96
# ╟─b8507c89-141e-540d-a921-45e23c5e5edc
# ╟─ac2867fb-65e1-564d-8d77-6d3ac488a58e
# ╠═2bf82bc1-00ed-54f5-bb7c-4d77def1e3e5
# ╟─6097b201-7bb3-54a3-892a-0078fd330ab6
# ╟─af28cd62-ecaa-506a-9575-8ca20ef8b4ea
# ╟─6b8fc75e-509c-58b2-aab6-43793ddc15f1
# ╟─a4b4352d-548b-5fe5-bb17-54b81837e214
# ╠═1599743a-2f83-5e91-a543-7112f82f187f
# ╟─c75df347-c624-5eab-ad38-c89a48c24b5a
# ╠═eb0f0bce-c704-5ba8-97f4-d0d02f187d8b
# ╟─67fe1d71-bba1-53cf-bc44-bd5f448b5f47
# ╠═1b21082d-654b-5e0e-9b8b-f91a94480141
# ╠═5db5aae8-2091-5897-ad42-11c90b74d3ce
# ╟─5ccadba5-705d-5715-a5a1-0b5c9cbddd89
# ╟─a913cbf8-0f4b-5390-9203-01c8e0d9d19d
# ╟─bf6fb7f7-7b1e-56c0-95c5-724b84fd957c
# ╠═eba67382-0821-5b0a-9756-0ee1ccb631f0
# ╟─4a5304f2-39b4-5a45-8535-395370feabee
# ╟─665b40f1-60a6-58d7-873d-ce105f54ca01
# ╠═e756e036-1d75-5b2f-aa9d-36c3a30ed5a3
# ╟─1700a289-a0e5-55bf-8049-969249de394d
# ╠═ca23bb65-4260-56c1-82de-7b99efafe8b0
# ╟─8a6b89ee-acfd-5ba5-a7ae-6dd9b8f1d81a
# ╟─f4ae24a3-d7ae-59ed-a6f2-ca88357c1b74
# ╠═ba77eddc-24ef-55c9-a8e6-fe5a1e5b531b
# ╟─9e5409cf-9d1b-5933-a88a-f53b5674a2d9
# ╟─5dfc66a0-1d7c-59e4-9665-82bf39f727ba
# ╟─68b02754-f78c-52e7-a3d9-8f559a536c58
# ╠═4462fb42-e53c-553b-9de7-b74244bea9d2
# ╟─e8a35e49-3bb2-5313-aacf-1982bfc76366
# ╟─dc869bdc-fb07-52ef-8448-ce6029aab6b0
# ╠═91b51f2f-8019-5944-acc8-8e565c7c70f5
# ╟─84391993-daba-545f-a8e0-687dd7bfc1ff
# ╟─1166fc0d-ba4f-5d44-b613-840da2a5fb18
# ╠═cece60d7-5076-57a2-a8e7-cdc6b97c3ada
# ╟─3cba99ea-d0b6-5421-937e-24a6836a90dc
# ╟─a0bd1bf1-4032-5a94-bfe9-1bb39e83fbd9
# ╠═c19a8d21-9d10-57fe-b502-b5d5339e4fce
# ╟─dfe05ca5-7d27-5f9e-8e44-0b3357300d72
# ╟─620d7b87-7485-5622-9a28-debddd915575
# ╠═9b202c06-07f1-5698-973e-3ba3b0bb1fd4
# ╟─29ed8110-3800-528a-809e-8c60657f76c7
# ╠═e80537b8-a62e-597d-90d9-6574ad625d4b
# ╟─e3c17d5b-1b0c-5f81-a016-b4b2fcd65125
# ╠═fdcebea3-1d51-5f0e-95b4-4b5e1fe8dfef
# ╟─f6d0314a-b471-561d-adfc-56bcfbbfe48c
# ╠═6e638870-5d37-5b19-b1b9-77bb85fbd158
# ╟─7c3ccc9e-a22d-58bd-838c-ce82afb8f29f
# ╠═1ae55a3e-551b-59bd-b4cf-6fbe59089f2b
# ╟─ccc77a72-47b1-5766-8d1a-8a1cfc688258
# ╟─b4ac9c44-bba6-5fde-9ace-e70a65d95dbc
# ╠═cb28ff0d-5bca-519a-bcd5-38bc22c67444
# ╟─1730fda0-59f2-5f5f-bf1c-dbfaac54ca1f
# ╟─ac54f16f-0a5e-5a5c-8d57-e63b99cdcc6e
# ╟─545835c9-e1de-586c-8076-4799727e703c
# ╟─bea45504-1699-5244-b274-c81f260cbc35
# ╠═8be9c9fb-e7c6-59bf-9657-e2ef3a2283d9
# ╟─cdb1f575-7bca-5e4c-b4e5-43aa135a7cab
# ╟─2ecab385-d69d-59de-9d3d-375c3e40317d
# ╟─1ecc7784-be44-500d-9189-7da004a4643f
# ╠═634b9b19-5226-552a-9948-c6903c7505ec
# ╟─1a217b86-b519-593d-82dd-1e6b99728cda
# ╠═2aebc10e-b9ca-5078-8ac6-c0f296ce8e6f
# ╠═f4827a24-52c7-55cd-b3c2-158d85ebe867
# ╟─9bea9626-e434-5f8d-8989-705f5517ac7e
# ╠═32f862dd-fe96-5a69-a639-954be1bac40d
# ╠═44a8941c-1ce9-5eb6-9b84-48b4a9cfeafb
# ╟─c8be0d8b-df12-57d0-a403-dbef47152967
# ╠═9b260cd5-92d8-5684-a1f7-f57fef5124ba
# ╟─d7945e5f-954f-5f5c-bf7a-c09c076c702f
# ╠═52f4a31b-7842-48e6-ac0b-7fa4212d4684
# ╠═7d852c73-4287-4d2c-b686-cc828e78bf54
# ╠═e0877f8b-2042-56ac-b7f6-98d1a96bc51e
# ╠═6690d258-f7ec-59db-90e6-208f1604436d
# ╠═c9486f92-df9f-5e9c-b848-37add01718c3
# ╠═70491698-7325-5f79-ae17-54dcf07e6136
# ╟─b5818ac1-71d1-5666-ba64-c62c72835c8f
# ╠═9ffdf137-4040-56c6-997a-71e1964a1fb2
# ╟─dcc0f73a-e953-57c9-ab5d-75efa8fb7122
# ╠═45a6016c-16ba-5751-baa0-c697921a4758
