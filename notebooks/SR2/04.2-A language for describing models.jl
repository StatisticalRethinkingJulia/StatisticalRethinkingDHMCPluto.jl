### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 237d7ab2-5f67-4e32-9bc9-ab31822e6153
using Pkg

# ╔═╡ 0b107122-77df-42a9-ad01-6866b2772ff6
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 2c8ee8a7-9ff4-474e-bd71-24f0cfa8d979
begin
    # General packages
    using LaTeXStrings

	# Graphics related packages
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ f8863350-54c3-4514-b610-7d22cfcc99bc
md" ## Chapter 4.2 A language for describing models."

# ╔═╡ f0c75a74-e4c8-4f50-9c82-89c139953607
md" ##### Set page layout for notebook."

# ╔═╡ 68cf61a8-bd84-42db-9c65-62635f086fe1
notebook_layout(left = "max(5px, 5%)", right = "max(10px, 37%)")

# ╔═╡ 4949ff9b-7d64-496d-8366-c5e27cff0c8a
md"In the book and associated R package `rethinking` statistical models are defined as illustrated below:
```
flist <- alist(
  height ~ dnorm( mu , sigma ) ,
  mu <- a + b*weight ,
  a ~ dnorm( 156 , 100 ) ,
  b ~ dnorm( 0 , 10 ) ,
  sigma ~ dunif( 0 , 50 )
)
```
"

# ╔═╡ c68300fb-d0f0-4967-8c73-85a648acb2b9
md"The author of the book states: *If that (the statistical model) doesn't make much sense, good. ... you're holding the right textbook, since this book teaches you how to read and write these mathematical descriptions* (page 77).
The Pluto notebooks in StatisticalRethinkingDHMCPluto are intended to allow experimenting with this learning process using [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) and [Julia](https://julialang.org).
In the R package `rethinking`, posterior values can be approximated by

```
# Simulate quadratic approximation (for simpler models)
m4.31 <- quap(flist, data=d2)
```
"

# ╔═╡ 8dc78e77-991e-4b15-bdd2-9281cc2b87f6
md"
or, in the second half of the book, generated using Stan by:
```
# Generate a Stan model and run a simulation
m4.32 <- ulam(flist, data=d2)
```
StatisticalRethinkingCmdStanPluto replaces R's `ulam()` by Stan through CmdStan.jl. In StatisticalRethinkingDHMCPluto each Stan model is translated to a Julia function and sampled with DynamicHMC.jl's NUTS sampler, the same algorithm Stan uses. Every notebook ends with the Stan version of its models, to check the translation."

# ╔═╡ a907a2d3-278d-4124-a2e5-3015ae8ad715
md"
!!! note
	A DynamicHMC.jl model is plain Julia: it shows every detail of the model, as a Stan program does, rather than the compact `alist`s of the book. If your preference is to use something closer to the `alist`s, Turing.jl is a better alternative, e.g. see [SR2TuringPluto](https://github.com/StatisticalRethinkingJulia/SR2TuringPluto.jl).
"

# ╔═╡ e53afc83-3c8b-4bd4-8f1c-7ac28e52fe15
md" ##### Introduction to a DynamicHMC.jl model"

# ╔═╡ bdb9310a-538c-4c37-92cd-94c414cd00a6
md"This model represents N experiments each tossing a globe n times and recording the number of times the globe lands on water (`W`) in an array `k`."

# ╔═╡ 94e9f4dd-819d-46e6-b3cb-f39b4f7635b8
md"R's `rethinking` model is defined as:
```
flist <- alist(
  theta ~ Uniform(0, 1)
  k ~ Binomial(n, theta)
)
```"

# ╔═╡ 5a50c07a-b0f7-4f14-af96-e83bb1fe0442
md"""
In the Stan language, as in StatisticalRethinkingCmdStanPluto, it is written in three blocks:

```stan
// Inferring a rate
data {
  int N;
  int<lower=1> n;
  array[N] int<lower=0> k;
}
parameters {
  real<lower=0,upper=1> theta;
}
model {
  // Prior distribution for θ
  theta ~ uniform(0, 1);
  // Observed Counts
  k ~ binomial(n, theta);
}
```

A DynamicHMC.jl model has the same three parts, written in Julia:

| Stan block | Julia |
|:-----------|:------|
| `data` | the fields of a struct |
| `parameters`, with their constraints | a transformation from TransformVariables.jl |
| `model` | a function of the struct and the parameters that returns the log posterior density |
"""

# ╔═╡ e0af44df-49a7-45f3-973e-2db6fef0a9b3
md"""
**The data.** Variables known (chosen or observed) are the data; as explained in section 2.3 of the book (*'Components of the model'*), variables can be observable or unobservable. Here these are the number of tosses in each experiment, `n`, and the number of times the globe landed on water in each experiment, `k`. Stan also needs the number of experiments, `N`; in Julia that is `length(k)`.
"""

# ╔═╡ 252f7457-a6ff-4b57-aa58-8ab8ed2155da
struct M1_1
	n::Int                # Number of tosses in each experiment
	k::Vector{Int}        # Number of times the globe lands on water
end

# ╔═╡ 4a4e824b-6ec1-4c44-b1e3-81713ed901dd
md"""
**The model.** In this golem, theta, the fraction of water on the globe surface, is assumed to generate the probability a toss lands on `W`. Theta cannot be observed and is the parameter of interest.

The model is a method that makes the struct callable. It receives the parameters as a NamedTuple `θ` and returns the log of the prior times the likelihood. Each `~` statement of the Stan model becomes a `logpdf` term:
"""

# ╔═╡ aba8f86d-1175-4bf3-8b48-a85702e7b4d5
function (m::M1_1)(θ)
	(; theta) = θ
	# Prior distribution for θ: theta ~ uniform(0, 1)
	lp = logpdf(Uniform(0, 1), theta)
	# Observed counts: k ~ binomial(n, theta)
	for k in m.k
		lp += logpdf(Binomial(m.n, theta; check_args = false), k)
	end
	lp
end

# ╔═╡ 440df72c-64c3-4bfa-8f62-3c4f150a0625
md"""
`check_args = false` stops `Binomial` from refusing a `theta` that rounds to exactly 0 or 1 while the sampler is warming up; the log density there is `-Inf`, and the step is rejected, as in Stan.

**The parameters.** We know theta is a probability, between 0 and 1. Stan declares this as `real<lower=0,upper=1> theta`. DynamicHMC samples on an unconstrained scale, so a transformation maps the real line onto (0, 1); `as𝕀` is that transformation:
"""

# ╔═╡ c74a0cf2-cf87-49e9-b43d-e58757369ea0
t1_1 = as((theta = as𝕀,))

# ╔═╡ 0a2ead3a-4496-44ae-8f0b-80e2a641d856
md"""
The sampler never sees a `theta` outside (0, 1). The transformation also adds the log of its Jacobian to the log density, so the model is written on the scale of `theta`, as in Stan.
"""

# ╔═╡ 03238e4d-7247-4a7e-913d-92d15b42da1c
md"
!!! note
	The names of distributions are not identical between Stan, R and Julia. Stan uses lower case (`binomial`), R uses `d` + name (`dbinom`), Julia uses the Distributions.jl type (`Binomial`). Parameterizations can also differ, e.g. Stan's `exponential(rate)` is Julia's `Exponential(1 / rate)`; see `docs/Translation.md`.
"

# ╔═╡ 4ee6c8f8-b698-4fca-b894-1f502e5fd879
md" ##### Running a DynamicHMC.jl model in Julia."

# ╔═╡ 76dd58a2-e4f6-4e78-884a-569dcfd69a62
md"1. Simulate the results of N repetitions of 9 tosses."

# ╔═╡ dc80bb6c-eed0-4be0-8b41-7845eac6c1c3
begin
	N = 10                        # Number of globe toss experiment
	d = Binomial(9, 0.66)         # 9 tosses (simulate 2/3 is water)
	k = rand(d, N)                # Simulate 15 trial results
	n = 9                         # Each experiment has 9 tosses
end;

# ╔═╡ dfc23f57-f3fc-4e15-a432-d8bc493fdeb4
md"2. Create the model: the struct with the data."

# ╔═╡ 9f55e9dd-e56b-4d79-9b83-fed69e44883c
m1_1 = M1_1(n, k);

# ╔═╡ 4fec12aa-3154-41b3-b5ba-a8b0040b557e
md"3. Sample using `dhmc_sample(model, transformation)` (the equivalent of `rethinking`'s ulam()). By default it runs 4 chains of 1000 draws, after warmup."

# ╔═╡ 48559163-3bf0-4fb2-862c-151557e0d21f
r1_1 = dhmc_sample(m1_1, t1_1; rng = Xoshiro(1));

# ╔═╡ 856726d5-23c5-4153-b1f6-a68330618096
md"4. Describe and check the results: the mean, standard deviation, effective sample size and R̂ of each parameter, and the statistics of the NUTS trees (acceptance rate, tree depth, divergences)."

# ╔═╡ 1e529b61-6a72-4c6c-974e-5fa37c78aff2
dhmc_summary(r1_1)

# ╔═╡ 78547084-8917-4dfd-b092-316eb65d6766
tree_summary(r1_1)

# ╔═╡ 61c61bad-cd90-4d11-beaf-42bac053f99e
md"5. Capture the draws in a DataFrame"

# ╔═╡ 8d5373c0-3d59-4b10-9ea8-8bfe62765ef7
begin
	post1_1_df = posterior_df(r1_1)
	model_summary(post1_1_df, [:theta])
end

# ╔═╡ a892f99e-5502-4594-9468-d2fcfc6863d5
md" The exact posterior is Beta(1 + sum(k), 1 + N * n - sum(k)):"

# ╔═╡ af3c7e14-386d-4cec-acfb-64a8d550a3dc
let
	b = Beta(1 + sum(k), 1 + N * n - sum(k))
	(mean = mean(b), std = std(b))
end

# ╔═╡ 8d30600d-aa91-448f-9295-d4fd80fc391a
md" #### Julia code snippet 4.6"

# ╔═╡ 27cc2906-da1d-429d-8e5c-f09bb7a45935
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
    w = 6
    n = 9
    p_grid = range(0, 1; length=100)
    bin_dens = [pdf(Binomial(n, p), w) for p in p_grid]
    uni_dens = [pdf(Uniform(0, 1), p) for p in p_grid];
    posterior = bin_dens .* uni_dens
    posterior /= sum(posterior)
	ax.xlabel = "probability of water"; ax.ylabel = "posterior probability"
	lines!(p_grid, posterior; color=:blue, linewidth=2)
	f
end

# ╔═╡ aa087fb5-0e3a-4001-a2ae-adf128d4afa5
md"""
#### The Stan model with CmdStan.jl, for comparison

The Stan program above, run as in StatisticalRethinkingCmdStanPluto. Needs a CmdStan installation (see the README).
"""

# ╔═╡ e699df91-a91f-450e-8fa8-88034a988ec1
stan1_1 = "
// Inferring a rate
data {
  int N;
  int<lower=1> n;
  array[N] int<lower=0> k;
}
parameters {
  real<lower=0,upper=1> theta;
}
model {
  // Prior distribution for θ
  theta ~ uniform(0, 1);
  // Observed Counts
  k ~ binomial(n, theta);
}";

# ╔═╡ bef39411-6541-4887-af49-593ba6d34ed9
begin
	m1_1s = StanModel("m1.1s", stan1_1)
	data = (N = N, n = n, k = k)
	fit1_1s = stan(m1_1s, Sample(); data)
	compare_posteriors(post1_1_df, posterior_df(fit1_1s))
end

# ╔═╡ Cell order:
# ╠═237d7ab2-5f67-4e32-9bc9-ab31822e6153
# ╠═0b107122-77df-42a9-ad01-6866b2772ff6
# ╠═2c8ee8a7-9ff4-474e-bd71-24f0cfa8d979
# ╟─f8863350-54c3-4514-b610-7d22cfcc99bc
# ╟─f0c75a74-e4c8-4f50-9c82-89c139953607
# ╠═68cf61a8-bd84-42db-9c65-62635f086fe1
# ╟─4949ff9b-7d64-496d-8366-c5e27cff0c8a
# ╟─c68300fb-d0f0-4967-8c73-85a648acb2b9
# ╟─8dc78e77-991e-4b15-bdd2-9281cc2b87f6
# ╟─a907a2d3-278d-4124-a2e5-3015ae8ad715
# ╟─e53afc83-3c8b-4bd4-8f1c-7ac28e52fe15
# ╟─bdb9310a-538c-4c37-92cd-94c414cd00a6
# ╟─94e9f4dd-819d-46e6-b3cb-f39b4f7635b8
# ╟─5a50c07a-b0f7-4f14-af96-e83bb1fe0442
# ╟─e0af44df-49a7-45f3-973e-2db6fef0a9b3
# ╠═252f7457-a6ff-4b57-aa58-8ab8ed2155da
# ╟─4a4e824b-6ec1-4c44-b1e3-81713ed901dd
# ╠═aba8f86d-1175-4bf3-8b48-a85702e7b4d5
# ╟─440df72c-64c3-4bfa-8f62-3c4f150a0625
# ╠═c74a0cf2-cf87-49e9-b43d-e58757369ea0
# ╟─0a2ead3a-4496-44ae-8f0b-80e2a641d856
# ╠═03238e4d-7247-4a7e-913d-92d15b42da1c
# ╟─4ee6c8f8-b698-4fca-b894-1f502e5fd879
# ╟─76dd58a2-e4f6-4e78-884a-569dcfd69a62
# ╠═dc80bb6c-eed0-4be0-8b41-7845eac6c1c3
# ╟─dfc23f57-f3fc-4e15-a432-d8bc493fdeb4
# ╠═9f55e9dd-e56b-4d79-9b83-fed69e44883c
# ╟─4fec12aa-3154-41b3-b5ba-a8b0040b557e
# ╠═48559163-3bf0-4fb2-862c-151557e0d21f
# ╟─856726d5-23c5-4153-b1f6-a68330618096
# ╠═1e529b61-6a72-4c6c-974e-5fa37c78aff2
# ╠═78547084-8917-4dfd-b092-316eb65d6766
# ╠═61c61bad-cd90-4d11-beaf-42bac053f99e
# ╠═8d5373c0-3d59-4b10-9ea8-8bfe62765ef7
# ╟─a892f99e-5502-4594-9468-d2fcfc6863d5
# ╠═af3c7e14-386d-4cec-acfb-64a8d550a3dc
# ╟─8d30600d-aa91-448f-9295-d4fd80fc391a
# ╠═27cc2906-da1d-429d-8e5c-f09bb7a45935
# ╟─aa087fb5-0e3a-4001-a2ae-adf128d4afa5
# ╠═e699df91-a91f-450e-8fa8-88034a988ec1
# ╠═bef39411-6541-4887-af49-593ba6d34ed9
