### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ cdf725c7-972a-5fb9-bbc7-e971cacf7e8e
using Pkg

# ╔═╡ 0b8fc034-8f46-5cae-8da5-2b8c1a519a09
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 66a1d62f-c3a8-5fe7-aedf-57b08107e989
begin
    # General packages
    using LaTeXStrings

	# Graphics related packages
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 2068b75d-e122-5f5c-b1cf-370d7bbe3cb8
md" ## Chapter 4.2 A language for describing models."

# ╔═╡ a5147412-5f10-5d97-a864-6d12f7681dc3
md" ##### Set page layout for notebook."

# ╔═╡ 1f03f27b-e5cc-5b81-996d-b51ef3c00ea1
notebook_layout(left = "max(5px, 5%)", right = "max(10px, 37%)")

# ╔═╡ a2c60a0e-0ad2-5dbc-ab9c-3823d5c59ecf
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

# ╔═╡ 7bd6c01a-d464-541b-bc78-b655aa684dda
md"The author of the book states: *If that (the statistical model) doesn't make much sense, good. ... you're holding the right textbook, since this book teaches you how to read and write these mathematical descriptions* (page 77).
The Pluto notebooks in StatisticalRethinkingDHMCPluto are intended to allow experimenting with this learning process using [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) and [Julia](https://julialang.org).
In the R package `rethinking`, posterior values can be approximated by

```
# Simulate quadratic approximation (for simpler models)
m4.31 <- quap(flist, data=d2)
```
"

# ╔═╡ b999be81-06bc-580d-80b4-044391d7df57
md"
or, in the second half of the book, generated using Stan by:
```
# Generate a Stan model and run a simulation
m4.32 <- ulam(flist, data=d2)
```
StatisticalRethinkingCmdStanPluto replaces R's `ulam()` by Stan through CmdStan.jl. In StatisticalRethinkingDHMCPluto each Stan model is translated to a Julia function and sampled with DynamicHMC.jl's NUTS sampler, the same algorithm Stan uses. Every notebook ends with the Stan version of its models, to check the translation."

# ╔═╡ ed305697-8be6-5b39-8f92-b9bc63be4d7b
md"
!!! note
	A DynamicHMC.jl model is plain Julia: it shows every detail of the model, as a Stan program does, rather than the compact `alist`s of the book. If your preference is to use something closer to the `alist`s, Turing.jl is a better alternative, e.g. see [SR2TuringPluto](https://github.com/StatisticalRethinkingJulia/SR2TuringPluto.jl).
"

# ╔═╡ 8cc8abf0-986e-5f8b-99d4-0b7ec1ce0da8
md" ##### Introduction to a DynamicHMC.jl model"

# ╔═╡ 73443cbe-8a0e-5467-8291-bbedd735d7e8
md"This model represents N experiments each tossing a globe n times and recording the number of times the globe lands on water (`W`) in an array `k`."

# ╔═╡ 78560283-47fb-50b9-a385-5c59003f7d50
md"R's `rethinking` model is defined as:
```
flist <- alist(
  theta ~ Uniform(0, 1)
  k ~ Binomial(n, theta)
)
```"

# ╔═╡ 82b6b2f8-bc15-5470-a86e-934ae7ef3d5c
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

# ╔═╡ cdda2c97-82db-5bb8-8371-7171fa6dd38c
md"""
**The data.** Variables known (chosen or observed) are the data; as explained in section 2.3 of the book (*'Components of the model'*), variables can be observable or unobservable. Here these are the number of tosses in each experiment, `n`, and the number of times the globe landed on water in each experiment, `k`. Stan also needs the number of experiments, `N`; in Julia that is `length(k)`.
"""

# ╔═╡ 871d28cc-3533-5739-ae36-af5b1fcd1e49
struct M1_1
	n::Int                # Number of tosses in each experiment
	k::Vector{Int}        # Number of times the globe lands on water
end

# ╔═╡ d69a4e4e-f6a1-5b87-82ce-1866132b7adf
md"""
**The model.** In this golem, theta, the fraction of water on the globe surface, is assumed to generate the probability a toss lands on `W`. Theta cannot be observed and is the parameter of interest.

The model is a method that makes the struct callable. It receives the parameters as a NamedTuple `θ` and returns the log of the prior times the likelihood. Each `~` statement of the Stan model becomes a `logpdf` term:
"""

# ╔═╡ 2bb828bb-205b-50c8-b41c-895baa53198d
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

# ╔═╡ c862cd8e-adc1-592e-9823-1f342c270127
md"""
`check_args = false` stops `Binomial` from refusing a `theta` that rounds to exactly 0 or 1 while the sampler is warming up; the log density there is `-Inf`, and the step is rejected, as in Stan.

**The parameters.** We know theta is a probability, between 0 and 1. Stan declares this as `real<lower=0,upper=1> theta`. DynamicHMC samples on an unconstrained scale, so a transformation maps the real line onto (0, 1); `as𝕀` is that transformation:
"""

# ╔═╡ 82bbd83e-078d-54c4-b14f-a915a73d6b88
t1_1 = as((theta = as𝕀,))

# ╔═╡ 1cf16991-4fc4-5899-8963-45de84dbe61d
md"""
The sampler never sees a `theta` outside (0, 1). The transformation also adds the log of its Jacobian to the log density, so the model is written on the scale of `theta`, as in Stan.
"""

# ╔═╡ ff502b14-6caa-5504-ac66-e5d3c2b08feb
md"
!!! note
	The names of distributions are not identical between Stan, R and Julia. Stan uses lower case (`binomial`), R uses `d` + name (`dbinom`), Julia uses the Distributions.jl type (`Binomial`). Parameterizations can also differ, e.g. Stan's `exponential(rate)` is Julia's `Exponential(1 / rate)`; see `docs/Translation.md`.
"

# ╔═╡ bb9ec6bb-4fd4-5d3d-9dda-1d242220f4bd
md" ##### Running a DynamicHMC.jl model in Julia."

# ╔═╡ 20ae925e-75e8-56d6-8cb4-456674b1aaa9
md"1. Simulate the results of N repetitions of 9 tosses."

# ╔═╡ 5be23b22-398f-5ea6-aa11-236eb9644a18
begin
	N = 10                        # Number of globe toss experiment
	d = Binomial(9, 0.66)         # 9 tosses (simulate 2/3 is water)
	k = rand(d, N)                # Simulate 15 trial results
	n = 9                         # Each experiment has 9 tosses
end;

# ╔═╡ ea7d9c88-5bf4-58af-a8aa-d339e33af329
md"2. Create the model: the struct with the data."

# ╔═╡ 7cd3e721-96f2-568b-b46e-389814176ede
m1_1 = M1_1(n, k);

# ╔═╡ add02b49-ad9d-509e-905b-fe7e4de74610
md"3. Sample using `dhmc_sample(model, transformation)` (the equivalent of `rethinking`'s ulam()). By default it runs 4 chains of 1000 draws, after warmup."

# ╔═╡ 91adee14-0258-551b-9117-3cd6e2acc62e
r1_1 = dhmc_sample(m1_1, t1_1; rng = Xoshiro(1));

# ╔═╡ 745fcbc5-7864-562a-94d7-24819c236cfb
md"4. Describe and check the results: the mean, standard deviation, effective sample size and R̂ of each parameter, and the statistics of the NUTS trees (acceptance rate, tree depth, divergences)."

# ╔═╡ 0d7224e8-eb15-5213-b980-f3ef8103e8ae
dhmc_summary(r1_1)

# ╔═╡ 75079961-95ba-5130-8e70-7cc98fed6664
tree_summary(r1_1)

# ╔═╡ 4886e603-1d57-5802-b94c-7ea573cc9398
md"5. Capture the draws in a DataFrame"

# ╔═╡ 6226d3b6-6d6a-56a1-bdf0-806037e2b4dd
begin
	post1_1_df = posterior_df(r1_1)
	model_summary(post1_1_df, [:theta])
end

# ╔═╡ be88caba-2528-5dc2-ba09-7d9f9f1c002c
md" The exact posterior is Beta(1 + sum(k), 1 + N * n - sum(k)):"

# ╔═╡ 94fbd271-e646-5cda-bb94-fff7d6a38885
let
	b = Beta(1 + sum(k), 1 + N * n - sum(k))
	(mean = mean(b), std = std(b))
end

# ╔═╡ a16657fb-3c07-5b9e-86f2-f5ad68bf0682
md" #### Julia code snippet 4.6"

# ╔═╡ a561e316-9f04-5792-9559-465e53b8b9ba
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

# ╔═╡ 33fa1ee2-de90-54b1-98ae-57b18fbadece
md"""
#### The Stan model with CmdStan.jl, for comparison

The Stan program above, run as in StatisticalRethinkingCmdStanPluto. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 48590369-04b0-5128-a51c-d6c0e26df084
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

# ╔═╡ 60aafe2e-2415-4636-89c4-68b2f8b2ea37
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ eb8be5aa-0338-4a74-a49a-f78791627c27
if compare_stan
	using CmdStan
end

# ╔═╡ 37d2f881-f5ad-53ba-b38c-ac549c5a2594
if compare_stan
	begin
		data = (N = N, n = n, k = k)
		res1_1 = compare_with_stan("m1.1", stan1_1, data, post1_1_df)
		fit1_1s = res1_1.fit
		res1_1.comparison
	end
end

# ╔═╡ 446d4102-0b7c-5230-afd4-c62bfc242fb8
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ ca2f7a2b-2290-542c-9a06-9a5f8cafce58
if compare_stan
	stan_timing = DataFrame([res1_1.timing])
end

# ╔═╡ Cell order:
# ╠═cdf725c7-972a-5fb9-bbc7-e971cacf7e8e
# ╠═0b8fc034-8f46-5cae-8da5-2b8c1a519a09
# ╠═66a1d62f-c3a8-5fe7-aedf-57b08107e989
# ╟─2068b75d-e122-5f5c-b1cf-370d7bbe3cb8
# ╟─a5147412-5f10-5d97-a864-6d12f7681dc3
# ╠═1f03f27b-e5cc-5b81-996d-b51ef3c00ea1
# ╟─a2c60a0e-0ad2-5dbc-ab9c-3823d5c59ecf
# ╟─7bd6c01a-d464-541b-bc78-b655aa684dda
# ╟─b999be81-06bc-580d-80b4-044391d7df57
# ╟─ed305697-8be6-5b39-8f92-b9bc63be4d7b
# ╟─8cc8abf0-986e-5f8b-99d4-0b7ec1ce0da8
# ╟─73443cbe-8a0e-5467-8291-bbedd735d7e8
# ╟─78560283-47fb-50b9-a385-5c59003f7d50
# ╟─82b6b2f8-bc15-5470-a86e-934ae7ef3d5c
# ╟─cdda2c97-82db-5bb8-8371-7171fa6dd38c
# ╠═871d28cc-3533-5739-ae36-af5b1fcd1e49
# ╟─d69a4e4e-f6a1-5b87-82ce-1866132b7adf
# ╠═2bb828bb-205b-50c8-b41c-895baa53198d
# ╟─c862cd8e-adc1-592e-9823-1f342c270127
# ╠═82bbd83e-078d-54c4-b14f-a915a73d6b88
# ╟─1cf16991-4fc4-5899-8963-45de84dbe61d
# ╠═ff502b14-6caa-5504-ac66-e5d3c2b08feb
# ╟─bb9ec6bb-4fd4-5d3d-9dda-1d242220f4bd
# ╟─20ae925e-75e8-56d6-8cb4-456674b1aaa9
# ╠═5be23b22-398f-5ea6-aa11-236eb9644a18
# ╟─ea7d9c88-5bf4-58af-a8aa-d339e33af329
# ╠═7cd3e721-96f2-568b-b46e-389814176ede
# ╟─add02b49-ad9d-509e-905b-fe7e4de74610
# ╠═91adee14-0258-551b-9117-3cd6e2acc62e
# ╟─745fcbc5-7864-562a-94d7-24819c236cfb
# ╠═0d7224e8-eb15-5213-b980-f3ef8103e8ae
# ╠═75079961-95ba-5130-8e70-7cc98fed6664
# ╠═4886e603-1d57-5802-b94c-7ea573cc9398
# ╠═6226d3b6-6d6a-56a1-bdf0-806037e2b4dd
# ╟─be88caba-2528-5dc2-ba09-7d9f9f1c002c
# ╠═94fbd271-e646-5cda-bb94-fff7d6a38885
# ╟─a16657fb-3c07-5b9e-86f2-f5ad68bf0682
# ╠═a561e316-9f04-5792-9559-465e53b8b9ba
# ╟─33fa1ee2-de90-54b1-98ae-57b18fbadece
# ╠═60aafe2e-2415-4636-89c4-68b2f8b2ea37
# ╠═eb8be5aa-0338-4a74-a49a-f78791627c27
# ╠═48590369-04b0-5128-a51c-d6c0e26df084
# ╠═37d2f881-f5ad-53ba-b38c-ac549c5a2594
# ╟─446d4102-0b7c-5230-afd4-c62bfc242fb8
# ╠═ca2f7a2b-2290-542c-9a06-9a5f8cafce58
