### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 7c8ec388-038b-421e-878a-fc44996e7adb
using Pkg

# ╔═╡ 9fdca76b-7b02-462b-9e22-573f70f71486
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ dd536c41-0e14-45e6-a294-8395c90264ec
begin
    # General packages
    using LaTeXStrings

	# Graphics related packages
	using CairoMakie

	# MCMC related packages
	using MCMCChains
	using MonteCarloMeasurements: Particles

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 389d58e5-8d04-418e-94f9-71c56b831b43
md" ## Chapter 4.3 Gaussian model of height (DynamicHMC)."

# ╔═╡ d4dd5499-b2d9-4a0e-a83a-3ad3890ebedf
md" ##### Set page layout for notebook."

# ╔═╡ 2b1228b4-4331-4450-b89d-5de776ebed4a
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 8daf17ec-a6ca-4bcf-8d1b-f4c34ad47b00
# Draws of a DynamicHMC result as MCMCChains.Chains (iterations × parameters × chains)
dhmc_chains(r) = Chains(permutedims(draws_array(r), (1, 3, 2)), r.names)

# ╔═╡ 021f946b-b8b1-41b5-b4b2-c8c3fd140630
md" #### Julia code snippet 4.7"

# ╔═╡ 7aced75a-9db0-4997-a7ce-df684f82004f
howell1 = CSV.read(sr_datadir("Howell1.csv"), DataFrame)

# ╔═╡ 2f741176-e03b-4276-98f6-2e82aad14d98
md" #### Julia code snippet 4.8"

# ╔═╡ 5b6d9a3d-9fdb-4e4f-921f-14387f6b3819
describe(howell1)

# ╔═╡ 811ce24e-7af7-41b2-9024-745ef983a91c
md" #### Julia code snippet 4.9"

# ╔═╡ 41564d14-d982-4458-adbf-8c55be1bc96c
describe(howell1)

# ╔═╡ 4b5454a9-3950-49b2-bb52-601d420f3132
md" #### Julia code snippet 4.10"

# ╔═╡ e894fe66-7eff-4f88-80e1-5f952940f89c
howell1.height

# ╔═╡ d36ed5d4-7f49-4c66-8e18-118899236f48
md" #### Julia code snippet 4.11"

# ╔═╡ 68cd4603-ea33-464a-98dd-2a75ea0f5fa2
d2 = howell1[howell1.age .>= 18,:];

# ╔═╡ 53ceeb8b-ed85-4b2a-a1ba-6cf9753a99b0
md" #### Julia code snippet 4.12"

# ╔═╡ 59233535-0149-496d-881c-1fbb558e062d
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
	x = 100:0.1:250
	lines!(x, pdf.(Normal(178, 20), x))
	f
end

# ╔═╡ f01aff0f-51df-4b39-8130-e4c2bd687497
md" #### Julia code snippet 4.13"

# ╔═╡ b2196b84-3965-43fe-bc81-25ec33aa74a8
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "dunif(x, 0, 50)")
	x = -10:0.1:60
	lines!(x, pdf.(Uniform(0, 50), x))
	f
end

# ╔═╡ 5f414d4d-9974-479f-a8d2-4f98ff8445cf
md" #### Julia code snippet 4.14"

# ╔═╡ cfe2dbd7-4785-40ea-8dc1-2c7058975ec5
let
	sample_mu = rand(Normal(178, 20), 10000)
	sample_sigma = rand(Uniform(0, 50), 10000)
	prior_h = [rand(Normal(sample_mu[i], sample_sigma[i]))[1] for i in 1:10000]
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Prior h", xlabel="h")
	density!(prior_h)
	f	
end

# ╔═╡ 4daa93e1-0a44-4f37-b1d7-283dc4a731a7
md" #### Julia code snippet 4.15"

# ╔═╡ ca573c9f-ca7d-48db-a46a-6e0c7be23e96
let
    sample_μ = rand(Normal(178, 100), 10000)
	sample_σ = rand(Uniform(0, 50), 10000)
    prior_h = [rand(Normal(μ, σ)) for (μ, σ) in zip(sample_μ, sample_σ)]
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
	density!(prior_h)
	vlines!([0, 272])
	f
end

# ╔═╡ 798ba403-2268-43b4-973c-5db9d36ac209
md"""
#### Julia code snippet 4.16

The Stan model of the CmdStan notebook:

```stan
data {
  int N;
  array[N] real<lower=0> height;
}
parameters {
  real<lower=0> sigma;
  real<lower=0,upper=250> mu;
}
model {
  // Priors for mu and sigma
  mu ~ normal(178, 20);
  sigma ~ uniform(0 , 50);

  // Observed heights
  height ~ normal(mu, sigma);
}
```

The DynamicHMC translation. The data block becomes the fields of a struct, the model block its log density, and the constraints of the parameters block a transformation. `sigma` is declared `<lower=0>`, but its `uniform(0, 50)` prior makes Stan reject values above 50, so its transformation gets both bounds.
"""

# ╔═╡ a1897abf-6a52-4cca-8e35-7d41a0b0bf7c
begin
	struct M4_1
		height::Vector{Float64}
	end

	function (m::M4_1)(θ)
		(; mu, sigma) = θ
		# Priors for mu and sigma
		lp = logpdf(Normal(178, 20), mu) + logpdf(Uniform(0, 50), sigma)
		# Observed heights
		lp + loglikelihood(Normal(mu, sigma), m.height)
	end

	t4_1 = as((sigma = as(Real, 0, 50), mu = as(Real, 0, 250)))
end;

# ╔═╡ fd35b045-d3c4-4f68-aa6e-ada18bb871ac
md"""
As in the CmdStan notebook, the model is fitted twice: with the quadratic approximation (`dhmc_quap`, as `rethinking`'s `quap()`: the posterior mode and the curvature there) and with NUTS (`dhmc_sample`).
"""

# ╔═╡ ba4ff6a3-8463-4b5a-aab1-15153ffa21b2
begin
	m4_1 = M4_1(d2.height)
	init = (mu = 180.0, sigma = 10.0)
	q4_1 = dhmc_quap(m4_1, t4_1; init)
end

# ╔═╡ 8a905958-01e6-439e-b2f4-a294cad92d82
begin
	r4_1 = dhmc_sample(m4_1, t4_1; init, rng = Xoshiro(41))    # NUTS, for comparison
	if q4_1.converged
		quap4_1_df = posterior_df(q4_1)   # DataFrame with draws from the approximation
		model_summary(quap4_1_df, [:mu, :sigma])
	end
end

# ╔═╡ 31c100f6-416e-45e1-9b47-44ce8538108e
md" R: `mu` 154.61 (sd 0.41), `sigma` 7.73 (sd 0.29)."

# ╔═╡ 836e3671-0655-49a2-b1f2-a452cefebaaa
post4_1 = posterior_df(r4_1)

# ╔═╡ da9cdfe9-9868-49a1-9ba8-6b84a75fa30e
let
	f = Figure(;size=default_figure_resolution)
    size = 10_000
	    
	ax = Axis(f[1, 1]; title="mu ~ rand(Normal(178, 20), $size)", xlabel="μ")
	xlims!(0, 300)
    prior_μ = rand(Normal(178, 20), size)
    density!(prior_μ)
	
	ax = Axis(f[1, 2]; title="sigma ~ rand(Uniform(0, 50), $size)", xlabel="σ")
	xlims!(-10, 60)
	prior_σ = rand(Uniform(0, 50), size)
    density!(prior_σ)

	ax = Axis(f[2, 1]; title="h ~ rand(Normal(mu, sigma), $size)")
	xlims!(0, 300)
	sample_mu = rand(Normal(178, 20), size)
	sample_sigma = rand(Uniform(0, 50), size)
	prior_h = [rand(Normal(sample_mu[i], sample_sigma[i]))[1] for i in 1:size]
    density!(prior_h)
	
	ax = Axis(f[2, 2]; title="mu ~ rand(Normal(178, 100), $size)\nh ~ rand(Normal(mu, sigma), $size)")
	xlims!(-200, 500)
	sample_mu = rand(Normal(178, 100), size)
	sample_sigma = rand(Uniform(0, 50), size)
	prior_h = [rand(Normal(sample_mu[i], sample_sigma[i]))[1] for i in 1:size]
    density!(prior_h)

	ax = Axis(f[3, 1]; title="Posterior h")
	xlims!(0, 300)
    density!(post4_1.mu)
	
	ax = Axis(f[3, 2]; title="Posterior sigma")
	xlims!(-10, 60)
    density!(post4_1.sigma)

    f
end

# ╔═╡ a8b668c3-281e-4a3c-ba2a-900752c05a46
let
    global μ_list = range(150, 160; length=100)
    global σ_list = range(7, 9; length=100)
    log_likelihood = [
        sum(logpdf.(Normal(μ, σ), d2.height))
            for μ ∈ μ_list, σ ∈ σ_list
    ]
    log_prod = log_likelihood .+ [
        logpdf.(Normal(178, 20), μ) + logpdf(Uniform(0, 50), σ)
            for μ ∈ μ_list, σ ∈ σ_list
    ];

    max_prod = maximum(log_prod)
    global prob = @. exp(log_prod - max_prod);
end

# ╔═╡ 3f356d20-ad59-4e72-91c0-ae726f7e1509
prob

# ╔═╡ 53b98355-b2e9-499e-be91-a1f8c2d2c133
md" #### Julia code snippet 4.17"

# ╔═╡ ca2e2d12-9857-49d3-8dda-44481422f7d4
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Contour plot")
	contour!(μ_list, σ_list, prob)
	f
end

# ╔═╡ 2518cbed-1a6b-45df-b55d-362ab3f36a45
md" #### Julia code snippet 4.18"

# ╔═╡ 36c17be5-3057-408c-b7cb-c4994203538a
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Heatmap plot")
	heatmap!(μ_list, σ_list, prob)
	f
end

# ╔═╡ dc6bdde9-f684-415f-a901-18ea4b6ba11f
md" #### Julia code snippet 4.19 & 4.20"

# ╔═╡ e81562b3-8e13-4291-be6d-4e0d2fbdee80
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
    indices = collect(Iterators.product(1:length(μ_list), 1:length(σ_list)));
    sample_idx = wsample(vec(indices), vec(prob), 10_000; replace=true)
    global sample_μs = μ_list[first.(sample_idx)]
    global sample_σs = σ_list[last.(sample_idx)]
	scatter!(sample_μs, sample_σs; alpha=0.1)
	f
end

# ╔═╡ aeee202a-290e-42de-bab4-08452c3ae03a
md" #### Julia code snippet 4.21"

# ╔═╡ e862a025-6337-40c1-9cad-cfd019d735f8
begin
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
    p1 = Makie.density!(sample_μs)
	ax = Axis(f[2, 1];)
    p2 = Makie.density!(sample_σs)
    f
end

# ╔═╡ 197e391b-9ef2-40b0-abce-2b3c3f50992b
md" #### Julia code snippet 4.22"

# ╔═╡ a4e9d8c4-d2a4-4675-aad1-8bdb43b590eb
hpdi(sample_μs, alpha=0.11)

# ╔═╡ 524b4910-fcc5-4571-9e47-ad07028bb21e
hpdi(sample_σs, alpha=0.11)

# ╔═╡ fa0c0b6f-cae3-4bd6-9ca3-3eef64afe837
md" #### Julia code snippet 4.23"

# ╔═╡ 303ceb7f-9d0f-4617-9e20-4f44810bff71
d3 = sample(d2.height, 20);

# ╔═╡ 9d2b7282-461b-4fdd-abd1-a25ffa5f1165
md" #### Julia code snippet 4.24"

# ╔═╡ 20aee8f7-615f-4b41-9919-98ea4ff33c97
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1])
	#xlims!(100, 200)
	ax.xlabel = "mu"; ax.ylabel = "sigma"
	# A new, wider grid, as in the book
	μ_list2 = range(150, 170; length=200)
	σ_list2 = range(4, 20; length=200)
    log_likelihood = [
        sum(logpdf.(Normal(μ, σ), d3))
            for μ ∈ μ_list2, σ ∈ σ_list2
    ]
    log_prod = log_likelihood .+ [
        logpdf.(Normal(178, 20), μ) + logpdf(Uniform(0, 50), σ)
            for μ ∈ μ_list2, σ ∈ σ_list2
    ]

    max_prod = maximum(log_prod)
    prob2 = @. exp(log_prod - max_prod)

    indices = collect(Iterators.product(1:length(μ_list2), 1:length(σ_list2)));
    sample2_idx = wsample(vec(indices), vec(prob2), 10_000; replace=true)
    global sample2_μ = μ_list2[first.(sample2_idx)]
    global sample2_σ = σ_list2[last.(sample2_idx)]

    Makie.scatter!(sample2_μ, sample2_σ; markersize=4, color=(:blue, 0.1))
	f
end

# ╔═╡ 2d64d4ac-efc8-4e7b-a2ba-b95cc94c3892
md" #### Julia code snippet 4.25"

# ╔═╡ 29771dd7-7c86-4ada-8b48-4084c5a17569
let
	f = Figure(;size=default_figure_resolution)
	# As dens(sample2.sigma, norm.comp=TRUE): the density and a normal with the same mean and sd
	ax = Axis(f[1, 1]; xlabel="sample2.sigma", ylabel="Density")
    density!(sample2_σ; color=(:blue, 0.2), strokecolor=:blue, strokewidth=2)
    μ = mean(sample2_σ)
    σ = std(sample2_σ)
	x = range(minimum(sample2_σ), maximum(sample2_σ); length=200)
    lines!(x, pdf.(Normal(μ, σ), x); color=:black)
	f
end

# ╔═╡ 29f8b9ac-8c5d-43f9-b13e-afa916a8def2
md" #### Julia code snippet 4.26"

# ╔═╡ 5a001047-b7a0-4587-96fc-d3b6ab8d3a3f
md" ##### Reuse `d2` from earlier."

# ╔═╡ 128b70b8-018f-465f-b017-e536f21bca92
md"""
#### Julia code snippet 4.27

Stan's model `m4_1_1` is m4.1 without bounds on `mu`:

```stan
parameters {
    real mu;
    real<lower=0> sigma;
}
```

The model function is the same; only the transformation changes.
"""

# ╔═╡ fe28f749-d03f-46e1-abce-50b2548a55b3
t4_1_1 = as((mu = asℝ, sigma = as(Real, 0, 50)))

# ╔═╡ cb5e4856-fb15-477a-bdc2-afb3858310da
begin
	r4_1_1 = dhmc_sample(m4_1, t4_1_1; rng = Xoshiro(411))
end;

# ╔═╡ 22df4af1-11cd-49ff-9213-e2ddbadd22df
md" #### Julia code snippet 4.28"

# ╔═╡ 7f8e0995-e2b8-4293-b568-855e74184a66
chns4_1_1 = dhmc_chains(r4_1_1)

# ╔═╡ e3305cf7-0afc-458d-b15d-67e02bc076dc
md" #### Julia code snippet 4.29"

# ╔═╡ 234bfd73-78be-445d-a6c5-bc0a373508d9
describe(chns4_1_1; q=[0.055, 0.945])

# ╔═╡ 20239814-5eb7-497e-bf93-21728cfbd13e
md" #### Julia code snippet 4.30"

# ╔═╡ b2ee2ff2-7c01-4174-aa18-9d8526f5f33d
md" Starting values for the sampler: `init`, as in Stan."

# ╔═╡ 834e92d3-f7a8-4855-babe-be580b267aa7
let
    init = (mu = mean(d2.height), sigma = std(d2.height))
    r4_1_2 = dhmc_sample(m4_1, t4_1_1; init, rng = Xoshiro(412))
    dhmc_chains(r4_1_2)
end

# ╔═╡ e84b7679-ecf8-44e7-82e0-f05e503d9bd9
md"""
#### Julia code snippet 4.31

A very narrow prior on `mu`, `normal(178, 0.1)`. In the Stan model of the CmdStan notebook the data are called `h`:

```stan
parameters {
  real<lower=0> sigma;
  real<lower=0,upper=250> mu;
}
model {
  // Priors for mu and sigma
  mu ~ normal(178, 0.1);
  sigma ~ uniform(0 , 50);

  // Observed heights
  h ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 21f6c2ec-ecd5-4fdd-ac08-e85f34fc70a7
begin
	struct M4_2
		h::Vector{Float64}
	end

	function (m::M4_2)(θ)
		(; mu, sigma) = θ
		lp = logpdf(Normal(178, 0.1), mu) + logpdf(Uniform(0, 50), sigma)
		lp + loglikelihood(Normal(mu, sigma), m.h)
	end
end;

# ╔═╡ a9d58e3d-4a2c-480f-b643-e38a4a19799c
let
    init = (mu = 178.0, sigma = 20.0)
    m4_2 = M4_2(d2.height)
    global q4_2 = dhmc_quap(m4_2, t4_1; init)
    global r4_2 = dhmc_sample(m4_2, t4_1; init, rng = Xoshiro(42))
    global post4_2_df = posterior_df(r4_2)
    part4_2 = (mu = Particles(post4_2_df.mu), sigma = Particles(post4_2_df.sigma))
end

# ╔═╡ bda94cd8-5816-4d3b-bcca-239a494c2042
begin
    quap4_2_df = posterior_df(q4_2)
    model_summary(quap4_2_df, [:mu, :sigma])
end

# ╔═╡ 02cd8efb-eb21-4dd9-a47b-6ed3eb191144
md" R: `mu` 177.86 (sd 0.10), `sigma` 24.52 (sd 0.93). The prior holds `mu` near 178, so `sigma` grows to make up for it."

# ╔═╡ 5bfeec30-3d81-41cb-8d0d-4618546dad79
begin
    chns4_2 = dhmc_chains(r4_2)
    describe(chns4_2; q=[0.055, 0.945])
end

# ╔═╡ 3809a48c-eeb4-4df9-b7ac-c6b761b286fd
md" #### Julia code snippet 4.32"

# ╔═╡ 9a410472-3f2b-4146-92f0-2cd8d52d4388
NamedArray(q4_1.vcov, (q4_1.names, q4_1.names))

# ╔═╡ 7a5eb212-b382-4bc1-9437-2271dd6a3e64
md" #### Julia code snippet 4.33"

# ╔═╡ 373957ed-78ef-4582-ac92-340e0d9a2929
let
    c = q4_1.vcov
    (diag = diag(c), cor = NamedArray(cov2cor(c, sqrt.(diag(c))), (q4_1.names, q4_1.names)))
end

# ╔═╡ 526c6fec-739c-401d-b36f-3182e4bdaea6
md" #### Julia code snippet 4.34"

# ╔═╡ 65b9217e-fac9-4001-80ef-bc2693d61d87
begin
	# As extract.samples(m4.1, n = 1e4): draws from the quadratic approximation
    samp_df = posterior_df(q4_1; draws = 10_000)
    first(samp_df, 5)
end

# ╔═╡ e4bae218-0eb7-4f05-9c78-2e049fcba667
md" #### Julia code snippet 4.35"

# ╔═╡ 92be4abd-b7e0-4d47-9dbb-b06706f82df3
model_summary(samp_df, [:mu, :sigma])

# ╔═╡ 576f6400-88b4-4ebf-9f00-185a57b29e95
md" #### Julia code snippet 4.36"

# ╔═╡ dd075cba-e421-497c-9e64-0da0fc07c2b1
let
	# As mvrnorm(n = 1e4, mu = coef(m4.1), Sigma = vcov(m4.1))
    mvn = MvNormal(q4_1.mode, q4_1.vcov)
    post = rand(mvn, 10_000)
    NamedArray(post[:, 1:5], (q4_1.names, string.(1:5)))
end

# ╔═╡ 41f8435d-8a16-41b3-ac85-33b554213673
md"""
#### m4.1 and m4.2 with CmdStan.jl, for comparison

Stan's NUTS and CmdStan.jl's `quap` on the Stan models of the CmdStan notebook. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 9eb769ca-3ce7-4995-8047-892a6252d5a8
stan4_1 = "
data {
  int N;
  array[N] real<lower=0> height;
}
parameters {
  real<lower=0> sigma;
  real<lower=0,upper=250> mu;
}
model {
  // Priors for mu and sigma
  mu ~ normal(178, 20);
  sigma ~ uniform(0 , 50);

  // Observed heights
  height ~ normal(mu, sigma);
}
";

# ╔═╡ fce724de-dcb6-42a0-811a-18721e07a3a1
stan4_2 = "
// Inferring the mean and std
data {
  int N;
  array[N] real<lower=0> h;
}
parameters {
  real<lower=0> sigma;
  real<lower=0,upper=250> mu;
}
model {
  // Priors for mu and sigma
  mu ~ normal(178, 0.1);
  sigma ~ uniform(0 , 50);

  // Observed heights
  h ~ normal(mu, sigma);
}";

# ╔═╡ 3e6dfc42-cd4b-42a1-b130-7545e6b0b58f
begin
	m4_1s = StanModel("m4.1s", stan4_1)
	fit4_1s = stan(m4_1s, Sample(); data = (N = length(d2.height), height = d2.height),
		init = (mu = 180.0, sigma = 10.0))
	compare_posteriors(post4_1, posterior_df(fit4_1s))
end

# ╔═╡ f0eb4131-a77a-4055-be88-d19e7fbbee77
begin
	m4_2s = StanModel("m4.2s", stan4_2)
	fit4_2s = stan(m4_2s, Sample(); data = (N = length(d2.height), h = d2.height),
		init = (mu = 178.0, sigma = 20.0))
	compare_posteriors(post4_2_df, posterior_df(fit4_2s))
end

# ╔═╡ 75c1573d-5535-48b0-87d8-cdca5117e812
md" The quadratic approximation of m4.1: `dhmc_quap` and CmdStan.jl's `quap`."

# ╔═╡ 3de42610-e8e5-426c-a632-152df8565512
let
	qs = quap(m4_1s; data = (N = length(d2.height), height = d2.height),
		init = (mu = 180.0, sigma = 10.0))
	DataFrame(parameter = ["mu", "sigma"],
		mode_dhmc_quap = [q4_1.mode[q4_1.names .== p][1] for p in ["mu", "sigma"]],
		mode_stan_quap = [qs.mode[qs.names .== p][1] for p in ["mu", "sigma"]],
		sd_dhmc_quap = [sqrt(q4_1.vcov[i, i]) for i in [findfirst(==("mu"), q4_1.names), findfirst(==("sigma"), q4_1.names)]],
		sd_stan_quap = [sqrt(qs.vcov[i, i]) for i in [findfirst(==("mu"), qs.names), findfirst(==("sigma"), qs.names)]])
end

# ╔═╡ Cell order:
# ╠═7c8ec388-038b-421e-878a-fc44996e7adb
# ╠═9fdca76b-7b02-462b-9e22-573f70f71486
# ╠═dd536c41-0e14-45e6-a294-8395c90264ec
# ╟─389d58e5-8d04-418e-94f9-71c56b831b43
# ╟─d4dd5499-b2d9-4a0e-a83a-3ad3890ebedf
# ╠═2b1228b4-4331-4450-b89d-5de776ebed4a
# ╠═8daf17ec-a6ca-4bcf-8d1b-f4c34ad47b00
# ╟─021f946b-b8b1-41b5-b4b2-c8c3fd140630
# ╠═7aced75a-9db0-4997-a7ce-df684f82004f
# ╟─2f741176-e03b-4276-98f6-2e82aad14d98
# ╠═5b6d9a3d-9fdb-4e4f-921f-14387f6b3819
# ╟─811ce24e-7af7-41b2-9024-745ef983a91c
# ╠═41564d14-d982-4458-adbf-8c55be1bc96c
# ╟─4b5454a9-3950-49b2-bb52-601d420f3132
# ╠═e894fe66-7eff-4f88-80e1-5f952940f89c
# ╟─d36ed5d4-7f49-4c66-8e18-118899236f48
# ╠═68cd4603-ea33-464a-98dd-2a75ea0f5fa2
# ╟─53ceeb8b-ed85-4b2a-a1ba-6cf9753a99b0
# ╠═59233535-0149-496d-881c-1fbb558e062d
# ╟─f01aff0f-51df-4b39-8130-e4c2bd687497
# ╠═b2196b84-3965-43fe-bc81-25ec33aa74a8
# ╟─5f414d4d-9974-479f-a8d2-4f98ff8445cf
# ╠═cfe2dbd7-4785-40ea-8dc1-2c7058975ec5
# ╟─4daa93e1-0a44-4f37-b1d7-283dc4a731a7
# ╠═ca573c9f-ca7d-48db-a46a-6e0c7be23e96
# ╟─798ba403-2268-43b4-973c-5db9d36ac209
# ╠═a1897abf-6a52-4cca-8e35-7d41a0b0bf7c
# ╟─fd35b045-d3c4-4f68-aa6e-ada18bb871ac
# ╠═ba4ff6a3-8463-4b5a-aab1-15153ffa21b2
# ╠═8a905958-01e6-439e-b2f4-a294cad92d82
# ╟─31c100f6-416e-45e1-9b47-44ce8538108e
# ╠═836e3671-0655-49a2-b1f2-a452cefebaaa
# ╠═da9cdfe9-9868-49a1-9ba8-6b84a75fa30e
# ╠═a8b668c3-281e-4a3c-ba2a-900752c05a46
# ╠═3f356d20-ad59-4e72-91c0-ae726f7e1509
# ╟─53b98355-b2e9-499e-be91-a1f8c2d2c133
# ╠═ca2e2d12-9857-49d3-8dda-44481422f7d4
# ╟─2518cbed-1a6b-45df-b55d-362ab3f36a45
# ╠═36c17be5-3057-408c-b7cb-c4994203538a
# ╟─dc6bdde9-f684-415f-a901-18ea4b6ba11f
# ╠═e81562b3-8e13-4291-be6d-4e0d2fbdee80
# ╟─aeee202a-290e-42de-bab4-08452c3ae03a
# ╠═e862a025-6337-40c1-9cad-cfd019d735f8
# ╟─197e391b-9ef2-40b0-abce-2b3c3f50992b
# ╠═a4e9d8c4-d2a4-4675-aad1-8bdb43b590eb
# ╠═524b4910-fcc5-4571-9e47-ad07028bb21e
# ╟─fa0c0b6f-cae3-4bd6-9ca3-3eef64afe837
# ╠═303ceb7f-9d0f-4617-9e20-4f44810bff71
# ╟─9d2b7282-461b-4fdd-abd1-a25ffa5f1165
# ╠═20aee8f7-615f-4b41-9919-98ea4ff33c97
# ╟─2d64d4ac-efc8-4e7b-a2ba-b95cc94c3892
# ╠═29771dd7-7c86-4ada-8b48-4084c5a17569
# ╟─29f8b9ac-8c5d-43f9-b13e-afa916a8def2
# ╟─5a001047-b7a0-4587-96fc-d3b6ab8d3a3f
# ╟─128b70b8-018f-465f-b017-e536f21bca92
# ╠═fe28f749-d03f-46e1-abce-50b2548a55b3
# ╠═cb5e4856-fb15-477a-bdc2-afb3858310da
# ╟─22df4af1-11cd-49ff-9213-e2ddbadd22df
# ╠═7f8e0995-e2b8-4293-b568-855e74184a66
# ╟─e3305cf7-0afc-458d-b15d-67e02bc076dc
# ╠═234bfd73-78be-445d-a6c5-bc0a373508d9
# ╟─20239814-5eb7-497e-bf93-21728cfbd13e
# ╟─b2ee2ff2-7c01-4174-aa18-9d8526f5f33d
# ╠═834e92d3-f7a8-4855-babe-be580b267aa7
# ╟─e84b7679-ecf8-44e7-82e0-f05e503d9bd9
# ╠═21f6c2ec-ecd5-4fdd-ac08-e85f34fc70a7
# ╠═a9d58e3d-4a2c-480f-b643-e38a4a19799c
# ╠═bda94cd8-5816-4d3b-bcca-239a494c2042
# ╟─02cd8efb-eb21-4dd9-a47b-6ed3eb191144
# ╠═5bfeec30-3d81-41cb-8d0d-4618546dad79
# ╟─3809a48c-eeb4-4df9-b7ac-c6b761b286fd
# ╠═9a410472-3f2b-4146-92f0-2cd8d52d4388
# ╟─7a5eb212-b382-4bc1-9437-2271dd6a3e64
# ╠═373957ed-78ef-4582-ac92-340e0d9a2929
# ╟─526c6fec-739c-401d-b36f-3182e4bdaea6
# ╠═65b9217e-fac9-4001-80ef-bc2693d61d87
# ╟─e4bae218-0eb7-4f05-9c78-2e049fcba667
# ╠═92be4abd-b7e0-4d47-9dbb-b06706f82df3
# ╟─576f6400-88b4-4ebf-9f00-185a57b29e95
# ╠═dd075cba-e421-497c-9e64-0da0fc07c2b1
# ╟─41f8435d-8a16-41b3-ac85-33b554213673
# ╠═9eb769ca-3ce7-4995-8047-892a6252d5a8
# ╠═fce724de-dcb6-42a0-811a-18721e07a3a1
# ╠═3e6dfc42-cd4b-42a1-b130-7545e6b0b58f
# ╠═f0eb4131-a77a-4055-be88-d19e7fbbee77
# ╟─75c1573d-5535-48b0-87d8-cdca5117e812
# ╠═3de42610-e8e5-426c-a632-152df8565512
