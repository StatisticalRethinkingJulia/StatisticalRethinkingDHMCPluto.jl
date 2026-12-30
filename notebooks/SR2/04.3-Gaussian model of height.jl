### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 475a1f55-3c2d-516a-99c2-34c44a99cff6
using Pkg

# ╔═╡ 8af9480a-3689-5fe6-af1f-c4635d9aff1d
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 2598abd3-2c8d-5a70-ba50-565875149429
begin
    # General packages
    using LaTeXStrings

	# Graphics related packages
	using CairoMakie

	# MCMC related packages
	using MCMCChains
	using MonteCarloMeasurements: Particles

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 87179cf6-6541-58b0-8209-506c2b3f70f1
md" ## Chapter 4.3 Gaussian model of height (DynamicHMC)."

# ╔═╡ e5dd5965-410e-5d1c-a175-b38fa549ecd7
md" ##### Set page layout for notebook."

# ╔═╡ 1ca8af62-f294-52d2-9509-a607b5582871
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 71aa23c6-d1b8-5845-b896-a304b1587e45
# Draws of a DynamicHMC result as MCMCChains.Chains (iterations × parameters × chains)
dhmc_chains(r) = Chains(permutedims(draws_array(r), (1, 3, 2)), r.names)

# ╔═╡ f2f8dd61-782e-5dbd-92a5-31181b913b19
md" #### Julia code snippet 4.7"

# ╔═╡ 86376f26-6642-5e9c-9657-9a92a0bd6b25
howell1 = CSV.read(sr_datadir("Howell1.csv"), DataFrame)

# ╔═╡ cc056837-9449-52a3-9f56-89859a90fcae
md" #### Julia code snippet 4.8"

# ╔═╡ 17fc8cce-795a-5348-bfff-415b7222e75f
describe(howell1)

# ╔═╡ eda5e238-647f-52f8-a3a7-d8c45960fb0b
md" #### Julia code snippet 4.9"

# ╔═╡ cc648f79-be36-576b-a0fa-dcafac5eff61
describe(howell1)

# ╔═╡ 8c576f6d-52a2-5db4-88d1-0ee92b58ba9d
md" #### Julia code snippet 4.10"

# ╔═╡ 6783b155-6546-56ff-8485-0d52ac0066cd
howell1.height

# ╔═╡ d0a9c2fa-1b43-5437-bd4c-909b75e3c4b0
md" #### Julia code snippet 4.11"

# ╔═╡ 2ed065d3-e02a-5906-b20d-bc841979fbe7
d2 = howell1[howell1.age .>= 18,:];

# ╔═╡ c54cdfd5-bd39-5d27-9530-097376df71db
md" #### Julia code snippet 4.12"

# ╔═╡ 1ab914cb-9193-5c02-9caf-4beebbf3f138
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
	x = 100:0.1:250
	lines!(x, pdf.(Normal(178, 20), x))
	f
end

# ╔═╡ 8afed9f6-3d87-507b-953d-5ffb6c35f4e4
md" #### Julia code snippet 4.13"

# ╔═╡ c8c0af7f-6d44-50ed-bc81-04334ae071ab
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "dunif(x, 0, 50)")
	x = -10:0.1:60
	lines!(x, pdf.(Uniform(0, 50), x))
	f
end

# ╔═╡ ff663aa9-d187-54c4-a9a5-8f9102d7b6bc
md" #### Julia code snippet 4.14"

# ╔═╡ 635efc0c-d23a-51f3-a07b-533174ff9f6a
let
	sample_mu = rand(Normal(178, 20), 10000)
	sample_sigma = rand(Uniform(0, 50), 10000)
	prior_h = [rand(Normal(sample_mu[i], sample_sigma[i]))[1] for i in 1:10000]
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Prior h", xlabel="h")
	density!(prior_h)
	f	
end

# ╔═╡ 4cb950cb-af53-5fd3-b36f-04609fc90ef9
md" #### Julia code snippet 4.15"

# ╔═╡ 7d8d560d-2db9-55e4-b325-77b3d6e9eb1e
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

# ╔═╡ c99f0281-30d6-5e75-a71a-6fd25b806163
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

# ╔═╡ 0f29a069-774e-5480-8049-38c7fa8d1273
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

# ╔═╡ bc201a3b-a1fd-5800-81c3-91f12c637cd2
md"""
As in the CmdStan notebook, the model is fitted twice: with the quadratic approximation (`dhmc_quap`, as `rethinking`'s `quap()`: the posterior mode and the curvature there) and with NUTS (`dhmc_sample`).
"""

# ╔═╡ 3f44cdb9-6399-54ed-b0a2-5f30d4206658
begin
	m4_1 = M4_1(d2.height)
	init = (mu = 180.0, sigma = 10.0)
	q4_1 = dhmc_quap(m4_1, t4_1; init)
end

# ╔═╡ 5f0263eb-cca8-5c40-bd25-bce0725b55e1
begin
	r4_1 = dhmc_sample(m4_1, t4_1; init, rng = Xoshiro(41))    # NUTS, for comparison
	if q4_1.converged
		quap4_1_df = posterior_df(q4_1)   # DataFrame with draws from the approximation
		model_summary(quap4_1_df, [:mu, :sigma])
	end
end

# ╔═╡ 6b4df02a-27a7-5359-b221-5fcef94e62df
md" R: `mu` 154.61 (sd 0.41), `sigma` 7.73 (sd 0.29)."

# ╔═╡ 11ac747d-5658-5f6f-8914-e3348fa8d6d9
post4_1 = posterior_df(r4_1)

# ╔═╡ 9a5ee79c-6094-5ab2-9d57-26a4d6b64831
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

# ╔═╡ ead1b97d-eddb-5a40-8abf-89518e2e9763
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

# ╔═╡ 19236ef8-4d19-5203-836d-11cf53bed88a
prob

# ╔═╡ 56edebed-9f23-5a3b-b4d0-f7733fa431b6
md" #### Julia code snippet 4.17"

# ╔═╡ 5ef3c8ec-c708-5787-ac2a-bd701ae59727
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Contour plot")
	contour!(μ_list, σ_list, prob)
	f
end

# ╔═╡ 752cf661-6401-5371-b5fc-466b56b395e5
md" #### Julia code snippet 4.18"

# ╔═╡ b811bdc9-8a6e-54af-85c8-4ca33fe48957
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Heatmap plot")
	heatmap!(μ_list, σ_list, prob)
	f
end

# ╔═╡ 484428a3-504e-529a-9e08-b1e17a6fe1b0
md" #### Julia code snippet 4.19 & 4.20"

# ╔═╡ 7e94f2fe-077e-5c42-876b-cdc00062b83c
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

# ╔═╡ cccae244-861e-54af-b8c8-e656066b72d9
md" #### Julia code snippet 4.21"

# ╔═╡ 7d45f2f8-3b84-5116-931c-a67b997b8f45
begin
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
    p1 = Makie.density!(sample_μs)
	ax = Axis(f[2, 1];)
    p2 = Makie.density!(sample_σs)
    f
end

# ╔═╡ 0ee5f0db-d14a-54ab-9ab4-d8c07d35d96d
md" #### Julia code snippet 4.22"

# ╔═╡ acf71fb8-cfcb-5269-8b38-de8beb9699d7
hpdi(sample_μs, alpha=0.11)

# ╔═╡ 393a949a-3a2d-56e6-9888-c010835fea0b
hpdi(sample_σs, alpha=0.11)

# ╔═╡ 474a278d-bcce-58d7-a336-389506ab57f6
md" #### Julia code snippet 4.23"

# ╔═╡ ceaf4fa9-9b52-5e5a-be46-0e18e32eae82
d3 = sample(d2.height, 20);

# ╔═╡ 41c251f4-4acf-546d-94bc-85c8c67291ed
md" #### Julia code snippet 4.24"

# ╔═╡ 8d5728f2-e0c1-5414-b282-e8f733835e19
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

# ╔═╡ dabf1dd5-bc20-528a-9f20-020bef614fdf
md" #### Julia code snippet 4.25"

# ╔═╡ a68837b1-77d8-5439-acff-3d98cd89a5bf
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

# ╔═╡ 56a5843f-0a8a-5eb6-b5b8-644e7db7b8bc
md" #### Julia code snippet 4.26"

# ╔═╡ 2882a576-b6a6-5156-af31-3edcfddce6fa
md" ##### Reuse `d2` from earlier."

# ╔═╡ dcf04bc7-0174-5301-a961-3ecc082d7916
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

# ╔═╡ 76953934-cfb4-5b30-b52d-3f9e734adc3b
t4_1_1 = as((mu = asℝ, sigma = as(Real, 0, 50)))

# ╔═╡ 366bf9ab-aa3f-5e95-bb0d-601cf6bd7e3e
begin
	r4_1_1 = dhmc_sample(m4_1, t4_1_1; rng = Xoshiro(411))
end;

# ╔═╡ 3cacc78c-b41a-555e-9178-24c32b493be0
md" #### Julia code snippet 4.28"

# ╔═╡ 7749f61a-a302-55f4-9ea1-1036902a65d1
chns4_1_1 = dhmc_chains(r4_1_1)

# ╔═╡ d0bae7a1-a218-56e3-802c-321132877f68
md" #### Julia code snippet 4.29"

# ╔═╡ bd2a139e-e968-5939-9dc9-0128cea3c6b2
describe(chns4_1_1; q=[0.055, 0.945])

# ╔═╡ 53035c51-1284-5224-b995-3ca2a5c89b63
md" #### Julia code snippet 4.30"

# ╔═╡ b8cc19e4-a84b-5755-b43f-536898e09f76
md" Starting values for the sampler: `init`, as in Stan."

# ╔═╡ e770b846-f91e-5f0d-bce9-a1d89a29310e
let
    init = (mu = mean(d2.height), sigma = std(d2.height))
    r4_1_2 = dhmc_sample(m4_1, t4_1_1; init, rng = Xoshiro(412))
    dhmc_chains(r4_1_2)
end

# ╔═╡ 7cbf9c49-e3e0-5d68-b12f-bbebc37c58bf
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

# ╔═╡ 70be3b36-21a3-5ad8-a04a-dd27663632f8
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

# ╔═╡ 3ecd2f23-1926-506a-8efa-38201f447587
let
    init = (mu = 178.0, sigma = 20.0)
    m4_2 = M4_2(d2.height)
    global q4_2 = dhmc_quap(m4_2, t4_1; init)
    global r4_2 = dhmc_sample(m4_2, t4_1; init, rng = Xoshiro(42))
    global post4_2_df = posterior_df(r4_2)
    part4_2 = (mu = Particles(post4_2_df.mu), sigma = Particles(post4_2_df.sigma))
end

# ╔═╡ 4ac7c5b9-0ff8-5e9d-a7e2-bb820b917631
begin
    quap4_2_df = posterior_df(q4_2)
    model_summary(quap4_2_df, [:mu, :sigma])
end

# ╔═╡ 18d72ef3-7aca-57cc-a41f-b9b9d3248532
md" R: `mu` 177.86 (sd 0.10), `sigma` 24.52 (sd 0.93). The prior holds `mu` near 178, so `sigma` grows to make up for it."

# ╔═╡ 515a6573-d002-5aeb-9b5b-bcc3eeb26b72
begin
    chns4_2 = dhmc_chains(r4_2)
    describe(chns4_2; q=[0.055, 0.945])
end

# ╔═╡ 8db5b720-12be-54e8-bfed-c720f4a95f16
md" #### Julia code snippet 4.32"

# ╔═╡ fc75af27-180b-5fc0-bdcf-3758f8caa268
NamedArray(q4_1.vcov, (q4_1.names, q4_1.names))

# ╔═╡ d44aa5a1-57f4-5b5f-ad38-1e421748437a
md" #### Julia code snippet 4.33"

# ╔═╡ 7aec6564-7208-5ac1-a1d9-f6b900fca880
let
    c = q4_1.vcov
    (diag = diag(c), cor = NamedArray(cov2cor(c, sqrt.(diag(c))), (q4_1.names, q4_1.names)))
end

# ╔═╡ d0a0a44e-cfa9-5017-b462-52aa640577ee
md" #### Julia code snippet 4.34"

# ╔═╡ 8cb27ec4-cf67-57a9-b0e7-045609372bc7
begin
	# As extract.samples(m4.1, n = 1e4): draws from the quadratic approximation
    samp_df = posterior_df(q4_1; draws = 10_000)
    first(samp_df, 5)
end

# ╔═╡ 0bb1f96d-b235-56c3-a0ef-1805587e29e4
md" #### Julia code snippet 4.35"

# ╔═╡ 21fe4877-c638-5ec5-bc1b-f4afa0119762
model_summary(samp_df, [:mu, :sigma])

# ╔═╡ 1216c3a4-e31a-50e9-a913-3983c21f51d1
md" #### Julia code snippet 4.36"

# ╔═╡ e7fbf8a9-88b3-5660-a323-6cd3ddd1265d
let
	# As mvrnorm(n = 1e4, mu = coef(m4.1), Sigma = vcov(m4.1))
    mvn = MvNormal(q4_1.mode, q4_1.vcov)
    post = rand(mvn, 10_000)
    NamedArray(post[:, 1:5], (q4_1.names, string.(1:5)))
end

# ╔═╡ 756cd63a-f4a4-5c19-b0ea-45568ea25504
md"""
#### m4.1 and m4.2 with CmdStan.jl, for comparison

Stan's NUTS and CmdStan.jl's `quap` on the Stan models of the CmdStan notebook. Needs a CmdStan installation (see the README).
"""

# ╔═╡ e35d4283-10a2-462a-b04f-686696ac046f
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 4f7264bc-58da-414d-a94a-aafdfbaf13a7
if compare_stan
	using CmdStan
end

# ╔═╡ a95de05b-9d67-5b74-aed0-1ddad543cf04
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

# ╔═╡ 94a7638a-f286-50be-a991-26f2d00b8b47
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

# ╔═╡ 5927a907-4721-534c-b874-40535d80b097
if compare_stan
	begin
		res4_1 = compare_with_stan("m4.1", stan4_1, (N = length(d2.height), height = d2.height), post4_1;
			init = (mu = 180.0, sigma = 10.0))
		m4_1s = res4_1.model
		fit4_1s = res4_1.fit
		res4_1.comparison
	end
end

# ╔═╡ 983100ce-151a-5259-9cad-ae7cf30130ed
if compare_stan
	begin
		res4_2 = compare_with_stan("m4.2", stan4_2, (N = length(d2.height), h = d2.height), post4_2_df;
			init = (mu = 178.0, sigma = 20.0))
		fit4_2s = res4_2.fit
		res4_2.comparison
	end
end

# ╔═╡ b690d974-9c7d-5d0e-90b7-ec91e128eabd
md" The quadratic approximation of m4.1: `dhmc_quap` and CmdStan.jl's `quap`."

# ╔═╡ 73101951-f568-5c49-8543-feb336a313de
if compare_stan
	let
		qs = quap(m4_1s; data = (N = length(d2.height), height = d2.height),
			init = (mu = 180.0, sigma = 10.0))
		DataFrame(parameter = ["mu", "sigma"],
			mode_dhmc_quap = [q4_1.mode[q4_1.names .== p][1] for p in ["mu", "sigma"]],
			mode_stan_quap = [qs.mode[qs.names .== p][1] for p in ["mu", "sigma"]],
			sd_dhmc_quap = [sqrt(q4_1.vcov[i, i]) for i in [findfirst(==("mu"), q4_1.names), findfirst(==("sigma"), q4_1.names)]],
			sd_stan_quap = [sqrt(qs.vcov[i, i]) for i in [findfirst(==("mu"), qs.names), findfirst(==("sigma"), qs.names)]])
	end
end

# ╔═╡ bc77a3da-70dc-5b44-bdda-5d0cfe7ff423
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ e6c2d5ff-f706-50a1-bdce-e33bf4a6f78e
if compare_stan
	stan_timing = DataFrame([res4_1.timing, res4_2.timing])
end

# ╔═╡ Cell order:
# ╠═475a1f55-3c2d-516a-99c2-34c44a99cff6
# ╠═8af9480a-3689-5fe6-af1f-c4635d9aff1d
# ╠═2598abd3-2c8d-5a70-ba50-565875149429
# ╟─87179cf6-6541-58b0-8209-506c2b3f70f1
# ╟─e5dd5965-410e-5d1c-a175-b38fa549ecd7
# ╠═1ca8af62-f294-52d2-9509-a607b5582871
# ╠═71aa23c6-d1b8-5845-b896-a304b1587e45
# ╟─f2f8dd61-782e-5dbd-92a5-31181b913b19
# ╠═86376f26-6642-5e9c-9657-9a92a0bd6b25
# ╟─cc056837-9449-52a3-9f56-89859a90fcae
# ╠═17fc8cce-795a-5348-bfff-415b7222e75f
# ╟─eda5e238-647f-52f8-a3a7-d8c45960fb0b
# ╠═cc648f79-be36-576b-a0fa-dcafac5eff61
# ╟─8c576f6d-52a2-5db4-88d1-0ee92b58ba9d
# ╠═6783b155-6546-56ff-8485-0d52ac0066cd
# ╟─d0a9c2fa-1b43-5437-bd4c-909b75e3c4b0
# ╠═2ed065d3-e02a-5906-b20d-bc841979fbe7
# ╟─c54cdfd5-bd39-5d27-9530-097376df71db
# ╠═1ab914cb-9193-5c02-9caf-4beebbf3f138
# ╟─8afed9f6-3d87-507b-953d-5ffb6c35f4e4
# ╠═c8c0af7f-6d44-50ed-bc81-04334ae071ab
# ╟─ff663aa9-d187-54c4-a9a5-8f9102d7b6bc
# ╠═635efc0c-d23a-51f3-a07b-533174ff9f6a
# ╟─4cb950cb-af53-5fd3-b36f-04609fc90ef9
# ╠═7d8d560d-2db9-55e4-b325-77b3d6e9eb1e
# ╟─c99f0281-30d6-5e75-a71a-6fd25b806163
# ╠═0f29a069-774e-5480-8049-38c7fa8d1273
# ╟─bc201a3b-a1fd-5800-81c3-91f12c637cd2
# ╠═3f44cdb9-6399-54ed-b0a2-5f30d4206658
# ╠═5f0263eb-cca8-5c40-bd25-bce0725b55e1
# ╟─6b4df02a-27a7-5359-b221-5fcef94e62df
# ╠═11ac747d-5658-5f6f-8914-e3348fa8d6d9
# ╠═9a5ee79c-6094-5ab2-9d57-26a4d6b64831
# ╠═ead1b97d-eddb-5a40-8abf-89518e2e9763
# ╠═19236ef8-4d19-5203-836d-11cf53bed88a
# ╟─56edebed-9f23-5a3b-b4d0-f7733fa431b6
# ╠═5ef3c8ec-c708-5787-ac2a-bd701ae59727
# ╟─752cf661-6401-5371-b5fc-466b56b395e5
# ╠═b811bdc9-8a6e-54af-85c8-4ca33fe48957
# ╟─484428a3-504e-529a-9e08-b1e17a6fe1b0
# ╠═7e94f2fe-077e-5c42-876b-cdc00062b83c
# ╟─cccae244-861e-54af-b8c8-e656066b72d9
# ╠═7d45f2f8-3b84-5116-931c-a67b997b8f45
# ╟─0ee5f0db-d14a-54ab-9ab4-d8c07d35d96d
# ╠═acf71fb8-cfcb-5269-8b38-de8beb9699d7
# ╠═393a949a-3a2d-56e6-9888-c010835fea0b
# ╟─474a278d-bcce-58d7-a336-389506ab57f6
# ╠═ceaf4fa9-9b52-5e5a-be46-0e18e32eae82
# ╟─41c251f4-4acf-546d-94bc-85c8c67291ed
# ╠═8d5728f2-e0c1-5414-b282-e8f733835e19
# ╟─dabf1dd5-bc20-528a-9f20-020bef614fdf
# ╠═a68837b1-77d8-5439-acff-3d98cd89a5bf
# ╟─56a5843f-0a8a-5eb6-b5b8-644e7db7b8bc
# ╟─2882a576-b6a6-5156-af31-3edcfddce6fa
# ╟─dcf04bc7-0174-5301-a961-3ecc082d7916
# ╠═76953934-cfb4-5b30-b52d-3f9e734adc3b
# ╠═366bf9ab-aa3f-5e95-bb0d-601cf6bd7e3e
# ╟─3cacc78c-b41a-555e-9178-24c32b493be0
# ╠═7749f61a-a302-55f4-9ea1-1036902a65d1
# ╟─d0bae7a1-a218-56e3-802c-321132877f68
# ╠═bd2a139e-e968-5939-9dc9-0128cea3c6b2
# ╟─53035c51-1284-5224-b995-3ca2a5c89b63
# ╟─b8cc19e4-a84b-5755-b43f-536898e09f76
# ╠═e770b846-f91e-5f0d-bce9-a1d89a29310e
# ╟─7cbf9c49-e3e0-5d68-b12f-bbebc37c58bf
# ╠═70be3b36-21a3-5ad8-a04a-dd27663632f8
# ╠═3ecd2f23-1926-506a-8efa-38201f447587
# ╠═4ac7c5b9-0ff8-5e9d-a7e2-bb820b917631
# ╟─18d72ef3-7aca-57cc-a41f-b9b9d3248532
# ╠═515a6573-d002-5aeb-9b5b-bcc3eeb26b72
# ╟─8db5b720-12be-54e8-bfed-c720f4a95f16
# ╠═fc75af27-180b-5fc0-bdcf-3758f8caa268
# ╟─d44aa5a1-57f4-5b5f-ad38-1e421748437a
# ╠═7aec6564-7208-5ac1-a1d9-f6b900fca880
# ╟─d0a0a44e-cfa9-5017-b462-52aa640577ee
# ╠═8cb27ec4-cf67-57a9-b0e7-045609372bc7
# ╟─0bb1f96d-b235-56c3-a0ef-1805587e29e4
# ╠═21fe4877-c638-5ec5-bc1b-f4afa0119762
# ╟─1216c3a4-e31a-50e9-a913-3983c21f51d1
# ╠═e7fbf8a9-88b3-5660-a323-6cd3ddd1265d
# ╟─756cd63a-f4a4-5c19-b0ea-45568ea25504
# ╠═e35d4283-10a2-462a-b04f-686696ac046f
# ╠═4f7264bc-58da-414d-a94a-aafdfbaf13a7
# ╠═a95de05b-9d67-5b74-aed0-1ddad543cf04
# ╠═94a7638a-f286-50be-a991-26f2d00b8b47
# ╠═5927a907-4721-534c-b874-40535d80b097
# ╠═983100ce-151a-5259-9cad-ae7cf30130ed
# ╟─b690d974-9c7d-5d0e-90b7-ec91e128eabd
# ╠═73101951-f568-5c49-8543-feb336a313de
# ╟─bc77a3da-70dc-5b44-bdda-5d0cfe7ff423
# ╠═e6c2d5ff-f706-50a1-bdce-e33bf4a6f78e
