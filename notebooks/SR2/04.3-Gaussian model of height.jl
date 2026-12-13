### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 64d9954b-3e8b-44ea-a357-0d8cbb23d69a
using Pkg

# ╔═╡ 6a4bed43-fabe-40e3-8d93-d891e4313206
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ d8a600b1-2183-4527-89dd-cb35c0357e45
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

# ╔═╡ ebe86ba2-3e7e-4dbd-813b-9126fc96a84f
md" ## Chapter 4.3 Gaussian model of height (DynamicHMC)."

# ╔═╡ 2a54b595-0ecb-46b8-ad70-5ba37390be16
md" ##### Set page layout for notebook."

# ╔═╡ 8ff3be79-6e35-4a62-aa1c-503f3f70c712
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 8ae657d0-3a92-4b84-87bb-84d0afaaae2c
# Draws of a DynamicHMC result as MCMCChains.Chains (iterations × parameters × chains)
dhmc_chains(r) = Chains(permutedims(draws_array(r), (1, 3, 2)), r.names)

# ╔═╡ d55d834d-843d-42ec-8536-c6b512f288d1
md" #### Julia code snippet 4.7"

# ╔═╡ 6f7ef696-54f1-4923-8b77-0ca3cb6d8d27
howell1 = CSV.read(sr_datadir("Howell1.csv"), DataFrame)

# ╔═╡ a59ff610-1815-477a-8f98-30db00d6f827
md" #### Julia code snippet 4.8"

# ╔═╡ e791ece2-5ae5-450a-88c2-434500b456ce
describe(howell1)

# ╔═╡ 29627eb4-d271-4048-8c32-90a9031be5cd
md" #### Julia code snippet 4.9"

# ╔═╡ e0453ae0-9ecd-42c8-b484-7db4a1739454
describe(howell1)

# ╔═╡ 7d12cc9e-6cac-4253-b5b4-f31bd2f7882c
md" #### Julia code snippet 4.10"

# ╔═╡ 28837040-20a1-44c7-990d-cb6726e0723a
howell1.height

# ╔═╡ a9e5b531-0e29-442a-90fd-c10f9afdc959
md" #### Julia code snippet 4.11"

# ╔═╡ 6eb2dd07-710f-4b8c-8c1a-45555fd2df39
d2 = howell1[howell1.age .>= 18,:];

# ╔═╡ a81b27f0-f87f-4b14-995f-f5df6e142a26
md" #### Julia code snippet 4.12"

# ╔═╡ 465c5755-43a3-4341-b36b-6d969def9301
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
	x = 100:0.1:250
	lines!(x, pdf.(Normal(178, 20), x))
	f
end

# ╔═╡ bbc9c35c-fc01-4ffe-ba61-7ea32ce7b819
md" #### Julia code snippet 4.13"

# ╔═╡ f0ddf349-8d28-4e44-a8fe-e9948673009b
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "x", ylabel = "dunif(x, 0, 50)")
	x = -10:0.1:60
	lines!(x, pdf.(Uniform(0, 50), x))
	f
end

# ╔═╡ 2d167a04-d40c-4062-8530-f8eb5e3e07d9
md" #### Julia code snippet 4.14"

# ╔═╡ 70284f10-1f25-4710-9898-7bf109084914
let
	sample_mu = rand(Normal(178, 20), 10000)
	sample_sigma = rand(Uniform(0, 50), 10000)
	prior_h = [rand(Normal(sample_mu[i], sample_sigma[i]))[1] for i in 1:10000]
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Prior h", xlabel="h")
	density!(prior_h)
	f	
end

# ╔═╡ 185a949a-a6b0-492f-b6c2-956809b7061a
md" #### Julia code snippet 4.15"

# ╔═╡ 1bb9677f-4d3a-4180-9eff-154430ed7768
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

# ╔═╡ cf75671b-3740-4a79-a3c8-2553662b80b8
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

# ╔═╡ 5d8a2cd7-0760-4ea0-b01f-af1ac615f19e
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

# ╔═╡ fe461c9a-7c07-4905-8ef5-f7c95cf768b1
md"""
As in the CmdStan notebook, the model is fitted twice: with the quadratic approximation (`dhmc_quap`, as `rethinking`'s `quap()`: the posterior mode and the curvature there) and with NUTS (`dhmc_sample`).
"""

# ╔═╡ 1d877bae-4b06-4a50-88dc-6c5d3d315cd4
begin
	m4_1 = M4_1(d2.height)
	init = (mu = 180.0, sigma = 10.0)
	q4_1 = dhmc_quap(m4_1, t4_1; init)
end

# ╔═╡ 3be2a1f4-039a-4291-b030-1bd7e54bdf62
begin
	r4_1 = dhmc_sample(m4_1, t4_1; init, rng = Xoshiro(41))    # NUTS, for comparison
	if q4_1.converged
		quap4_1_df = posterior_df(q4_1)   # DataFrame with draws from the approximation
		model_summary(quap4_1_df, [:mu, :sigma])
	end
end

# ╔═╡ af8c729e-32a0-43b1-b739-280c6eb179a4
md" R: `mu` 154.61 (sd 0.41), `sigma` 7.73 (sd 0.29)."

# ╔═╡ 58c417b4-eb5a-4028-98e9-41928f99bacf
post4_1 = posterior_df(r4_1)

# ╔═╡ e6bdf054-4941-4c24-b692-a8a2a993a3d1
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

# ╔═╡ 6ceebd31-b452-4280-8a46-f193deca8e43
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

# ╔═╡ 2ffa473c-0f24-4c3e-8b1d-3dd6358db251
prob

# ╔═╡ e2291f0d-6fc4-414c-bed3-a70d2bd2c70e
md" #### Julia code snippet 4.17"

# ╔═╡ 7b3cfa67-10d2-4be9-97c0-235533cde259
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Contour plot")
	contour!(μ_list, σ_list, prob)
	f
end

# ╔═╡ c3847dc1-2996-42cc-a3a0-a40048ce5201
md" #### Julia code snippet 4.18"

# ╔═╡ f0e6a0b0-71de-4417-8b69-2c67e7050e3c
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="Heatmap plot")
	heatmap!(μ_list, σ_list, prob)
	f
end

# ╔═╡ a34a6880-74f6-42d2-a5bb-2e9677fdae00
md" #### Julia code snippet 4.19 & 4.20"

# ╔═╡ a940ae13-a4a7-462a-852b-c1e215b677ea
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

# ╔═╡ ca8d42e0-77c2-421a-9f59-4a89f9a096cd
md" #### Julia code snippet 4.21"

# ╔═╡ c1f9e6ff-1bf2-4954-927e-dc31c700522a
begin
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1];)
    p1 = Makie.density!(sample_μs)
	ax = Axis(f[2, 1];)
    p2 = Makie.density!(sample_σs)
    f
end

# ╔═╡ f016bae5-7728-4910-b225-7bef28367ec8
md" #### Julia code snippet 4.22"

# ╔═╡ b1960b51-18be-4201-b40c-4e497c14c02a
hpdi(sample_μs, alpha=0.11)

# ╔═╡ 1d8ed255-2c51-4e4c-a690-b3ba6b0bdef1
hpdi(sample_σs, alpha=0.11)

# ╔═╡ ef638381-933c-4ad7-8f47-b1dc1485c266
md" #### Julia code snippet 4.23"

# ╔═╡ a876d119-0e0b-48d9-9bab-ee9013245a3d
d3 = sample(d2.height, 20);

# ╔═╡ 3f39c70b-7802-4d62-9621-bcc3ad107e7f
md" #### Julia code snippet 4.24"

# ╔═╡ 040e70c2-d2ed-40a0-9267-11cdc8ace5af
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

# ╔═╡ 45384de9-364a-46e6-b304-7ccfd5ecd236
md" #### Julia code snippet 4.25"

# ╔═╡ b13253fc-a765-4508-abc4-b6c6a464ceba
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

# ╔═╡ dc84a7e0-3914-4656-b342-18e84ae80c9c
md" #### Julia code snippet 4.26"

# ╔═╡ 639a7bec-cf91-45f2-ae46-f49639b10dbe
md" ##### Reuse `d2` from earlier."

# ╔═╡ 6aa1a82d-fe25-426e-859a-27c497eb3aa7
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

# ╔═╡ 7e05f1e1-aa44-4eb5-87a4-91e872735a69
begin
	t4_1_1 = as((mu = asℝ, sigma = as(Real, 0, 50)))
	r4_1_1 = dhmc_sample(m4_1, t4_1_1; rng = Xoshiro(411))
end;

# ╔═╡ fde08cd3-c905-47b1-8d9f-01d76a10c69f
md" #### Julia code snippet 4.28"

# ╔═╡ 777dae99-88ec-4b60-948e-44346fae3b1a
chns4_1_1 = dhmc_chains(r4_1_1)

# ╔═╡ 1e954f20-7977-4271-82a5-17be19204a3f
md" #### Julia code snippet 4.29"

# ╔═╡ 1a1d056e-0925-4857-a09a-09afbec426c2
describe(chns4_1_1; q=[0.055, 0.945])

# ╔═╡ 6a64db38-4122-4fe9-b85b-8a796302087d
md" #### Julia code snippet 4.30"

# ╔═╡ 00fb7f6e-6126-494d-89db-13100043c353
md" Starting values for the sampler: `init`, as in Stan."

# ╔═╡ d067a523-080e-493f-a7e4-7c1bce1cd95d
let
    init = (mu = mean(d2.height), sigma = std(d2.height))
    r4_1_2 = dhmc_sample(m4_1, t4_1_1; init, rng = Xoshiro(412))
    dhmc_chains(r4_1_2)
end

# ╔═╡ 856de09c-e779-4c7f-bb0c-158cb768a262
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

# ╔═╡ b9705aed-cd29-401d-bec9-408eed61e48e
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

# ╔═╡ af444080-81c8-42d5-b167-3eb685749ed2
let
    init = (mu = 178.0, sigma = 20.0)
    m4_2 = M4_2(d2.height)
    global q4_2 = dhmc_quap(m4_2, t4_1; init)
    global r4_2 = dhmc_sample(m4_2, t4_1; init, rng = Xoshiro(42))
    global post4_2_df = posterior_df(r4_2)
    part4_2 = (mu = Particles(post4_2_df.mu), sigma = Particles(post4_2_df.sigma))
end

# ╔═╡ 2e240c05-dde7-4feb-9c1a-2715f7acd8d2
begin
    quap4_2_df = posterior_df(q4_2)
    model_summary(quap4_2_df, [:mu, :sigma])
end

# ╔═╡ 2709bd17-ece5-43a2-9bee-06642bfe9bde
md" R: `mu` 177.86 (sd 0.10), `sigma` 24.52 (sd 0.93). The prior holds `mu` near 178, so `sigma` grows to make up for it."

# ╔═╡ 41f7f373-785e-4bd4-8df9-fe539a11378c
begin
    chns4_2 = dhmc_chains(r4_2)
    describe(chns4_2; q=[0.055, 0.945])
end

# ╔═╡ e5b74a9b-f9a7-4982-95c0-5e39c8bd7f6b
md" #### Julia code snippet 4.32"

# ╔═╡ d882cb2a-fb8a-48aa-ae7d-63c30c5ca98f
NamedArray(q4_1.vcov, (q4_1.names, q4_1.names))

# ╔═╡ c6dcd042-b9cf-46e1-ba18-b3da3e5908bf
md" #### Julia code snippet 4.33"

# ╔═╡ c5fb9e28-ada9-40d7-85b4-29bc7a290461
let
    c = q4_1.vcov
    (diag = diag(c), cor = NamedArray(cov2cor(c, sqrt.(diag(c))), (q4_1.names, q4_1.names)))
end

# ╔═╡ db907bb4-e9ea-4bc2-b82f-bb6d07a75558
md" #### Julia code snippet 4.34"

# ╔═╡ 6ed8cd81-9f38-44b5-9870-206a6b9384f5
begin
	# As extract.samples(m4.1, n = 1e4): draws from the quadratic approximation
    samp_df = posterior_df(q4_1; draws = 10_000)
    first(samp_df, 5)
end

# ╔═╡ b3634dbc-8c18-438e-8815-92630d32e75b
md" #### Julia code snippet 4.35"

# ╔═╡ 32f53480-1c80-433f-97cf-9dfe1e359657
model_summary(samp_df, [:mu, :sigma])

# ╔═╡ a6c0fd49-5ea0-48a2-835a-43427845a6d4
md" #### Julia code snippet 4.36"

# ╔═╡ 607860f0-76b3-4213-9936-489bf1be6b5c
let
	# As mvrnorm(n = 1e4, mu = coef(m4.1), Sigma = vcov(m4.1))
    mvn = MvNormal(q4_1.mode, q4_1.vcov)
    post = rand(mvn, 10_000)
    NamedArray(post[:, 1:5], (q4_1.names, string.(1:5)))
end

# ╔═╡ 94114a3d-3534-407e-9dc5-2b7f09b447a6
md"""
#### m4.1 and m4.2 with CmdStan.jl, for comparison

Stan's NUTS and CmdStan.jl's `quap` on the Stan models of the CmdStan notebook. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 817f1fc8-228f-42a4-a707-14a717ff0e48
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

# ╔═╡ d3d932be-5ae1-479b-97da-b81b01af944f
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

# ╔═╡ 5dfeb896-0735-48d1-b790-2dd45448cab9
begin
	m4_1s = StanModel("m4.1s", stan4_1)
	fit4_1s = stan(m4_1s, Sample(); data = (N = length(d2.height), height = d2.height),
		init = (mu = 180.0, sigma = 10.0))
	compare_posteriors(post4_1, posterior_df(fit4_1s))
end

# ╔═╡ edbb7930-2052-4242-a06f-ed18038bc2e4
begin
	m4_2s = StanModel("m4.2s", stan4_2)
	fit4_2s = stan(m4_2s, Sample(); data = (N = length(d2.height), h = d2.height),
		init = (mu = 178.0, sigma = 20.0))
	compare_posteriors(post4_2_df, posterior_df(fit4_2s))
end

# ╔═╡ a13d6676-e643-4146-a753-3f736e7c46c9
md" The quadratic approximation of m4.1: `dhmc_quap` and CmdStan.jl's `quap`."

# ╔═╡ eb40f67f-6c3e-44d4-b087-5780741e4121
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
# ╠═64d9954b-3e8b-44ea-a357-0d8cbb23d69a
# ╠═6a4bed43-fabe-40e3-8d93-d891e4313206
# ╠═d8a600b1-2183-4527-89dd-cb35c0357e45
# ╟─ebe86ba2-3e7e-4dbd-813b-9126fc96a84f
# ╟─2a54b595-0ecb-46b8-ad70-5ba37390be16
# ╠═8ff3be79-6e35-4a62-aa1c-503f3f70c712
# ╠═8ae657d0-3a92-4b84-87bb-84d0afaaae2c
# ╟─d55d834d-843d-42ec-8536-c6b512f288d1
# ╠═6f7ef696-54f1-4923-8b77-0ca3cb6d8d27
# ╟─a59ff610-1815-477a-8f98-30db00d6f827
# ╠═e791ece2-5ae5-450a-88c2-434500b456ce
# ╟─29627eb4-d271-4048-8c32-90a9031be5cd
# ╠═e0453ae0-9ecd-42c8-b484-7db4a1739454
# ╟─7d12cc9e-6cac-4253-b5b4-f31bd2f7882c
# ╠═28837040-20a1-44c7-990d-cb6726e0723a
# ╟─a9e5b531-0e29-442a-90fd-c10f9afdc959
# ╠═6eb2dd07-710f-4b8c-8c1a-45555fd2df39
# ╟─a81b27f0-f87f-4b14-995f-f5df6e142a26
# ╠═465c5755-43a3-4341-b36b-6d969def9301
# ╟─bbc9c35c-fc01-4ffe-ba61-7ea32ce7b819
# ╠═f0ddf349-8d28-4e44-a8fe-e9948673009b
# ╟─2d167a04-d40c-4062-8530-f8eb5e3e07d9
# ╠═70284f10-1f25-4710-9898-7bf109084914
# ╟─185a949a-a6b0-492f-b6c2-956809b7061a
# ╠═1bb9677f-4d3a-4180-9eff-154430ed7768
# ╟─cf75671b-3740-4a79-a3c8-2553662b80b8
# ╠═5d8a2cd7-0760-4ea0-b01f-af1ac615f19e
# ╟─fe461c9a-7c07-4905-8ef5-f7c95cf768b1
# ╠═1d877bae-4b06-4a50-88dc-6c5d3d315cd4
# ╠═3be2a1f4-039a-4291-b030-1bd7e54bdf62
# ╟─af8c729e-32a0-43b1-b739-280c6eb179a4
# ╠═58c417b4-eb5a-4028-98e9-41928f99bacf
# ╠═e6bdf054-4941-4c24-b692-a8a2a993a3d1
# ╠═6ceebd31-b452-4280-8a46-f193deca8e43
# ╠═2ffa473c-0f24-4c3e-8b1d-3dd6358db251
# ╟─e2291f0d-6fc4-414c-bed3-a70d2bd2c70e
# ╠═7b3cfa67-10d2-4be9-97c0-235533cde259
# ╟─c3847dc1-2996-42cc-a3a0-a40048ce5201
# ╠═f0e6a0b0-71de-4417-8b69-2c67e7050e3c
# ╟─a34a6880-74f6-42d2-a5bb-2e9677fdae00
# ╠═a940ae13-a4a7-462a-852b-c1e215b677ea
# ╟─ca8d42e0-77c2-421a-9f59-4a89f9a096cd
# ╠═c1f9e6ff-1bf2-4954-927e-dc31c700522a
# ╟─f016bae5-7728-4910-b225-7bef28367ec8
# ╠═b1960b51-18be-4201-b40c-4e497c14c02a
# ╠═1d8ed255-2c51-4e4c-a690-b3ba6b0bdef1
# ╟─ef638381-933c-4ad7-8f47-b1dc1485c266
# ╠═a876d119-0e0b-48d9-9bab-ee9013245a3d
# ╟─3f39c70b-7802-4d62-9621-bcc3ad107e7f
# ╠═040e70c2-d2ed-40a0-9267-11cdc8ace5af
# ╟─45384de9-364a-46e6-b304-7ccfd5ecd236
# ╠═b13253fc-a765-4508-abc4-b6c6a464ceba
# ╟─dc84a7e0-3914-4656-b342-18e84ae80c9c
# ╟─639a7bec-cf91-45f2-ae46-f49639b10dbe
# ╟─6aa1a82d-fe25-426e-859a-27c497eb3aa7
# ╠═7e05f1e1-aa44-4eb5-87a4-91e872735a69
# ╟─fde08cd3-c905-47b1-8d9f-01d76a10c69f
# ╠═777dae99-88ec-4b60-948e-44346fae3b1a
# ╟─1e954f20-7977-4271-82a5-17be19204a3f
# ╠═1a1d056e-0925-4857-a09a-09afbec426c2
# ╟─6a64db38-4122-4fe9-b85b-8a796302087d
# ╟─00fb7f6e-6126-494d-89db-13100043c353
# ╠═d067a523-080e-493f-a7e4-7c1bce1cd95d
# ╟─856de09c-e779-4c7f-bb0c-158cb768a262
# ╠═b9705aed-cd29-401d-bec9-408eed61e48e
# ╠═af444080-81c8-42d5-b167-3eb685749ed2
# ╠═2e240c05-dde7-4feb-9c1a-2715f7acd8d2
# ╟─2709bd17-ece5-43a2-9bee-06642bfe9bde
# ╠═41f7f373-785e-4bd4-8df9-fe539a11378c
# ╟─e5b74a9b-f9a7-4982-95c0-5e39c8bd7f6b
# ╠═d882cb2a-fb8a-48aa-ae7d-63c30c5ca98f
# ╟─c6dcd042-b9cf-46e1-ba18-b3da3e5908bf
# ╠═c5fb9e28-ada9-40d7-85b4-29bc7a290461
# ╟─db907bb4-e9ea-4bc2-b82f-bb6d07a75558
# ╠═6ed8cd81-9f38-44b5-9870-206a6b9384f5
# ╟─b3634dbc-8c18-438e-8815-92630d32e75b
# ╠═32f53480-1c80-433f-97cf-9dfe1e359657
# ╟─a6c0fd49-5ea0-48a2-835a-43427845a6d4
# ╠═607860f0-76b3-4213-9936-489bf1be6b5c
# ╟─94114a3d-3534-407e-9dc5-2b7f09b447a6
# ╠═817f1fc8-228f-42a4-a707-14a717ff0e48
# ╠═d3d932be-5ae1-479b-97da-b81b01af944f
# ╠═5dfeb896-0735-48d1-b790-2dd45448cab9
# ╠═edbb7930-2052-4242-a06f-ed18038bc2e4
# ╟─a13d6676-e643-4146-a753-3f736e7c46c9
# ╠═eb40f67f-6c3e-44d4-b087-5780741e4121
