### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 5ec5b4b3-7e3c-4560-a994-ff4e910c5592
using Pkg

# ╔═╡ 2d6ec33a-831f-4256-be52-19e44875b25a
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ c1c28438-fc58-465a-b8c4-423ded1183c4
begin
	using Random
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, CmdStan.jl, support functions and data
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ ffc1c407-9de0-476a-9b2b-1927bd17ab69
md" ## Chapter 4.4 Linear predictions (DynamicHMC)"

# ╔═╡ 33f9375a-0cab-430a-9506-f6d2c823c9ba
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 6137503f-7af9-4fce-ac41-89ef1751dd3e
md"""
The CmdStan version of this notebook fits the models with `quap()` (the quadratic approximation) and, for the priors, also with Stan's NUTS. Here every model is sampled with DynamicHMC's NUTS, and the main model m4.3 is compared with Stan's NUTS at the end.
"""

# ╔═╡ 04dc83cc-dc41-4bd5-82ff-d49ec8be73fe
md" #### Julia code snippet 4.37"

# ╔═╡ 27b2093d-cc5e-4e5f-87fd-287c8c865bc8
begin
    d = CSV.read(sr_datadir("Howell1.csv"), DataFrame)
    d2 = d[d.age .>= 18, :]
end

# ╔═╡ b281d0cf-04ef-48d1-9a60-62a6b8e15e5f
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "Weight", ylabel = "Height", title = "Scatter plot of Howell1 data")
	scatter!(d2.weight, d2.height)
	f
end

# ╔═╡ 11706b77-ab7c-446f-a110-2c2bfb0ab6f4
md" #### Julia code snippet 4.38"

# ╔═╡ ce543e0b-51aa-4afb-ab4d-df63fed9331c
begin
    Random.seed!(2971)
    N = 100
    a = rand(Normal(178, 20), N)
    b = rand(Normal(0, 10), N)
end;

# ╔═╡ d3ddd47a-b5c6-46da-9012-b0bc575a1970
md" #### Julia code snippet 4.39"

# ╔═╡ 2e0706d5-a8cd-4275-94fb-d46b5ad61192
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight", ylabel = "height", title = "b ~ dnorm(0,10)")
	xlims!(extrema(d2.weight)...)
	ylims!(-100, 400)
	hlines!([0]; color = :black, linestyle = :dash)
	hlines!([272]; color = :black, linewidth = 0.5)
    x_mean = mean(d2.weight)
	x = collect(extrema(d2.weight))
    for (α, β) ∈ zip(a, b)
        lines!(x, α .+ β .* (x .- x_mean); color = (:black, 0.2))
    end
	f
end

# ╔═╡ 38f4326f-161c-4ddf-b0d9-80f75beb6319
md"""
##### Prior predictive simulation

The Stan models `stan4_3a` and `stan4_3b` have no data block, so sampling them gives draws from the priors of snippets 4.38 and 4.41:

```stan
parameters {
  real alpha;
  real beta;            // stan4_3b: real<lower=0> beta;
}
model {
  alpha ~ normal(178, 20);
  beta ~ normal(0, 10); // stan4_3b: beta ~ lognormal(0, 1);
}
```

Without data the DynamicHMC models need no fields. `beta`'s `<lower=0>` constraint becomes `asℝ₊`.
"""

# ╔═╡ da8add1c-3312-44ab-81e8-44fcbf8a1307
begin
	struct Prior4_3a end
	(::Prior4_3a)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(Normal(0, 10), θ.beta)
	t4_3a = as((alpha = asℝ, beta = asℝ))

	struct Prior4_3b end
	(::Prior4_3b)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(LogNormal(0, 1), θ.beta)
	t4_3b = as((alpha = asℝ, beta = asℝ₊))
end;

# ╔═╡ efcc81af-5588-475f-b207-0de3c0f41ae8
begin
	post4_3a = posterior_df(dhmc_sample(Prior4_3a(), t4_3a; rng = Xoshiro(1)))
	post4_3b = posterior_df(dhmc_sample(Prior4_3b(), t4_3b; rng = Xoshiro(2)))
end;

# ╔═╡ 07a6657a-9060-4b59-99dc-b1f22b432903
md" ###### Draws from the prior of m4.3a"

# ╔═╡ 7f866bfe-6e6c-4813-b45a-1ced10c80607
model_summary(post4_3a, [:alpha, :beta])

# ╔═╡ 06f07e80-ad60-409d-b5ab-066c8eb98124
md" ###### Draws from the prior of m4.3b"

# ╔═╡ e91076d6-028f-4a26-9f39-3392c138c9be
model_summary(post4_3b, [:alpha, :beta])

# ╔═╡ a46cdbec-3222-4df9-b882-fc7026a7f0e6
md" ## snippet 4.40"

# ╔═╡ 1000dc29-0b54-492a-8d0a-cc714fd1c685
let
	# As dens(rlnorm(1e4, 0, 1), xlim = c(0, 5), adj = 0.1)
	b = rand(LogNormal(0, 1), 10_000)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "b", ylabel = "Density")
	density!(b; bandwidth = 0.1 * KernelDensity.default_bandwidth(b), npoints = 512,  # as R's density()
		color = (:blue, 0.2), strokecolor = :blue, strokewidth = 2)
	xlims!(0, 5)
	f
end

# ╔═╡ 1134a0e4-2518-4857-8596-83c834b56d63
md" ### snippets 4.39 & 4.41"

# ╔═╡ e40b863f-cb26-4143-ac19-b4653c15cdcd
function prior_lines!(ax, alpha, beta)
	x = range(30.0, stop = 70.0, length = 50)
	xbar = mean(x)
	ylims!(ax, -100, 400)
	for i in 1:30
		lines!(ax, x, alpha[i] .+ beta[i] .* (x .- xbar), color = :grey)
	end
	hlines!(ax, [0.0, 272.0]; color = :darkred)
	text!(ax, "Embryo", position = (30.0, 1), color = :darkblue)
	text!(ax, "World's largest person (272 cm)", position = (30.0, 273.0), color = :darkblue)
end

# ╔═╡ 54b1632a-7558-467f-9dfe-7f23dcd6646d
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; ylabel = "height [cm]", xlabel = "weight [kg]", title = "beta ~ Normal(0, 10)")
	prior_lines!(ax, post4_3a.alpha, post4_3a.beta)
	ax = Axis(f[1, 2]; ylabel = "height [cm]", xlabel = "weight [kg]", title = "beta ~ LogNormal(0, 1)")
	prior_lines!(ax, post4_3b.alpha, post4_3b.beta)
	f
end

# ╔═╡ dbd3c9cf-4e14-4fb7-8d4c-210ebc9f87c3
md"""
The same prior with `log_beta ~ normal(0, 1)` as parameter (Stan model `stan4_3c`). `log_beta` is unconstrained, so its transformation is `asℝ`.
"""

# ╔═╡ 39a8fbc7-a3c1-4341-9347-6dd7b7abcec9
begin
	struct Prior4_3c end
	(::Prior4_3c)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(Normal(0, 1), θ.log_beta)
	t4_3c = as((alpha = asℝ, log_beta = asℝ))
	post4_3c = posterior_df(dhmc_sample(Prior4_3c(), t4_3c; rng = Xoshiro(3)))
	model_summary(post4_3c, [:alpha, :log_beta])
end

# ╔═╡ 1bcd3853-a887-48f6-8340-eb56570c8358
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; ylabel = "height [cm]", xlabel = "weight [kg]", title = "beta ~ LogNormal(0, 1)")
	prior_lines!(ax, post4_3b.alpha, post4_3b.beta)
	ax = Axis(f[1, 2]; ylabel = "height [cm]", xlabel = "weight [kg]", title = "beta = exp(log_beta), log_beta ~ Normal(0, 1)")
	prior_lines!(ax, post4_3c.alpha, exp.(post4_3c.log_beta))
	f
end

# ╔═╡ ffd75b42-5050-4161-a1df-2df794ed33c7
md" ## 4.4.2 - Finding the posterior distribution."

# ╔═╡ b3b3737f-f8d5-45c3-adfc-ac0ce5b039fb
md" #### Julia code snippet 4.42"

# ╔═╡ 1a87c45e-91b7-4ab2-a753-928f8bf29ace
stan4_3 = "
data {
    int N;
    vector[N] weight;
    vector[N] height;
    real xbar;
}
parameters {
    real a;
    real<lower=0> b;
    real<lower=0, upper=50> sigma;
}
model {
    a ~ normal(178, 20);
    b ~ lognormal(0, 1);
    sigma ~ uniform(0, 50);
    height ~ normal(a + b * (weight - xbar), sigma);
}
";

# ╔═╡ a3708eea-bf60-4dcc-9975-5402d57a248d
md"""
The DynamicHMC translation of `stan4_3`. `N` is not needed: it is the length of the data vectors. The vectorised `height ~ normal(...)` becomes a sum over the observations.
"""

# ╔═╡ 1f543875-30b9-4656-a96d-cdab6207434a
begin
	struct M4_3{T}
		weight::T
		height::T
		xbar::Float64
	end
	M4_3(df::DataFrame) = M4_3(df.weight, df.height, mean(df.weight))

	function (m::M4_3)(θ)
		(; a, b, sigma) = θ
		logpdf(Normal(178, 20), a) + logpdf(LogNormal(0, 1), b) +
			logpdf(Uniform(0, 50), sigma) +
			sum(i -> logpdf(Normal(a + b * (m.weight[i] - m.xbar), sigma), m.height[i]),
				eachindex(m.height))
	end

	t4_3 = as((a = asℝ, b = asℝ₊, sigma = as(Real, 0, 50)))
end;

# ╔═╡ 1e69f73f-359e-413e-b96d-fe5751455d1f
begin
	xbar = mean(d2.weight)
	r4_3 = dhmc_sample(M4_3(d2), t4_3; rng = Xoshiro(43))
	dhmc_summary(r4_3)
end

# ╔═╡ e6977a72-f7c3-47ef-bb84-d3e2998c013e
md" #### Julia code snippet 4.43"

# ╔═╡ caa79d70-c9a5-48c8-8775-90e8fbff963e
md" The same model with `log_b` as parameter. `exp(log_b)` has the same posterior as `b` above."

# ╔═╡ 2bf4d0d5-9ae6-40f9-9d9b-8a6f5784005a
begin
	struct M4_3log_b{T}
		weight::T
		height::T
		xbar::Float64
	end

	function (m::M4_3log_b)(θ)
		(; a, log_b, sigma) = θ
		b = exp(log_b)
		logpdf(Normal(178, 20), a) + logpdf(Normal(0, 1), log_b) +
			logpdf(Uniform(0, 50), sigma) +
			sum(i -> logpdf(Normal(a + b * (m.weight[i] - m.xbar), sigma), m.height[i]),
				eachindex(m.height))
	end

	t4_3log_b = as((a = asℝ, log_b = asℝ, sigma = as(Real, 0, 50)))
	post4_3log_b = posterior_df(dhmc_sample(
		M4_3log_b(d2.weight, d2.height, mean(d2.weight)), t4_3log_b; rng = Xoshiro(1)))
	post4_3log_b.b = exp.(post4_3log_b.log_b)
	model_summary(post4_3log_b, [:a, :log_b, :b, :sigma])
end

# ╔═╡ 4add220f-fbf2-4992-8f87-cc4701e7253f
md" ## 4.4.3 - Interpreting the posterior distribution."

# ╔═╡ 606c47ad-5e47-4c59-9882-c9853a62bac6
md" #### Julia code snippet 4.44"

# ╔═╡ cdef97ea-2891-4d11-bac3-c49702d5a350
begin
	post4_3 = posterior_df(r4_3)
	model_summary(post4_3, [:a, :b, :sigma])
end

# ╔═╡ 09b77fe6-4464-4169-9310-0b28d36310bd
md" #### Julia code snippet 4.45"

# ╔═╡ 3d72f8b4-e3b1-479d-a4ab-85db3d3141dc
md" The covariance of the draws (the CmdStan notebook shows `q4_3s.vcov`, the covariance of the quadratic approximation)."

# ╔═╡ f10cd845-6dac-4b29-b649-6efd2757a44c
round.(cov(Matrix(post4_3[:, [:a, :b, :sigma]])); digits = 3)

# ╔═╡ 0f7a5ee9-161f-4874-8b61-69c74e3b18fa
md" #### Julia code snippet 4.46"

# ╔═╡ f92a49a1-9037-41a2-ab2e-4411bb1b0736
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "Posterior mean line of m4.3")
	scatter!(d2.weight, d2.height)
	x = range(extrema(d2.weight)...; length = 50)
	lines!(x, mean(post4_3.a) .+ mean(post4_3.b) .* (x .- xbar); color = :black)
	f
end

# ╔═╡ f3dd6746-524b-4496-aa89-e1dc201fc4fe
md" #### Julia code snippet 4.47"

# ╔═╡ 137cfe1d-ff74-4557-b782-37add08fd005
first(post4_3, 5)

# ╔═╡ cf6f5f15-a5b7-4135-a357-029773ad64a9
md" #### Julia code snippets 4.48 and 4.49"

# ╔═╡ 7f077921-ba9c-45cf-83f7-41736ddd1f49
md" 20 lines from the posterior, fitted to the first N people."

# ╔═╡ 6d0d1d91-c17c-40b3-b3b4-b23b8c106c08
let
	f = Figure(; size = default_figure_resolution)
	for (i, N) in enumerate([10, 50, 150, 352])
		dN = d2[1:N, :]
		m = M4_3(dN)
		post = posterior_df(dhmc_sample(m, t4_3; ndraws = 200, nchains = 1, rng = Xoshiro(i)))
		ax = Axis(f[fldmod1(i, 2)...]; title = "N = $N", xlabel = "weight [kg]", ylabel = "height [cm]")
		xlims!(ax, extrema(d2.weight)...)
		ylims!(ax, extrema(d2.height)...)
		scatter!(dN.weight, dN.height)
		x = range(extrema(d2.weight)...; length = 2)
		for r in eachrow(post[end-19:end, :])
			lines!(x, r.a .+ r.b .* (x .- m.xbar); color = (:black, 0.3))
		end
	end
	f
end

# ╔═╡ e8cf2813-1426-42e2-9c7c-d2be8ae9dc6d
md" #### Julia code snippet 4.50"

# ╔═╡ 64f5fe90-7759-48bd-a565-6e44609eaa5d
mu_at_50 = post4_3.a .+ post4_3.b .* (50 - xbar);

# ╔═╡ 1cc51886-2128-4d93-90d0-30b7be63262c
md" #### Julia code snippet 4.51"

# ╔═╡ dccd8bf0-0e01-4c8c-b112-7a894220eaef
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "mu | weight = 50", ylabel = "density")
	density!(mu_at_50)
	f
end

# ╔═╡ eeb4bc37-cdf9-4300-9c6c-729b397b629a
md" #### Julia code snippet 4.52"

# ╔═╡ 834ae4cf-cfcb-4227-9f5d-f48726af6d3d
PI(mu_at_50)

# ╔═╡ d72e00e4-1be4-4e5b-bb07-83b64c4a9463
md" #### Julia code snippets 4.53 and 4.54"

# ╔═╡ 57474f2e-e40b-486f-971b-20069beea44c
md" `link()` computes `mu` for each draw of the posterior (here: 4000) and each weight in `weight_seq`. It returns one vector per weight."

# ╔═╡ 8885aab2-0f0e-4898-a200-9676257be570
begin
	weight_seq = 25:70
	mu = link(post4_3, (r, x) -> r.a + r.b * (x - xbar), weight_seq)
	size(mu), size(mu[1])
end

# ╔═╡ 4093edbd-87f8-4305-a75e-e938cedbbc72
md" #### Julia code snippet 4.55"

# ╔═╡ 2030de9d-808a-4f62-84c9-f28e7646a69d
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "mu for the first 100 draws")
	for i in 1:100
		scatter!(weight_seq, getindex.(mu, i); color = (:darkblue, 0.1), markersize = 6)
	end
	f
end

# ╔═╡ 3890f08c-655c-4fbb-b95a-72d8ed844b90
md" #### Julia code snippet 4.56"

# ╔═╡ cffa8e3e-601d-4c3b-bd3d-7fc60a30ab09
begin
	mu_mean = mean.(mu)
	mu_PI = PI.(mu)
	mu_HPDI = hpdi.(mu)
end;

# ╔═╡ 8008ad74-d71d-4fa2-b1fd-75be3268ed09
md" #### Julia code snippet 4.57"

# ╔═╡ 3122ca47-5c9c-4b00-97ec-585f7ab7192f
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "Mean mu and 89% PI of mu")
	scatter!(d2.weight, d2.height; color = (:darkblue, 0.5))
	band!(weight_seq, first.(mu_PI), last.(mu_PI); color = (:grey, 0.5))
	lines!(weight_seq, mu_mean; color = :black)
	f
end

# ╔═╡ 4b5c4175-995b-47bd-a892-81b0eff967fa
md" #### Julia code snippet 4.58"

# ╔═╡ 3db531c1-7df8-461f-99fc-869a597d4a4c
md" What `link()` does, written out."

# ╔═╡ 0bf82a1b-483a-491d-a9b1-c44f57cb37b3
let
	mu_link(weight) = post4_3.a .+ post4_3.b .* (weight - xbar)
	mu = mu_link.(weight_seq)
	mean.(mu) ≈ mu_mean
end

# ╔═╡ 56a92417-3ecf-4f88-99a2-dbdafa1cef99
md" #### Julia code snippet 4.59"

# ╔═╡ cac1e44d-dfc1-4565-b498-971e2c36e532
md" `simulate()` draws heights for each draw of the posterior and each weight. It returns one vector per weight, as `link()` does."

# ╔═╡ 15aa7d8e-e517-446c-a594-24ebc412c7b3
begin
	sim_height = simulate(post4_3, (r, x) -> Normal(r.a + r.b * (x - xbar), r.sigma), weight_seq; seed = 1)
	size(sim_height), size(sim_height[1])
end

# ╔═╡ 0e965ab7-327c-41b1-88e0-363f9611c2ac
md" #### Julia code snippet 4.60"

# ╔═╡ f07998af-8951-4d46-a011-cd89e8a9f581
height_PI = PI.(sim_height);

# ╔═╡ a95f03aa-beb6-4922-8575-e04ca9eeb0a2
md" #### Julia code snippet 4.61"

# ╔═╡ 4c6dadf7-3aef-43e6-a8ea-72082c601817
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]",
		title = "89% HPDI of mu (dark) and 89% PI of simulated heights (light)")
	scatter!(d2.weight, d2.height; color = (:darkblue, 0.5))
	band!(weight_seq, first.(height_PI), last.(height_PI); color = (:grey, 0.3))
	band!(weight_seq, first.(mu_HPDI), last.(mu_HPDI); color = (:grey, 0.6))
	lines!(weight_seq, mu_mean; color = :black)
	f
end

# ╔═╡ e8cf35da-5791-43d4-80c0-b09a68d5e093
md" #### Julia code snippet 4.62"

# ╔═╡ bf73992b-fdce-4afe-bd30-d5468a0163cc
md" More draws give smoother interval boundaries: 4 chains of 2500 draws."

# ╔═╡ 24508fb5-10b0-4864-a1ce-5469bc888ac3
let
	post = posterior_df(dhmc_sample(M4_3(d2), t4_3; ndraws = 2500, rng = Xoshiro(1)))
	sim = simulate(post, (r, x) -> Normal(r.a + r.b * (x - xbar), r.sigma), weight_seq; seed = 1)
	PI.(sim)[[1, end]]
end

# ╔═╡ 0c547f72-9893-4e81-bc95-7812b5e81697
md" #### Julia code snippet 4.63"

# ╔═╡ 76abedaa-6157-4ea6-bc09-c222d6d8ae07
md" What `simulate()` does, written out."

# ╔═╡ 6d78616a-8add-4f53-b446-aada7cecd87c
let
	sim = [rand.(Normal.(post4_3.a .+ post4_3.b .* (w - xbar), post4_3.sigma)) for w in weight_seq]
	PI.(sim)[[1, end]]
end

# ╔═╡ f8b793cb-c9f0-4189-95e1-4586054092a5
md"""
#### m4.3 with CmdStan.jl, for comparison

Stan's NUTS on `stan4_3`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ c800068d-a295-41ac-94cd-1811f3f17159
begin
	data4_3 = (N = nrow(d2), weight = d2.weight, height = d2.height, xbar = xbar)
	m4_3s = StanModel("m4.3s", stan4_3)
	fit4_3s = stan(m4_3s, Sample(); data = data4_3, init = (a = 178.0, b = 1.0, sigma = 10.0))
	post4_3s = posterior_df(fit4_3s)
	model_summary(post4_3s, [:a, :b, :sigma])
end

# ╔═╡ c9e2e828-d84e-4307-936c-4784c3e027b0
let
	f = Figure(; size = default_figure_resolution)
	for (i, p) in enumerate([:a, :b, :sigma])
		ax = Axis(f[1, i]; title = "Posterior $p", xlabel = string(p))
		density!(ax, post4_3[!, p]; label = "DynamicHMC", color = (:darkblue, 0.4))
		density!(ax, post4_3s[!, p]; label = "Stan", color = (:darkred, 0.4))
		axislegend(ax)
	end
	f
end

# ╔═╡ Cell order:
# ╠═5ec5b4b3-7e3c-4560-a994-ff4e910c5592
# ╠═2d6ec33a-831f-4256-be52-19e44875b25a
# ╠═c1c28438-fc58-465a-b8c4-423ded1183c4
# ╟─ffc1c407-9de0-476a-9b2b-1927bd17ab69
# ╠═33f9375a-0cab-430a-9506-f6d2c823c9ba
# ╟─6137503f-7af9-4fce-ac41-89ef1751dd3e
# ╟─04dc83cc-dc41-4bd5-82ff-d49ec8be73fe
# ╠═27b2093d-cc5e-4e5f-87fd-287c8c865bc8
# ╠═b281d0cf-04ef-48d1-9a60-62a6b8e15e5f
# ╟─11706b77-ab7c-446f-a110-2c2bfb0ab6f4
# ╠═ce543e0b-51aa-4afb-ab4d-df63fed9331c
# ╟─d3ddd47a-b5c6-46da-9012-b0bc575a1970
# ╠═2e0706d5-a8cd-4275-94fb-d46b5ad61192
# ╟─38f4326f-161c-4ddf-b0d9-80f75beb6319
# ╠═da8add1c-3312-44ab-81e8-44fcbf8a1307
# ╠═efcc81af-5588-475f-b207-0de3c0f41ae8
# ╟─07a6657a-9060-4b59-99dc-b1f22b432903
# ╠═7f866bfe-6e6c-4813-b45a-1ced10c80607
# ╟─06f07e80-ad60-409d-b5ab-066c8eb98124
# ╠═e91076d6-028f-4a26-9f39-3392c138c9be
# ╟─a46cdbec-3222-4df9-b882-fc7026a7f0e6
# ╠═1000dc29-0b54-492a-8d0a-cc714fd1c685
# ╟─1134a0e4-2518-4857-8596-83c834b56d63
# ╠═e40b863f-cb26-4143-ac19-b4653c15cdcd
# ╠═54b1632a-7558-467f-9dfe-7f23dcd6646d
# ╟─dbd3c9cf-4e14-4fb7-8d4c-210ebc9f87c3
# ╠═39a8fbc7-a3c1-4341-9347-6dd7b7abcec9
# ╠═1bcd3853-a887-48f6-8340-eb56570c8358
# ╟─ffd75b42-5050-4161-a1df-2df794ed33c7
# ╟─b3b3737f-f8d5-45c3-adfc-ac0ce5b039fb
# ╠═1a87c45e-91b7-4ab2-a753-928f8bf29ace
# ╟─a3708eea-bf60-4dcc-9975-5402d57a248d
# ╠═1f543875-30b9-4656-a96d-cdab6207434a
# ╠═1e69f73f-359e-413e-b96d-fe5751455d1f
# ╟─e6977a72-f7c3-47ef-bb84-d3e2998c013e
# ╟─caa79d70-c9a5-48c8-8775-90e8fbff963e
# ╠═2bf4d0d5-9ae6-40f9-9d9b-8a6f5784005a
# ╟─4add220f-fbf2-4992-8f87-cc4701e7253f
# ╟─606c47ad-5e47-4c59-9882-c9853a62bac6
# ╠═cdef97ea-2891-4d11-bac3-c49702d5a350
# ╟─09b77fe6-4464-4169-9310-0b28d36310bd
# ╟─3d72f8b4-e3b1-479d-a4ab-85db3d3141dc
# ╠═f10cd845-6dac-4b29-b649-6efd2757a44c
# ╟─0f7a5ee9-161f-4874-8b61-69c74e3b18fa
# ╠═f92a49a1-9037-41a2-ab2e-4411bb1b0736
# ╟─f3dd6746-524b-4496-aa89-e1dc201fc4fe
# ╠═137cfe1d-ff74-4557-b782-37add08fd005
# ╟─cf6f5f15-a5b7-4135-a357-029773ad64a9
# ╟─7f077921-ba9c-45cf-83f7-41736ddd1f49
# ╠═6d0d1d91-c17c-40b3-b3b4-b23b8c106c08
# ╟─e8cf2813-1426-42e2-9c7c-d2be8ae9dc6d
# ╠═64f5fe90-7759-48bd-a565-6e44609eaa5d
# ╟─1cc51886-2128-4d93-90d0-30b7be63262c
# ╠═dccd8bf0-0e01-4c8c-b112-7a894220eaef
# ╟─eeb4bc37-cdf9-4300-9c6c-729b397b629a
# ╠═834ae4cf-cfcb-4227-9f5d-f48726af6d3d
# ╟─d72e00e4-1be4-4e5b-bb07-83b64c4a9463
# ╟─57474f2e-e40b-486f-971b-20069beea44c
# ╠═8885aab2-0f0e-4898-a200-9676257be570
# ╟─4093edbd-87f8-4305-a75e-e938cedbbc72
# ╠═2030de9d-808a-4f62-84c9-f28e7646a69d
# ╟─3890f08c-655c-4fbb-b95a-72d8ed844b90
# ╠═cffa8e3e-601d-4c3b-bd3d-7fc60a30ab09
# ╟─8008ad74-d71d-4fa2-b1fd-75be3268ed09
# ╠═3122ca47-5c9c-4b00-97ec-585f7ab7192f
# ╟─4b5c4175-995b-47bd-a892-81b0eff967fa
# ╟─3db531c1-7df8-461f-99fc-869a597d4a4c
# ╠═0bf82a1b-483a-491d-a9b1-c44f57cb37b3
# ╟─56a92417-3ecf-4f88-99a2-dbdafa1cef99
# ╟─cac1e44d-dfc1-4565-b498-971e2c36e532
# ╠═15aa7d8e-e517-446c-a594-24ebc412c7b3
# ╟─0e965ab7-327c-41b1-88e0-363f9611c2ac
# ╠═f07998af-8951-4d46-a011-cd89e8a9f581
# ╟─a95f03aa-beb6-4922-8575-e04ca9eeb0a2
# ╠═4c6dadf7-3aef-43e6-a8ea-72082c601817
# ╟─e8cf35da-5791-43d4-80c0-b09a68d5e093
# ╟─bf73992b-fdce-4afe-bd30-d5468a0163cc
# ╠═24508fb5-10b0-4864-a1ce-5469bc888ac3
# ╟─0c547f72-9893-4e81-bc95-7812b5e81697
# ╟─76abedaa-6157-4ea6-bc09-c222d6d8ae07
# ╠═6d78616a-8add-4f53-b446-aada7cecd87c
# ╟─f8b793cb-c9f0-4189-95e1-4586054092a5
# ╠═c800068d-a295-41ac-94cd-1811f3f17159
# ╠═c9e2e828-d84e-4307-936c-4784c3e027b0
