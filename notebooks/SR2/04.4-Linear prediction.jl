### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 660174a6-c8d1-5738-ae19-46f13bc70b0d
using Pkg

# ╔═╡ 460d97fd-df0e-5b5f-b61a-03ce98e7d405
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 8f997fc1-1fa0-5bc1-ae76-912ac2433185
begin
	# Graphics specific
	using CairoMakie
    using LaTeXStrings

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ e43995e3-97d4-5afc-82cf-53a323e6142a
md" ## Chapter 4.4 Linear predictions (DynamicHMC)"

# ╔═╡ 6dfb5ef7-538e-5c8a-a358-74d8067d0bf3
md" ##### Set page layout for notebooks."

# ╔═╡ d5c52b4d-3276-5261-827e-8862ec9422f2
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 3f92d9e5-5f98-57c6-af2d-5b8379c1ce49
md" #### Julia code snippet 4.37"

# ╔═╡ afb21a80-7c83-5fd6-885c-7d680643cd69
begin
    d = CSV.read(sr_datadir("Howell1.csv"), DataFrame)
    d2 = d[d.age .>= 18,:]
end

# ╔═╡ 2f227eeb-54f9-526e-bd07-af49f16ec574
let

	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Weight", ylabel="Height", title="Scatter plot of Howell1 data")
	Makie.scatter!(d2.weight, d2.height)
	f
end

# ╔═╡ 41f97d3b-3bbd-534f-a42e-4831f7b1e820
md" #### Julia code snippet 4.38"

# ╔═╡ cae10a10-ba42-5b1a-a980-3e893381cbe9
begin
    Random.seed!(2971)
    N = 100
    a = rand(Normal(178, 20), N)
    b = rand(Normal(0, 10), N);
end;

# ╔═╡ ee751cf7-0181-5207-9d80-fa1f2770268a
md" #### Julia code snippet 4.39"

# ╔═╡ 16fb92c7-c8a4-5f4d-82e8-fdf180cbf1f2
let
	# As 4.39: the prior lines, with the y-axis from -100 to 400
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="weight", ylabel="height", title="b ~ dnorm(0,10)")
	xlims!(extrema(d2.weight)...)
	ylims!(-100, 400)
	hlines!([0]; color=:black, linestyle=:dash)
	hlines!([272]; color=:black, linewidth=0.5)
    x_mean = mean(d2.weight)
	x = collect(extrema(d2.weight))
    for (α, β) ∈ zip(a, b)
        lines!(x, α .+ β .* (x .- x_mean); color=(:black, 0.2))
    end
	f
end

# ╔═╡ 41c1c354-c632-5791-80ab-4af06a755ece
md"""
##### Prior predictive simulation with DynamicHMC.

The Stan models `stan4_3a` and `stan4_3b` of the CmdStan notebook have no data block: sampling them gives draws from the priors of snippets 4.38 and 4.41.

```stan
parameters {
 real alpha;                       // Intercept
 real beta;                        // Slope (regression coefficients)
}
model {
    alpha ~ normal(178, 20);
    beta ~ normal(0, 10);
}
```

`stan4_3b` declares `real<lower=0> beta` with `beta ~ lognormal(0, 1)`. Without data the DynamicHMC models need no fields; `beta`'s `<lower=0>` constraint becomes `asℝ₊`. `dhmc_quap()` gives the quadratic approximation of the priors.
"""

# ╔═╡ edab9d42-a3e7-56ac-bb92-c3e48e3066d1
begin
	struct Prior4_3a end
	(::Prior4_3a)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(Normal(0, 10), θ.beta)
	t4_3a = as((alpha = asℝ, beta = asℝ))

	struct Prior4_3b end
	(::Prior4_3b)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(LogNormal(0, 1), θ.beta)
	t4_3b = as((alpha = asℝ, beta = asℝ₊))
end;

# ╔═╡ c638f4dc-3443-5d96-94bc-a0bfbaba9ec1
begin
    init = (alpha = 170.0, beta = 2.0)
    q4_3a = dhmc_quap(Prior4_3a(), t4_3a; init)
    quap4_3a_df = posterior_df(q4_3a; rng = Xoshiro(1))
	post4_3a_df = posterior_df(dhmc_sample(Prior4_3a(), t4_3a; init, rng = Xoshiro(1)))
    q4_3b = dhmc_quap(Prior4_3b(), t4_3b; init)
    quap4_3b_df = posterior_df(q4_3b; rng = Xoshiro(2))
	post4_3b_df = posterior_df(dhmc_sample(Prior4_3b(), t4_3b; init, rng = Xoshiro(2)))
end;

# ╔═╡ 4bfdc67a-af65-5dce-ac71-111863ba7813
md" ###### Quadratic approximation of the prior of m4.3a"

# ╔═╡ c837c938-8cce-5c00-8545-ad21b06317f0
model_summary(quap4_3a_df, [:alpha, :beta])

# ╔═╡ 905adaf9-cc4c-574f-ba39-fdccda9a5995
md" ###### DynamicHMC draws from the prior of m4.3a"

# ╔═╡ 250e1e1d-06ae-5ef4-866b-2ba1341e3009
model_summary(post4_3a_df, [:alpha, :beta])

# ╔═╡ 93e49e0a-5223-56b7-9fc6-e8755377faff
md" ###### Quadratic approximation of the prior of m4.3b"

# ╔═╡ 5b82b084-0ecf-5aa9-99c4-f7b4b7e057fa
model_summary(quap4_3b_df, [:alpha, :beta])

# ╔═╡ d160c4b0-f7cc-5815-8872-b50ca9785461
md" ###### DynamicHMC draws from the prior of m4.3b"

# ╔═╡ 8a72b986-af7b-574b-a6ed-fdeb94f1336d
model_summary(post4_3b_df, [:alpha, :beta])

# ╔═╡ db00cdea-b73d-5d28-8800-9ab594ccf52a
md"""
###### Modes of the priors (behind the quadratic approximations)

The mode of LogNormal(0, 1) is exp(-1) ≈ 0.37; its mean is exp(0.5) ≈ 1.65. The quadratic approximation, a Normal at the mode, misses the long right tail that the draws show.
"""

# ╔═╡ cb223b66-4df8-5af9-b084-ce792405bd3f
q4_3a

# ╔═╡ 47cfe3a6-26e4-536d-a799-e6669fe6c403
q4_3b

# ╔═╡ 24d0a9a9-0a7d-5aa0-b800-f71ffe345c37
md" ## snippet 4.40"

# ╔═╡ efa094de-2e78-5327-a1e5-c614be329f7a
let
	# As dens(rlnorm(1e4, 0, 1), xlim = c(0, 5), adj = 0.1)
	b = rand(LogNormal(0, 1), 10_000)
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="b", ylabel="Density")
	density!(b; bandwidth = 0.1 * KernelDensity.default_bandwidth(b), npoints = 512,  # as R's density()
		color=(:blue, 0.2), strokecolor=:blue, strokewidth=2)
	xlims!(0, 5)
	f
end

# ╔═╡ b4eee43f-fe05-51a7-8660-a788d24c19cd
md" ### snippets 4.39 & 4.41"

# ╔═╡ 1274879c-c84a-50fc-ab3b-ffba7e441d27
let
	begin
	    x = range(30.0, stop=70.0, length=50)
	    xbar = mean(x)

		f = Figure(;size=default_figure_resolution)
		ax = Axis(f[1, 1]; ylabel="height [cm]", xlabel="weight [kg]", title="beta ~ Normal(0, 10)")
	    ylims!(ax, -100, 400)
	    for i in 1:30
	        lines!(x, post4_3a_df.alpha[i] .+ post4_3a_df.beta[i] .* (x .- xbar), color=:grey)
	    end
	    hlines!([0.0, 272.0]; color=:darkred)
	    text!("Embryo", position=(30.0, 1), color=:darkblue)
	    text!("World's largest person (272 cm)", position=(30.0, 273.0), color=:darkblue)
		
	    ax = Axis(f[1, 2]; ylabel="height [cm]", xlabel="weight [kg]", title="beta ~ LogNormal(0, 1)")
		ylims!(ax, -100, 400)
	    for i in 1:30
	        lines!(x, post4_3b_df.alpha[i] .+ post4_3b_df.beta[i] .* (x .- xbar), color=:grey)
	    end
	    hlines!([0.0, 272.0]; color=:darkred)
	    text!("Embryo", position=(30.0, 1), color=:darkblue)
	    text!("World's largest person (272 cm)", position=(30.0, 273.0), color=:darkblue)
	
	    f
	end
end

# ╔═╡ 2774310a-3711-55cd-b94b-570ab516e2b6
md"""
The Stan model `stan4_3c` samples `log_beta ~ normal(0, 1)` instead; `exp(log_beta)` then has the LogNormal(0, 1) prior of `beta`.
"""

# ╔═╡ 9da946ef-217d-58b1-854b-81c3cebd13c1
begin
	struct Prior4_3c end
	(::Prior4_3c)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(Normal(0, 1), θ.log_beta)
	t4_3c = as((alpha = asℝ, log_beta = asℝ))
    q4_3c = dhmc_quap(Prior4_3c(), t4_3c; init = (alpha = 170.0, log_beta = 0.0))
    quap4_3c_df = posterior_df(q4_3c; rng = Xoshiro(3))
    model_summary(quap4_3c_df, [:alpha, :log_beta])
end

# ╔═╡ 23ff2d01-a61a-5c9d-a06b-aa581b26968d
let
	begin
	    x = range(30.0, stop=70.0, length=50)
	    xbar = mean(x)

		f = Figure(;size=default_figure_resolution)
	    ax = Axis(f[1, 1]; ylabel="height [cm]", xlabel="weight [kg]", title="beta ~ LogNormal(0, 1)")
		ylims!(ax, -100, 400)
	    for i in 1:30
	        lines!(x, post4_3b_df.alpha[i] .+ post4_3b_df.beta[i] .* (x .- xbar), color=:grey)
	    end
	    hlines!([0.0, 272.0], color=:darkred)
	    text!("Embryo", position=(30.0, 1), color=:darkblue)
	    text!("World's largest person (272 cm)", position=(30.0, 273.0), color=:darkblue)
	
		ax = Axis(f[1, 2]; ylabel="height [cm]", xlabel="weight [kg]", title="beta = exp(log_beta), log_beta ~ Normal(0, 1)")
	    ylims!(ax, -100, 400)
	    for i in 1:30
	        lines!(x, quap4_3c_df.alpha[i] .+ exp(quap4_3c_df.log_beta[i]) .* (x .- xbar), color=:grey)
	    end
	    hlines!([0.0, 272.0], color=:darkred)
	    text!("Embryo", position=(30.0, 1.0), color=:darkblue)
	    text!("World's largest person (272 cm)", position=(30.0, 273.0), color=:darkblue)
		
	    f
	end
end

# ╔═╡ 793da9b0-6b7e-5d29-9ed9-bbcf5a5e48e9
md" ## 4.4.2 - Finding the posterior distribution."

# ╔═╡ 88fb03de-6c55-5a4d-9117-e18cff22c332
md"""
#### Julia code snippet 4.42

The Stan model of the CmdStan notebook:

```stan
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
```

The DynamicHMC translation. `N` is not needed: it is the length of the data vectors. The vectorised `height ~ normal(...)` becomes a sum over the observations.
"""

# ╔═╡ 71a9625f-f114-597b-8a0a-220ff73a23f4
begin
	struct M4_3{T}
		weight::T
		height::T
		xbar::Float64
	end

	function (m::M4_3)(θ)
		(; a, b, sigma) = θ
		lp = logpdf(Normal(178, 20), a) + logpdf(LogNormal(0, 1), b) +
			logpdf(Uniform(0, 50), sigma)
		for i in eachindex(m.height)
			lp += logpdf(Normal(a + b * (m.weight[i] - m.xbar), sigma), m.height[i])
		end
		lp
	end

	t4_3 = as((a = asℝ, b = asℝ₊, sigma = as(Real, 0, 50)))
end;

# ╔═╡ 380bdeb4-19a8-5919-b843-ee4b3a050e50
md" As in the book, the model is fitted with the quadratic approximation; NUTS draws follow, for comparison."

# ╔═╡ a326147c-4e45-5739-a309-686f0a74d027
begin
	xbar = mean(d2.weight)
	m4_3 = M4_3(d2.weight, d2.height, xbar)
	init4_3 = (a = 178.0, b = 1.0, sigma = 10.0)
	q4_3 = dhmc_quap(m4_3, t4_3; init = init4_3)
end

# ╔═╡ 51a91d07-07de-5a44-aef6-c299c28b3686
begin
	r4_3 = dhmc_sample(m4_3, t4_3; init = init4_3, rng = Xoshiro(43))
	dhmc_summary(r4_3)
end

# ╔═╡ 7a03d72e-98d7-581e-9e97-64a76aa81cc2
md" #### Julia code snippet 4.43"

# ╔═╡ a2f0bed9-5bac-58af-8275-f78db466e0ae
md" The same model with `log_b` as parameter. `exp(log_b)` has the same posterior as `b` above."

# ╔═╡ cc78727e-0495-5b1c-bce6-bfd3ad0e80ab
begin
	struct M4_3log_b{T}
		weight::T
		height::T
		xbar::Float64
	end

	function (m::M4_3log_b)(θ)
		(; a, log_b, sigma) = θ
		b = exp(log_b)
		lp = logpdf(Normal(178, 20), a) + logpdf(Normal(0, 1), log_b) +
			logpdf(Uniform(0, 50), sigma)
		for i in eachindex(m.height)
			lp += logpdf(Normal(a + b * (m.weight[i] - m.xbar), sigma), m.height[i])
		end
		lp
	end
end;

# ╔═╡ 9132e8d8-2c8b-54f6-a84c-fc6ce641ba59
let
	t = as((a = asℝ, log_b = asℝ, sigma = as(Real, 0, 50)))
	q = dhmc_quap(M4_3log_b(d2.weight, d2.height, xbar), t; init = (a = 178.0, log_b = 0.0, sigma = 10.0))
	post = posterior_df(q; rng = Xoshiro(1))
	post.b = exp.(post.log_b)
	model_summary(post, [:a, :log_b, :b, :sigma])
end

# ╔═╡ b725397b-a581-539e-a97f-5bdf265df9a7
md" ## 4.4.3 - Interpreting the posterior distribution."

# ╔═╡ 1a64a302-be7c-552c-98f9-48b683ff81c5
md" #### Julia code snippet 4.44"

# ╔═╡ a218ef65-8c54-5018-a386-83a67570a67b
begin
	post4_3 = posterior_df(q4_3; rng = Xoshiro(1))
	model_summary(post4_3, [:a, :b, :sigma])
end

# ╔═╡ a25ffaed-b192-5ed5-8088-f6d5075ceba6
md" R: `a` 154.60 (sd 0.27), `b` 0.90 (sd 0.04), `sigma` 5.07 (sd 0.19)."

# ╔═╡ 6eadefc6-7f10-5a43-a628-a545205a1748
md" #### Julia code snippet 4.45"

# ╔═╡ 557161d3-15c2-5d1e-9008-335342994a0a
NamedArray(round.(q4_3.vcov; digits = 3), (q4_3.names, q4_3.names))

# ╔═╡ cfc2e788-bd14-5386-9663-5442ee9624c1
md" #### Julia code snippet 4.46"

# ╔═╡ bdad1a34-0201-5127-8e4c-767b6d421590
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "Posterior mean line of m4.3")
	scatter!(d2.weight, d2.height)
	x = range(extrema(d2.weight)...; length = 50)
	lines!(x, mean(post4_3.a) .+ mean(post4_3.b) .* (x .- xbar); color = :black)
	f
end

# ╔═╡ 1c8bd598-8b4a-54e6-993b-92bff5257180
md" #### Julia code snippet 4.47"

# ╔═╡ a5798348-81a0-5112-a9d9-df44bf062cf4
first(post4_3, 5)

# ╔═╡ b82f38cc-f043-55cb-951c-8e049816a14f
md" #### Julia code snippets 4.48 and 4.49"

# ╔═╡ 4b8dc665-0d2a-5209-ae58-2be6903f92e4
md" 20 lines from the posterior, fitted to the first N people."

# ╔═╡ fc883b20-af93-57c0-a54e-6038e5a9eb94
let
	f = Figure(; size = default_figure_resolution)
	for (i, N) in enumerate([10, 50, 150, 352])
		dN = d2[1:N, :]
		xbarN = mean(dN.weight)
		q = dhmc_quap(M4_3(dN.weight, dN.height, xbarN), t4_3; init = init4_3)
		post = posterior_df(q; draws = 20, rng = Xoshiro(1))
		ax = Axis(f[fldmod1(i, 2)...]; title = "N = $N", xlabel = "weight [kg]", ylabel = "height [cm]")
		xlims!(ax, extrema(d2.weight)...)
		ylims!(ax, extrema(d2.height)...)
		scatter!(dN.weight, dN.height)
		x = range(extrema(d2.weight)...; length = 2)
		for r in eachrow(post)
			lines!(x, r.a .+ r.b .* (x .- xbarN); color = (:black, 0.3))
		end
	end
	f
end

# ╔═╡ a9b0fb4a-0c0e-5959-b35b-796f9bb97358
md" #### Julia code snippet 4.50"

# ╔═╡ e0adeb1e-d7c8-5b0d-b701-c867b9a38045
mu_at_50 = post4_3.a .+ post4_3.b .* (50 - xbar);

# ╔═╡ 8b183393-c974-58a9-b902-617daecdf454
md" #### Julia code snippet 4.51"

# ╔═╡ d6773432-d9b7-56ff-b75e-89b8a4059f8e
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "mu | weight = 50", ylabel = "density")
	density!(mu_at_50)
	f
end

# ╔═╡ 203a52c2-a4f2-5acc-acea-95611e377610
md" #### Julia code snippet 4.52"

# ╔═╡ e1b051a4-6fe4-586b-ad92-9ea4914f4ec6
PI(mu_at_50)

# ╔═╡ 5553cda0-de2b-5f65-bfca-d8b5c571a767
md" #### Julia code snippets 4.53 and 4.54"

# ╔═╡ 6c1b28c3-9f6f-5467-92b9-8e0967a3088d
md" `link()` computes `mu` for each draw of the posterior (here: 4000) and each weight in `weight_seq`. It returns one vector per weight."

# ╔═╡ b961174d-de3a-5bbf-b8d9-7bc635da681a
begin
	weight_seq = 25:70
	mu = link(post4_3, (r, x) -> r.a + r.b * (x - xbar), weight_seq)
	size(mu), size(mu[1])
end

# ╔═╡ 1c165320-54e1-5d19-b26b-c7421191e79d
md" #### Julia code snippet 4.55"

# ╔═╡ 4fa0bf43-1f41-5c2c-96bf-5992fecc4859
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "mu for the first 100 draws")
	for i in 1:100
		scatter!(weight_seq, getindex.(mu, i); color = (:darkblue, 0.1), markersize = 6)
	end
	f
end

# ╔═╡ edf62013-eced-54de-b1e4-97bad6ee862f
md" #### Julia code snippet 4.56"

# ╔═╡ 55602b6f-3c06-5c90-a6d5-6ae975af411e
begin
	mu_mean = mean.(mu)
	mu_PI = PI.(mu)
	mu_HPDI = hpdi.(mu)
end;

# ╔═╡ 4438d425-9411-5441-9994-50c6e540cb26
md" #### Julia code snippet 4.57"

# ╔═╡ 32af4eb1-35e4-5bef-afd8-12ece5081635
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "Mean mu and 89% PI of mu")
	scatter!(d2.weight, d2.height; color = (:darkblue, 0.5))
	band!(weight_seq, first.(mu_PI), last.(mu_PI); color = (:grey, 0.5))
	lines!(weight_seq, mu_mean; color = :black)
	f
end

# ╔═╡ de1de2b7-9b9a-5968-b297-09c91f33a59c
md" #### Julia code snippet 4.58"

# ╔═╡ abb0181c-3403-5e98-b615-306b4cc7a3cf
md" What `link()` does, written out."

# ╔═╡ 2e8baaaf-6973-5021-b8ce-a38295833e67
let
	mu_link(weight) = post4_3.a .+ post4_3.b .* (weight - xbar)
	mu = mu_link.(weight_seq)
	mean.(mu) ≈ mu_mean
end

# ╔═╡ 4ef3690f-f2b0-5a3f-8789-ae1794b3d1dd
md" #### Julia code snippet 4.59"

# ╔═╡ 197ac3e9-aca4-5d64-912c-620a710aaa2e
md" `simulate()` draws heights for each draw of the posterior and each weight. It returns one vector per weight, as `link()` does."

# ╔═╡ 8ed17a6f-29ef-53b5-8b3c-27f601bc4c79
begin
	sim_height = simulate(post4_3, (r, x) -> Normal(r.a + r.b * (x - xbar), r.sigma), weight_seq; seed = 1)
	size(sim_height), size(sim_height[1])
end

# ╔═╡ c709ecfe-57ac-5f5a-a988-3afbc29d7176
md" #### Julia code snippet 4.60"

# ╔═╡ d14ac2ce-5ec1-58c0-a277-e45555b9aa6e
height_PI = PI.(sim_height);

# ╔═╡ 402a2664-86fe-5e3d-bab7-7b2b07ec158f
md" #### Julia code snippet 4.61"

# ╔═╡ 1a4dcf28-4aaf-581e-ad67-f38b0b3a8e8a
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

# ╔═╡ 8c9f5d13-def2-5342-b535-3d6a4a2797dc
md" #### Julia code snippet 4.62"

# ╔═╡ 92ba2ef6-3ac3-596f-8247-e352b8d59a1f
md" More draws give smoother interval boundaries."

# ╔═╡ ecafcd57-b34f-5bfd-a522-75c34f5089ee
let
	post = posterior_df(q4_3; draws = 10_000, rng = Xoshiro(1))
	sim = simulate(post, (r, x) -> Normal(r.a + r.b * (x - xbar), r.sigma), weight_seq; seed = 1)
	PI.(sim)[[1, end]]
end

# ╔═╡ baa7836b-e788-5627-a532-3b4a85fc7512
md" #### Julia code snippet 4.63"

# ╔═╡ 6f6a70d4-709a-53dd-a159-0fdc7ad314e9
md" What `simulate()` does, written out."

# ╔═╡ b83a9155-9768-50ef-b4d6-ba3edc708869
let
	sim = [rand.(Normal.(post4_3.a .+ post4_3.b .* (w - xbar), post4_3.sigma)) for w in weight_seq]
	PI.(sim)[[1, end]]
end

# ╔═╡ 1baa4efd-109c-5af9-b4e5-c59d2bb3ab21
md"""
#### m4.3 with CmdStan.jl, for comparison

The quadratic approximation and the NUTS draws of m4.3 against Stan's. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 14564017-5cda-4329-be9f-b3d2db762f65
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 2c251c8d-2d00-40cc-bc05-312c4ca43fee
if compare_stan
	using CmdStan
end

# ╔═╡ 95090d54-aca5-5256-bff8-f780d493a6a0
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

# ╔═╡ 8f1daceb-f462-5721-adeb-d55840124c91
if compare_stan
	begin
		data4_3 = (N = nrow(d2), weight = d2.weight, height = d2.height, xbar = xbar)
		res4_3 = compare_with_stan("m4.3", stan4_3, data4_3, posterior_df(r4_3); init = init4_3)
		m4_3s = res4_3.model
		q4_3s = quap(m4_3s; data = data4_3, seed = 1, init = init4_3)
		fit4_3s = res4_3.fit
	end
end;

# ╔═╡ c265f741-4cff-5bbc-b323-6a0a926f6016
md" Quadratic approximations: `dhmc_quap` against CmdStan.jl's `quap`."

# ╔═╡ 9252e8e1-64b0-55f2-a5af-4277bb7943f0
if compare_stan
	let
		i = [findfirst(==(p), q4_3.names) for p in ["a", "b", "sigma"]]
		j = [findfirst(==(p), q4_3s.names) for p in ["a", "b", "sigma"]]
		DataFrame(parameter = ["a", "b", "sigma"],
			mode_dhmc_quap = q4_3.mode[i], mode_stan_quap = q4_3s.mode[j],
			sd_dhmc_quap = sqrt.(diag(q4_3.vcov)[i]), sd_stan_quap = sqrt.(diag(q4_3s.vcov)[j]))
	end
end

# ╔═╡ 7e9573d9-91fc-5fe5-ac40-f20cd8dfe1ef
md" NUTS: DynamicHMC against Stan."

# ╔═╡ 097863cc-16cd-5407-83b8-e34579275107
if compare_stan
	res4_3.comparison
end

# ╔═╡ c6ae46a6-2f77-5b05-9582-ad4067181090
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 41c41ac3-330f-5ba9-a808-7993592ac4c7
if compare_stan
	stan_timing = DataFrame([res4_3.timing])
end

# ╔═╡ Cell order:
# ╠═660174a6-c8d1-5738-ae19-46f13bc70b0d
# ╠═460d97fd-df0e-5b5f-b61a-03ce98e7d405
# ╠═8f997fc1-1fa0-5bc1-ae76-912ac2433185
# ╟─e43995e3-97d4-5afc-82cf-53a323e6142a
# ╟─6dfb5ef7-538e-5c8a-a358-74d8067d0bf3
# ╠═d5c52b4d-3276-5261-827e-8862ec9422f2
# ╟─3f92d9e5-5f98-57c6-af2d-5b8379c1ce49
# ╠═afb21a80-7c83-5fd6-885c-7d680643cd69
# ╠═2f227eeb-54f9-526e-bd07-af49f16ec574
# ╟─41f97d3b-3bbd-534f-a42e-4831f7b1e820
# ╠═cae10a10-ba42-5b1a-a980-3e893381cbe9
# ╟─ee751cf7-0181-5207-9d80-fa1f2770268a
# ╠═16fb92c7-c8a4-5f4d-82e8-fdf180cbf1f2
# ╟─41c1c354-c632-5791-80ab-4af06a755ece
# ╠═edab9d42-a3e7-56ac-bb92-c3e48e3066d1
# ╠═c638f4dc-3443-5d96-94bc-a0bfbaba9ec1
# ╟─4bfdc67a-af65-5dce-ac71-111863ba7813
# ╠═c837c938-8cce-5c00-8545-ad21b06317f0
# ╟─905adaf9-cc4c-574f-ba39-fdccda9a5995
# ╠═250e1e1d-06ae-5ef4-866b-2ba1341e3009
# ╟─93e49e0a-5223-56b7-9fc6-e8755377faff
# ╠═5b82b084-0ecf-5aa9-99c4-f7b4b7e057fa
# ╟─d160c4b0-f7cc-5815-8872-b50ca9785461
# ╠═8a72b986-af7b-574b-a6ed-fdeb94f1336d
# ╟─db00cdea-b73d-5d28-8800-9ab594ccf52a
# ╠═cb223b66-4df8-5af9-b084-ce792405bd3f
# ╠═47cfe3a6-26e4-536d-a799-e6669fe6c403
# ╟─24d0a9a9-0a7d-5aa0-b800-f71ffe345c37
# ╠═efa094de-2e78-5327-a1e5-c614be329f7a
# ╟─b4eee43f-fe05-51a7-8660-a788d24c19cd
# ╠═1274879c-c84a-50fc-ab3b-ffba7e441d27
# ╟─2774310a-3711-55cd-b94b-570ab516e2b6
# ╠═9da946ef-217d-58b1-854b-81c3cebd13c1
# ╠═23ff2d01-a61a-5c9d-a06b-aa581b26968d
# ╟─793da9b0-6b7e-5d29-9ed9-bbcf5a5e48e9
# ╟─88fb03de-6c55-5a4d-9117-e18cff22c332
# ╠═71a9625f-f114-597b-8a0a-220ff73a23f4
# ╟─380bdeb4-19a8-5919-b843-ee4b3a050e50
# ╠═a326147c-4e45-5739-a309-686f0a74d027
# ╠═51a91d07-07de-5a44-aef6-c299c28b3686
# ╟─7a03d72e-98d7-581e-9e97-64a76aa81cc2
# ╟─a2f0bed9-5bac-58af-8275-f78db466e0ae
# ╠═cc78727e-0495-5b1c-bce6-bfd3ad0e80ab
# ╠═9132e8d8-2c8b-54f6-a84c-fc6ce641ba59
# ╟─b725397b-a581-539e-a97f-5bdf265df9a7
# ╟─1a64a302-be7c-552c-98f9-48b683ff81c5
# ╠═a218ef65-8c54-5018-a386-83a67570a67b
# ╟─a25ffaed-b192-5ed5-8088-f6d5075ceba6
# ╟─6eadefc6-7f10-5a43-a628-a545205a1748
# ╠═557161d3-15c2-5d1e-9008-335342994a0a
# ╟─cfc2e788-bd14-5386-9663-5442ee9624c1
# ╠═bdad1a34-0201-5127-8e4c-767b6d421590
# ╟─1c8bd598-8b4a-54e6-993b-92bff5257180
# ╠═a5798348-81a0-5112-a9d9-df44bf062cf4
# ╟─b82f38cc-f043-55cb-951c-8e049816a14f
# ╟─4b8dc665-0d2a-5209-ae58-2be6903f92e4
# ╠═fc883b20-af93-57c0-a54e-6038e5a9eb94
# ╟─a9b0fb4a-0c0e-5959-b35b-796f9bb97358
# ╠═e0adeb1e-d7c8-5b0d-b701-c867b9a38045
# ╟─8b183393-c974-58a9-b902-617daecdf454
# ╠═d6773432-d9b7-56ff-b75e-89b8a4059f8e
# ╟─203a52c2-a4f2-5acc-acea-95611e377610
# ╠═e1b051a4-6fe4-586b-ad92-9ea4914f4ec6
# ╟─5553cda0-de2b-5f65-bfca-d8b5c571a767
# ╟─6c1b28c3-9f6f-5467-92b9-8e0967a3088d
# ╠═b961174d-de3a-5bbf-b8d9-7bc635da681a
# ╟─1c165320-54e1-5d19-b26b-c7421191e79d
# ╠═4fa0bf43-1f41-5c2c-96bf-5992fecc4859
# ╟─edf62013-eced-54de-b1e4-97bad6ee862f
# ╠═55602b6f-3c06-5c90-a6d5-6ae975af411e
# ╟─4438d425-9411-5441-9994-50c6e540cb26
# ╠═32af4eb1-35e4-5bef-afd8-12ece5081635
# ╟─de1de2b7-9b9a-5968-b297-09c91f33a59c
# ╟─abb0181c-3403-5e98-b615-306b4cc7a3cf
# ╠═2e8baaaf-6973-5021-b8ce-a38295833e67
# ╟─4ef3690f-f2b0-5a3f-8789-ae1794b3d1dd
# ╟─197ac3e9-aca4-5d64-912c-620a710aaa2e
# ╠═8ed17a6f-29ef-53b5-8b3c-27f601bc4c79
# ╟─c709ecfe-57ac-5f5a-a988-3afbc29d7176
# ╠═d14ac2ce-5ec1-58c0-a277-e45555b9aa6e
# ╟─402a2664-86fe-5e3d-bab7-7b2b07ec158f
# ╠═1a4dcf28-4aaf-581e-ad67-f38b0b3a8e8a
# ╟─8c9f5d13-def2-5342-b535-3d6a4a2797dc
# ╟─92ba2ef6-3ac3-596f-8247-e352b8d59a1f
# ╠═ecafcd57-b34f-5bfd-a522-75c34f5089ee
# ╟─baa7836b-e788-5627-a532-3b4a85fc7512
# ╟─6f6a70d4-709a-53dd-a159-0fdc7ad314e9
# ╠═b83a9155-9768-50ef-b4d6-ba3edc708869
# ╟─1baa4efd-109c-5af9-b4e5-c59d2bb3ab21
# ╠═14564017-5cda-4329-be9f-b3d2db762f65
# ╠═2c251c8d-2d00-40cc-bc05-312c4ca43fee
# ╠═95090d54-aca5-5256-bff8-f780d493a6a0
# ╠═8f1daceb-f462-5721-adeb-d55840124c91
# ╟─c265f741-4cff-5bbc-b323-6a0a926f6016
# ╠═9252e8e1-64b0-55f2-a5af-4277bb7943f0
# ╟─7e9573d9-91fc-5fe5-ac40-f20cd8dfe1ef
# ╠═097863cc-16cd-5407-83b8-e34579275107
# ╟─c6ae46a6-2f77-5b05-9582-ad4067181090
# ╠═41c41ac3-330f-5ba9-a808-7993592ac4c7
