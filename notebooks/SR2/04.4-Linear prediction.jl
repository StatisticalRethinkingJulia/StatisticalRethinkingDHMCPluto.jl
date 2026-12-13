### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 40ed9ce2-dd00-4c42-b431-522c980ccb6d
using Pkg

# ╔═╡ 45491903-4382-4c22-957b-d612ff5442e1
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ fec2f940-a8bd-458d-88a8-7cef8b9517be
begin
	# Graphics specific
	using CairoMakie
    using LaTeXStrings

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 9e64fb7b-64bf-4e9d-b3ae-a96916af21e2
md" ## Chapter 4.4 Linear predictions (DynamicHMC)"

# ╔═╡ 888d3b6c-5dd5-4df3-8428-763caebea645
md" ##### Set page layout for notebooks."

# ╔═╡ 21c6d045-6741-408f-acde-3cb027af8404
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 5e4bdee9-567b-4aad-b4a7-e29e17a2bedb
md" #### Julia code snippet 4.37"

# ╔═╡ 106119cb-266f-4dbe-ae6c-d6f1e34c18e8
begin
    d = CSV.read(sr_datadir("Howell1.csv"), DataFrame)
    d2 = d[d.age .>= 18,:]
end

# ╔═╡ 8fb456d5-6548-4315-943b-ed7b1c650764
let

	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Weight", ylabel="Height", title="Scatter plot of Howell1 data")
	Makie.scatter!(d2.weight, d2.height)
	f
end

# ╔═╡ 8bab5b82-917d-4597-b620-a4e7f4cb0c49
md" #### Julia code snippet 4.38"

# ╔═╡ c1604277-5a0c-421e-ac6d-597889e1bba0
begin
    Random.seed!(2971)
    N = 100
    a = rand(Normal(178, 20), N)
    b = rand(Normal(0, 10), N);
end;

# ╔═╡ e99864b3-eadf-42ed-85bd-71abce239b3f
md" #### Julia code snippet 4.39"

# ╔═╡ acb25f72-eac4-4e41-90ec-8d766dc9941d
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

# ╔═╡ 2af23515-b264-42e1-b558-16397c2d16c8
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

# ╔═╡ ba301f8a-5d76-475a-832e-c6fbc5872e6a
begin
	struct Prior4_3a end
	(::Prior4_3a)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(Normal(0, 10), θ.beta)
	t4_3a = as((alpha = asℝ, beta = asℝ))

	struct Prior4_3b end
	(::Prior4_3b)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(LogNormal(0, 1), θ.beta)
	t4_3b = as((alpha = asℝ, beta = asℝ₊))
end;

# ╔═╡ 38112814-93de-48d6-9301-90545778c393
begin
    init = (alpha = 170.0, beta = 2.0)
    q4_3a = dhmc_quap(Prior4_3a(), t4_3a; init)
    quap4_3a_df = posterior_df(q4_3a; rng = Xoshiro(1))
	post4_3a_df = posterior_df(dhmc_sample(Prior4_3a(), t4_3a; init, rng = Xoshiro(1)))
    q4_3b = dhmc_quap(Prior4_3b(), t4_3b; init)
    quap4_3b_df = posterior_df(q4_3b; rng = Xoshiro(2))
	post4_3b_df = posterior_df(dhmc_sample(Prior4_3b(), t4_3b; init, rng = Xoshiro(2)))
end;

# ╔═╡ 445a5d10-ce0c-4f2a-b994-806d443c6a7a
md" ###### Quadratic approximation of the prior of m4.3a"

# ╔═╡ 9e798b2c-f38c-4e39-9640-4a83969e96ee
model_summary(quap4_3a_df, [:alpha, :beta])

# ╔═╡ 70f0f151-c361-4b4c-89d8-2989cf6ef404
md" ###### DynamicHMC draws from the prior of m4.3a"

# ╔═╡ 3c5662e4-4cba-4c65-bb3e-dbed8e24f901
model_summary(post4_3a_df, [:alpha, :beta])

# ╔═╡ 1d8dcbeb-a838-4e60-a8b2-5e25784e2249
md" ###### Quadratic approximation of the prior of m4.3b"

# ╔═╡ ed98890e-cbd2-428e-8d94-5b2678059583
model_summary(quap4_3b_df, [:alpha, :beta])

# ╔═╡ f86f6c83-d9ea-4118-a269-b0410f3f07c0
md" ###### DynamicHMC draws from the prior of m4.3b"

# ╔═╡ 584cc391-fc3e-4d85-b501-63e1cf7ae961
model_summary(post4_3b_df, [:alpha, :beta])

# ╔═╡ a88c8e56-f53a-4443-ad3f-434237833d8e
md"""
###### Modes of the priors (behind the quadratic approximations)

The mode of LogNormal(0, 1) is exp(-1) ≈ 0.37; its mean is exp(0.5) ≈ 1.65. The quadratic approximation, a Normal at the mode, misses the long right tail that the draws show.
"""

# ╔═╡ bc222278-737b-4939-a0f0-67d36908db07
q4_3a

# ╔═╡ f694fc64-4c9c-4a7a-95e9-7a05e87c392f
q4_3b

# ╔═╡ 6794d0f1-9361-4238-ad7a-36c92baac84d
md" ## snippet 4.40"

# ╔═╡ e055e4a2-e55c-406c-81a7-b16d4f607ca0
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

# ╔═╡ dd661860-0723-40d3-b0fb-f18a15eba9d2
md" ### snippets 4.39 & 4.41"

# ╔═╡ 40eeadf5-3d59-4949-af85-33e8229cb94d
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

# ╔═╡ 8db6dc24-737d-4d7c-95a0-3ca0d1cea07c
md"""
The Stan model `stan4_3c` samples `log_beta ~ normal(0, 1)` instead; `exp(log_beta)` then has the LogNormal(0, 1) prior of `beta`.
"""

# ╔═╡ 87dcfab8-ee5f-46d5-9f53-b64efd4743c3
begin
	struct Prior4_3c end
	(::Prior4_3c)(θ) = logpdf(Normal(178, 20), θ.alpha) + logpdf(Normal(0, 1), θ.log_beta)
	t4_3c = as((alpha = asℝ, log_beta = asℝ))
    q4_3c = dhmc_quap(Prior4_3c(), t4_3c; init = (alpha = 170.0, log_beta = 0.0))
    quap4_3c_df = posterior_df(q4_3c; rng = Xoshiro(3))
    model_summary(quap4_3c_df, [:alpha, :log_beta])
end

# ╔═╡ b8fa5429-2d56-480a-bebb-f9132b1e3534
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

# ╔═╡ 38911a46-c5eb-4e54-a35f-fd54e406575e
md" ## 4.4.2 - Finding the posterior distribution."

# ╔═╡ 23cbae32-8d88-4de8-b295-8bdb6c7ccbc8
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

# ╔═╡ a39226a8-bbbd-4f87-92a9-53de7da62b03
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

# ╔═╡ 92547fc5-c0f7-45ae-9a0b-3710a97cc01d
md" As in the book, the model is fitted with the quadratic approximation; NUTS draws follow, for comparison."

# ╔═╡ 2d06c64c-8d03-4420-b766-7a4a726d9291
begin
	xbar = mean(d2.weight)
	m4_3 = M4_3(d2.weight, d2.height, xbar)
	init4_3 = (a = 178.0, b = 1.0, sigma = 10.0)
	q4_3 = dhmc_quap(m4_3, t4_3; init = init4_3)
end

# ╔═╡ 2eeb4630-3e16-49e1-ada3-40b1def7319d
begin
	r4_3 = dhmc_sample(m4_3, t4_3; init = init4_3, rng = Xoshiro(43))
	dhmc_summary(r4_3)
end

# ╔═╡ b051d0c9-506d-4678-87e0-3f86a6888728
md" #### Julia code snippet 4.43"

# ╔═╡ 471816cd-a1c2-4d5f-ad45-0df40f4d9c85
md" The same model with `log_b` as parameter. `exp(log_b)` has the same posterior as `b` above."

# ╔═╡ 1f831f8a-41bf-4f26-9b29-6b1e5ce6e278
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

# ╔═╡ c46b3ad3-a553-4e38-a534-fa64928a59f1
let
	t = as((a = asℝ, log_b = asℝ, sigma = as(Real, 0, 50)))
	q = dhmc_quap(M4_3log_b(d2.weight, d2.height, xbar), t; init = (a = 178.0, log_b = 0.0, sigma = 10.0))
	post = posterior_df(q; rng = Xoshiro(1))
	post.b = exp.(post.log_b)
	model_summary(post, [:a, :log_b, :b, :sigma])
end

# ╔═╡ abf14463-4b58-4e40-95c2-17998a3b18fa
md" ## 4.4.3 - Interpreting the posterior distribution."

# ╔═╡ 2f8d0421-7e1a-4f04-bffb-9f9bc256676e
md" #### Julia code snippet 4.44"

# ╔═╡ 0a88b702-ba28-4a54-a6ea-c3820f4ff136
begin
	post4_3 = posterior_df(q4_3; rng = Xoshiro(1))
	model_summary(post4_3, [:a, :b, :sigma])
end

# ╔═╡ 2eb36350-cc46-4177-bf10-2037768a5402
md" R: `a` 154.60 (sd 0.27), `b` 0.90 (sd 0.04), `sigma` 5.07 (sd 0.19)."

# ╔═╡ e821c729-a675-49e0-8b77-ce9182f0cc44
md" #### Julia code snippet 4.45"

# ╔═╡ 00f52aff-e627-4f98-a22a-2489a5b13093
NamedArray(round.(q4_3.vcov; digits = 3), (q4_3.names, q4_3.names))

# ╔═╡ 502b1f19-6f00-47d4-a6f7-227ea4fbdde1
md" #### Julia code snippet 4.46"

# ╔═╡ 54db82a0-7582-4991-ad34-b6cc462fe877
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "Posterior mean line of m4.3")
	scatter!(d2.weight, d2.height)
	x = range(extrema(d2.weight)...; length = 50)
	lines!(x, mean(post4_3.a) .+ mean(post4_3.b) .* (x .- xbar); color = :black)
	f
end

# ╔═╡ c0aca413-ccf5-4b75-aa6a-a6779d0877df
md" #### Julia code snippet 4.47"

# ╔═╡ 59555c5b-ebaa-4cf2-8327-ca6676433640
first(post4_3, 5)

# ╔═╡ 36cc4ae0-c06f-48c4-b6f1-8232a2e779cf
md" #### Julia code snippets 4.48 and 4.49"

# ╔═╡ bad0dcf3-d963-41df-8a58-b98cad79ecb6
md" 20 lines from the posterior, fitted to the first N people."

# ╔═╡ fcd970ab-9753-4f3e-b3fe-2e99b9b4fb2d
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

# ╔═╡ 12326e72-f1ad-40d7-8e92-2f6f1eacfc78
md" #### Julia code snippet 4.50"

# ╔═╡ 82f16b90-cfbe-49b5-b4f4-243db5ca923d
mu_at_50 = post4_3.a .+ post4_3.b .* (50 - xbar);

# ╔═╡ 8ec633fb-304b-4f45-b7fc-4b568202717f
md" #### Julia code snippet 4.51"

# ╔═╡ c9ffde85-aee4-42ed-acbd-b14125df63fd
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "mu | weight = 50", ylabel = "density")
	density!(mu_at_50)
	f
end

# ╔═╡ dafb14e1-461b-4dc7-889d-5ed6c24ef682
md" #### Julia code snippet 4.52"

# ╔═╡ 979d1ec1-29bd-4c0d-93a7-e7acd752db8e
PI(mu_at_50)

# ╔═╡ 03fd6c6d-7935-4a4a-83a5-a113309973fc
md" #### Julia code snippets 4.53 and 4.54"

# ╔═╡ 7aa5c480-3bfb-42f4-8c24-0ce2bf94a443
md" `link()` computes `mu` for each draw of the posterior (here: 4000) and each weight in `weight_seq`. It returns one vector per weight."

# ╔═╡ ed9cb881-c82d-4395-ab8b-415c9ab5f445
begin
	weight_seq = 25:70
	mu = link(post4_3, (r, x) -> r.a + r.b * (x - xbar), weight_seq)
	size(mu), size(mu[1])
end

# ╔═╡ ebc949e8-a54c-45ad-b7ff-326679ecc8d1
md" #### Julia code snippet 4.55"

# ╔═╡ b112ee2d-2b6c-41d0-afae-d20cc18d9ca1
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "mu for the first 100 draws")
	for i in 1:100
		scatter!(weight_seq, getindex.(mu, i); color = (:darkblue, 0.1), markersize = 6)
	end
	f
end

# ╔═╡ 4235bbdf-67f0-438a-b782-1bdd4560afa6
md" #### Julia code snippet 4.56"

# ╔═╡ 2e4b1ac4-8112-406a-a8af-7f2c3a3be43a
begin
	mu_mean = mean.(mu)
	mu_PI = PI.(mu)
	mu_HPDI = hpdi.(mu)
end;

# ╔═╡ dd38000c-1d4d-437c-90b2-bb8e734db52a
md" #### Julia code snippet 4.57"

# ╔═╡ 93b4abdd-7e72-4177-ad41-c0c249878c77
let
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "weight [kg]", ylabel = "height [cm]", title = "Mean mu and 89% PI of mu")
	scatter!(d2.weight, d2.height; color = (:darkblue, 0.5))
	band!(weight_seq, first.(mu_PI), last.(mu_PI); color = (:grey, 0.5))
	lines!(weight_seq, mu_mean; color = :black)
	f
end

# ╔═╡ 728d40af-8e39-466f-9b77-6f93642e0a7e
md" #### Julia code snippet 4.58"

# ╔═╡ a1a5c929-8f9d-4808-b47c-3e1f47e4fe90
md" What `link()` does, written out."

# ╔═╡ 30e37722-8140-4cbf-aed1-da94d7e2ad5d
let
	mu_link(weight) = post4_3.a .+ post4_3.b .* (weight - xbar)
	mu = mu_link.(weight_seq)
	mean.(mu) ≈ mu_mean
end

# ╔═╡ 24d49b4d-78ae-4c9a-95ca-0edb803712f2
md" #### Julia code snippet 4.59"

# ╔═╡ 649b1d64-8acc-42f7-9f5c-d7e235cb1c75
md" `simulate()` draws heights for each draw of the posterior and each weight. It returns one vector per weight, as `link()` does."

# ╔═╡ 3521ca3a-a575-40a6-8a21-d1fe0b1352f4
begin
	sim_height = simulate(post4_3, (r, x) -> Normal(r.a + r.b * (x - xbar), r.sigma), weight_seq; seed = 1)
	size(sim_height), size(sim_height[1])
end

# ╔═╡ 29f8b58e-9d24-40b1-840c-a52c7f9ec825
md" #### Julia code snippet 4.60"

# ╔═╡ 9ad1fe7e-12d5-4b4e-a0f7-3c94e0a102f6
height_PI = PI.(sim_height);

# ╔═╡ f00bfa8c-fef5-40a9-ad43-f6bdcb6dd167
md" #### Julia code snippet 4.61"

# ╔═╡ faa08e60-beda-4bc9-a4c8-61bf78c94c78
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

# ╔═╡ 8fc8bdb0-bc64-44e5-ba38-430c8bc26830
md" #### Julia code snippet 4.62"

# ╔═╡ e0ddf0d9-0a9c-4c8e-bce4-ac5331594bee
md" More draws give smoother interval boundaries."

# ╔═╡ 156d4c8a-f72f-47f9-a508-ca0ed053e7f7
let
	post = posterior_df(q4_3; draws = 10_000, rng = Xoshiro(1))
	sim = simulate(post, (r, x) -> Normal(r.a + r.b * (x - xbar), r.sigma), weight_seq; seed = 1)
	PI.(sim)[[1, end]]
end

# ╔═╡ 64551088-9374-4725-aa6e-3460bf22f7d1
md" #### Julia code snippet 4.63"

# ╔═╡ c88463a0-a8cc-449b-b782-dfcb3b761482
md" What `simulate()` does, written out."

# ╔═╡ 3c2888b4-4595-4e31-be8c-12e2ce238d69
let
	sim = [rand.(Normal.(post4_3.a .+ post4_3.b .* (w - xbar), post4_3.sigma)) for w in weight_seq]
	PI.(sim)[[1, end]]
end

# ╔═╡ 42672ee2-6e66-4bb2-872e-8743cc5e71ef
md"""
#### m4.3 with CmdStan.jl, for comparison

The quadratic approximation and the NUTS draws of m4.3 against Stan's. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 7d4c9e52-431d-4e7d-ab5f-4e84477ab1f8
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

# ╔═╡ d63051e2-e16a-4a1d-897c-562852ca5c1c
begin
	data4_3 = (N = nrow(d2), weight = d2.weight, height = d2.height, xbar = xbar)
	m4_3s = StanModel("m4.3s", stan4_3)
	q4_3s = quap(m4_3s; data = data4_3, seed = 1, init = init4_3)
	fit4_3s = stan(m4_3s, Sample(); data = data4_3, init = init4_3)
end;

# ╔═╡ fd14cd8f-792c-4f85-876f-624965da0750
md" Quadratic approximations: `dhmc_quap` against CmdStan.jl's `quap`."

# ╔═╡ a6a1effe-a7d6-495d-a7aa-bfe77885f032
let
	i = [findfirst(==(p), q4_3.names) for p in ["a", "b", "sigma"]]
	j = [findfirst(==(p), q4_3s.names) for p in ["a", "b", "sigma"]]
	DataFrame(parameter = ["a", "b", "sigma"],
		mode_dhmc_quap = q4_3.mode[i], mode_stan_quap = q4_3s.mode[j],
		sd_dhmc_quap = sqrt.(diag(q4_3.vcov)[i]), sd_stan_quap = sqrt.(diag(q4_3s.vcov)[j]))
end

# ╔═╡ d5d28afc-351b-498a-918a-a030357818a2
md" NUTS: DynamicHMC against Stan."

# ╔═╡ 1e1ac66c-ad74-4e53-9ea3-f9d0a7166a99
compare_posteriors(posterior_df(r4_3), posterior_df(fit4_3s))

# ╔═╡ Cell order:
# ╠═40ed9ce2-dd00-4c42-b431-522c980ccb6d
# ╠═45491903-4382-4c22-957b-d612ff5442e1
# ╠═fec2f940-a8bd-458d-88a8-7cef8b9517be
# ╟─9e64fb7b-64bf-4e9d-b3ae-a96916af21e2
# ╟─888d3b6c-5dd5-4df3-8428-763caebea645
# ╠═21c6d045-6741-408f-acde-3cb027af8404
# ╟─5e4bdee9-567b-4aad-b4a7-e29e17a2bedb
# ╠═106119cb-266f-4dbe-ae6c-d6f1e34c18e8
# ╠═8fb456d5-6548-4315-943b-ed7b1c650764
# ╟─8bab5b82-917d-4597-b620-a4e7f4cb0c49
# ╠═c1604277-5a0c-421e-ac6d-597889e1bba0
# ╟─e99864b3-eadf-42ed-85bd-71abce239b3f
# ╠═acb25f72-eac4-4e41-90ec-8d766dc9941d
# ╟─2af23515-b264-42e1-b558-16397c2d16c8
# ╠═ba301f8a-5d76-475a-832e-c6fbc5872e6a
# ╠═38112814-93de-48d6-9301-90545778c393
# ╟─445a5d10-ce0c-4f2a-b994-806d443c6a7a
# ╠═9e798b2c-f38c-4e39-9640-4a83969e96ee
# ╟─70f0f151-c361-4b4c-89d8-2989cf6ef404
# ╠═3c5662e4-4cba-4c65-bb3e-dbed8e24f901
# ╟─1d8dcbeb-a838-4e60-a8b2-5e25784e2249
# ╠═ed98890e-cbd2-428e-8d94-5b2678059583
# ╟─f86f6c83-d9ea-4118-a269-b0410f3f07c0
# ╠═584cc391-fc3e-4d85-b501-63e1cf7ae961
# ╟─a88c8e56-f53a-4443-ad3f-434237833d8e
# ╠═bc222278-737b-4939-a0f0-67d36908db07
# ╠═f694fc64-4c9c-4a7a-95e9-7a05e87c392f
# ╟─6794d0f1-9361-4238-ad7a-36c92baac84d
# ╠═e055e4a2-e55c-406c-81a7-b16d4f607ca0
# ╟─dd661860-0723-40d3-b0fb-f18a15eba9d2
# ╠═40eeadf5-3d59-4949-af85-33e8229cb94d
# ╟─8db6dc24-737d-4d7c-95a0-3ca0d1cea07c
# ╠═87dcfab8-ee5f-46d5-9f53-b64efd4743c3
# ╠═b8fa5429-2d56-480a-bebb-f9132b1e3534
# ╟─38911a46-c5eb-4e54-a35f-fd54e406575e
# ╟─23cbae32-8d88-4de8-b295-8bdb6c7ccbc8
# ╠═a39226a8-bbbd-4f87-92a9-53de7da62b03
# ╟─92547fc5-c0f7-45ae-9a0b-3710a97cc01d
# ╠═2d06c64c-8d03-4420-b766-7a4a726d9291
# ╠═2eeb4630-3e16-49e1-ada3-40b1def7319d
# ╟─b051d0c9-506d-4678-87e0-3f86a6888728
# ╟─471816cd-a1c2-4d5f-ad45-0df40f4d9c85
# ╠═1f831f8a-41bf-4f26-9b29-6b1e5ce6e278
# ╠═c46b3ad3-a553-4e38-a534-fa64928a59f1
# ╟─abf14463-4b58-4e40-95c2-17998a3b18fa
# ╟─2f8d0421-7e1a-4f04-bffb-9f9bc256676e
# ╠═0a88b702-ba28-4a54-a6ea-c3820f4ff136
# ╟─2eb36350-cc46-4177-bf10-2037768a5402
# ╟─e821c729-a675-49e0-8b77-ce9182f0cc44
# ╠═00f52aff-e627-4f98-a22a-2489a5b13093
# ╟─502b1f19-6f00-47d4-a6f7-227ea4fbdde1
# ╠═54db82a0-7582-4991-ad34-b6cc462fe877
# ╟─c0aca413-ccf5-4b75-aa6a-a6779d0877df
# ╠═59555c5b-ebaa-4cf2-8327-ca6676433640
# ╟─36cc4ae0-c06f-48c4-b6f1-8232a2e779cf
# ╟─bad0dcf3-d963-41df-8a58-b98cad79ecb6
# ╠═fcd970ab-9753-4f3e-b3fe-2e99b9b4fb2d
# ╟─12326e72-f1ad-40d7-8e92-2f6f1eacfc78
# ╠═82f16b90-cfbe-49b5-b4f4-243db5ca923d
# ╟─8ec633fb-304b-4f45-b7fc-4b568202717f
# ╠═c9ffde85-aee4-42ed-acbd-b14125df63fd
# ╟─dafb14e1-461b-4dc7-889d-5ed6c24ef682
# ╠═979d1ec1-29bd-4c0d-93a7-e7acd752db8e
# ╟─03fd6c6d-7935-4a4a-83a5-a113309973fc
# ╟─7aa5c480-3bfb-42f4-8c24-0ce2bf94a443
# ╠═ed9cb881-c82d-4395-ab8b-415c9ab5f445
# ╟─ebc949e8-a54c-45ad-b7ff-326679ecc8d1
# ╠═b112ee2d-2b6c-41d0-afae-d20cc18d9ca1
# ╟─4235bbdf-67f0-438a-b782-1bdd4560afa6
# ╠═2e4b1ac4-8112-406a-a8af-7f2c3a3be43a
# ╟─dd38000c-1d4d-437c-90b2-bb8e734db52a
# ╠═93b4abdd-7e72-4177-ad41-c0c249878c77
# ╟─728d40af-8e39-466f-9b77-6f93642e0a7e
# ╟─a1a5c929-8f9d-4808-b47c-3e1f47e4fe90
# ╠═30e37722-8140-4cbf-aed1-da94d7e2ad5d
# ╟─24d49b4d-78ae-4c9a-95ca-0edb803712f2
# ╟─649b1d64-8acc-42f7-9f5c-d7e235cb1c75
# ╠═3521ca3a-a575-40a6-8a21-d1fe0b1352f4
# ╟─29f8b58e-9d24-40b1-840c-a52c7f9ec825
# ╠═9ad1fe7e-12d5-4b4e-a0f7-3c94e0a102f6
# ╟─f00bfa8c-fef5-40a9-ad43-f6bdcb6dd167
# ╠═faa08e60-beda-4bc9-a4c8-61bf78c94c78
# ╟─8fc8bdb0-bc64-44e5-ba38-430c8bc26830
# ╟─e0ddf0d9-0a9c-4c8e-bce4-ac5331594bee
# ╠═156d4c8a-f72f-47f9-a508-ca0ed053e7f7
# ╟─64551088-9374-4725-aa6e-3460bf22f7d1
# ╟─c88463a0-a8cc-449b-b782-dfcb3b761482
# ╠═3c2888b4-4595-4e31-be8c-12e2ce238d69
# ╟─42672ee2-6e66-4bb2-872e-8743cc5e71ef
# ╠═7d4c9e52-431d-4e7d-ab5f-4e84477ab1f8
# ╠═d63051e2-e16a-4a1d-897c-562852ca5c1c
# ╟─fd14cd8f-792c-4f85-876f-624965da0750
# ╠═a6a1effe-a7d6-495d-a7aa-bfe77885f032
# ╟─d5d28afc-351b-498a-918a-a030357818a2
# ╠═1e1ac66c-ad74-4e53-9ea3-f9d0a7166a99
