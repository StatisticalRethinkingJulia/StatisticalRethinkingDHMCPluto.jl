### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ e25aa37c-a461-56e8-b00b-230332276438
using Pkg

# ╔═╡ 90c9fb0f-cfb2-5421-a5e6-1efeae15912a
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 432a6ba7-80f5-5552-889e-c85a94f413b1
begin
	# Script specific
    using BSplines

	# Graphics related
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
	using StatisticalRethinkingDHMCPlutoSupport: scale!   # Makie also exports a scale!
end

# ╔═╡ b2c23a2c-213c-58c1-94b5-2faeccff697c
md" ## 4.5 - Curves from lines (DynamicHMC)."

# ╔═╡ e39fb219-f2dd-543f-946b-0161f31114a3
md" ##### Set page layout for notebook."

# ╔═╡ 71d32080-0897-589d-abe6-e5202e10ee95
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 38df22b9-b98b-54f8-8dfb-2191b2829c8e
md" #### Julia code snippet 4.64"

# ╔═╡ 0b2eb37a-2dd9-51f2-9022-7773cc8139f6
begin
    howell1 = CSV.read(sr_datadir("Howell1.csv"), DataFrame)
    scale_df_cols!(howell1, [:height, :weight])
    howell1.weight_s2 = howell1.weight_s.^2
    howell1.weight_s3 = howell1.weight_s.^3
	howell1
end

# ╔═╡ eb04e78e-20ba-5fdf-bd53-bbe9229d5916
md"""
##### The Stan language model of the CmdStan notebook

One Stan program serves the linear, quadratic and cubic models: the unused powers of the weight are passed as zeros.

```stan
data{
    int N;
    vector[N] height;
    vector[N] weight_s;
    vector[N] weight_s2;
    vector[N] weight_s3;
    real<lower=0> beta2_sd;    // 1 in m4.5, 10 in m4.6, as in the book
}
parameters{
    real alpha;
    real beta1;
    real beta2;
	real beta3;
    real<lower=0,upper=50> sigma;
}
model{
    vector[N] mu;
    sigma ~ uniform( 0 , 50 );
    beta1 ~ lognormal( 0 , 1 );
    beta2 ~ normal( 0 , beta2_sd );
    beta3 ~ normal( 0 , 10 );
    alpha ~ normal( 178 , 20 );
    mu = alpha + beta1 * weight_s + beta2 * weight_s2 + beta3 * weight_s3;
    height ~ normal( mu , sigma );
}
```

##### The DynamicHMC translation

`beta1` is declared `real`, but its `lognormal` prior makes Stan reject negative values, so its transformation is `asℝ₊`.
"""

# ╔═╡ dca60717-abe7-5837-8621-6ddd71faa19c
begin
	struct M4_5
		height::Vector{Float64}
		weight_s::Vector{Float64}
		weight_s2::Vector{Float64}
		weight_s3::Vector{Float64}
		beta2_sd::Float64
	end

	function (m::M4_5)(θ)
		(; alpha, beta1, beta2, beta3, sigma) = θ
		lp = logpdf(Uniform(0, 50), sigma) + logpdf(LogNormal(0, 1), beta1) +
			logpdf(Normal(0, m.beta2_sd), beta2) + logpdf(Normal(0, 10), beta3) +
			logpdf(Normal(178, 20), alpha)
		for i in eachindex(m.height)
			mu = alpha + beta1 * m.weight_s[i] + beta2 * m.weight_s2[i] + beta3 * m.weight_s3[i]
			lp += logpdf(Normal(mu, sigma), m.height[i])
		end
		lp
	end

	t4_5 = as((alpha = asℝ, beta1 = asℝ₊, beta2 = asℝ, beta3 = asℝ, sigma = as(Real, 0, 50)))
	init4_5 = (alpha = 140.0, beta1 = 15.0, beta2 = -5.0, beta3 = 0.0, sigma = 10.0)
	zeros_N = zeros(nrow(howell1))
end;

# ╔═╡ 863d52ac-7b56-58c3-987a-a57ddfcd9e00
md" #### The linear model (left panel of Figure 4.11; not a book snippet)"

# ╔═╡ 658ed289-2a03-53e7-b372-ce2969877a5a
md" As in the CmdStan notebook: the quadratic approximation for the figures, and NUTS for comparison."

# ╔═╡ 663e84a1-68c5-5dc6-949d-071bfee52d43
begin
	m4_5_1 = M4_5(howell1.height, howell1.weight_s, zeros_N, zeros_N, 10.0)
	q4_5_1 = dhmc_quap(m4_5_1, t4_5; init = init4_5)
	quap4_5_1_df = posterior_df(q4_5_1; rng = Xoshiro(1))
	r4_5_1 = dhmc_sample(m4_5_1, t4_5; init = init4_5, rng = Xoshiro(451))
	dhmc_summary(r4_5_1)
end

# ╔═╡ 433366a9-0dba-5a54-9fb0-20bc48b6b23e
md" #### Julia code snippets 4.65 - 4.66 (m4.5, with `b2 ~ normal(0, 1)`)"

# ╔═╡ f38c19f9-61ba-54d7-8c93-c665d6b47ceb
begin
	m4_5_2 = M4_5(howell1.height, howell1.weight_s, howell1.weight_s2, zeros_N, 1.0)
	q4_5_2 = dhmc_quap(m4_5_2, t4_5; init = init4_5)
	quap4_5_2_df = posterior_df(q4_5_2; rng = Xoshiro(2))
	r4_5_2 = dhmc_sample(m4_5_2, t4_5; init = init4_5, rng = Xoshiro(452))
	dhmc_summary(r4_5_2)
end

# ╔═╡ 6fe2c3fe-d53a-5f73-aa5f-89fb4fef7287
md" #### Julia code snippet 4.69 (m4.6, with `b2 ~ normal(0, 10)`)"

# ╔═╡ 9cf5b8e8-9af6-5778-909b-35ce68e56df9
begin
	m4_5_3 = M4_5(howell1.height, howell1.weight_s, howell1.weight_s2, howell1.weight_s3, 10.0)
	q4_5_3 = dhmc_quap(m4_5_3, t4_5; init = init4_5)
	quap4_5_3_df = posterior_df(q4_5_3; rng = Xoshiro(3))
	r4_5_3 = dhmc_sample(m4_5_3, t4_5; init = init4_5, rng = Xoshiro(453))
	dhmc_summary(r4_5_3)
end

# ╔═╡ d0a0923e-a7a8-5980-ae6d-4c59a6301443
rethinking = "
        mean   sd   5.5%  94.5%
a     146.06 0.37 145.47 146.65
b1     21.73 0.29  21.27  22.19
b2     -7.80 0.27  -8.24  -7.36
sigma   5.77 0.18   5.49   6.06
";

# ╔═╡ fa11b2ca-3881-5b85-ab8e-70d050c05bd0
md" #### Summaries of the linear model, m4.5 and m4.6"

# ╔═╡ 42da756c-70e7-5d67-b5e6-59571153e1cc
model_summary(quap4_5_1_df, [:alpha, :beta1, :sigma])

# ╔═╡ 0feee344-6ec5-5885-89bd-3daf73d64f3c
model_summary(quap4_5_2_df, [:alpha, :beta1, :beta2, :sigma])

# ╔═╡ 811504a6-ade7-5216-bd05-dee6ddb604fa
model_summary(quap4_5_3_df, [:alpha, :beta1, :beta2, :beta3, :sigma])

# ╔═╡ 093b4c06-0044-51f3-bd19-649e9a84a0f3
md" #### Julia code snippets 4.67 - 4.68 (Figure 4.11)"

# ╔═╡ 0d1c7b49-7499-5a14-940c-8627c95d8036
let
	# As 4.67 - 4.68, for each of the three models: the mean of mu, the 89% interval of mu
	# and the 89% interval of simulated heights
	weight_seq = range(-2.2, 2; length=30)
	models = [
		("linear", quap4_5_1_df, (r, x) -> r.alpha + r.beta1 * x),
		("quadratic", quap4_5_2_df, (r, x) -> r.alpha + r.beta1 * x + r.beta2 * x^2),
		("cubic", quap4_5_3_df, (r, x) -> r.alpha + r.beta1 * x + r.beta2 * x^2 + r.beta3 * x^3)]
	PI89(v) = quantile(v, [0.055, 0.945])

	f = Figure(;size=  default_figure_resolution)
	for (i, (title, df, mu_f)) in enumerate(models)
		mu = [[mu_f(r, x) for r in eachrow(df)] for x in weight_seq]
		sim_height = [[rand(Normal(mu_f(r, x), r.sigma)) for r in eachrow(df)] for x in weight_seq]
		mu_PI = PI89.(mu)
		height_PI = PI89.(sim_height)

		ax = Axis(f[1, i]; xlabel="weight_s", ylabel="height", title)
		scatter!(howell1.weight_s, howell1.height; color=(:blue, 0.3), markersize=5)
		band!(weight_seq, first.(height_PI), last.(height_PI); color=(:grey, 0.3))
		band!(weight_seq, first.(mu_PI), last.(mu_PI); color=(:grey, 0.6))
		lines!(weight_seq, mean.(mu); color=:black)
	end
	f
end

# ╔═╡ fd39e19c-1c90-5bc2-91d8-94c16ff5223b
md" #### Julia code snippets 4.70 - 4.71"

# ╔═╡ 2ab86afd-58a5-5775-948f-0224e747b266
let
	# As 4.70 - 4.71: the data, with the standardized weights labelled on the natural scale
	at = -2:1:2
	labels = at .* std(howell1.weight) .+ mean(howell1.weight)
	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="weight", ylabel="height",
		xticks=(at, string.(round.(labels, digits=1))))
	scatter!(howell1.weight_s, howell1.height; color=(:blue, 0.5))
	f
end

# ╔═╡ 20d93c41-4597-5780-a0af-33fef29603f0
scale_factor = std(howell1.weight) + mean(howell1.weight)

# ╔═╡ 74118cb4-ea8a-5a10-9e1d-012e401d810d
let
	mu_range = -2:1:2
	xtick_values = [string(round(mu .* scale_factor, digits=2)) for mu in mu_range]
end

# ╔═╡ 275132ba-8775-53c7-9788-8024ac359a57
md" #### Julia code snippet 4.72"

# ╔═╡ 92216648-4c29-5d53-b504-961c469ee7b5
begin
	df = CSV.read(sr_datadir("cherry_blossoms.csv"), DataFrame; missingstring = "NA")
	df = dropmissing(df, :doy)
end;

# ╔═╡ 4db4367f-d93f-5546-b736-e85f44d0947c
let
	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="year", ylabel="doy", title="Cherry blossom")
	Makie.scatter!(df.year, df.doy)
	f
end

# ╔═╡ 2a2c6116-0f0b-535e-8149-57a09d9e67e0
describe(df)

# ╔═╡ aa8b16f4-d86d-585d-9b7a-36c6869676fb
begin
	num_knots = 15
	knot_list = quantile(df.year, range(0, 1, length = num_knots))
	basis = BSplineBasis(4, knot_list)
	B = basismatrix(basis, df.year)
end;

# ╔═╡ bcc914e1-7d68-59cc-8964-6d3183cab584
let
	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="year", ylabel="basis value", title="....")
	for y in eachcol(B)
		Makie.lines!(df.year, y)
	end
	f
end

# ╔═╡ c0442579-3e95-5c12-ad72-40f5b8bae30d
md"""
#### Julia code snippet 4.76

The Stan model of the CmdStan notebook:

```stan
data {
    int n;
    int k;
    array[n] int doy;
    matrix[n, k] B;
}
parameters {
    real a;
    vector[k] w;
    real<lower=0> sigma;
}
transformed parameters {
    vector[n] mu;
    mu = a + B * w;
}
model {
    for (i in 1:n) {
        doy[i] ~ normal(mu[i], sigma);
    }
    a ~ normal(100, 10);
    w ~ normal(0, 10);
    sigma ~ exponential(1);
}
```

The DynamicHMC translation. The vector `w` becomes `as(Vector, k)`; its draws are named `w.1`, `w.2`, … as in Stan. Stan's `exponential(1)` is a rate, Julia's `Exponential` takes the scale: `Exponential(1 / 1)`. The `transformed parameters` block `mu` is computed inside the model; it is not stored with the draws, so it is recomputed from them in snippet 4.78.
"""

# ╔═╡ 436a89e7-4a5f-5b20-b31d-f30810bc4fe3
begin
	struct M4_7
		doy::Vector{Float64}
		B::Matrix{Float64}
		a_sd::Float64          # 10 in m4.7, 1 in m4.7alt
	end

	function (m::M4_7)(θ)
		(; a, w, sigma) = θ
		mu = a .+ m.B * w
		lp = logpdf(Normal(100, m.a_sd), a) + sum(wi -> logpdf(Normal(0, 10), wi), w) +
			logpdf(Exponential(1), sigma)
		for i in eachindex(m.doy)
			lp += logpdf(Normal(mu[i], sigma), m.doy[i])
		end
		lp
	end

	t4_7 = as((a = asℝ, w = as(Vector, size(B, 2)), sigma = asℝ₊))
end;

# ╔═╡ 4cb65581-1cb0-5a20-a41f-675719aa7813
begin
	r4_7 = dhmc_sample(M4_7(df.doy, B, 10.0), t4_7; rng = Xoshiro(47))
	tree_summary(r4_7)
end

# ╔═╡ eaabff15-54b5-56e8-b6f7-7438de6bddf9
begin
	w_str = ["w.$i" for i in 1:length(basis)]
	cols = ["a", "sigma", w_str...]
end

# ╔═╡ 7c300f07-c4db-5e07-ade3-c80cb347e720
begin
	post4_7_df = posterior_df(r4_7)
	model_summary(post4_7_df, cols)
end

# ╔═╡ 4a472da9-9d34-5139-a908-65790cb92569
md" #### Julia code snippet 4.77"

# ╔═╡ fbccd6a9-01d2-5be8-a11f-c00113553487
begin
	post_3 = post4_7_df[:, ["a"; w_str; "sigma"]]
	w_3 = mean.(eachcol(post_3[:, w_str]))              # either
	w_3 = [mean(post_3[:, col]) for col in w_str]       # or
	
	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="year", ylabel="basis * weight", title="....")
	for y in eachcol(B .* w_3')
		Makie.lines!(df.year, y)
	end
	f
end

# ╔═╡ f1209318-d1e9-520e-a8a0-1986a7e270dc
md" #### Julia code snippet 4.78"

# ╔═╡ 82118684-9680-5de9-8445-9a82f9043e57
let
	mu_3 = post_3.a' .+ B * Array(post_3[!, w_str])'
	m, l, u = meanlowerupper(mu_3)

	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Observations", ylabel="day in year")
	Makie.scatter!(df.year, df.doy)
	Makie.lines!(df.year, m)
	Makie.band!(Int.(df.year), l, u; color=(:orange, 0.3))
	f
end

# ╔═╡ 51dbdb72-746c-5768-89fe-b4be5a92f82b
md" #### Julia code snippet 4.79"

# ╔═╡ a9c39dd0-05db-58c9-b933-00354ed8ac22
md" m4.7alt: in R the linear model is written out per observation (with `sapply`) and the prior is `a ~ normal(100, 1)`. The DynamicHMC model computes `mu` the same way for both; only the prior of `a` changes."

# ╔═╡ 854e281a-747c-5a93-ba41-fbbf2c72b577
begin
	r4_7alt = dhmc_sample(M4_7(df.doy, B, 1.0), t4_7; rng = Xoshiro(471))
	dhmc_summary(r4_7alt)[in.(dhmc_summary(r4_7alt).parameters, Ref(["a", "sigma"])), :]
end

# ╔═╡ 971f2190-943d-5157-9807-5acb2ae47a2f
md"""
#### The Stan models with CmdStan.jl, for comparison

The polynomial models and the splines of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 2782cf85-2cba-55d6-9d35-cf5ac50e3d3d
stan4_5 = "
data{
    int N;
    vector[N] height;
    vector[N] weight_s;
    vector[N] weight_s2;
    vector[N] weight_s3;
    real<lower=0> beta2_sd;    // 1 in m4.5, 10 in m4.6, as in the book
}
parameters{
    real alpha;
    real beta1;
    real beta2;
	real beta3;
    real<lower=0,upper=50> sigma;
}
model{
    vector[N] mu;
    sigma ~ uniform( 0 , 50 );
    beta1 ~ lognormal( 0 , 1 );
    beta2 ~ normal( 0 , beta2_sd );
    beta3 ~ normal( 0 , 10 );
    alpha ~ normal( 178 , 20 );
    mu = alpha + beta1 * weight_s + beta2 * weight_s2 + beta3 * weight_s3;
    height ~ normal( mu , sigma );
}
";

# ╔═╡ 6728f0d0-b520-4d2e-ae08-b6c245b3ce35
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ ab565fa9-d93b-45b5-ac4e-c406ed41b939
if compare_stan
	using CmdStan
end

# ╔═╡ 5f4cec08-1a1c-5dc9-b134-c9ced5c7b7d1
if compare_stan
	begin
		stan4_5_res = map(1:3, [m4_5_1, m4_5_2, m4_5_3], [r4_5_1, r4_5_2, r4_5_3]) do k, m, r
			data = (N = length(m.height), height = m.height, weight_s = m.weight_s,
				weight_s2 = m.weight_s2, weight_s3 = m.weight_s3, beta2_sd = m.beta2_sd)
			compare_with_stan("m4.5.$k", stan4_5, data, posterior_df(r);
				params = [:alpha, [Symbol("beta$i") for i in 1:k]..., :sigma], init = init4_5)
		end
	end
end;

# ╔═╡ d1a0b2c3-ebc0-5ea7-b6d6-8493c58a3885
if compare_stan
	stan4_5_res[1].comparison
end

# ╔═╡ c7b05a5f-756d-5c88-94db-d64b36c3498e
if compare_stan
	stan4_5_res[2].comparison
end

# ╔═╡ 75bd8646-258c-52b5-9c54-b86a57de0047
if compare_stan
	stan4_5_res[3].comparison
end

# ╔═╡ bd60deb2-ef00-5398-8433-14d05d4d086c
stan4_7 = "
data {
    int n;
    int k;
    array[n] int doy;
    matrix[n, k] B;
}
parameters {
    real a;
    vector[k] w;
    real<lower=0> sigma;
}
transformed parameters {
    vector[n] mu;
    mu = a + B * w;
}
model {
    for (i in 1:n) {
        doy[i] ~ normal(mu[i], sigma);
    }
    a ~ normal(100, 10);
    w ~ normal(0, 10);
    sigma ~ exponential(1);
}
";

# ╔═╡ dbc1c561-aa2d-5206-93fe-38fb2265b416
stan4_7alt = "
data {
    int n;
    int k;
    array[n] int doy;
    matrix[n, k] B;
}
parameters {
    real a;
    vector[k] w;
    real<lower=0> sigma;
}
model {
    vector[n] mu;
    for (i in 1:n)
        mu[i] = a + sum(B[i] .* w');
    a ~ normal(100, 1);
    w ~ normal(0, 10);
    sigma ~ exponential(1);
    doy ~ normal(mu, sigma);
}
";

# ╔═╡ 0379e2fe-569f-521d-858f-126b1766549c
if compare_stan
	begin
		data4_7 = (n = size(B, 1), k = size(B, 2), doy = Int.(df.doy), B = B)
		res4_7 = compare_with_stan("m4.7", stan4_7, data4_7, post4_7_df; params = [:a, :w, :sigma])
		res4_7.comparison
	end
end

# ╔═╡ 9730d7c5-15f9-5b83-8900-e960b11457ad
if compare_stan
	begin
		res4_7alt = compare_with_stan("m4.7alt", stan4_7alt, data4_7, posterior_df(r4_7alt);
			params = [:a, :w, :sigma], seed = 1)
		res4_7alt.comparison
	end
end

# ╔═╡ d27174d7-8757-50f8-bfa9-802b51446920
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 037b4786-b81e-5794-8265-011d97e544e6
if compare_stan
	stan_timing = DataFrame([[r.timing for r in stan4_5_res]; res4_7.timing; res4_7alt.timing])
end

# ╔═╡ Cell order:
# ╠═e25aa37c-a461-56e8-b00b-230332276438
# ╠═90c9fb0f-cfb2-5421-a5e6-1efeae15912a
# ╠═432a6ba7-80f5-5552-889e-c85a94f413b1
# ╟─b2c23a2c-213c-58c1-94b5-2faeccff697c
# ╟─e39fb219-f2dd-543f-946b-0161f31114a3
# ╠═71d32080-0897-589d-abe6-e5202e10ee95
# ╟─38df22b9-b98b-54f8-8dfb-2191b2829c8e
# ╠═0b2eb37a-2dd9-51f2-9022-7773cc8139f6
# ╟─eb04e78e-20ba-5fdf-bd53-bbe9229d5916
# ╠═dca60717-abe7-5837-8621-6ddd71faa19c
# ╟─863d52ac-7b56-58c3-987a-a57ddfcd9e00
# ╟─658ed289-2a03-53e7-b372-ce2969877a5a
# ╠═663e84a1-68c5-5dc6-949d-071bfee52d43
# ╟─433366a9-0dba-5a54-9fb0-20bc48b6b23e
# ╠═f38c19f9-61ba-54d7-8c93-c665d6b47ceb
# ╟─6fe2c3fe-d53a-5f73-aa5f-89fb4fef7287
# ╠═9cf5b8e8-9af6-5778-909b-35ce68e56df9
# ╠═d0a0923e-a7a8-5980-ae6d-4c59a6301443
# ╟─fa11b2ca-3881-5b85-ab8e-70d050c05bd0
# ╠═42da756c-70e7-5d67-b5e6-59571153e1cc
# ╠═0feee344-6ec5-5885-89bd-3daf73d64f3c
# ╠═811504a6-ade7-5216-bd05-dee6ddb604fa
# ╟─093b4c06-0044-51f3-bd19-649e9a84a0f3
# ╠═0d1c7b49-7499-5a14-940c-8627c95d8036
# ╟─fd39e19c-1c90-5bc2-91d8-94c16ff5223b
# ╠═2ab86afd-58a5-5775-948f-0224e747b266
# ╠═20d93c41-4597-5780-a0af-33fef29603f0
# ╠═74118cb4-ea8a-5a10-9e1d-012e401d810d
# ╟─275132ba-8775-53c7-9788-8024ac359a57
# ╠═92216648-4c29-5d53-b504-961c469ee7b5
# ╠═4db4367f-d93f-5546-b736-e85f44d0947c
# ╠═2a2c6116-0f0b-535e-8149-57a09d9e67e0
# ╠═aa8b16f4-d86d-585d-9b7a-36c6869676fb
# ╠═bcc914e1-7d68-59cc-8964-6d3183cab584
# ╟─c0442579-3e95-5c12-ad72-40f5b8bae30d
# ╠═436a89e7-4a5f-5b20-b31d-f30810bc4fe3
# ╠═4cb65581-1cb0-5a20-a41f-675719aa7813
# ╠═eaabff15-54b5-56e8-b6f7-7438de6bddf9
# ╠═7c300f07-c4db-5e07-ade3-c80cb347e720
# ╟─4a472da9-9d34-5139-a908-65790cb92569
# ╠═fbccd6a9-01d2-5be8-a11f-c00113553487
# ╟─f1209318-d1e9-520e-a8a0-1986a7e270dc
# ╠═82118684-9680-5de9-8445-9a82f9043e57
# ╟─51dbdb72-746c-5768-89fe-b4be5a92f82b
# ╟─a9c39dd0-05db-58c9-b933-00354ed8ac22
# ╠═854e281a-747c-5a93-ba41-fbbf2c72b577
# ╟─971f2190-943d-5157-9807-5acb2ae47a2f
# ╠═6728f0d0-b520-4d2e-ae08-b6c245b3ce35
# ╠═ab565fa9-d93b-45b5-ac4e-c406ed41b939
# ╠═2782cf85-2cba-55d6-9d35-cf5ac50e3d3d
# ╠═5f4cec08-1a1c-5dc9-b134-c9ced5c7b7d1
# ╠═d1a0b2c3-ebc0-5ea7-b6d6-8493c58a3885
# ╠═c7b05a5f-756d-5c88-94db-d64b36c3498e
# ╠═75bd8646-258c-52b5-9c54-b86a57de0047
# ╠═bd60deb2-ef00-5398-8433-14d05d4d086c
# ╠═dbc1c561-aa2d-5206-93fe-38fb2265b416
# ╠═0379e2fe-569f-521d-858f-126b1766549c
# ╠═9730d7c5-15f9-5b83-8900-e960b11457ad
# ╟─d27174d7-8757-50f8-bfa9-802b51446920
# ╠═037b4786-b81e-5794-8265-011d97e544e6
