### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ df8bea66-6a33-47b9-a7f1-bf8d3fdd3208
using Pkg

# ╔═╡ 0ea63f7c-60f5-4936-bbd5-10108ded564f
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ b4a04273-abc3-46e9-be40-9e53942fc3af
begin
	# Script specific
    using BSplines

	# Graphics related
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
	using StatisticalRethinkingDHMCPlutoSupport: scale!   # Makie also exports a scale!
end

# ╔═╡ e4fe68c7-4e92-4987-865f-81e400d0170b
md" ## 4.5 - Curves from lines (DynamicHMC)."

# ╔═╡ 955a9e11-6527-4faa-b227-f40cde5e012e
md" ##### Set page layout for notebook."

# ╔═╡ 59bd625c-4928-4ca8-be24-5b437e69d466
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 0554fee5-6eba-4d42-ab26-7679ad26eb46
md" #### Julia code snippet 4.64"

# ╔═╡ 11be1fcd-c4fe-4064-8d9f-63b4755daf70
begin
    howell1 = CSV.read(sr_datadir("Howell1.csv"), DataFrame)
    scale_df_cols!(howell1, [:height, :weight])
    howell1.weight_s2 = howell1.weight_s.^2
    howell1.weight_s3 = howell1.weight_s.^3
	howell1
end

# ╔═╡ b6473c96-fa51-4120-a0f2-c1998c00d351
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

# ╔═╡ 69f1477a-7487-4e9e-a0cd-fc196a5e4da9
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

# ╔═╡ a5e19e8b-1840-4261-a4e9-a25d43d473bf
md" #### The linear model (left panel of Figure 4.11; not a book snippet)"

# ╔═╡ a44cf141-3fb7-4265-b06f-75c16b82aec0
md" As in the CmdStan notebook: the quadratic approximation for the figures, and NUTS for comparison."

# ╔═╡ cba86e56-8e50-49c9-9bef-3d71aea3acf9
begin
	m4_5_1 = M4_5(howell1.height, howell1.weight_s, zeros_N, zeros_N, 10.0)
	q4_5_1 = dhmc_quap(m4_5_1, t4_5; init = init4_5)
	quap4_5_1_df = posterior_df(q4_5_1; rng = Xoshiro(1))
	r4_5_1 = dhmc_sample(m4_5_1, t4_5; init = init4_5, rng = Xoshiro(451))
	dhmc_summary(r4_5_1)
end

# ╔═╡ 82fda3d5-46c4-4e86-aac7-ea424bf770a7
md" #### Julia code snippets 4.65 - 4.66 (m4.5, with `b2 ~ normal(0, 1)`)"

# ╔═╡ b3373fff-ec03-49f1-8118-85003a29a5ec
begin
	m4_5_2 = M4_5(howell1.height, howell1.weight_s, howell1.weight_s2, zeros_N, 1.0)
	q4_5_2 = dhmc_quap(m4_5_2, t4_5; init = init4_5)
	quap4_5_2_df = posterior_df(q4_5_2; rng = Xoshiro(2))
	r4_5_2 = dhmc_sample(m4_5_2, t4_5; init = init4_5, rng = Xoshiro(452))
	dhmc_summary(r4_5_2)
end

# ╔═╡ f69ef6de-8c06-4481-ba79-66581e756775
md" #### Julia code snippet 4.69 (m4.6, with `b2 ~ normal(0, 10)`)"

# ╔═╡ c8aeb1b2-e0c5-4ec1-8da4-8818d16d8bd7
begin
	m4_5_3 = M4_5(howell1.height, howell1.weight_s, howell1.weight_s2, howell1.weight_s3, 10.0)
	q4_5_3 = dhmc_quap(m4_5_3, t4_5; init = init4_5)
	quap4_5_3_df = posterior_df(q4_5_3; rng = Xoshiro(3))
	r4_5_3 = dhmc_sample(m4_5_3, t4_5; init = init4_5, rng = Xoshiro(453))
	dhmc_summary(r4_5_3)
end

# ╔═╡ e9ab5252-8333-4166-9c42-bf2f9f6ab77f
rethinking = "
        mean   sd   5.5%  94.5%
a     146.06 0.37 145.47 146.65
b1     21.73 0.29  21.27  22.19
b2     -7.80 0.27  -8.24  -7.36
sigma   5.77 0.18   5.49   6.06
";

# ╔═╡ ec1ddcd5-3614-4179-96d6-76e1582b2654
md" #### Summaries of the linear model, m4.5 and m4.6"

# ╔═╡ 47caca01-b15d-4e34-8c79-933e5c05eff7
model_summary(quap4_5_1_df, [:alpha, :beta1, :sigma])

# ╔═╡ aacb7a71-4a9e-42ce-9ea9-9fe4b14f386b
model_summary(quap4_5_2_df, [:alpha, :beta1, :beta2, :sigma])

# ╔═╡ f42ed19b-c460-4738-8751-9e4701b00125
model_summary(quap4_5_3_df, [:alpha, :beta1, :beta2, :beta3, :sigma])

# ╔═╡ c8ad3937-f908-47e7-9fc4-97bf89a5537a
md" #### Julia code snippets 4.67 - 4.68 (Figure 4.11)"

# ╔═╡ bf97e32b-fc26-4063-ac9b-a9f821a71a05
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

# ╔═╡ 45e023bc-04b8-4455-b0fb-686aa3c1b6a1
md" #### Julia code snippets 4.70 - 4.71"

# ╔═╡ f2810047-87a0-4f2a-9e49-85ac98f52997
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

# ╔═╡ 6ca3a204-e982-495b-93b5-d8cc861842ae
scale_factor = std(howell1.weight) + mean(howell1.weight)

# ╔═╡ f9b1de65-aa93-477e-a9ed-ed7fe3783945
let
	mu_range = -2:1:2
	xtick_values = [string(round(mu .* scale_factor, digits=2)) for mu in mu_range]
end

# ╔═╡ c5432a98-4230-49b1-8bc3-630f896706a9
md" #### Julia code snippet 4.72"

# ╔═╡ 1f92e62b-ac3d-440a-b04f-e342c5e2034b
begin
	df = CSV.read(sr_datadir("cherry_blossoms.csv"), DataFrame; missingstring = "NA")
	df = dropmissing(df, :doy)
end;

# ╔═╡ 213bd007-b59b-4997-abc8-7932ed41466f
let
	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="year", ylabel="doy", title="Cherry blossom")
	Makie.scatter!(df.year, df.doy)
	f
end

# ╔═╡ b969535a-ed0c-4ab0-9bbe-1b5aee8b6aae
describe(df)

# ╔═╡ c58ef749-84b8-434b-b0a3-11a46a7f40d6
begin
	num_knots = 15
	knot_list = quantile(df.year, range(0, 1, length = num_knots))
	basis = BSplineBasis(4, knot_list)
	B = basismatrix(basis, df.year)
end;

# ╔═╡ 7eb2c885-67cd-48a0-9c67-87df7e852a11
let
	f = Figure(;size=  default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="year", ylabel="basis value", title="....")
	for y in eachcol(B)
		Makie.lines!(df.year, y)
	end
	f
end

# ╔═╡ ca1eb0d9-9124-4437-bc30-7446ff5cf00e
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

# ╔═╡ 9b2270b6-d4fb-4693-82a7-a8ad34e54d97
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

# ╔═╡ e88443b8-3174-4a55-9f66-d125d159288e
begin
	r4_7 = dhmc_sample(M4_7(df.doy, B, 10.0), t4_7; rng = Xoshiro(47))
	tree_summary(r4_7)
end

# ╔═╡ 6683d89d-7754-4c36-84d0-f65f300c448e
begin
	w_str = ["w.$i" for i in 1:length(basis)]
	cols = ["a", "sigma", w_str...]
end

# ╔═╡ 7c06f911-ee8f-4b81-9302-15cfbf21ddce
begin
	post4_7_df = posterior_df(r4_7)
	model_summary(post4_7_df, cols)
end

# ╔═╡ c68bb587-d356-4e98-939a-65999ccd1165
md" #### Julia code snippet 4.77"

# ╔═╡ 44150798-4cf8-47f2-8e8c-58a6e0f91423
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

# ╔═╡ 2087d5dd-af4a-4dd0-bc49-4990ea08b057
md" #### Julia code snippet 4.78"

# ╔═╡ 5ef55943-4b80-4a76-b70e-502374bc5f7c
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

# ╔═╡ 8ae14313-7c49-4a35-bc81-6cf39aee0c3d
md" #### Julia code snippet 4.79"

# ╔═╡ da81abc5-a532-4f47-8fc9-1513ee889a69
md" m4.7alt: in R the linear model is written out per observation (with `sapply`) and the prior is `a ~ normal(100, 1)`. The DynamicHMC model computes `mu` the same way for both; only the prior of `a` changes."

# ╔═╡ 513a4718-5a5f-4599-b698-aeb992e54557
begin
	r4_7alt = dhmc_sample(M4_7(df.doy, B, 1.0), t4_7; rng = Xoshiro(471))
	dhmc_summary(r4_7alt)[in.(dhmc_summary(r4_7alt).parameters, Ref(["a", "sigma"])), :]
end

# ╔═╡ 4fae4388-dd83-4cf7-9889-5895d3b1aa27
md"""
#### The Stan models with CmdStan.jl, for comparison

The polynomial models and the splines of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 2f9495af-498c-4980-88e1-a241df39600f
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

# ╔═╡ 53c2f234-0f74-41fb-b620-70c9dd48cd2b
begin
	m4_5s = StanModel("m4.5s", stan4_5)
	stan4_5_dfs = map([m4_5_1, m4_5_2, m4_5_3]) do m
		data = (N = length(m.height), height = m.height, weight_s = m.weight_s,
			weight_s2 = m.weight_s2, weight_s3 = m.weight_s3, beta2_sd = m.beta2_sd)
		posterior_df(stan(m4_5s, Sample(); data, init = init4_5))
	end
end;

# ╔═╡ 0f84854c-31d2-4e55-9a1f-ae56f83a06f2
compare_posteriors(posterior_df(r4_5_1), stan4_5_dfs[1], [:alpha, :beta1, :sigma])

# ╔═╡ a216ce6e-3cac-4efd-8985-7a578a5100f7
compare_posteriors(posterior_df(r4_5_2), stan4_5_dfs[2], [:alpha, :beta1, :beta2, :sigma])

# ╔═╡ cbb1d94f-9933-4ac2-a52e-7a7a3f0d1bd9
compare_posteriors(posterior_df(r4_5_3), stan4_5_dfs[3], [:alpha, :beta1, :beta2, :beta3, :sigma])

# ╔═╡ 36f9ce52-ea66-4398-a0e8-53fabd3fe2fa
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

# ╔═╡ 2c010a56-e381-4840-b7a6-99ce1d5bcf15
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

# ╔═╡ 9320944b-c185-4960-ba4a-54ce2f08f3f7
begin
	data4_7 = (n = size(B, 1), k = size(B, 2), doy = Int.(df.doy), B = B)
	fit4_7s = stan(StanModel("m4.7s", stan4_7), Sample(); data = data4_7)
	compare_posteriors(post4_7_df, posterior_df(fit4_7s), [:a, :w, :sigma])
end

# ╔═╡ df1be4e3-4d4b-49b4-9289-4c5d2fbf8492
begin
	fit4_7alts = stan(StanModel("m4.7alts", stan4_7alt), Sample(); data = data4_7, seed = 1)
	compare_posteriors(posterior_df(r4_7alt), posterior_df(fit4_7alts), [:a, :w, :sigma])
end

# ╔═╡ Cell order:
# ╠═df8bea66-6a33-47b9-a7f1-bf8d3fdd3208
# ╠═0ea63f7c-60f5-4936-bbd5-10108ded564f
# ╠═b4a04273-abc3-46e9-be40-9e53942fc3af
# ╟─e4fe68c7-4e92-4987-865f-81e400d0170b
# ╟─955a9e11-6527-4faa-b227-f40cde5e012e
# ╠═59bd625c-4928-4ca8-be24-5b437e69d466
# ╟─0554fee5-6eba-4d42-ab26-7679ad26eb46
# ╠═11be1fcd-c4fe-4064-8d9f-63b4755daf70
# ╟─b6473c96-fa51-4120-a0f2-c1998c00d351
# ╠═69f1477a-7487-4e9e-a0cd-fc196a5e4da9
# ╟─a5e19e8b-1840-4261-a4e9-a25d43d473bf
# ╟─a44cf141-3fb7-4265-b06f-75c16b82aec0
# ╠═cba86e56-8e50-49c9-9bef-3d71aea3acf9
# ╟─82fda3d5-46c4-4e86-aac7-ea424bf770a7
# ╠═b3373fff-ec03-49f1-8118-85003a29a5ec
# ╟─f69ef6de-8c06-4481-ba79-66581e756775
# ╠═c8aeb1b2-e0c5-4ec1-8da4-8818d16d8bd7
# ╠═e9ab5252-8333-4166-9c42-bf2f9f6ab77f
# ╟─ec1ddcd5-3614-4179-96d6-76e1582b2654
# ╠═47caca01-b15d-4e34-8c79-933e5c05eff7
# ╠═aacb7a71-4a9e-42ce-9ea9-9fe4b14f386b
# ╠═f42ed19b-c460-4738-8751-9e4701b00125
# ╟─c8ad3937-f908-47e7-9fc4-97bf89a5537a
# ╠═bf97e32b-fc26-4063-ac9b-a9f821a71a05
# ╟─45e023bc-04b8-4455-b0fb-686aa3c1b6a1
# ╠═f2810047-87a0-4f2a-9e49-85ac98f52997
# ╠═6ca3a204-e982-495b-93b5-d8cc861842ae
# ╠═f9b1de65-aa93-477e-a9ed-ed7fe3783945
# ╟─c5432a98-4230-49b1-8bc3-630f896706a9
# ╠═1f92e62b-ac3d-440a-b04f-e342c5e2034b
# ╠═213bd007-b59b-4997-abc8-7932ed41466f
# ╠═b969535a-ed0c-4ab0-9bbe-1b5aee8b6aae
# ╠═c58ef749-84b8-434b-b0a3-11a46a7f40d6
# ╠═7eb2c885-67cd-48a0-9c67-87df7e852a11
# ╟─ca1eb0d9-9124-4437-bc30-7446ff5cf00e
# ╠═9b2270b6-d4fb-4693-82a7-a8ad34e54d97
# ╠═e88443b8-3174-4a55-9f66-d125d159288e
# ╠═6683d89d-7754-4c36-84d0-f65f300c448e
# ╠═7c06f911-ee8f-4b81-9302-15cfbf21ddce
# ╟─c68bb587-d356-4e98-939a-65999ccd1165
# ╠═44150798-4cf8-47f2-8e8c-58a6e0f91423
# ╟─2087d5dd-af4a-4dd0-bc49-4990ea08b057
# ╠═5ef55943-4b80-4a76-b70e-502374bc5f7c
# ╟─8ae14313-7c49-4a35-bc81-6cf39aee0c3d
# ╟─da81abc5-a532-4f47-8fc9-1513ee889a69
# ╠═513a4718-5a5f-4599-b698-aeb992e54557
# ╟─4fae4388-dd83-4cf7-9889-5895d3b1aa27
# ╠═2f9495af-498c-4980-88e1-a241df39600f
# ╠═53c2f234-0f74-41fb-b620-70c9dd48cd2b
# ╠═0f84854c-31d2-4e55-9a1f-ae56f83a06f2
# ╠═a216ce6e-3cac-4efd-8985-7a578a5100f7
# ╠═cbb1d94f-9933-4ac2-a52e-7a7a3f0d1bd9
# ╠═36f9ce52-ea66-4398-a0e8-53fabd3fe2fa
# ╠═2c010a56-e381-4840-b7a6-99ce1d5bcf15
# ╠═9320944b-c185-4960-ba4a-54ce2f08f3f7
# ╠═df1be4e3-4d4b-49b4-9289-4c5d2fbf8492
