### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ a6b18f00-2604-564c-8380-c1ac33f12867
using Pkg

# ╔═╡ 2cba99cf-8505-5249-bb85-b1378251f406
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 2d3bba25-dad2-58cc-af12-0f690c5d2bbb
begin
	# Graphics related
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
	import StatsFuns: logsumexp
end

# ╔═╡ 43a9a7ad-979c-597d-8672-d7015b56b9ec
md" ## 7.4 - Predicting predictive accuracy and 7.5 - Model comparison (DynamicHMC)."

# ╔═╡ e0d9f2d6-a184-5468-b9a9-aabbe55445b1
md" ##### Used packages in this notebook."

# ╔═╡ f0e19626-c93d-5d02-857c-bf7396602c8f
md" ##### Set page layout for notebook."

# ╔═╡ 61253a35-7ca8-5571-a8c7-096ea825ddbd
notebook_layout()

# ╔═╡ e3478b71-f058-5061-b480-05b78b70418d
md" ## 7.4 - Predicting predictive accuracy."

# ╔═╡ f0e9c6c8-32bc-5cc2-b19c-1369d95cc0ce
md" #### Julia code snippet 7.19"

# ╔═╡ 70256e97-6ea5-59cf-b0d4-59f35ccdac13
cars = CSV.read(sr_datadir("cars.csv"), DataFrame)

# ╔═╡ 8fb58a17-46db-5418-b624-c9db574af162
md"""
The Stan model `stan7_19` of the CmdStan notebook:

```stan
data {
    int N;
    vector[N] speed;
    vector[N] dist;
}
parameters {
    real a;
    real b;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 100);
    b ~ normal(0, 10);
    sigma ~ exponential(1);
    dist ~ normal(a + b * speed, sigma);
}
```
"""

# ╔═╡ 00541399-3395-4824-b48c-2f5300d653f8
begin
	struct M7_19
		dist::Vector{Float64}
		speed::Vector{Float64}
	end

	function (m::M7_19)(θ)
		(; a, b, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 100), a) + logpdf(Normal(0, 10), b) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.dist)
			lp += logpdf(Normal(a + b * m.speed[i], sigma), m.dist[i])
		end
		lp
	end

	t7_19 = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 5aecae53-e412-5f9a-bd5d-116263a5ed25
m7_19 = M7_19(cars.dist, cars.speed);

# ╔═╡ 97ba471a-5a9e-51e2-85a2-dd0486dfc8a7
begin
	q7_19 = dhmc_quap(m7_19, t7_19; init = (a = 0.0, b = 1.0, sigma = 10.0))
	post7_19 = posterior_df(q7_19; draws = 1000, rng = Xoshiro(94))
	model_summary(post7_19, [:a, :b, :sigma])
end

# ╔═╡ 53c6bc6e-a273-5f01-8379-2307a0a026eb
md" #### Julia code snippet 7.20"

# ╔═╡ 2f72eda9-a4c2-582d-997f-8789e215467d
md" The log likelihood of each observation (rows) for each of the 1000 draws (columns)."

# ╔═╡ 16f236d8-349c-52fa-92f3-2d2633388584
begin
	n_samples = nrow(post7_19)
	logprob = [logpdf(Normal(r.a + r.b * s, r.sigma), d) for (s, d) in zip(cars.speed, cars.dist), r in eachrow(post7_19)]
	size(logprob)
end

# ╔═╡ 5a09e3c4-c864-5d5b-8cc4-4b271821de98
md" #### Julia code snippet 7.21"

# ╔═╡ 4b8738dc-f846-5840-87af-558b11381bfb
begin
	n_cases = nrow(cars)
	lppd_cars = [logsumexp(logprob[i, :]) - log(n_samples) for i in 1:n_cases]
end;

# ╔═╡ 4d43080d-0c7a-5668-9c4f-5833c7cc7cf3
md" #### Julia code snippet 7.22"

# ╔═╡ ba7c4da6-d71e-58c6-ae9c-21f7e62839ea
pWAIC = [var(logprob[i, :]) for i in 1:n_cases];

# ╔═╡ 8da651d0-1179-51f2-bfae-0ee2dd262e87
md" #### Julia code snippet 7.23"

# ╔═╡ 6ddcfd42-2aaa-52f7-914e-be5431564a6b
-2 * (sum(lppd_cars) - sum(pWAIC))

# ╔═╡ 11de0cb5-c8de-598c-9b24-28cfd6c318b7
md" #### Julia code snippet 7.24"

# ╔═╡ ab4e9c5e-56db-58fc-8a72-522cbfd961b8
begin
	waic_vec = -2 .* (lppd_cars .- pWAIC)
	sqrt(n_cases * var(waic_vec))
end

# ╔═╡ 13ed849e-3e05-5157-92e8-75af4ca16677
md" `waic()` from StatisticalRethinkingDHMCPlutoSupport does the same, from a matrix with one row per draw. Its penalty divides by the number of draws, as R's `rethinking` does, so it differs slightly from the result above."

# ╔═╡ 24be2c4d-23f9-57ac-9761-7c8d5c63941f
waic(logprob')

# ╔═╡ e807e367-d374-5868-8b8e-6225bde8fe53
md" ## 7.5 - Model comparison."

# ╔═╡ 9b5dd530-f4b3-5196-a850-69960c00027f
md" #### The fungus data and models of chapter 6 (Julia code snippets 6.13, 6.15 - 6.17)"

# ╔═╡ 57098c1f-8ebf-55b5-9d87-e89572c20035
md" Julia's random numbers differ from R's, so the simulated plants are copied from R (`set.seed(71)`, snippet 6.13). With the same data and `quap()` the results below match the book's."

# ╔═╡ adbb822d-fba0-5c8c-90a7-ceb43bd8e8fe
begin
	# R: set.seed(71); h0 <- rnorm(N, 10, 2); fungus <- rbinom(N, 1, 0.5 - treatment*0.4); h1 <- h0 + rnorm(N, 5 - 3*fungus)
	N_plants = 100
	h0 = [
		9.136316, 9.105626, 9.042855, 10.834291, 9.164199, 7.625672, 7.855429, 12.006568, 7.783043, 12.526861,
		10.585901, 11.096550, 8.266690, 9.579474, 8.945670, 6.757244, 11.657870, 11.562659, 9.782177, 9.848021,
		9.370316, 6.427792, 9.519831, 10.236252, 6.486194, 6.035933, 10.525574, 13.348238, 9.879829, 10.812460,
		10.801174, 7.007481, 9.123739, 10.139669, 9.978441, 9.441272, 12.970572, 12.886556, 12.380928, 10.414104,
		8.934501, 11.738026, 5.592808, 8.018580, 9.564466, 7.545683, 10.249442, 9.475606, 7.982438, 9.932372,
		7.514281, 14.179036, 12.472595, 9.540242, 9.095851, 12.758704, 11.851902, 12.671088, 10.448354, 7.584858,
		14.182318, 10.335658, 12.486711, 16.251765, 13.909934, 9.530831, 8.773060, 9.706493, 9.609992, 12.288041,
		10.783307, 11.935213, 8.932954, 8.235359, 11.186016, 7.211482, 9.171769, 12.164331, 8.688027, 10.028956,
		8.601324, 12.362746, 10.071638, 12.026649, 9.338934, 12.588285, 10.562037, 11.036701, 9.555400, 13.165464,
		9.227042, 6.675259, 5.818838, 9.724274, 11.944584, 6.781211, 9.015878, 5.811263, 8.209360, 9.948589]
	treatment = repeat([0, 1]; inner = N_plants ÷ 2)
	fungus = [
		0, 0, 0, 0, 1, 0, 1, 0, 1, 0,
		1, 0, 1, 0, 0, 0, 1, 0, 1, 1,
		0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
		1, 1, 0, 0, 1, 0, 0, 1, 1, 0,
		0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
		0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
	h1 = [
		14.345788, 15.623924, 14.386665, 15.837422, 11.469124, 11.107757, 10.719927, 17.860526, 9.647720, 16.472809,
		12.500246, 15.689399, 10.779174, 15.978794, 13.689700, 12.274612, 14.612659, 15.746473, 11.419430, 11.260161,
		13.764445, 11.071513, 14.866884, 14.804618, 10.923358, 10.551913, 11.066042, 18.521596, 15.492026, 16.408409,
		12.446595, 9.157068, 13.158071, 14.098734, 10.751478, 16.434371, 17.410952, 16.737634, 14.347588, 15.632942,
		13.390932, 13.600482, 6.057598, 10.700429, 12.211672, 7.936819, 14.425274, 13.921112, 12.447915, 15.617196,
		13.128628, 17.958292, 14.950532, 16.240725, 14.788849, 16.181501, 17.455585, 15.896264, 17.626031, 11.690800,
		17.702500, 17.300716, 18.056423, 21.979133, 18.448249, 15.777977, 13.765626, 15.268086, 12.248596, 17.805365,
		15.469561, 16.178844, 15.213742, 12.823000, 16.444509, 12.212834, 14.381935, 17.000799, 13.992590, 13.187817,
		13.842718, 17.769125, 14.237424, 18.300570, 14.808016, 17.273129, 15.476398, 17.298185, 15.878521, 17.903015,
		16.381273, 13.632934, 9.213313, 16.921325, 16.351148, 12.058563, 13.764293, 11.799564, 12.804295, 13.653099]
	plants = DataFrame(; h0, h1, treatment, fungus)
	describe(plants)
end

# ╔═╡ 1e4a67c8-a1b1-51a7-bcbb-32b9ddcd79f1
md"""
The fungus models of 06.2, with a method `loglik_terms(m, θ)`: the log likelihood of each observation for parameters `θ`, as `log_lik` in `generated quantities`.

The Stan model `stan6_6` of the CmdStan notebook:

```stan
data {
    int N;
    vector[N] h0;
    vector[N] h1;
}
parameters {
    real<lower=0> p;
    real<lower=0> sigma;
}
model {
    p ~ lognormal(0, 0.25);
    sigma ~ exponential(1);
    h1 ~ normal(h0 * p, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(h1[i] | h0[i] * p, sigma);
}
```
"""

# ╔═╡ cbcfe3e9-e9b6-5bcd-85af-073f46aaee70
begin
	struct M6_6
		h0::Vector{Float64}
		h1::Vector{Float64}
	end

	function (m::M6_6)(θ)
		(; p, sigma) = θ
		lp = logpdf(LogNormal(0, 0.25), p) + logpdf(Exponential(1), sigma)
		for i in eachindex(m.h1)
			lp += logpdf(Normal(m.h0[i] * p, sigma), m.h1[i])
		end
		lp
	end

	loglik_terms(m::M6_6, θ) = logpdf.(Normal.(m.h0 .* θ.p, θ.sigma), m.h1)
	t6_6 = as((p = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ e3d83e46-653d-5f14-a3c9-d9d3c0dcb98e
md"""
The Stan model `stan6_7` of the CmdStan notebook:

```stan
data {
    int N;
    vector[N] h0;
    vector[N] h1;
    vector[N] treatment;
    vector[N] fungus;
}
parameters {
    real<lower=0> a;
    real bt;
    real bf;
    real<lower=0> sigma;
}
transformed parameters {
    vector[N] mu = h0 .* (a + bt * treatment + bf * fungus);
}
model {
    a ~ lognormal(0, 0.2);
    bt ~ normal(0, 0.5);
    bf ~ normal(0, 0.5);
    sigma ~ exponential(1);
    h1 ~ normal(mu, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(h1[i] | mu[i], sigma);
}
```
"""

# ╔═╡ 57b5519f-7db2-5f3d-8bfc-7d71aa1c10d3
md"""
The Stan model `stan6_8` of the CmdStan notebook:

```stan
data {
    int N;
    vector[N] h0;
    vector[N] h1;
    vector[N] treatment;
}
parameters {
    real<lower=0> a;
    real bt;
    real<lower=0> sigma;
}
transformed parameters {
    vector[N] mu = h0 .* (a + bt * treatment);
}
model {
    a ~ lognormal(0, 0.2);
    bt ~ normal(0, 0.5);
    sigma ~ exponential(1);
    h1 ~ normal(mu, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(h1[i] | mu[i], sigma);
}
```
"""

# ╔═╡ 39c50768-af35-5869-9989-bd05b32f5ab6
begin
	struct M6_8
		h0::Vector{Float64}
		h1::Vector{Float64}
		treatment::Vector{Float64}
	end

	function (m::M6_8)(θ)
		(; a, bt, sigma) = θ
		lp = logpdf(LogNormal(0, 0.2), a) + logpdf(Normal(0, 0.5), bt) + logpdf(Exponential(1), sigma)
		lp + sum(loglik_terms(m, θ))
	end

	loglik_terms(m::M6_8, θ) = logpdf.(Normal.(m.h0 .* (θ.a .+ θ.bt .* m.treatment), θ.sigma), m.h1)
	t6_8 = as((a = asℝ₊, bt = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 703daf5b-4c55-5fdb-8e47-3f7c1e63f441
begin
	struct M6_7
		h0::Vector{Float64}
		h1::Vector{Float64}
		treatment::Vector{Float64}
		fungus::Vector{Float64}
	end

	function (m::M6_7)(θ)
		(; a, bt, bf, sigma) = θ
		lp = logpdf(LogNormal(0, 0.2), a) + logpdf(Normal(0, 0.5), bt) + logpdf(Normal(0, 0.5), bf) +
			logpdf(Exponential(1), sigma)
		lp + sum(loglik_terms(m, θ))
	end

	loglik_terms(m::M6_7, θ) =
		logpdf.(Normal.(m.h0 .* (θ.a .+ θ.bt .* m.treatment .+ θ.bf .* m.fungus), θ.sigma), m.h1)
	t6_7 = as((a = asℝ₊, bt = asℝ, bf = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 58f2b0f5-7989-594a-b899-5b26dd21a9fa
begin
	data_plants = (N = N_plants, h0 = h0, h1 = h1, treatment = treatment, fungus = fungus)
	m6_6 = M6_6(h0, h1)
	m6_7 = M6_7(h0, h1, treatment, fungus)
	m6_8 = M6_8(h0, h1, treatment)
	q6_6 = dhmc_quap(m6_6, t6_6)
	q6_7 = dhmc_quap(m6_7, t6_7)
	q6_8 = dhmc_quap(m6_8, t6_8)
	# Log likelihood of each observation for each quap draw (draws × observations)
	quap_ll(m, q) = permutedims(reduce(hcat,
		[loglik_terms(m, NamedTuple(r)) for r in eachrow(posterior_df(q; rng = Xoshiro(1)))]))
	ll6_6, ll6_7, ll6_8 = quap_ll(m6_6, q6_6), quap_ll(m6_7, q6_7), quap_ll(m6_8, q6_8)
	size(ll6_7)
end

# ╔═╡ 8db8a404-d081-5b23-ac58-9a2d3bfa0518
md" #### Julia code snippet 7.25"

# ╔═╡ 16eef175-e25f-55a0-a0b8-a41760215735
waic(ll6_7)

# ╔═╡ 30888c2c-730b-5be6-8ede-c2f5a07a23fb
md" #### Julia code snippet 7.26"

# ╔═╡ 3efb9cde-3778-597f-b521-020c6be50423
md" `compare_models()` from StatisticalRethinkingDHMCPlutoSupport lists the models from best to worst by WAIC (or PSIS), with standard errors (`SE`), differences with the best model (`dWAIC`), the standard errors of those differences (`dSE`), the penalties (`pWAIC`) and the Akaike weights, as R's `compare()` does."

# ╔═╡ 11da682c-a104-5e67-9c25-d8d098926c71
compare_models("m6.6" => ll6_6, "m6.7" => ll6_7, "m6.8" => ll6_8)

# ╔═╡ f7ee006c-7fda-5faa-b9fb-24decc830d39
md" #### Julia code snippet 7.27"

# ╔═╡ f080c04b-23d1-5f49-bda2-822c24bf8070
begin
	waic6_6 = waic(ll6_6; pointwise = true).WAIC
	waic6_7 = waic(ll6_7; pointwise = true).WAIC
	waic6_8 = waic(ll6_8; pointwise = true).WAIC
	diff6_7_6_8 = waic6_7 .- waic6_8
	dse6_7_6_8 = sqrt(N_plants * var(diff6_7_6_8))
end

# ╔═╡ 9cc2ded3-e41f-5a77-900b-3cf310bd35d9
md" #### Julia code snippet 7.28"

# ╔═╡ f47cb5f8-a907-526b-9e77-42f1e35319db
md" The 99% interval of the difference (z = 2.6). In the book this is `40.0 + c(-1,1)*10.4*2.6`."

# ╔═╡ 3aba1943-0e18-59ff-9da9-a4644133dcc8
sum(waic6_8 .- waic6_7) .+ [-1, 1] .* dse6_7_6_8 .* 2.6

# ╔═╡ ee37808c-8d59-565c-854a-d3eecc91b0bf
md" #### Julia code snippet 7.29"

# ╔═╡ 556fafb0-6795-5bc9-89aa-5064965d6ba7
md" Filled points: in-sample deviance. Open points: WAIC, with its standard error. Triangles: the difference with the best model, with its standard error."

# ╔═╡ e3bfafec-0aa1-5704-af5c-6a10013f94e6
let
	cmp = compare_models("m6.6" => ll6_6, "m6.7" => ll6_7, "m6.8" => ll6_8)
	lls = Dict("m6.6" => ll6_6, "m6.7" => ll6_7, "m6.8" => ll6_8)
	dev = [-2sum(lppd(lls[m])) for m in cmp.model]
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "deviance", yticks = (1:3, cmp.model), yreversed = true,
		title = "Comparison of the fungus models")
	y = 1:3
	rangebars!(ax, y, cmp.WAIC .- cmp.SE, cmp.WAIC .+ cmp.SE; direction = :x, color = :black)
	scatter!(ax, cmp.WAIC, y; color = :white, strokecolor = :black, strokewidth = 1.5)
	scatter!(ax, dev, y; color = :black)
	yd = y[2:end] .- 0.3
	w = cmp.WAIC[2:end]
	rangebars!(ax, yd, w .- cmp.dSE[2:end], w .+ cmp.dSE[2:end]; direction = :x, color = :grey)
	scatter!(ax, w, yd; marker = :utriangle, color = :grey)
	f
end

# ╔═╡ 62e1c166-3555-58fc-a416-0f785766dcef
md" #### Julia code snippet 7.30"

# ╔═╡ 89eab7ef-652f-5479-b05c-57cd7a563988
sqrt(N_plants * var(waic6_6 .- waic6_8))

# ╔═╡ c363d6c4-f4ef-5e1d-840b-6a6f4673db69
md" #### Julia code snippet 7.31"

# ╔═╡ 8d39dec0-560d-5425-8609-079fe7ed0ec8
md" The standard errors of all the pairwise differences."

# ╔═╡ fe84b111-4a8a-577b-bfe3-9f4a2f457810
let
	w = [waic6_6, waic6_7, waic6_8]
	names = ["m6_6", "m6_7", "m6_8"]
	NamedArray([i == j ? NaN : sqrt(N_plants * var(w[i] .- w[j])) for i in 1:3, j in 1:3], (names, names))
end

# ╔═╡ dc119ffd-0f78-5210-acae-995cc81d102f
md" ### 7.5.2 - Outliers and other illusions."

# ╔═╡ 56243c22-26a3-563c-9539-1f6ab0561d81
md" #### Julia code snippet 7.32"

# ╔═╡ f3142db6-50c7-59de-8f3f-0058086045bd
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim = ';')
	scale_df_cols!(waffles, [:MedianAgeMarriage, :Divorce, :Marriage])
	A, D, M = waffles.MedianAgeMarriage_s, waffles.Divorce_s, waffles.Marriage_s
end;

# ╔═╡ 93d55584-b544-58f0-a1b7-a52e82d9930b
md"""
m5.1 - m5.3: one model for K predictors in the columns of `X`. The distribution of `D` is a field, so the Student-t model (m5.3t) below is the same struct.

The Stan model `stan5_x` of the CmdStan notebook:

```stan
data {
    int N;
    int K;
    matrix[N, K] X;
    vector[N] D;
}
parameters {
    real a;
    vector[K] b;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 0.2);
    b ~ normal(0, 0.5);
    sigma ~ exponential(1);
    D ~ normal(a + X * b, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(D[i] | a + X[i] * b, sigma);
}
```
"""

# ╔═╡ a64594c7-f1ea-5050-8edb-6e0205937b6f
begin
	struct M5_x{F}
		X::Matrix{Float64}    # N × K
		D::Vector{Float64}
		dist::F               # (mu, sigma) -> the distribution of D
	end
	M5_x(X, D) = M5_x(X, D, (mu, sigma) -> Normal(mu, sigma))

	function (m::M5_x)(θ)
		(; a, b, sigma) = θ
		lp = logpdf(Normal(0, 0.2), a) + sum(bi -> logpdf(Normal(0, 0.5), bi), b) +
			logpdf(Exponential(1), sigma)
		mu = a .+ m.X * b
		lp + sum(logpdf(m.dist(mu[i], sigma), m.D[i]) for i in eachindex(m.D))
	end

	t5_x(K) = as((a = asℝ, b = as(Vector, K), sigma = asℝ₊))
end;

# ╔═╡ 4c3a65df-affd-5bea-a0ca-69ca96362641
md" PSIS is sensitive to the tails of the draws. R's `PSIS()` of a `quap()` fit uses draws from the normal approximation on the constrained scale, as `posterior_df` of a `dhmc_quap` fit does. (CmdStan's Laplace draws are normal on the unconstrained scale, `log(sigma)`, which gives PSIS values about 1.5 lower; the CmdStan notebook therefore draws from the mode and covariance.) `quap_loglik()` draws from the mode and covariance of the `dhmc_quap()` fit, as R does."

# ╔═╡ 35934256-f43f-5467-942b-352c516eca9e
# Log likelihood (draws × observations) of `D` for `n` draws of (a, b..., sigma) from the
# normal approximation of `q`, as rethinking's `PSIS()` of a `quap()` fit
function quap_loglik(q, X; n = 4000, seed = 1, dist = (mu, sigma) -> Normal(mu, sigma))
	Random.seed!(seed)
	P = permutedims(rand(MvNormal(q.mode, Matrix(Symmetric(q.vcov))), n))
	[logpdf(dist(P[s, 1] + X[i, :]' * P[s, 2:end-1], P[s, end]), D[i])
		for s in 1:n, i in eachindex(D)]
end

# ╔═╡ f73d335f-f3d1-5ea5-83a6-3676f01b5703
begin
	waffle_data(X) = (N = length(D), K = size(X, 2), X = X, D = D)
	q5_1 = dhmc_quap(M5_x(reshape(A, :, 1), D), t5_x(1))
	q5_2 = dhmc_quap(M5_x(reshape(M, :, 1), D), t5_x(1))
	q5_3 = dhmc_quap(M5_x([M A], D), t5_x(2))
	ll5_1 = quap_loglik(q5_1, reshape(A, :, 1))
	ll5_2 = quap_loglik(q5_2, reshape(M, :, 1))
	ll5_3 = quap_loglik(q5_3, [M A])
	model_summary(posterior_df(q5_3; rng = Xoshiro(1)), [:a, Symbol("b.1"), Symbol("b.2"), :sigma])
end

# ╔═╡ b7787af4-732c-50a1-9431-cc36ced3ab97
md" #### Julia code snippet 7.33"

# ╔═╡ d98e6e98-e7e5-5c0a-9909-cba9884562fb
compare_models("m5.1" => ll5_1, "m5.2" => ll5_2, "m5.3" => ll5_3; criterion = :PSIS)

# ╔═╡ c5ea372f-78d9-5674-8d38-d5694900eaf4
pk_qualify(psisloo(ll5_3)[3])

# ╔═╡ 7d11e3ff-f96e-5ec0-b699-7242902715d1
md" #### Julia code snippet 7.34"

# ╔═╡ b2830c28-2924-5661-af68-336d59284ad3
md" Idaho (ID) and Maine (ME) are hard to predict: they have large Pareto k values and WAIC penalties."

# ╔═╡ e561f32f-84c3-5d50-bcec-0279f8cd8908
let
	ks = psisloo(ll5_3)[3]
	penalty = waic(ll5_3; pointwise = true).penalty
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "PSIS Pareto k", ylabel = "WAIC penalty", title = "Gaussian model (m5.3)")
	vlines!(ax, [0.5]; color = :grey, linestyle = :dash)
	scatter!(ax, ks, penalty; color = :white, strokecolor = :darkblue, strokewidth = 1.5)
	for i in sortperm(ks; rev = true)[1:2]
		text!(ax, ks[i], penalty[i]; text = waffles.Loc[i], offset = (5, 5))
	end
	f
end

# ╔═╡ fe7ad47d-1e07-5e47-8acf-97b1d62d8968
md" #### Julia code snippet 7.35"

# ╔═╡ 4086a537-0778-5cc6-9893-a061818d1bd1
md" The same model with a Student-t distribution (ν = 2), which has thicker tails."

# ╔═╡ ba07b3cd-17f7-50b3-bba2-feb82964ac3d
md"""
The Stan model `stan5_3t` of the CmdStan notebook:

```stan
data {
    int N;
    int K;
    matrix[N, K] X;
    vector[N] D;
}
parameters {
    real a;
    vector[K] b;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 0.2);
    b ~ normal(0, 0.5);
    sigma ~ exponential(1);
    D ~ student_t(2, a + X * b, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = student_t_lpdf(D[i] | 2, a + X[i] * b, sigma);
}
```
"""

# ╔═╡ 5534e7ab-d046-5dc7-b484-cfcc9c168feb
m5_3t = M5_x([M A], D, (mu, sigma) -> mu + sigma * TDist(2));

# ╔═╡ ab926d09-5321-5781-a90a-5c19bc854164
begin
	q5_3t = dhmc_quap(m5_3t, t5_x(2))
	ll5_3t = quap_loglik(q5_3t, [M A]; dist = (mu, sigma) -> mu + sigma * TDist(2))
	pk_qualify(psisloo(ll5_3t)[3])
end

# ╔═╡ 5c6939dd-c87d-5908-a713-43cd42006cde
md" With the Student-t model the coefficient of `A` (`b[2]`) moves further from zero, because Idaho has less influence."

# ╔═╡ fe7f5334-c602-539b-aea9-93c0a4c744a6
let
	b5_3 = posterior_df(q5_3; rng = Xoshiro(1))[:, "b.2"]
	b5_3t = posterior_df(q5_3t; rng = Xoshiro(1))[:, "b.2"]
	DataFrame(model = ["m5.3", "m5.3t"], mean_bA = mean.([b5_3, b5_3t]), sd_bA = std.([b5_3, b5_3t]))
end

# ╔═╡ b26b0a0e-6d3b-557a-8806-94f3fed21792
compare_models("m5.3" => ll5_3, "m5.3t" => ll5_3t; criterion = :PSIS)

# ╔═╡ b9c9768a-3f7b-5e5d-bea8-d632d2ca85d6
md"""
#### The Stan models with CmdStan.jl, for comparison

The models above are fitted with the quadratic approximation, as in the book. Here each DynamicHMC model is also sampled with NUTS and compared with Stan's NUTS draws, and the `dhmc_quap` modes with those of CmdStan.jl's `quap`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 7c6217a1-4b98-5bf9-adaa-06e251f6f8a2
stan7_19 = "
data {
    int N;
    vector[N] speed;
    vector[N] dist;
}
parameters {
    real a;
    real b;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 100);
    b ~ normal(0, 10);
    sigma ~ exponential(1);
    dist ~ normal(a + b * speed, sigma);
}
";

# ╔═╡ c852ba49-bfed-56ee-bd8e-b97ef9142ab1
stan6_6 = "
data {
    int N;
    vector[N] h0;
    vector[N] h1;
}
parameters {
    real<lower=0> p;
    real<lower=0> sigma;
}
model {
    p ~ lognormal(0, 0.25);
    sigma ~ exponential(1);
    h1 ~ normal(h0 * p, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(h1[i] | h0[i] * p, sigma);
}
";

# ╔═╡ 5a8717c1-a9f9-53bd-896a-9a7cffc60ced
stan6_7 = "
data {
    int N;
    vector[N] h0;
    vector[N] h1;
    vector[N] treatment;
    vector[N] fungus;
}
parameters {
    real<lower=0> a;
    real bt;
    real bf;
    real<lower=0> sigma;
}
transformed parameters {
    vector[N] mu = h0 .* (a + bt * treatment + bf * fungus);
}
model {
    a ~ lognormal(0, 0.2);
    bt ~ normal(0, 0.5);
    bf ~ normal(0, 0.5);
    sigma ~ exponential(1);
    h1 ~ normal(mu, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(h1[i] | mu[i], sigma);
}
";

# ╔═╡ 6cf17816-50b6-518d-851b-3fd0a1ac584f
stan6_8 = "
data {
    int N;
    vector[N] h0;
    vector[N] h1;
    vector[N] treatment;
}
parameters {
    real<lower=0> a;
    real bt;
    real<lower=0> sigma;
}
transformed parameters {
    vector[N] mu = h0 .* (a + bt * treatment);
}
model {
    a ~ lognormal(0, 0.2);
    bt ~ normal(0, 0.5);
    sigma ~ exponential(1);
    h1 ~ normal(mu, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(h1[i] | mu[i], sigma);
}
";

# ╔═╡ 9bf4ae4a-8aaa-5919-8d76-0c7a9d254126
stan5_x = "
data {
    int N;
    int K;
    matrix[N, K] X;
    vector[N] D;
}
parameters {
    real a;
    vector[K] b;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 0.2);
    b ~ normal(0, 0.5);
    sigma ~ exponential(1);
    D ~ normal(a + X * b, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = normal_lpdf(D[i] | a + X[i] * b, sigma);
}
";

# ╔═╡ 46770e3e-17a8-5078-9121-feb9f358816e
stan5_3t = "
data {
    int N;
    int K;
    matrix[N, K] X;
    vector[N] D;
}
parameters {
    real a;
    vector[K] b;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 0.2);
    b ~ normal(0, 0.5);
    sigma ~ exponential(1);
    D ~ student_t(2, a + X * b, sigma);
}
generated quantities {
    vector[N] log_lik;
    for (i in 1:N)
        log_lik[i] = student_t_lpdf(D[i] | 2, a + X[i] * b, sigma);
}
";

# ╔═╡ 0dba7ea1-f7f4-481f-b788-4eaba86885b9
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ af925525-c0d6-4812-97b0-22000a88856e
if compare_stan
	using CmdStan
end

# ╔═╡ baef650b-d82f-507b-8c3a-c3d140422373
if compare_stan
	stan_models = [
		("m7.19", stan7_19, (N = nrow(cars), speed = cars.speed, dist = cars.dist), m7_19, t7_19),
		("m6.6", stan6_6, data_plants, m6_6, t6_6),
		("m6.7", stan6_7, data_plants, m6_7, t6_7),
		("m6.8", stan6_8, data_plants, m6_8, t6_8),
		("m5.1", stan5_x, waffle_data(reshape(A, :, 1)), M5_x(reshape(A, :, 1), D), t5_x(1)),
		("m5.2", stan5_x, waffle_data(reshape(M, :, 1)), M5_x(reshape(M, :, 1), D), t5_x(1)),
		("m5.3", stan5_x, waffle_data([M A]), M5_x([M A], D), t5_x(2)),
		("m5.3t", stan5_3t, waffle_data([M A]), m5_3t, t5_x(2)),
	]
end;

# ╔═╡ af3a7df6-54d1-5f2f-acce-b736a683a378
if compare_stan
	stan_results = map(enumerate(stan_models)) do (i, (name, prog, data, m, t))
		post = posterior_df(dhmc_sample(m, t; rng = Xoshiro(740 + i)))
		compare_with_stan(name, prog, data, post)
	end
end;

# ╔═╡ a309ac32-83a2-51f7-937e-798f1df08210
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 65ce3654-9c23-5955-8d23-850628087ff7
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 33707c00-d005-5ea2-98b8-524c5eb0b7a5
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ e1c5fa15-905d-5e31-92ca-d443eeba3011
if compare_stan
	quap_comparison = mapreduce(vcat, stan_models) do (name, prog, data, m, t)
		q = dhmc_quap(m, t)
		qs = quap(StanModel(replace(name, "." => "_") * "s", prog); data, seed = 1)
		DataFrame(model = name, parameter = q.names, mode_dhmc_quap = q.mode,
			mode_stan_quap = [qs.mode[findfirst(==(p), qs.names)] for p in q.names])
	end
end

# ╔═╡ e23ecd0d-e3a8-58fe-9dc0-53bd283aea14
md" The largest difference between the `dhmc_quap` and the Stan `quap` modes:"

# ╔═╡ 4b5ba153-c582-5b0e-bfe3-879ca76013ee
if compare_stan
	maximum(abs, quap_comparison.mode_dhmc_quap - quap_comparison.mode_stan_quap)
end

# ╔═╡ 0b89195a-07ef-549c-97c1-247d1a2a4366
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ e34bffce-69d0-5a2a-a01c-5aa88b3e9422
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╟─43a9a7ad-979c-597d-8672-d7015b56b9ec
# ╟─e0d9f2d6-a184-5468-b9a9-aabbe55445b1
# ╠═a6b18f00-2604-564c-8380-c1ac33f12867
# ╠═2cba99cf-8505-5249-bb85-b1378251f406
# ╠═2d3bba25-dad2-58cc-af12-0f690c5d2bbb
# ╟─f0e19626-c93d-5d02-857c-bf7396602c8f
# ╠═61253a35-7ca8-5571-a8c7-096ea825ddbd
# ╟─e3478b71-f058-5061-b480-05b78b70418d
# ╟─f0e9c6c8-32bc-5cc2-b19c-1369d95cc0ce
# ╠═70256e97-6ea5-59cf-b0d4-59f35ccdac13
# ╟─8fb58a17-46db-5418-b624-c9db574af162
# ╠═00541399-3395-4824-b48c-2f5300d653f8
# ╠═5aecae53-e412-5f9a-bd5d-116263a5ed25
# ╠═97ba471a-5a9e-51e2-85a2-dd0486dfc8a7
# ╟─53c6bc6e-a273-5f01-8379-2307a0a026eb
# ╟─2f72eda9-a4c2-582d-997f-8789e215467d
# ╠═16f236d8-349c-52fa-92f3-2d2633388584
# ╟─5a09e3c4-c864-5d5b-8cc4-4b271821de98
# ╠═4b8738dc-f846-5840-87af-558b11381bfb
# ╟─4d43080d-0c7a-5668-9c4f-5833c7cc7cf3
# ╠═ba7c4da6-d71e-58c6-ae9c-21f7e62839ea
# ╟─8da651d0-1179-51f2-bfae-0ee2dd262e87
# ╠═6ddcfd42-2aaa-52f7-914e-be5431564a6b
# ╟─11de0cb5-c8de-598c-9b24-28cfd6c318b7
# ╠═ab4e9c5e-56db-58fc-8a72-522cbfd961b8
# ╟─13ed849e-3e05-5157-92e8-75af4ca16677
# ╠═24be2c4d-23f9-57ac-9761-7c8d5c63941f
# ╟─e807e367-d374-5868-8b8e-6225bde8fe53
# ╟─9b5dd530-f4b3-5196-a850-69960c00027f
# ╟─57098c1f-8ebf-55b5-9d87-e89572c20035
# ╠═adbb822d-fba0-5c8c-90a7-ceb43bd8e8fe
# ╟─1e4a67c8-a1b1-51a7-bcbb-32b9ddcd79f1
# ╠═cbcfe3e9-e9b6-5bcd-85af-073f46aaee70
# ╟─e3d83e46-653d-5f14-a3c9-d9d3c0dcb98e
# ╠═703daf5b-4c55-5fdb-8e47-3f7c1e63f441
# ╟─57b5519f-7db2-5f3d-8bfc-7d71aa1c10d3
# ╠═39c50768-af35-5869-9989-bd05b32f5ab6
# ╠═58f2b0f5-7989-594a-b899-5b26dd21a9fa
# ╟─8db8a404-d081-5b23-ac58-9a2d3bfa0518
# ╠═16eef175-e25f-55a0-a0b8-a41760215735
# ╟─30888c2c-730b-5be6-8ede-c2f5a07a23fb
# ╟─3efb9cde-3778-597f-b521-020c6be50423
# ╠═11da682c-a104-5e67-9c25-d8d098926c71
# ╟─f7ee006c-7fda-5faa-b9fb-24decc830d39
# ╠═f080c04b-23d1-5f49-bda2-822c24bf8070
# ╟─9cc2ded3-e41f-5a77-900b-3cf310bd35d9
# ╟─f47cb5f8-a907-526b-9e77-42f1e35319db
# ╠═3aba1943-0e18-59ff-9da9-a4644133dcc8
# ╟─ee37808c-8d59-565c-854a-d3eecc91b0bf
# ╟─556fafb0-6795-5bc9-89aa-5064965d6ba7
# ╠═e3bfafec-0aa1-5704-af5c-6a10013f94e6
# ╟─62e1c166-3555-58fc-a416-0f785766dcef
# ╠═89eab7ef-652f-5479-b05c-57cd7a563988
# ╟─c363d6c4-f4ef-5e1d-840b-6a6f4673db69
# ╟─8d39dec0-560d-5425-8609-079fe7ed0ec8
# ╠═fe84b111-4a8a-577b-bfe3-9f4a2f457810
# ╟─dc119ffd-0f78-5210-acae-995cc81d102f
# ╟─56243c22-26a3-563c-9539-1f6ab0561d81
# ╠═f3142db6-50c7-59de-8f3f-0058086045bd
# ╟─93d55584-b544-58f0-a1b7-a52e82d9930b
# ╠═a64594c7-f1ea-5050-8edb-6e0205937b6f
# ╟─4c3a65df-affd-5bea-a0ca-69ca96362641
# ╠═35934256-f43f-5467-942b-352c516eca9e
# ╠═f73d335f-f3d1-5ea5-83a6-3676f01b5703
# ╟─b7787af4-732c-50a1-9431-cc36ced3ab97
# ╠═d98e6e98-e7e5-5c0a-9909-cba9884562fb
# ╠═c5ea372f-78d9-5674-8d38-d5694900eaf4
# ╟─7d11e3ff-f96e-5ec0-b699-7242902715d1
# ╟─b2830c28-2924-5661-af68-336d59284ad3
# ╠═e561f32f-84c3-5d50-bcec-0279f8cd8908
# ╟─fe7ad47d-1e07-5e47-8acf-97b1d62d8968
# ╟─4086a537-0778-5cc6-9893-a061818d1bd1
# ╟─ba07b3cd-17f7-50b3-bba2-feb82964ac3d
# ╠═5534e7ab-d046-5dc7-b484-cfcc9c168feb
# ╠═ab926d09-5321-5781-a90a-5c19bc854164
# ╟─5c6939dd-c87d-5908-a713-43cd42006cde
# ╠═fe7f5334-c602-539b-aea9-93c0a4c744a6
# ╠═b26b0a0e-6d3b-557a-8806-94f3fed21792
# ╟─b9c9768a-3f7b-5e5d-bea8-d632d2ca85d6
# ╠═0dba7ea1-f7f4-481f-b788-4eaba86885b9
# ╠═af925525-c0d6-4812-97b0-22000a88856e
# ╠═7c6217a1-4b98-5bf9-adaa-06e251f6f8a2
# ╠═c852ba49-bfed-56ee-bd8e-b97ef9142ab1
# ╠═5a8717c1-a9f9-53bd-896a-9a7cffc60ced
# ╠═6cf17816-50b6-518d-851b-3fd0a1ac584f
# ╠═9bf4ae4a-8aaa-5919-8d76-0c7a9d254126
# ╠═46770e3e-17a8-5078-9121-feb9f358816e
# ╠═baef650b-d82f-507b-8c3a-c3d140422373
# ╠═af3a7df6-54d1-5f2f-acce-b736a683a378
# ╠═a309ac32-83a2-51f7-937e-798f1df08210
# ╟─65ce3654-9c23-5955-8d23-850628087ff7
# ╠═33707c00-d005-5ea2-98b8-524c5eb0b7a5
# ╠═e1c5fa15-905d-5e31-92ca-d443eeba3011
# ╟─e23ecd0d-e3a8-58fe-9dc0-53bd283aea14
# ╠═4b5ba153-c582-5b0e-bfe3-879ca76013ee
# ╟─0b89195a-07ef-549c-97c1-247d1a2a4366
# ╠═e34bffce-69d0-5a2a-a01c-5aa88b3e9422
