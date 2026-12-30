### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ fce1926c-406b-53ce-b737-ea8908be7640
using Pkg

# ╔═╡ 5dd5cd43-9122-5d95-b648-e171a03e3302
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 5a7a8618-c631-5ecb-9cfd-dd317a9beb8a
begin
	# Notebook specific
	using GLM
	using MonteCarloMeasurements
	
	# Graphics related
	using CairoMakie

	# Causal inference support
	using GraphViz
	using CausalInference

	# Stan specific
	using SplitApplyCombine
	
	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ dede5bf4-1d76-5e8b-b219-bdcf3c68e3e0
md" ## 7.1b - Rethinking section 7.1 (DynamicHMC)."

# ╔═╡ 1f42d28f-f2a8-587c-8a55-ff210fc62444
md" ##### Set page layout for notebook."

# ╔═╡ b7aeaaed-e083-5389-bdac-4d3f04045427
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 3500px;
    	padding-left: max(10px, 5%);
    	padding-right: max(5px, 20%);
	}
</style>
"""

# ╔═╡ 4c5f7ccd-f612-5fb3-b723-36382fd4c90a
md" #### Julia code snippet 7.01"

# ╔═╡ 50068d90-41f5-5334-9cff-527dbbbf5736
begin
	sppnames = [:afarensis, :africanus, :habilis,
		:boisei, :rudolfensis, :ergaster, :sapiens]
	brainvol = [438, 452, 612, 521, 752, 871, 1350]
	masskg = [37, 35.5, 34.5, 41.5, 55.5, 61, 53.5]
	df = DataFrame(species = sppnames, brain = brainvol, mass = masskg)
end

# ╔═╡ cf9bad00-b984-534d-bbe2-ac65917108a0
md" #### Julia code snippet 7.02"

# ╔═╡ a2c23cad-cd72-5d9a-9131-d506ecdc3ceb
begin
	df[!, :brain_s] = df.brain / maximum(df.brain) 
	scale_df_cols!(df, :mass)
	data = (N = size(df, 1), brain = df.brain_s, mass = df.mass_s)
end

# ╔═╡ cb1caf4f-99dd-5ca8-a9e6-47bb31d40a21
df

# ╔═╡ 36f14a1a-3a55-5549-b304-c602e09b6af6
md"""
Stan models m7.1 - m7.6 differ only in the degree of the polynomial. The DynamicHMC model is one `Polynomial` for degree `K`; m7.6 fixes sigma at 0.001.

The Stan model `stan7_1` of the CmdStan notebook:

```stan
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[1] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i];
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i];
    }
}
```
"""

# ╔═╡ 90441b2e-af26-55b7-bfca-dc613e3601be
begin
	struct Polynomial
		brain::Vector{Float64}
		mass::Matrix{Float64}         # N × K: mass, mass^2, ..., mass^K
		sigma::Union{Nothing, Float64}  # a fixed sigma, or nothing to use exp(log_sigma)
	end
	Polynomial(brain, mass::Vector, K::Integer; sigma = nothing) =
		Polynomial(brain, [x^i for x in mass, i in 1:K], sigma)

	function (m::Polynomial)(θ)
		(; a, b, log_sigma) = θ
		mu = a .+ m.mass * b
		lp = logpdf(Normal(0.5, 1), a) + sum(bi -> logpdf(Normal(0, 10), bi), b) +
			logpdf(Normal(0, 1), log_sigma)
		sigma = isnothing(m.sigma) ? exp(log_sigma) : m.sigma
		for i in eachindex(m.brain)
			lp += logpdf(Normal(mu[i], sigma), m.brain[i])
		end
		lp
	end

	polynomial_transformation(K) = as((a = asℝ, b = as(Vector, K), log_sigma = asℝ))

	# The draws as CmdStan.jl's DataFrame(fit; nested = true): a vector per draw for b,
	# and Stan's generated quantities mu (and brain_pred, for the mass steps).
	function nested_draws(post::DataFrame, m::Polynomial; mass_steps = nothing)
		K = size(m.mass, 2)
		b = [collect(r) for r in eachrow(Matrix(post[:, ["b.$i" for i in 1:K]]))]
		ndf = DataFrame(a = post.a, b = b, log_sigma = post.log_sigma,
			mu = [a .+ m.mass * bi for (a, bi) in zip(post.a, b)])
		isnothing(mass_steps) ||
			(ndf.brain_pred = [a .+ mass_steps * bi for (a, bi) in zip(post.a, b)])
		ndf
	end

	m7_1 = Polynomial(df.brain_s, df.mass_s, 1)
end;

# ╔═╡ d41fa0fb-d621-55db-ad94-94a0e3ff966d
md" ##### Quick check if the MAP estimates from `quap` are in line with R"

# ╔═╡ c04f930f-893d-552f-94e1-477a101044d6
let
	init = (a = 0.0, b = zeros(1), log_sigma = 0.0)
	global q7_1 = dhmc_quap(m7_1, polynomial_transformation(1); init)
	global r7_1 = dhmc_sample(m7_1, polynomial_transformation(1); rng = Xoshiro(71))
	[q7_1.mode...]
end

# ╔═╡ d3b4fb54-a0fa-5093-aeed-42c32e1d4ee7
q7_1

# ╔═╡ e246bfef-b8f8-5c49-88b3-bc5aca10acf9
md" R:  0.5285431  0.1671091 -1.7067065"

# ╔═╡ 95794663-a2b4-5e62-9abf-b7a5afec337c
ndf = nested_draws(posterior_df(r7_1), m7_1)

# ╔═╡ e2dd24ca-cbac-5b38-86a2-e600b116a6a6
[mean(ndf.a), mean(ndf.b), mean(ndf.mu)]

# ╔═╡ 8ad7de3d-8997-51bc-b8bc-1cee9a5dd37b
[std(ndf.a), std(ndf.b), std(ndf.mu)]

# ╔═╡ 13676414-b8a1-5b81-88c6-bfc9df0e26c0
md"""
The Stan model `stan7_2` of the CmdStan notebook:

```stan
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[2] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2;
    }
}
```
"""

# ╔═╡ 4f5bf86d-53eb-5c1a-9ea6-45e01a9d9586
m7_2 = Polynomial(df.brain_s, df.mass_s, 2);

# ╔═╡ 4789f96e-27e7-555b-8b16-66bee0839985
let
	init = (a = 0.0, b = zeros(2), log_sigma = 0.0)
	global q7_2 = dhmc_quap(m7_2, polynomial_transformation(2); init)
	global r7_2 = dhmc_sample(m7_2, polynomial_transformation(2); rng = Xoshiro(72))
	[q7_2.mode...]
end

# ╔═╡ 3d5d2488-cb50-5ccf-965c-4a8916fc0548
q7_2

# ╔═╡ e97c6984-95e6-54be-a2e1-fbbfc754486e
ndf2 = nested_draws(posterior_df(r7_2), m7_2)

# ╔═╡ b73e0cf0-ba23-58b3-b30b-9f70ede4afef
[mean(ndf2.a), mean(ndf2.b), mean(ndf2.mu)]

# ╔═╡ 4f6faaa1-942a-5e45-86b0-2a4fbe0c80d3
md" R:  0.19512884 -0.09790736  0.61211382 -1.74971017 "

# ╔═╡ 41fcf944-194b-5369-b078-09a197bd8c91
md"""
The Stan model `stan7_3` of the CmdStan notebook:

```stan
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[3] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3;
    }
}
```
"""

# ╔═╡ 83d60926-5716-59c5-9ba2-9a8019d2b883
m7_3 = Polynomial(df.brain_s, df.mass_s, 3);

# ╔═╡ 590d1aca-108d-57b4-87e6-ef78a876d551
md"""
The Stan model `stan7_4` of the CmdStan notebook:

```stan
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[4] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 + b[4] * mass_std[i]^4;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4;
    }
}
```
"""

# ╔═╡ f8a37995-05d4-5dae-a825-de00c9f54a81
m7_4 = Polynomial(df.brain_s, df.mass_s, 4);

# ╔═╡ b978cd44-94a7-5643-95fe-d3ecf699efc3
md"""
The Stan model `stan7_5` of the CmdStan notebook:

```stan
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[5] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5;
    }
}
```
"""

# ╔═╡ c8ead608-aea4-56e8-82d0-5221fff2ed28
m7_5 = Polynomial(df.brain_s, df.mass_s, 5);

# ╔═╡ 9e5eca2d-056d-5578-9cae-02eb55a29e4a
md"""
The Stan model `stan7_6` of the CmdStan notebook:

```stan
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[6] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5 + b[6] * mass_std[i]^6;
    }
    brain_std ~ normal( mu , 0.001 );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5+ b[6] * mass_std[i]^6;
    }
}
```
"""

# ╔═╡ 8990097a-d310-58b6-8738-b362e20902df
m7_6 = Polynomial(df.brain_s, df.mass_s, 6; sigma = 0.001);

# ╔═╡ ae384bb4-2c22-5f62-a6f6-a145422b99e3
begin
	models = [m7_1, m7_2, m7_3, m7_4, m7_5, m7_6]
	post7 = map(1:6) do k
		# start at the quadratic approximation's mode: from a random start m7.6 (sigma fixed
		# at 0.001) doesn't find the narrow posterior
		q = dhmc_quap(models[k], polynomial_transformation(k); init = (a = 0.5, b = zeros(k), log_sigma = 0.0))
		init = (a = q.mode[1], b = q.mode[2:k + 1], log_sigma = q.mode[end])
		posterior_df(dhmc_sample(models[k], polynomial_transformation(k); rng = Xoshiro(700 + k), init))
	end
end;

# ╔═╡ b39abdd2-b23d-5078-b829-34f38a5c7d9d
md"""
!!! note
	The higher degree polynomials are hard to sample: 7 observations do not tell much about `log_sigma`, and m7.4 and m7.5 have many divergent transitions (with DynamicHMC and with Stan). m7.6, with sigma fixed at 0.001, has a very narrow posterior; each chain starts at the mode of the quadratic approximation to find it. That is why the book (and 07.1) use the quadratic approximation for these models.
"""

# ╔═╡ 5f2c18c4-917f-5735-b7f4-e35115bc25d8
let
	f = Figure(; size=default_figure_resolution)
	r2array = Float64[]
	for k in 1:6
		l = k > 3 ? 2 : 1
		m = k > 3 ? k - 3 : k
		N = size(df, 1)
		data = (N = N, brain_std = df.brain_s, mass_std = df.mass_s)
		mu_range = LinRange(minimum(df.mass_s), maximum(df.mass_s), 100)

		ndf1 = nested_draws(post7[k], models[k])
		dft = DataFrame(m=df.mass_s, b = mean(ndf1.mu), u=mean(ndf1.mu) .+ std(ndf1.mu), 
			l=mean(ndf1.mu) .- std(ndf1.mu))
		sort!(dft, :m)
		
		mus = mean(ndf1.mu)
		r = mus - df.brain_s
		append!(r2array, 1 - var(r; corrected=false) / var(df.brain_s; corrected=false))
		
		ax = Axis(f[l, m]; xlabel="Body mass [kg]", ylabel="Brain volume [cc]", 
			title="R2 = $(round(r2array[end]; digits=2)), k=$k")
		#ylims!(-0.1, 1.4)
		Makie.scatter!(df.mass_s, df.brain_s)
		Makie.lines!(dft.m, dft.b)
		Makie.band!(dft.m, dft.l, dft.u; color=(:grey, 0.3))
		
	end
	f
end

# ╔═╡ 32b7bf05-175a-5c9a-bdc7-6d5e8b13ed49
let
	k = 1
	N = size(df, 1)
	data = (N = N, brain_std = df.brain_s, mass_std = df.mass_s)
	global mu_range3 = LinRange(minimum(df.mass_s), maximum(df.mass_s), 5)
	global mu_rv3 = [mu_range3 .^ i for i in 1:k]
	global mu_rvc3 = combinedims(mu_rv3)
	global ndf3 = nested_draws(post7[k], models[k])
	global res3 = link(ndf3, (r, x) -> r.a .+ dot(r.b, mu_rvc3[x, :]), 1:length(mu_range3))
	global res3a = combinedims(res3)
	global m3, l3, u3 = estimparam(res3a)
end

# ╔═╡ 1e9980d5-19aa-56d8-9fe7-459f825e7abd
ndf3

# ╔═╡ a636b534-890e-5961-91b5-5e15b15c2634
[minimum(mu_range3), maximum(mu_range3)]

# ╔═╡ e8d459ce-b0d5-5ac5-af43-17127f96e49f
mu_rvc3

# ╔═╡ e33971c6-0dcf-54da-9eed-1d5479ece8d1
ndf3.a[1] .+ ndf3.b[1] .* mu_range3[1]

# ╔═╡ 9c074a7e-8337-5d00-a844-5f100188a8a2
ndf3.a[2] .+ ndf3.b[2] .* mu_range3[1]

# ╔═╡ 8e4f8b3e-69b2-5391-823a-9df883451ee8
ndf3.a[1] .+ ndf3.b[1] .* mu_range3[2]

# ╔═╡ b8554f5f-456b-5da7-975d-92ada0c542e9
res3

# ╔═╡ c684c528-8c8d-515c-b9f8-3aa4962e0e24
md"""
The same model with the polynomial terms as data, and `brain_pred` for a range of mass values. For K = 6 sigma is not fixed here. In DynamicHMC this is `Polynomial` again; `nested_draws` computes `mu` and `brain_pred`.

The Stan model `stan7_7` of the CmdStan notebook:

```stan
data {
	int < lower = 1 > N; 			// Sample size
	int < lower = 1 > K;			// Degree of polynomial
	int < lower = 1 > L;			// Number of predicted brain values
	vector[N] brain; 				// Outcome
	matrix[N, K] mass; 				// Predictor
	matrix[L, K] mass_steps;        // Predictor steps
}
parameters {
 real a;                        // Intercept
 vector[K] b;                  // K slope(s)
 real log_sigma;    	// Error SD
}
transformed parameters {
    vector[N] mu;
	vector[L] brain_pred;
    mu = a + mass * b;
	brain_pred = a + mass_steps * b;
}
model {
  a ~ normal(0.5, 1);         	//Priors
  b ~ normal(0, 10);
  log_sigma ~ normal(0, 1);
  brain ~ normal(mu , exp(log_sigma));   // Likelihood
}
```
"""

# ╔═╡ f8ec929a-3553-5a27-9e2d-e18e6fa5b7e0
polynomial_model(k) = Polynomial(df.brain_s, df.mass_s, k);

# ╔═╡ b1bc5824-37f5-5ae9-8ff1-a0e4a810e636
let
	k = 1
	N = size(df, 1)
	global mass4 = zeros(N, k)
	for j in 1:N
		mass4[j, :] = [df.mass_s[j]^i for i in 1:k]
	end
	global mass_steps = LinRange(minimum(df.mass_s), maximum(df.mass_s), 5)
	l = length(mass_steps)
	global mass_steps4 = zeros(l, k)
	for j in 1:l
		mass_steps4[j, :] = [mass_steps[j]^i for i in 1:k]
	end
	data = (N = N, K=k, L=l, brain = df.brain_s, mass = mass4, mass_steps=mass_steps4)
	m = polynomial_model(k)
	r = dhmc_sample(m, polynomial_transformation(k); rng = Xoshiro(77))
	global post7_7 = posterior_df(r)
	global ndf4 = nested_draws(post7_7, m; mass_steps = mass_steps4)
	
	global mu_rv4 = [mass_steps .^ i for i in 1:k]
	global mu_rvc4 = combinedims(mu_rv4)
	global res4 = link(ndf4, (r, x) -> r.a .+ dot(r.b, mu_rvc4[x, :]), 1:length(mass_steps))
	global res4a = combinedims(res4)
	global m4, l4, u4 = estimparam(res4a)
	ndf4
end

# ╔═╡ 45d421ff-ab5b-5b77-ba78-0f6ec5e350c4
ndf4

# ╔═╡ 896ef07a-73e2-5b73-9722-5d5de533299f
mean(ndf4.mu)

# ╔═╡ 93b16374-7c62-599b-bd75-0aa7695cab76
mean(ndf4.brain_pred)

# ╔═╡ e769a5ae-9ea3-5bf5-9c61-e0fb61b8d762
mass4

# ╔═╡ f99465e2-8bcb-53c4-8bc6-8b155bf3cd2d
mu_rvc4

# ╔═╡ daf86ad0-71be-5559-8590-f2f02add2c64
ndf4.a[1]

# ╔═╡ 4493c8ba-211f-5c3d-891d-9c9e16f965e4
ndf4.b[1, :]

# ╔═╡ 65b44d56-a3bd-5f8a-9b37-f02619a12289
mu_rvc4[1, :]

# ╔═╡ dd9a2442-4e08-5144-84e3-7659a54c1e27
ndf4.a[1] .+ dot(ndf4.b[1], mu_rvc4[1, :])

# ╔═╡ 4661d204-4d7f-5786-b3ed-9c6eee4498a8
ndf4.a[2] .+ dot(ndf4.b[2], mu_rvc4[1, :])

# ╔═╡ 7a5722b5-ad95-5a85-a5c7-3e9452409157
ndf4.a[1] .+ dot(ndf4.b[1], mu_rvc4[2, :])

# ╔═╡ aa646298-0901-5b78-b367-839c096f40b9
res4

# ╔═╡ b21d7132-0c8c-51bd-9a5e-61dc56e3b5d2
let
	f = Figure(; size=default_figure_resolution)
	r2array = Float64[]
	for k in 1:6
		lr = k > 3 ? 2 : 1
		mc = k > 3 ? k - 3 : k
		N = size(df, 1)
		mass5 = zeros(N, k)
		for j in 1:N
			mass5[j, :] = [df.mass_s[j]^i for i in 1:k]
		end
		mass_steps = LinRange(minimum(df.mass_s), maximum(df.mass_s), 100)
		l = length(mass_steps)
		mass_steps5 = zeros(l, k)
		for j in 1:l
			mass_steps5[j, :] = [mass_steps[j]^i for i in 1:k]
		end
		data = (N = N, K=k, L=l, brain = df.brain_s, mass = mass5, mass_steps=mass_steps5)
		m = polynomial_model(k)
		r = dhmc_sample(m, polynomial_transformation(k); rng = Xoshiro(770 + k))
		global ndf5 = nested_draws(posterior_df(r), m; mass_steps = mass_steps5)
		dft = DataFrame(m=df.mass_s, b = mean(ndf5.mu), u=mean(ndf5.mu) .+ std(ndf5.mu), 
			l=mean(ndf5.mu) .- std(ndf5.mu))
		dft = DataFrame(m=mass_steps, b = mean(ndf5.brain_pred), 
			u=mean(ndf5.brain_pred) .+ std(ndf5.brain_pred), 
			l=mean(ndf5.brain_pred) .- std(ndf5.brain_pred))
		sort!(dft, :m)
		
		mus = mean(ndf5.mu)
		r = mus - df.brain_s
		append!(r2array, 1 - var(r; corrected=false) / var(df.brain_s; corrected=false))
		
		ax = Axis(f[lr, mc]; xlabel="Body mass [kg]", ylabel="Brain volume [cc]", 
			title="R2 = $(round(r2array[end]; digits=2)), k=$k")
		#ylims!(-0.1, 1.4)
		Makie.scatter!(df.mass_s, df.brain_s)
		Makie.lines!(dft.m, dft.b)
		Makie.band!(dft.m, dft.l, dft.u; color=(:grey, 0.3))
		
	end
	f
end

# ╔═╡ 64571955-c334-5bd0-85e2-aa31c1c439b3
md"""
#### The Stan models with CmdStan.jl, for comparison

m7.1 - m7.6 and m7.7 (k = 1) sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 5452f47a-16b8-4a1b-b794-6ae025e01682
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ e58abc8a-9b4b-4894-bd70-274b7228efb1
if compare_stan
	using CmdStan
end

# ╔═╡ 007f3f69-b90c-5df4-b394-e463d5cb0e07
stan7_1 = "
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[1] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i];
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i];
    }
}
";

# ╔═╡ 5865acf3-9146-5546-8b63-1bdb23c7fae1
stan7_2 = "
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[2] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2;
    }
}
";

# ╔═╡ 8cea2444-62bc-5018-9c92-cd0094a66a55
stan7_3 = "
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[3] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3;
    }
}
";

# ╔═╡ 33468a4e-1cc5-53dc-af4b-7dc18d4e1338
stan7_4 = "
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[4] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 + b[4] * mass_std[i]^4;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4;
    }
}
";

# ╔═╡ a1148cff-f17a-551a-8dd4-f6c64ce6c4e1
stan7_5 = "
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[5] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5;
    }
    brain_std ~ normal( mu , exp(log_sigma) );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5;
    }
}
";

# ╔═╡ 195c90fe-26cd-556e-b96f-135692cfd00f
stan7_6 = "
data{
    int<lower=1> N;
    vector[N] brain_std;
    vector[N] mass_std;
}
parameters{
    vector[6] b;
    real a;
	real log_sigma;
}
model{
    vector[N] mu;
    b ~ normal( 0 , 10 );
    a ~ normal( 0.5 , 1 );
	log_sigma ~ normal(0, 1);
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5 + b[6] * mass_std[i]^6;
    }
    brain_std ~ normal( mu , 0.001 );
}
generated quantities{
    vector[N] mu;
    for ( i in 1:N ) {
        mu[i] = a + b[1] * mass_std[i] + b[2] * mass_std[i]^2 + b[3] * mass_std[i]^3 +
			b[4] * mass_std[i]^4 + b[5] * mass_std[i]^5+ b[6] * mass_std[i]^6;
    }
}
";

# ╔═╡ 1c8902bc-81f7-565a-a588-96298af4e54e
stan7_7 = "
data {
	int < lower = 1 > N; 			// Sample size
	int < lower = 1 > K;			// Degree of polynomial
	int < lower = 1 > L;			// Number of predicted brain values
	vector[N] brain; 				// Outcome
	matrix[N, K] mass; 				// Predictor
	matrix[L, K] mass_steps;        // Predictor steps
}
parameters {
 real a;                        // Intercept
 vector[K] b;                  // K slope(s)
 real log_sigma;    	// Error SD
}
transformed parameters {
    vector[N] mu;
	vector[L] brain_pred;
    mu = a + mass * b;
	brain_pred = a + mass_steps * b;
}
model {
  a ~ normal(0.5, 1);         	//Priors
  b ~ normal(0, 10);
  log_sigma ~ normal(0, 1);
  brain ~ normal(mu , exp(log_sigma));   // Likelihood
}
";

# ╔═╡ cb2eea56-76ac-5e4e-abed-676df4a7dc1b
if compare_stan
	stan_results = let
		data = (N = nrow(df), brain_std = df.brain_s, mass_std = df.mass_s)
		stans = [stan7_1, stan7_2, stan7_3, stan7_4, stan7_5, stan7_6]
		res = [compare_with_stan("m7.$k", stans[k], data, post7[k]) for k in 1:6]
		data7 = (N = nrow(df), K = 1, L = 5, brain = df.brain_s, mass = reshape(df.mass_s, :, 1),
			mass_steps = reshape(collect(mass_steps), :, 1))
		[res; compare_with_stan("m7.7 (k = 1)", stan7_7, data7, post7_7)]
	end
end;

# ╔═╡ 1b4bb4dd-7524-5d9d-a548-37b831412888
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ b6bac0b4-094d-592c-82a1-3b3b32330301
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation, without m7.4 and m7.5 (divergent transitions with both samplers, see the note above) and without `log_sigma` of m7.6 (not in its likelihood, poorly sampled by Stan):"

# ╔═╡ ef551b66-cef4-5531-989c-53361c060b8a
if compare_stan
	maximum(abs, filter(r -> r.model ∉ ("m7.4", "m7.5") && !(r.model == "m7.6" && r.parameters == "log_sigma"), stan_comparison).z)
end

# ╔═╡ 4aa7747a-67a6-5bfa-9e1a-6af6ddb5ec1e
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 7e241a82-de22-5e99-8348-b0202ab07624
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═fce1926c-406b-53ce-b737-ea8908be7640
# ╠═5dd5cd43-9122-5d95-b648-e171a03e3302
# ╟─dede5bf4-1d76-5e8b-b219-bdcf3c68e3e0
# ╟─1f42d28f-f2a8-587c-8a55-ff210fc62444
# ╠═b7aeaaed-e083-5389-bdac-4d3f04045427
# ╠═5a7a8618-c631-5ecb-9cfd-dd317a9beb8a
# ╟─4c5f7ccd-f612-5fb3-b723-36382fd4c90a
# ╠═50068d90-41f5-5334-9cff-527dbbbf5736
# ╟─cf9bad00-b984-534d-bbe2-ac65917108a0
# ╠═a2c23cad-cd72-5d9a-9131-d506ecdc3ceb
# ╠═cb1caf4f-99dd-5ca8-a9e6-47bb31d40a21
# ╟─36f14a1a-3a55-5549-b304-c602e09b6af6
# ╠═90441b2e-af26-55b7-bfca-dc613e3601be
# ╟─d41fa0fb-d621-55db-ad94-94a0e3ff966d
# ╠═c04f930f-893d-552f-94e1-477a101044d6
# ╠═d3b4fb54-a0fa-5093-aeed-42c32e1d4ee7
# ╠═e246bfef-b8f8-5c49-88b3-bc5aca10acf9
# ╠═95794663-a2b4-5e62-9abf-b7a5afec337c
# ╠═e2dd24ca-cbac-5b38-86a2-e600b116a6a6
# ╠═8ad7de3d-8997-51bc-b8bc-1cee9a5dd37b
# ╟─13676414-b8a1-5b81-88c6-bfc9df0e26c0
# ╠═4f5bf86d-53eb-5c1a-9ea6-45e01a9d9586
# ╠═4789f96e-27e7-555b-8b16-66bee0839985
# ╠═3d5d2488-cb50-5ccf-965c-4a8916fc0548
# ╠═e97c6984-95e6-54be-a2e1-fbbfc754486e
# ╠═b73e0cf0-ba23-58b3-b30b-9f70ede4afef
# ╠═4f6faaa1-942a-5e45-86b0-2a4fbe0c80d3
# ╟─41fcf944-194b-5369-b078-09a197bd8c91
# ╠═83d60926-5716-59c5-9ba2-9a8019d2b883
# ╟─590d1aca-108d-57b4-87e6-ef78a876d551
# ╠═f8a37995-05d4-5dae-a825-de00c9f54a81
# ╟─b978cd44-94a7-5643-95fe-d3ecf699efc3
# ╠═c8ead608-aea4-56e8-82d0-5221fff2ed28
# ╟─9e5eca2d-056d-5578-9cae-02eb55a29e4a
# ╠═8990097a-d310-58b6-8738-b362e20902df
# ╠═ae384bb4-2c22-5f62-a6f6-a145422b99e3
# ╟─b39abdd2-b23d-5078-b829-34f38a5c7d9d
# ╠═5f2c18c4-917f-5735-b7f4-e35115bc25d8
# ╠═32b7bf05-175a-5c9a-bdc7-6d5e8b13ed49
# ╠═1e9980d5-19aa-56d8-9fe7-459f825e7abd
# ╠═a636b534-890e-5961-91b5-5e15b15c2634
# ╠═e8d459ce-b0d5-5ac5-af43-17127f96e49f
# ╠═e33971c6-0dcf-54da-9eed-1d5479ece8d1
# ╠═9c074a7e-8337-5d00-a844-5f100188a8a2
# ╠═8e4f8b3e-69b2-5391-823a-9df883451ee8
# ╠═b8554f5f-456b-5da7-975d-92ada0c542e9
# ╟─c684c528-8c8d-515c-b9f8-3aa4962e0e24
# ╠═f8ec929a-3553-5a27-9e2d-e18e6fa5b7e0
# ╠═b1bc5824-37f5-5ae9-8ff1-a0e4a810e636
# ╠═45d421ff-ab5b-5b77-ba78-0f6ec5e350c4
# ╠═896ef07a-73e2-5b73-9722-5d5de533299f
# ╠═93b16374-7c62-599b-bd75-0aa7695cab76
# ╠═e769a5ae-9ea3-5bf5-9c61-e0fb61b8d762
# ╠═f99465e2-8bcb-53c4-8bc6-8b155bf3cd2d
# ╠═daf86ad0-71be-5559-8590-f2f02add2c64
# ╠═4493c8ba-211f-5c3d-891d-9c9e16f965e4
# ╠═65b44d56-a3bd-5f8a-9b37-f02619a12289
# ╠═dd9a2442-4e08-5144-84e3-7659a54c1e27
# ╠═4661d204-4d7f-5786-b3ed-9c6eee4498a8
# ╠═7a5722b5-ad95-5a85-a5c7-3e9452409157
# ╠═aa646298-0901-5b78-b367-839c096f40b9
# ╠═b21d7132-0c8c-51bd-9a5e-61dc56e3b5d2
# ╟─64571955-c334-5bd0-85e2-aa31c1c439b3
# ╠═5452f47a-16b8-4a1b-b794-6ae025e01682
# ╠═e58abc8a-9b4b-4894-bd70-274b7228efb1
# ╠═007f3f69-b90c-5df4-b394-e463d5cb0e07
# ╠═5865acf3-9146-5546-8b63-1bdb23c7fae1
# ╠═8cea2444-62bc-5018-9c92-cd0094a66a55
# ╠═33468a4e-1cc5-53dc-af4b-7dc18d4e1338
# ╠═a1148cff-f17a-551a-8dd4-f6c64ce6c4e1
# ╠═195c90fe-26cd-556e-b96f-135692cfd00f
# ╠═1c8902bc-81f7-565a-a588-96298af4e54e
# ╠═cb2eea56-76ac-5e4e-abed-676df4a7dc1b
# ╠═1b4bb4dd-7524-5d9d-a548-37b831412888
# ╟─b6bac0b4-094d-592c-82a1-3b3b32330301
# ╠═ef551b66-cef4-5531-989c-53361c060b8a
# ╟─4aa7747a-67a6-5bfa-9e1a-6af6ddb5ec1e
# ╠═7e241a82-de22-5e99-8348-b0202ab07624
