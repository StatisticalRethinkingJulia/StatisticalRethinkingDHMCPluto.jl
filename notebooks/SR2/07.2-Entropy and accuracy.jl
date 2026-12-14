### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 0f67158b-ffbe-5a9b-b1a5-d368b40efddc
md" ## 7.2 - Entropy and accuracy (DynamicHMC)."

# ╔═╡ 367d9625-6693-51f8-8c65-61eb050f9aa5
md" ##### Set page layout for notebook."

# ╔═╡ 7508d388-5922-5126-bf16-cdbcac89ef29
using Pkg

# ╔═╡ c395d446-b8f1-537f-870b-ceb263fd21f0
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ cbf824d9-ca13-5724-8618-7c1a751bf5ea
begin
	# Graphics related
	using CairoMakie

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 766edd80-d2c5-528b-8415-39edd28bd652
notebook_layout()

# ╔═╡ 51bf64b5-af82-5634-960e-744283b9a004
md" ### Julia code snippet 7.12"

# ╔═╡ a44cede9-64aa-5782-a438-902d17bb9a93
begin
	p = [0.3, 0.7]
	q = [0.25, 0.75]
	earth = [0.7, 0.3]
	mars = [0.01, 0.99]
end;

# ╔═╡ 4690a424-1a0a-5199-8db8-84e27b25f4be
begin
	# Entropy
	H(p) = - sum(p .* log.(p))

	# Cross entropy
	H(p, q) = - sum(p .* log.(q))
end

# ╔═╡ d9ce4cb9-12c7-53c2-bbbd-a9838784c9ab
H(p)

# ╔═╡ 5e97073b-0c20-59f6-b854-c2ec7e768e46
H([0.01, 0.99])

# ╔═╡ ce713ac8-a329-52f6-9f0d-b3e06e7d18df
H([0.7, 0.15, 0.15])

# ╔═╡ 16ef1850-1a8d-5800-a8c4-36ce86c00ab6
H(p, q)

# ╔═╡ e1ec9761-c96b-5c35-8b02-ee5f151549be
md" ##### Kullback-Leibler divergence."

# ╔═╡ 6d2e2ac4-d953-5408-a2c6-66b67a078815
D(p, q) = sum(p .* log.(p ./ q))

# ╔═╡ dd987e65-c7e2-5a3f-8a04-a6243bd77aa8
D(p, q)

# ╔═╡ 0cf4deb4-55ab-5f59-b00e-b08f3026fadd
begin
	qrange = 0.001:0.01:1.0
	res = Float64[]
	for qstep in qrange
		qs = [qstep, 1-qstep]
		append!(res, [D(p, qs)])
	end
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="q[1]", ylabel="Divergence q from p")
	scatter!(qrange, res)
	vlines!([0.3]; color=:darkred, linestyle=:dash)
	f
end

# ╔═╡ b5079345-79bb-5238-ac79-3deac7db9ddf
D(p, q)

# ╔═╡ c64e5663-1bb8-5f36-a52d-f839202eeb95
H(p, q) - H(p)

# ╔═╡ 488ba83a-6c0d-5dfb-976a-5b2cadbc5dd1
md" ##### Divergence from earth -> mars."

# ╔═╡ b0ac8c33-6c55-5362-8123-210206efb4b7
md"
!!! note
    `D(p, q)` is the divergence of `q` from the target `p`. Using Earth (`q`) to predict Mars (`p`) gives `D(mars, earth)` = 1.14, as in the book.
"

# ╔═╡ 0306253f-401f-5ce7-bc4a-be16bc7a7394
D(mars, earth)

# ╔═╡ dbe6ae11-023f-5dcb-9dd6-c4882d15add1
md" ##### Divergence from mars -> earth."

# ╔═╡ 881043b9-8f2a-5935-9d2d-9f2fc6942342
D(earth, mars)

# ╔═╡ 8ca6dd12-ece7-51bf-a1a4-2abebabcff54
md" #### Julia code snippet 7.01"

# ╔═╡ 3b442f61-966b-54c1-aed7-9f48878c7eb3
begin
	sppnames = [:afarensis, :africanus, :habilis, :boisei, :rudolfensis, :ergaster, :sapiens]
	brainvol = [438, 452, 612, 521, 752, 871, 1350]
	masskg = [37, 35.5, 34.5, 41.5, 55.5, 61, 53.5]
	df = DataFrame(species = sppnames, brain = brainvol, mass = masskg)
	df[!, :brain_s] = df.brain / maximum(df.brain) 
	scale_df_cols!(df, :mass)
	df
end

# ╔═╡ 8a97c9c5-56c7-500e-978c-6bb18927bfba
md" #### Julia code snippet 7.02"

# ╔═╡ 8acd0327-fac4-5203-a3ce-e5f93d0a075b
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="body mass [kg]", ylabel="brain vol [cc]")
	scatter!(df.mass, df.brain)
	
	for (ind, species) in enumerate(df.species)
		yadj =8
		if species == :afarensis
			yadj = -38
		end
		text!(String(df[ind, :species]); position=(df[ind, :mass] - 0.9, df[ind, :brain] + yadj))
	end
	f
end

# ╔═╡ e0cb788b-36bf-5af2-a4c5-bce59a7bd1bf
md"""
m7.1 - m7.5: the polynomials of 07.1, with `log_lik` in `generated quantities`. The DynamicHMC model is `Polynomial`, with `loglik_matrix` for the pointwise log likelihood.

The Stan model `stan7_2` of the CmdStan notebook:

```stan
data {
	 int < lower = 1 > N; 			// Sample size
	 int < lower = 1 > K;			// Degree of polynomial
	 vector[N] brain; 				// Outcome
	 matrix[N, K] mass; 			// Predictor
}

parameters {
	real a;                        // Intercept
	vector[K] b;                  // K slope(s)
	real log_sigma;
}

transformed parameters {
    vector[N] mu;
    mu = a + mass * b;
}

model {
	a ~ normal(0.5, 1);        
	b ~ normal(0, 10);
	log_sigma ~ normal(0, 1);
	brain ~ normal(mu , exp(log_sigma));
}
generated quantities {
	vector[N] log_lik;
	real sigma = exp(log_sigma);
	for (i in 1:N)
		log_lik[i] = normal_lpdf(brain[i] | mu[i], sigma);
}
```
"""

# ╔═╡ 93cde4c7-d8b4-5d7a-81e3-693dbd9ab05e
begin
	struct Polynomial
		brain::Vector{Float64}
		mass::Matrix{Float64}             # N × K: mass, mass^2, ..., mass^K
		sigma::Union{Nothing, Float64}    # a fixed sigma (m7.6), or nothing: parameter log_sigma
	end
	Polynomial(brain, mass::Matrix; sigma = nothing) = Polynomial(brain, mass, sigma)

	function (m::Polynomial)(θ)
		(; a, b) = θ
		mu = a .+ m.mass * b
		lp = logpdf(Normal(0.5, 1), a) + sum(bi -> logpdf(Normal(0, 10), bi), b)
		if isnothing(m.sigma)
			lp += logpdf(Normal(0, 1), θ.log_sigma)
			sigma = exp(θ.log_sigma)
		else
			sigma = m.sigma
		end
		lp + sum(logpdf(Normal(mu[i], sigma), m.brain[i]) for i in eachindex(m.brain))
	end

	function polynomial_transformation(m::Polynomial)
		K = size(m.mass, 2)
		isnothing(m.sigma) ? as((a = asℝ, b = as(Vector, K), log_sigma = asℝ)) :
			as((a = asℝ, b = as(Vector, K)))
	end

	# Stan's `generated quantities` log_lik: draws × observations
	function loglik_matrix(m::Polynomial, post::DataFrame)
		K = size(m.mass, 2)
		b = Matrix(post[:, ["b.$i" for i in 1:K]])
		mu = post.a .+ b * m.mass'
		sigma = isnothing(m.sigma) ? exp.(post.log_sigma) : fill(m.sigma, nrow(post))
		logpdf.(Normal.(mu, sigma), m.brain')
	end
end;

# ╔═╡ 027e8bba-fca0-5034-88dd-5668db1ea951
sig6 = 0.001

# ╔═╡ f1721b63-e6a0-52bd-bf4b-61b30cfb49ac
md"""
m7.6: sigma fixed at `sig6` = 0.001, so no `log_sigma` parameter. In DynamicHMC: `Polynomial(brain, mass; sigma = sig6)`.

The Stan model `stan7_6` of the CmdStan notebook:

```stan
data {
	 int < lower = 1 > N; 			// Sample size
	 int < lower = 1 > K;			// Degree of polynomial
	 vector[N] brain; 				// Outcome
	 matrix[N, K] mass; 			// Predictor
}

parameters {
	real a;                        // Intercept
	vector[K] b;                  // K slope(s)
}

transformed parameters {
    vector[N] mu;
    mu = a + mass * b;
}

model {
	a ~ normal(0.5, 1);        
	b ~ normal(0, 10);
	brain ~ normal(mu , 0.001);
}
generated quantities {
	vector[N] log_lik;
	real sigma;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(brain[i] | mu[i], 0.001);
	sigma = 0.001;
}
```
"""

# ╔═╡ 7b1dcccf-913b-5cf4-a79b-77eae699c6ba
begin
	loo = Vector{Float64}(undef, 6)
	loos = Vector{Vector{Float64}}(undef, 6)
	pk = Vector{Vector{Float64}}(undef, 6)
	deviance = Vector{Float64}(undef, 6)
end;

# ╔═╡ 1b30616b-a9d5-5c59-9f32-d48cee9fa65e
md" #### Julia code snippets 7.13 - 7.15"

# ╔═╡ 960887d3-e434-5837-b537-d309fc45133d
md" The log pointwise predictive density (lppd) of the brain volume models m7.1 - m7.6."

# ╔═╡ 2c8dd238-d601-572a-b1fd-9bafc4c4c921
let
	global lppd_res = Matrix{Float64}(undef, 6, 7)

	for K in 1:6
		mass = create_observation_matrix(df.mass_s, K)

		# As the book, use the quadratic approximation of each model (`dhmc_quap`)
		if K < 6
			m = Polynomial(df.brain_s, mass)
			init = (a = 0.5, b = zeros(K), log_sigma = 0.0)
		else
			m = Polynomial(df.brain_s, mass; sigma = sig6)
			init = (a = 0.5, b = zeros(K))
		end
		q7_2 = dhmc_quap(m, polynomial_transformation(m); init)
		global post7_2_df = posterior_df(q7_2; rng = Xoshiro(K))

		global log_lik = loglik_matrix(m, post7_2_df)
		lppd_res[K, :] = lppd(log_lik)
		loo[K], loos[K], pk[K] = psisloo(log_lik)
		deviance[K] = -2sum(lppd(log_lik))
	end
	deviance
end

# ╔═╡ 7e941d3f-5be3-5542-aeb8-c0590ce26ec6
-deviance/2

# ╔═╡ f39177a1-2971-5a83-9a83-625a9ca73bbe
sum(lppd_res', dims=1)

# ╔═╡ 6a3484cc-f303-5bde-a26c-c0a7aa82d0da
lppd_res[1, :]

# ╔═╡ c8b52e49-ef51-53cd-a86c-2b5e04b22f5b
md"
!!! note

	Take a look at these runs using `psisloo()` from StatisticalRethinkingDHMCPlutoSupport, which uses PSIS.jl. This is explained later in chapter 7.
"

# ╔═╡ 110961c5-b9d5-5d3d-bd79-f46a429d0f3b
loo

# ╔═╡ c20aac04-33ef-59ef-961f-56bdac082a2d
sum.(loos)

# ╔═╡ 4b8d0a5c-b33b-5f20-bb3b-3cc43076b4fa
pk_qualify(pk[1])

# ╔═╡ 492128f7-3dfa-52ca-a133-01b33227d947
let
	f = Figure(; size=default_figure_resolution)
	r = 1
	c = 1
	for i in 1:6
		if i > 3
			r = 2
			c = i - 3
		else
			r = 1
			c = i
		end
		ax = Axis(f[r, c]; title="PSIS diagnostic plot for K = $i", xlabel="Observed datapoint", ylabel="pareto shape k")
		ylims!(0, 1.2)
		scatter!(pk[i])
		hlines!([0.5, 0.7, 1]; color=[:red, :green, :purple])
	end
	f
end

# ╔═╡ afeb2e9b-bdd0-5329-996d-95ff8a7701e4
md"""
The Stan model `stan7_9` of the CmdStan notebook:

```stan
data {
    int<lower=1> K;
    int<lower=0> N;
    matrix[N, K] x;
    vector[N] y;
}
parameters {
    real a;
    vector[K] b;
    real<lower=0> sigma;
}
transformed parameters {
    vector[N] mu;
    mu = a + x * b;
}
model {
	a ~ normal(0, 100);
	b ~ normal(0, 10);
	sigma ~ exponential(1);
    y ~ normal(mu, sigma);          // observed model
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
}
```
"""

# ╔═╡ 8cfa3c26-e514-56ea-90ae-a0506fd60b0b
begin
	struct M7_9
		y::Vector{Float64}
		x::Matrix{Float64}    # N × K
	end

	function (m::M7_9)(θ)
		(; a, b, sigma) = θ
		mu = a .+ m.x * b
		logpdf(Normal(0, 100), a) + sum(bi -> logpdf(Normal(0, 10), bi), b) +
			logpdf(Exponential(1), sigma) + sum(logpdf.(Normal.(mu, sigma), m.y))
	end

	t7_9(K) = as((a = asℝ, b = as(Vector, K), sigma = asℝ₊))
end;

# ╔═╡ c2aabf1d-b454-57ba-a975-a8847aadfe48
begin
	Ns = [20, 100] 				# Number of observations
	rho = [0.15, -0.4]			# Correlations of y with x1 and x2
	kseq = 1:5 					# Number of parameters (the intercept and k - 1 slopes), as R's `k`
	L = 1000 					# Number of simulations (the book uses 10,000)
	K = 5 						# Number of slopes in the WAIC and PSIS comparison below
end;

# ╔═╡ eeda15bb-2960-5e5f-be1d-a2e309edd274
md"
!!! note
	1,000 simulations for each N and k (10,000 quadratic approximations in all) take less than a minute with `dhmc_quap`; with CmdStan.jl's `quap` (the CmdStan notebook) about 2 minutes. The book uses 10,000.
"

# ╔═╡ d720299d-1327-58d9-9ad9-1ec69d989444
md" #### Julia code snippets 7.16 - 7.18"

# ╔═╡ 461df3cc-f727-5113-b598-e88eec50ee95
md"""
The model of R's `sim_train_test`: sigma is fixed at 1, `a` has a flat prior and the k - 1 slopes `normal(0, 100)`. It is fitted with the quadratic approximation, as in R.

The Stan model `stan7_16` of the CmdStan notebook:

```stan
data {
	int<lower=0> K;          // number of slopes, k - 1
	int<lower=1> N;
	matrix[N, K] x;
	vector[N] y;
}
parameters {
	real a;
	vector[K] b;
}
model {
	b ~ normal(0, 100);
	y ~ normal(a + x * b, 1);
}
```
"""

# ╔═╡ a69bd970-accf-526d-bc5f-2690b285ba9b
begin
	struct M7_16
		y::Vector{Float64}
		x::Matrix{Float64}    # N × (k - 1)
	end

	# `a` has a flat prior; sigma is fixed at 1
	function (m::M7_16)(θ)
		(; a, b) = θ
		lp = sum(bi -> logpdf(Normal(0, 100), bi), b; init = 0.0)
		lp + sum(logpdf.(Normal.(a .+ m.x * b, 1), m.y))
	end

	t7_16(k) = as((a = asℝ, b = as(Vector, k - 1)))
end;

# ╔═╡ 6b6757cd-3deb-5d8a-836e-d5f016272220
# Same simulation as `sim_train_test` in StatisticalRethinkingDHMCPlutoSupport, but it also
# returns the outcomes of the test set: (y_train, x_train, y_test, x_test).
function sim_train_test_split(; N=20, K=5, rho=[0.15, -0.4])
    n_dim = max(1 + length(rho), K + 1)
    Rho = zeros(n_dim, n_dim)
    for i in 1:n_dim
        Rho[i, i] = 1.0
    end
    for i in eachindex(rho)
        Rho[i+1, 1] = Rho[1, i+1] = rho[i]
    end
    train = Matrix(rand(MvNormal(zeros(n_dim), Rho), N)')
    test = Matrix(rand(MvNormal(zeros(n_dim), Rho), N)')
    (train[:, 1], train[:, 2:K+1], test[:, 1], test[:, 2:K+1])
end

# ╔═╡ 80fceabc-99c7-5878-9dfe-5463797a09af
# As R's `sim_train_test(N = N, k = k)`: the deviance of the quap fit in the training and the test sample.
function sim_train_test_dev(; N = 20, k = 3, rho = [0.15, -0.4])
	y, x_train, y_test, x_test = sim_train_test_split(; N, K = max(k - 1, 2), rho)
	q = dhmc_quap(M7_16(y, x_train[:, 1:k-1]), t7_16(k))
	post = posterior_df(q; draws = 1000)
	b = k > 1 ? Matrix(post[:, ["b.$i" for i in 1:k-1]]) : zeros(nrow(post), 0)
	dev(x, y) = -2sum(lppd(logpdf.(Normal.(post.a .+ b * x[:, 1:k-1]', 1), y')))
	(dev(x_train, y), dev(x_test, y_test))
end

# ╔═╡ 3bf984c3-2be3-5535-9021-2625fc1f6502
# R: dev <- sapply(kseq, function(k) { r <- mcreplicate(1e4, sim_train_test(N = N, k = k), mc.cores = 4);
#        c(mean(r[1, ]), mean(r[2, ]), sd(r[1, ]), sd(r[2, ])) })
dev7_16 = map(Ns) do N
	reduce(hcat, map(kseq) do k
		r = [sim_train_test_dev(; N, k, rho) for _ in 1:L]
		[mean(first.(r)), mean(last.(r)), std(first.(r)), std(last.(r))]
	end)
end;

# ╔═╡ a24c3d1c-974b-5715-9887-c574e5079f9b
# Figure 7.6: in sample (blue) and out of sample (open), with +- 1 standard deviation
let
	f = Figure(; size=default_figure_resolution)
	for (i, N) in enumerate(Ns)
		dev = dev7_16[i]
		ax = Axis(f[1, i]; title="N = $N", xlabel="number of parameters", ylabel="deviance")
		scatter!(ax, kseq, dev[1, :]; color=:darkblue, label="in sample")
		rangebars!(ax, kseq, dev[1, :] .- dev[3, :], dev[1, :] .+ dev[3, :]; color=:darkblue)
		scatter!(ax, kseq .+ 0.1, dev[2, :]; color=:white, strokecolor=:black, strokewidth=1,
			label="out of sample")
		rangebars!(ax, kseq .+ 0.1, dev[2, :] .- dev[4, :], dev[2, :] .+ dev[4, :]; color=:black)
		axislegend(ax; position=:rt)
	end
	f
end

# ╔═╡ e832f417-1a57-5f92-aefc-efde541bbb61
# Rows: mean in sample, mean out of sample, sd in sample, sd out of sample (as R's `dev`)
dev7_16

# ╔═╡ bef28a2f-6e30-57e1-b301-229ec04acb11
md"
!!! note
	Compare waic and psis estimates to in-sample estimate
"

# ╔═╡ 2967b418-68b7-5243-8180-ceff16c8c71f
begin
	devs = Vector{Float64}(undef, 2)
	y, x_train, y_test, x_test = sim_train_test_split(; N=20, K=5, rho)
	data = (N = size(x_train, 1), K = size(x_train, 2), y = y, x = x_train)
	m7_9 = M7_9(y, x_train)
	r7_9 = dhmc_sample(m7_9, t7_9(data.K); rng = Xoshiro(79))
	begin

		# use `logprob()` from StatisticalRethinkingDHMCPlutoSupport

		post7_9_df = posterior_df(r7_9)
		lp_train = logprob(post7_9_df, x_train, y, data.K)
		devs[1] = -2sum(lppd(lp_train))
		lp_test = logprob(post7_9_df, x_test, y_test, data.K)
		devs[2] = -2sum(lppd(lp_test))
	end
end;

# ╔═╡ cbec097a-bb9a-52ec-aae0-d5cc99889272
devs

# ╔═╡ 531cff2b-f40f-5ffd-ba1a-f43c9365c308
begin
	# Stan's `generated quantities` log_lik: draws × N
	ll = pointwise_loglik(θ -> logpdf.(Normal.(θ.a .+ m7_9.x * θ.b, θ.sigma), m7_9.y), r7_9)
	waic(ll)
end

# ╔═╡ 5375ed5e-1010-56f8-9e83-06d4cc580517
begin
	loo7_9, loos7_9, pk7_9 = psisloo(ll)
	-2loo7_9
end

# ╔═╡ b120dc56-bf39-5e67-8b04-8e1220fb269c
# In-sample deviance from the pointwise log likelihood (Stan: `log_lik` in `generated quantities`),
# the same as `devs[1]`
-2sum(lppd(ll))

# ╔═╡ af27d7d8-fd9f-5ff1-a5d5-6fd160aa34bc
md"""
#### The Stan models with CmdStan.jl, for comparison

m7.9 sampled with Stan against the DynamicHMC draws, and the lppd of m7.1 - m7.6 from CmdStan.jl's `quap` against `dhmc_quap`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ fd45974f-e490-52f5-9330-5b74b2b047fe
stan7_2 = "
data {
	 int < lower = 1 > N; 			// Sample size
	 int < lower = 1 > K;			// Degree of polynomial
	 vector[N] brain; 				// Outcome
	 matrix[N, K] mass; 			// Predictor
}

parameters {
	real a;                        // Intercept
	vector[K] b;                  // K slope(s)
	real log_sigma;
}

transformed parameters {
    vector[N] mu;
    mu = a + mass * b;
}

model {
	a ~ normal(0.5, 1);        
	b ~ normal(0, 10);
	log_sigma ~ normal(0, 1);
	brain ~ normal(mu , exp(log_sigma));
}
generated quantities {
	vector[N] log_lik;
	real sigma = exp(log_sigma);
	for (i in 1:N)
		log_lik[i] = normal_lpdf(brain[i] | mu[i], sigma);
}
";

# ╔═╡ a26f8069-32b9-5fd8-b60f-bfdd9297c83a
stan7_6 = "
data {
	 int < lower = 1 > N; 			// Sample size
	 int < lower = 1 > K;			// Degree of polynomial
	 vector[N] brain; 				// Outcome
	 matrix[N, K] mass; 			// Predictor
}

parameters {
	real a;                        // Intercept
	vector[K] b;                  // K slope(s)
}

transformed parameters {
    vector[N] mu;
    mu = a + mass * b;
}

model {
	a ~ normal(0.5, 1);        
	b ~ normal(0, 10);
	brain ~ normal(mu , $(sig6));
}
generated quantities {
	vector[N] log_lik;
	real sigma;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(brain[i] | mu[i], $(sig6));
	sigma = $(sig6);
}
";

# ╔═╡ cc459638-8844-5e86-8001-6ec52c9e0d71
stan7_9 = "
data {
    int<lower=1> K;
    int<lower=0> N;
    matrix[N, K] x;
    vector[N] y;
}
parameters {
    real a;
    vector[K] b;
    real<lower=0> sigma;
}
transformed parameters {
    vector[N] mu;
    mu = a + x * b;
}
model {
	a ~ normal(0, 100);
	b ~ normal(0, 10);
	sigma ~ exponential(1);
    y ~ normal(mu, sigma);          // observed model
}
generated quantities {
	vector[N] log_lik;
	for (i in 1:N)
		log_lik[i] = normal_lpdf(y[i] | mu[i], sigma);
}
";

# ╔═╡ cf33fcec-ce80-4c53-ad1c-f6b4459f6e3a
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ df136cee-ffc1-4ba4-ae77-d938e8b65a0e
if compare_stan
	using CmdStan
end

# ╔═╡ 85eda341-a759-573f-891f-5f7bc507315d
if compare_stan
	res7_9 = compare_with_stan("m7.9", stan7_9, data, post7_9_df)
end;

# ╔═╡ e23bfd9a-8a3b-5a8c-a150-c5e0a68be500
if compare_stan
	stan_comparison = res7_9.comparison
end

# ╔═╡ 38d05643-c985-5d82-8a3b-09ab316f400b
md" The largest difference between the DynamicHMC and the Stan posterior means of m7.9, in units of their standard deviation:"

# ╔═╡ 6f9ee8a1-1842-57d4-9adc-bc7f21c4e228
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ 376348ef-f56c-5d38-a5fa-966f567d8e4b
if compare_stan
	lppd_comparison = map(1:6) do K
		mass = create_observation_matrix(df.mass_s, K)
		data = (N = nrow(df), K, brain = df.brain_s, mass)
		sm = K < 6 ? StanModel("m7_2s", stan7_2) : StanModel("m7_6s", stan7_6)
		init = K < 6 ? (a = 0.5, b = zeros(K), log_sigma = 0.0) : (a = 0.5, b = zeros(K))
		q = quap(sm; data, init, seed = 1)
		(model = "m7.$K", lppd_dhmc_quap = sum(lppd_res[K, :]), lppd_stan_quap = sum(lppd(loglik(q))))
	end |> DataFrame
end

# ╔═╡ aa414cab-5f78-5038-9572-48f50a46b8ee
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 89626151-ba20-5068-88e0-b037281afc04
if compare_stan
	stan_timing = DataFrame([res7_9.timing])
end

# ╔═╡ Cell order:
# ╟─0f67158b-ffbe-5a9b-b1a5-d368b40efddc
# ╟─367d9625-6693-51f8-8c65-61eb050f9aa5
# ╠═7508d388-5922-5126-bf16-cdbcac89ef29
# ╠═c395d446-b8f1-537f-870b-ceb263fd21f0
# ╠═cbf824d9-ca13-5724-8618-7c1a751bf5ea
# ╠═766edd80-d2c5-528b-8415-39edd28bd652
# ╟─51bf64b5-af82-5634-960e-744283b9a004
# ╠═a44cede9-64aa-5782-a438-902d17bb9a93
# ╠═4690a424-1a0a-5199-8db8-84e27b25f4be
# ╠═d9ce4cb9-12c7-53c2-bbbd-a9838784c9ab
# ╠═5e97073b-0c20-59f6-b854-c2ec7e768e46
# ╠═ce713ac8-a329-52f6-9f0d-b3e06e7d18df
# ╠═16ef1850-1a8d-5800-a8c4-36ce86c00ab6
# ╠═e1ec9761-c96b-5c35-8b02-ee5f151549be
# ╠═6d2e2ac4-d953-5408-a2c6-66b67a078815
# ╟─dd987e65-c7e2-5a3f-8a04-a6243bd77aa8
# ╠═0cf4deb4-55ab-5f59-b00e-b08f3026fadd
# ╠═b5079345-79bb-5238-ac79-3deac7db9ddf
# ╠═c64e5663-1bb8-5f36-a52d-f839202eeb95
# ╟─488ba83a-6c0d-5dfb-976a-5b2cadbc5dd1
# ╟─b0ac8c33-6c55-5362-8123-210206efb4b7
# ╠═0306253f-401f-5ce7-bc4a-be16bc7a7394
# ╟─dbe6ae11-023f-5dcb-9dd6-c4882d15add1
# ╠═881043b9-8f2a-5935-9d2d-9f2fc6942342
# ╟─8ca6dd12-ece7-51bf-a1a4-2abebabcff54
# ╠═3b442f61-966b-54c1-aed7-9f48878c7eb3
# ╟─8a97c9c5-56c7-500e-978c-6bb18927bfba
# ╠═8acd0327-fac4-5203-a3ce-e5f93d0a075b
# ╟─e0cb788b-36bf-5af2-a4c5-bce59a7bd1bf
# ╠═93cde4c7-d8b4-5d7a-81e3-693dbd9ab05e
# ╠═027e8bba-fca0-5034-88dd-5668db1ea951
# ╟─f1721b63-e6a0-52bd-bf4b-61b30cfb49ac
# ╠═7b1dcccf-913b-5cf4-a79b-77eae699c6ba
# ╟─1b30616b-a9d5-5c59-9f32-d48cee9fa65e
# ╟─960887d3-e434-5837-b537-d309fc45133d
# ╠═2c8dd238-d601-572a-b1fd-9bafc4c4c921
# ╠═7e941d3f-5be3-5542-aeb8-c0590ce26ec6
# ╠═f39177a1-2971-5a83-9a83-625a9ca73bbe
# ╠═6a3484cc-f303-5bde-a26c-c0a7aa82d0da
# ╟─c8b52e49-ef51-53cd-a86c-2b5e04b22f5b
# ╠═110961c5-b9d5-5d3d-bd79-f46a429d0f3b
# ╠═c20aac04-33ef-59ef-961f-56bdac082a2d
# ╠═4b8d0a5c-b33b-5f20-bb3b-3cc43076b4fa
# ╠═492128f7-3dfa-52ca-a133-01b33227d947
# ╟─afeb2e9b-bdd0-5329-996d-95ff8a7701e4
# ╠═8cfa3c26-e514-56ea-90ae-a0506fd60b0b
# ╠═c2aabf1d-b454-57ba-a975-a8847aadfe48
# ╟─eeda15bb-2960-5e5f-be1d-a2e309edd274
# ╟─d720299d-1327-58d9-9ad9-1ec69d989444
# ╟─461df3cc-f727-5113-b598-e88eec50ee95
# ╠═a69bd970-accf-526d-bc5f-2690b285ba9b
# ╠═6b6757cd-3deb-5d8a-836e-d5f016272220
# ╠═80fceabc-99c7-5878-9dfe-5463797a09af
# ╠═3bf984c3-2be3-5535-9021-2625fc1f6502
# ╠═a24c3d1c-974b-5715-9887-c574e5079f9b
# ╠═e832f417-1a57-5f92-aefc-efde541bbb61
# ╠═bef28a2f-6e30-57e1-b301-229ec04acb11
# ╠═2967b418-68b7-5243-8180-ceff16c8c71f
# ╠═cbec097a-bb9a-52ec-aae0-d5cc99889272
# ╠═531cff2b-f40f-5ffd-ba1a-f43c9365c308
# ╠═5375ed5e-1010-56f8-9e83-06d4cc580517
# ╠═b120dc56-bf39-5e67-8b04-8e1220fb269c
# ╟─af27d7d8-fd9f-5ff1-a5d5-6fd160aa34bc
# ╠═cf33fcec-ce80-4c53-ad1c-f6b4459f6e3a
# ╠═df136cee-ffc1-4ba4-ae77-d938e8b65a0e
# ╠═fd45974f-e490-52f5-9330-5b74b2b047fe
# ╠═a26f8069-32b9-5fd8-b60f-bfdd9297c83a
# ╠═cc459638-8844-5e86-8001-6ec52c9e0d71
# ╠═85eda341-a759-573f-891f-5f7bc507315d
# ╠═e23bfd9a-8a3b-5a8c-a150-c5e0a68be500
# ╟─38d05643-c985-5d82-8a3b-09ab316f400b
# ╠═6f9ee8a1-1842-57d4-9adc-bc7f21c4e228
# ╠═376348ef-f56c-5d38-a5fa-966f567d8e4b
# ╟─aa414cab-5f78-5038-9572-48f50a46b8ee
# ╠═89626151-ba20-5068-88e0-b037281afc04
