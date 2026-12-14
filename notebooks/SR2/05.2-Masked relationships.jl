### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ a26f8e08-239a-4db8-a6b3-cc943ca524ca
using Pkg

# ╔═╡ 85e980c6-9e79-416b-94cc-2dd3ce5fe7b9
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 314962c4-b709-4ead-986f-8f44d57ec0ec
begin
	# Notebook specific
	using GLM

	# Graphics related
	using CairoMakie
	using LaTeXStrings

	# Graphs related
	using GraphViz

	# Causal inference support
	using CausalInference

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 8a0a9b30-4e5d-4542-aa5b-99ee66d84fc5
md" ## 5.2 - Masked relationships (DynamicHMC)."

# ╔═╡ 5e398f26-2631-4943-97b3-6255a75a8f75
md" ##### Set page layout for notebook."

# ╔═╡ 434fdd9b-5515-499f-b526-b8701a1ab6b3
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 3500px;
    	padding-left: max(80px, 0%);
    	padding-right: max(200px, 35%);
	}
</style>
"""

# ╔═╡ d028dee3-d054-47b9-b612-9d1811270bcf
md" #### Julia code snippets 5.28 - 5.29 and 5.32"

# ╔═╡ aac4bcec-9af9-4456-a8c3-c99a600b333f
begin
	df = CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';')
	df.lmass = log.(df.mass)
	df.neocortex_perc = [x == "NA" ? missing : parse(Float64, x) for x in df.neocortex_perc]

	# As the book (5.29): standardize over all 29 rows, skipping the missing values
	for var in [:kcal_per_g, :neocortex_perc, :lmass]
		x = skipmissing(df[!, var])
		df[!, Symbol(var, "_s")] = (df[!, var] .- mean(x)) ./ std(x)
	end

	# Then keep the 17 complete cases (5.32)
	df = disallowmissing!(dropmissing(df, :neocortex_perc))
end;

# ╔═╡ 4fb7928a-1c50-4f62-a65e-e98d83607126
md" #### Julia code snippet 5.31"

# ╔═╡ 468cdf1f-610c-4240-9797-197de4743839
md" The raw `neocortex_perc` column has missing values (`NA`). As in the book, the cell above standardizes each variable over all 29 rows and then keeps only the 17 complete cases (snippet 5.32), so the standardized columns of `df` don't have mean 0."

# ╔═╡ b5d10f58-f994-4e28-aa3b-532672e44087
CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';').neocortex_perc

# ╔═╡ 881dc248-0ad7-47bb-8420-fa0b4e7ee69f
md" #### Julia code snippets 5.30 and 5.33"

# ╔═╡ 4fe7f2db-1fd5-479b-893e-09f6549555de
md" The draft model m5.5_draft, fitted to the complete cases."

# ╔═╡ d04ef9f9-050f-4cff-9a0a-2ef098c9423c
md"""
##### The DynamicHMC models

Except m5.7_A, the Stan models of this notebook are Gaussian regressions of the form introduced in the 05.1 notebook, so they use `Regression` from the support package: `Regression(y, (bN = NC,), a_sd, b_sd)` is the model with outcome `y`, intercept `a ~ Normal(0, a_sd)`, slope `bN ~ Normal(0, b_sd)` on predictor `NC`, and `sigma ~ Exponential(1)`. `transformation(m)` gives its transformation.
"""

# ╔═╡ 93b5db2b-b71f-4674-94bb-08f07139b1b4
md"""
The Stan model `stan_5_5_draft` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
}
parameters {
 real a; // Intercept
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 1);           //Priors
  bN ~ normal(0, 1);
  sigma ~ exponential(1);
  mu = a + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 74ba2fe5-9892-4ca4-8fc0-339d8232b8ed
begin
	m5_5_draft = Regression(df.kcal_per_g_s, (bN = df.neocortex_perc_s,), 1.0, 1.0)
	r5_5_draft = dhmc_sample(m5_5_draft, transformation(m5_5_draft); rng = Xoshiro(550))
	dhmc_summary(r5_5_draft)
end

# ╔═╡ 6331fd3a-0774-414e-8558-586414b9a60c
begin
	post5_5_draft_df = posterior_df(r5_5_draft)
	model_summary(post5_5_draft_df, [:a, :bN, :sigma])
end

# ╔═╡ 2c7487ca-5dc6-431c-bff4-e6dcd708013d
md" #### Julia code snippet 5.34"

# ╔═╡ 7bb00da0-36c8-4923-8cca-f9422c606ea9
md" Lines drawn from the priors of m5.5_draft: with `a ~ Normal(0, 1)` and `bN ~ Normal(0, 1)` many are impossibly steep."

# ╔═╡ 93b7c669-70f6-4a1f-952b-b6817a149c98
let
	Random.seed!(1)
	a = rand(Normal(0, 1), 50)
	bN = rand(Normal(0, 1), 50)
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title="m5.5_draft: a ~ Normal(0, 1), bN ~ Normal(0, 1)",
		xlabel="neocortex percent (std)", ylabel="kilocal per g (std)")
	x = [-2, 2]
	for j in 1:50
		lines!(x, a[j] .+ bN[j] .* x; color=(:black, 0.3))
	end
	xlims!(ax, -2, 2)
	ylims!(ax, -2, 2)
	f
end

# ╔═╡ 1553f874-a584-4c80-b97b-3f9d24ce295b
md" #### Julia code snippet 5.35"

# ╔═╡ 11231fe0-89f3-4e77-944d-a67a5792e632
md"""
The Stan model `stan5_5_1` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
}

parameters {
 real a; // Intercept
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bN ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 7387642d-e59d-48ed-a9d9-5cdb29022537
md" #### Julia code snippet 5.36"

# ╔═╡ 4643e46b-e64b-417f-beaf-320b2833e7e9
begin
	m5_5_1 = Regression(df.kcal_per_g_s, (bN = df.neocortex_perc_s,), 0.2, 0.5)
	r5_5_1 = dhmc_sample(m5_5_1, transformation(m5_5_1); rng = Xoshiro(551))
	dhmc_summary(r5_5_1)
end

# ╔═╡ 26d2ae30-f6af-4733-b01d-60d9d825a545
begin
	post5_5_1_df = posterior_df(r5_5_1)
	ms5_5_1 = model_summary(post5_5_1_df, [:a, :bN, :sigma])
end

# ╔═╡ a50df45d-3f56-43f3-b88b-50922daf69a4
md"""
The Stan model `stan5_5_2` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] LM; // Predictor
}

parameters {
 real a; // Intercept
 real bLM; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bLM ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bLM * LM;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 53a05eda-9430-4643-a867-5e528137ff83
begin
	m5_5_2 = Regression(df.kcal_per_g_s, (bLM = df.lmass_s,), 0.2, 0.5)
	r5_5_2 = dhmc_sample(m5_5_2, transformation(m5_5_2); rng = Xoshiro(552))
	dhmc_summary(r5_5_2)
end

# ╔═╡ ce6b54d8-d2f2-4054-a6ab-d952030c110a
begin
	post5_5_2_df = posterior_df(r5_5_2)
	ms5_5_2 = model_summary(post5_5_2_df, [:a, :bLM, :sigma])
end

# ╔═╡ 5723b9e6-4c8b-403b-a80f-24cc023931e9
md" #### Julia code snippet 5.37"

# ╔═╡ 692089f3-f8c7-42f6-bdee-0da518ed6af6
let
	x_range = -2.2:0.01:1.6
	f = Figure(resulution=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="neocortex percent (std)", ylabel="kcal per g (std)",
		title="Kcal_per_g vs. neocortex_perc" * "\nshowing predicted and hpd range")
	res = link(post5_5_1_df, (r, x) -> r.a + r.bN * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	band!(x_range, l, u; color=(:grey, 0.3))
	scatter!(df.neocortex_perc_s, df.kcal_per_g_s)
	lines!(x_range, summary_value(ms5_5_1, :a, :mean) .+ summary_value(ms5_5_1, :bN, :mean) .* x_range)
	ax = Axis(f[1, 2];  xlabel="log body mass (std)", ylabel="kcal per g (std)",
		title= "Kcal_per_g vs. log body mass" * "\nshowing predicted and hpd range")
	res = link(post5_5_2_df, (r, x) -> r.a + r.bLM * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	band!(x_range, l, u; color=(:grey, 0.3))
	scatter!(df.lmass_s, df.kcal_per_g_s)	
	lines!(x_range, summary_value(ms5_5_2, :a, :mean) .+ summary_value(ms5_5_2, :bLM, :mean) .* x_range)
	f
end

# ╔═╡ 6e7f06ee-c953-4cea-ae4f-b5804dfee7ca
md" #### Julia code snippet 5.38"

# ╔═╡ 34bb145a-6163-4d17-be56-8993baa5c4a9
md"""
The Stan model `stan5_5` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
}

parameters {
 real a; // Intercept
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bN ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 952dad03-ff0c-4a6b-8e5f-ece288f50d96
begin
	m5_5 = Regression(df.kcal_per_g_s, (bN = df.neocortex_perc_s,), 0.2, 0.5)
	r5_5 = dhmc_sample(m5_5, transformation(m5_5); rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ b4d59b96-dff7-482d-9951-069bc4a93fa8
md"""
The Stan model `stan5_6` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] M; // Predictor
}

parameters {
 real a; // Intercept
 real bM; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bM ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bM * M;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 8292d4e1-dfb7-43d9-8bc6-b5871b1be011
begin
	m5_6 = Regression(df.kcal_per_g_s, (bM = df.lmass_s,), 0.2, 0.5)
	r5_6 = dhmc_sample(m5_6, transformation(m5_6); rng = Xoshiro(56))
	dhmc_summary(r5_6)
end

# ╔═╡ 8c6908a6-287a-43e9-8339-2bd3c2076515
md"""
The Stan model `stan5_7` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
 vector[N] M; // Predictor
}

parameters {
 real a; // Intercept
 real bM; // Slope (regression coefficients)
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bN ~ normal(0, 0.5);
  bM ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bM * M + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 0b874f29-2d4f-4357-8af9-8c7cec44337d
begin
	m5_7 = Regression(df.kcal_per_g_s, (bM = df.lmass_s, bN = df.neocortex_perc_s), 0.2, 0.5)
	r5_7 = dhmc_sample(m5_7, transformation(m5_7); rng = Xoshiro(57))
	dhmc_summary(r5_7)
end

# ╔═╡ 74a956cd-ed7b-4f9a-99eb-d6cef826d263
md" #### Julia code snippet 5.39"

# ╔═╡ a3195c22-260c-41a3-843f-adce648842b7
begin
	(s1, p1) = plot_model_coef(["m5.5" => posterior_df(r5_5), "m5.6" => posterior_df(r5_6), "m5.7" => posterior_df(r5_7)], [:a, :bN, :bM];
		title="Masked relationships: bN & bM Normal estimates")
	p1
end

# ╔═╡ ad16903b-2806-41f6-904b-c133d1e9274f
s1

# ╔═╡ 14e25e62-b56a-4e45-addf-6f8d61a00904
begin
	data_df = DataFrame(M=df[!, :lmass_s])
	data_df.N = df[!, :neocortex_perc_s]
	data_df.K = df[:, :kcal_per_g_s]
	data_df
end

# ╔═╡ a680af2c-a8d0-43c9-9730-292da51ee124
dag5_7_1 = create_fci_dag("dag5_7_1", data_df, "DiGraph dag5_7 {M -> K; M -> N; N -> K;}");

# ╔═╡ 5881bfd0-da03-4285-9baf-6e254d365c07
gvplot(dag5_7_1; title_g="Assumed generational model")

# ╔═╡ ef52f50c-4b10-43d8-ba87-7b5481a70f43
begin
	dag5_7_2 = create_fci_dag("dag5_7_2", data_df, "DiGraph dag5_7 {M -> K; N -> M; N -> K;}")
	gvplot(dag5_7_2; title_g="Assumed generational model")
end

# ╔═╡ 48705725-568e-4ab3-bfc0-af9df39f3ec2
md" #### Julia code snippet 5.44"

# ╔═╡ 452b79f8-45fd-449d-b0fe-b95324f09022
md" All DAGs that imply the same conditional independencies, so data alone can't tell them apart:"

# ╔═╡ 0b4fe8d6-62e4-424e-8d0e-6765ca450d0e
begin
	dag5_7 = DAG("dag{ M -> K <- N; M -> N }")
	MElist = equivalent_dags(dag5_7)
end

# ╔═╡ 305ddcc4-f5e8-43f4-bee8-e3c8e69c1cc4
let
	f = Figure(; size=default_figure_resolution)
	for (i, dag) in enumerate(MElist)
		ax = Axis(f[fldmod1(i, 3)...]; aspect=DataAspect())
		image!(ax, rotr90(create_png_image(gvplot(dag))))
		hidedecorations!(ax)
		hidespines!(ax)
	end
	f
end

# ╔═╡ 1a8a343d-3be4-49b5-ae02-3184db1078d7
md" #### Julia code snippet 5.40"

# ╔═╡ f3400f9c-6029-4683-9d74-65d3a001437b
let
	x_range = -3:0.1:3
	title = "Partial model: Kcal_per_g_s vs. neocortex_perc_s" * "\n89% predicted and mean range"
	global post5_5_df = posterior_df(r5_5)

	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; title, xlabel="neocortex_perc", ylabel="kcal_per_g")
	scatter!(df.neocortex_perc_s, df.kcal_per_g_s)
	res = link(post5_5_df, (r, x) -> r.a + r.bN * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	lines!(x_range, m; color=:darkred)
	band!(x_range, l, u; color=(:grey, 0.3))

	x_range = -2:0.1:2
	title = "Partial model: Kcal_per_g_s vs. lmass_s" * "\n89% predicted and mean range"
	global post5_6_df = posterior_df(r5_6)

	ax = Axis(f[1, 2]; title, xlabel="lmass_s", ylabel="kcal_per_g_s")
	scatter!(df.lmass_s, df.kcal_per_g_s)
	res = link(post5_6_df, (r, x) -> r.a + r.bM * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	lines!(x_range, m; color=:darkred)
	band!(x_range, l, u; color=(:grey, 0.3))

	x_range = -2:0.1:2
	title = "Full model: Kcal_per_g_s vs. neocortex_perc_s" * "\n89% predicted and mean range"
	global post5_7_df = posterior_df(r5_7)

	ax = Axis(f[2, 1]; title, xlabel="neocortex_perc_s", ylabel="kcal_per_g_s")
	scatter!(df.neocortex_perc_s, df.kcal_per_g_s)
	res = link(post5_7_df, (r, x) -> r.a + r.bN * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	lines!(x_range, m; color=:darkred)
	band!(x_range, l, u; color=(:grey, 0.3))

	x_range = -2:0.1:2
	title = "Full model: Kcal_per_g_s vs. lmass_s" * "\n89% predicted and mean range"

	ax = Axis(f[2, 2]; title, xlabel="lmass_s", ylabel="kcal_per_g_s")
	scatter!(df.lmass_s, df.kcal_per_g_s)
	res = link(post5_7_df, (r, x) -> r.a + r.bM * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	lines!(x_range, m; color=:darkred)
	band!(x_range, l, u; color=(:grey, 0.3))

	f
end

# ╔═╡ 5a67e451-cc60-4026-8f5e-0caed25fbaf1
begin
	n = 100
	sim_data_df = DataFrame(:M => rand(Normal(), n),)
	sim_data_df.NC = [rand(Normal(sim_data_df[i, :M]), 1)[1] for i in 1:n]
	sim_data_df.K = [rand(Normal(sim_data_df[i, :NC] - sim_data_df[i, :M]), 1)[1] for i in 1:n]
	scale_df_cols!(sim_data_df, [:K, :M, :NC])
end;

# ╔═╡ 7e35cb10-78ec-4b60-b87d-f218a604836a
md"""
The Stan model `stan5_7_A` of the CmdStan notebook:

```stan
data {
  int N;
  vector[N] K;
  vector[N] M;
  vector[N] NC;
}
parameters {
  real a;
  real bN;
  real bM;
  real aNC;
  real bMNC;
  real<lower=0> sigma;
  real<lower=0> sigma_NC;
}
model {
  // M -> K <- NC
  vector[N] mu = a + bN * NC + bM * M;
  a ~ normal( 0 , 0.2 );
  bN ~ normal( 0 , 0.5 );
  bM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  K ~ normal( mu , sigma );
  // M -> NC
  vector[N] mu_NC = aNC + bMNC * M;
  aNC ~ normal( 0 , 0.2 );
  bMNC ~ normal( 0 , 0.5 );
  sigma_NC ~ exponential( 1 );
  NC ~ normal( mu_NC , sigma_NC );
}
```
"""

# ╔═╡ cf0b5b4a-9a00-4c60-bb06-97412d763b85
md"""
m5.7_A has two outcomes, K and NC, each with its own regression, so it is written out rather than built from `Regression`:
"""

# ╔═╡ c9c70f12-429f-400e-855d-6dda966d63b1
begin
	struct M5_7_A
		K::Vector{Float64}
		M::Vector{Float64}
		NC::Vector{Float64}
	end

	function (m::M5_7_A)(θ)
		(; a, bN, bM, aNC, bMNC, sigma, sigma_NC) = θ
		# M -> K <- NC
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bN) + logpdf(Normal(0, 0.5), bM) +
			logpdf(Exponential(1), sigma)
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bN * m.NC[i] + bM * m.M[i], sigma), m.K[i])
		end
		# M -> NC
		lp += logpdf(Normal(0, 0.2), aNC) + logpdf(Normal(0, 0.5), bMNC) + logpdf(Exponential(1), sigma_NC)
		for i in eachindex(m.NC)
			lp += logpdf(Normal(aNC + bMNC * m.M[i], sigma_NC), m.NC[i])
		end
		lp
	end

	t5_7_A = as((a = asℝ, bN = asℝ, bM = asℝ, aNC = asℝ, bMNC = asℝ, sigma = asℝ₊, sigma_NC = asℝ₊))
end;

# ╔═╡ ab8a1efa-3f01-4eee-9f09-4525c56e234e
begin
	m5_7_A = M5_7_A(sim_data_df.K_s, sim_data_df.M_s, sim_data_df.NC_s)
	r5_7_A = dhmc_sample(m5_7_A, t5_7_A; rng = Xoshiro(571))
	dhmc_summary(r5_7_A)
end

# ╔═╡ 36dec6b5-2790-4320-8062-4df6e3499f4c
md" #### Julia code snippet 5.40"

# ╔═╡ 62ab6e88-6e19-420d-9257-bc35f8c3b421
a_seq = range(-2, stop=2, length=100);

# ╔═╡ bf5b4c4a-d6a9-4078-8253-4d7a2c1340cb
md" #### Julia code snippet 5.41"

# ╔═╡ fbcd3512-a48a-4c88-ab8a-9fc10e429fa9
post5_7_A_df = posterior_df(r5_7_A)

# ╔═╡ d4866cf6-b442-4cb0-b391-6d9ed3b45874
m_sim, d_sim = simulate(post5_7_A_df, [:aNC, :bMNC, :sigma_NC], a_seq, [:a, :bM, :bN, :sigma]);

# ╔═╡ 5ec1bc47-5503-4fe7-bea8-c7033440e402
md" #### Julia code snippet 5.42"

# ╔═╡ 282a02ec-ab36-412d-a9b0-7baefcb69223
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Manipulated M", ylabel="Counterfactual K",
	  title="Total counterfactual effect of M on K")
	m, l, u = estimparam(d_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))

	ax = Axis(f[1, 2]; xlabel="Manipulated M", ylabel="Counterfactual N",
		title="Counterfactual effect of M on N")
	m, l, u = estimparam(m_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))

	f
end

# ╔═╡ 280fef73-0d08-4983-b2e2-2206c4483c1a
md" ##### NC -> K"

# ╔═╡ 92cd24b9-8546-4ebf-bbfe-4dd5436e2ab6
begin
	nc_seq = range(-2, stop=2, length=100)
	nc_k_sim = zeros(size(post5_7_A_df, 1), length(nc_seq))
	for j in 1:size(post5_7_A_df, 1)
	  for i in 1:length(nc_seq)
		d = Normal(post5_7_A_df[j, :a] + post5_7_A_df[j, :bN] * nc_seq[i], post5_7_A_df[j, :sigma])
		nc_k_sim[j, i] = rand(d, 1)[1]
	  end
	end
end

# ╔═╡ 7264cbf8-0c8c-43c4-ac27-7d845fd6b4af
nc_k_sim

# ╔═╡ 6351ac21-208b-463e-8b89-2d934b5a4f90
begin
	f = Figure(;size=default_figure_resolution)

	ax = Axis(f[1, 1]; xlabel="Manipulated M", ylabel="Counterfactual K",
	  title="Total counterfactual effect of M on K")
	m, l, u = estimparam(d_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))

	ax = Axis(f[1, 2]; xlabel="Manipulated M", ylabel="Counterfactual N",
		title="Counterfactual effect of M on N")
	m, l, u = estimparam(m_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))
	
	ax = Axis(f[2, 1:2]; xlabel="Manipulated N", ylabel="Counterfactual K",
	  title="Counterfactual effect of N on K")
	lines!(nc_seq, mean(nc_k_sim, dims=1)[1, :])
	m, l, u = estimparam(nc_k_sim)
	lines!(nc_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))
	
	f
end

# ╔═╡ cdff036c-e890-47b6-8b03-d58cd8190632
md" #### Julia code snippet 5.41-42"

# ╔═╡ 8c56f90f-b522-4a7f-b913-d0b6be06dd0c
Nobs = 10000;

# ╔═╡ 3170b3db-91ce-479e-a6cd-5a94de3ebe7a
let
	# M -> K <- N
	# M -> N
	M = rand(Normal(), Nobs)
	N = [rand(Normal(x), 1)[1] for x in M]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global dfMN = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ f8520a86-2b02-4152-9c0b-49ea17789de1
let
	# M -> K <- N
	# N -> M
	N = rand(Normal(), Nobs)
	M = [rand(Normal(x), 1)[1] for x in N]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global dfNM = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ 8b6cfb3b-3be1-4ee7-99ec-f4c598f5b354
let
	# M -> K <- N
	# N <- U -> M
	U = rand(Normal(), Nobs)
	N = [rand(Normal(x), 1)[1] for x in U]
	M = [rand(Normal(x), 1)[1] for x in U]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global
	dfMUN = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ 5703c45a-fa46-486f-8a04-0ba094b6eac3
begin
	d1_str = "DiGraph d1 {M->K; M->N; N->K;}"
	d1 = create_pcalg_gauss_dag("d1", dfMN, d1_str)
end;

# ╔═╡ c2fe4c71-4cf5-45bf-8628-250af15dcb39
g_MN = pcalg(dfMN, 0.25, gausscitest)

# ╔═╡ 307cf660-4939-42d3-89d7-3f788a7e12b5
g_oracle_MN = fcialg(3, dseporacle, d1.g)

# ╔═╡ 9d4a3ad0-6088-48a6-897d-6e66e55a6cb4
g_gauss_MN = fcialg(dfMN, 0.05, gausscitest)

# ╔═╡ 4b48ac5f-4add-427b-abd8-30206aca3135
let
    fci_oracle_dot_str = to_gv(g_oracle_MN, d1.vars)
    fci_gauss_dot_str = to_gv(g_gauss_MN, d1.vars)
    g1 = GraphViz.Graph(d1.g_dot_str)
    g2 = GraphViz.Graph(d1.est_g_dot_str)
    g3 = GraphViz.Graph(fci_oracle_dot_str)
    g4 = GraphViz.Graph(fci_gauss_dot_str)
    f = Figure(;size=default_figure_resolution)
    ax = Axis(f[1, 1]; aspect=DataAspect(), title="True (generational) DAG")
    CairoMakie.image!(rotr90(create_png_image(g1)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[1, 2]; aspect=DataAspect(), title="PC estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g2)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[2, 1]; aspect=DataAspect(), title="FCI oracle estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g3)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[2, 2]; aspect=DataAspect(), title="FCI gauss estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g4)))
    hidedecorations!(ax)
    hidespines!(ax)
    f
end

# ╔═╡ 04f34c1c-812e-4978-bd69-d8b5be11e2a8
begin
	d2_str = "DiGraph d2 {M->K; N->M; N->K;}"
	d2 = create_pcalg_gauss_dag("d2", dfNM, d2_str)
end;

# ╔═╡ c92a5964-41df-41fd-afee-5cc9fd99d6e2
g_NM = pcalg(dfNM, 0.25, gausscitest)

# ╔═╡ 082eb1a3-3dd3-4eaa-94fd-9828115d9c8a
g_oracle_NM = fcialg(3, dseporacle, d2.g)

# ╔═╡ bfde8ce7-7b22-4817-8dc4-849ca1b93a0f
g_gauss_NM = fcialg(dfNM, 0.05, gausscitest)

# ╔═╡ 9ca303df-d182-463d-9b8a-68af907d0b18
let
    fci_oracle_dot_str = to_gv(g_oracle_NM, d2.vars)
    fci_gauss_dot_str = to_gv(g_gauss_NM, d2.vars)
    g1 = GraphViz.Graph(d2.g_dot_str)
    g2 = GraphViz.Graph(d2.est_g_dot_str)
    g3 = GraphViz.Graph(fci_oracle_dot_str)
    g4 = GraphViz.Graph(fci_gauss_dot_str)
    f = Figure(;size=default_figure_resolution)
    ax = Axis(f[1, 1]; aspect=DataAspect(), title="True (generational) DAG")
    CairoMakie.image!(rotr90(create_png_image(g1)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[1, 2]; aspect=DataAspect(), title="PC estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g2)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[2, 1]; aspect=DataAspect(), title="FCI oracle estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g3)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[2, 2]; aspect=DataAspect(), title="FCI gauss estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g4)))
    hidedecorations!(ax)
    hidespines!(ax)
    f
end

# ╔═╡ b198a1b4-ae0d-4b7d-9b00-383ad3e413e0
begin
	d3_str = "DiGraph d1 {M->K; M->N; N->K;}"
	d3 = create_pcalg_gauss_dag("d3", dfMUN, d1_str)
end;

# ╔═╡ 008afb1e-278d-4e86-84ed-7a5570c40180
g_MUN = pcalg(dfMUN, 0.25, gausscitest)

# ╔═╡ 66b3a29b-f6cf-4366-9f02-c3da9a16638b
g_oracle_MUN = fcialg(3, dseporacle, d3.g)

# ╔═╡ a7eabde9-8d07-40da-b1ee-24687f81e31c
g_gauss_MUN = fcialg(dfMUN, 0.05, gausscitest)

# ╔═╡ 7d21b879-5f60-4f68-9b2c-e021bad9e318
let
    fci_oracle_dot_str = to_gv(g_oracle_MUN, d1.vars)
    fci_gauss_dot_str = to_gv(g_gauss_MUN, d1.vars)
    g1 = GraphViz.Graph(d3.g_dot_str)
    g2 = GraphViz.Graph(d3.est_g_dot_str)
    g3 = GraphViz.Graph(fci_oracle_dot_str)
    g4 = GraphViz.Graph(fci_gauss_dot_str)
    f = Figure(;size=default_figure_resolution)
    ax = Axis(f[1, 1]; aspect=DataAspect(), title="DAG with M <- U -> N")
    CairoMakie.image!(rotr90(create_png_image(g1)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[1, 2]; aspect=DataAspect(), title="PC estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g2)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[2, 1]; aspect=DataAspect(), title="FCI oracle estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g3)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[2, 2]; aspect=DataAspect(), title="FCI gauss estimated DAG")
    CairoMakie.image!(rotr90(create_png_image(g4)))
    hidedecorations!(ax)
    hidespines!(ax)
    f
end

# ╔═╡ 80ea3e50-140f-46f8-a0db-4e7357b07a91
let
    g1 = GraphViz.Graph(d1.est_g_dot_str)
    g2 = GraphViz.Graph(d2.est_g_dot_str)
    g3 = GraphViz.Graph(d3.est_g_dot_str)
    f = Figure(;size=default_figure_resolution)
    ax = Axis(f[1, 1]; aspect=DataAspect(), title="PC estimated DAG d1")
    CairoMakie.image!(rotr90(create_png_image(g1)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[1, 2]; aspect=DataAspect(), title="PC estimated DAG d2")
    CairoMakie.image!(rotr90(create_png_image(g2)))
    hidedecorations!(ax)
    hidespines!(ax)
    ax = Axis(f[1, 3]; aspect=DataAspect(), title="PC estimated DAG d3")
    CairoMakie.image!(rotr90(create_png_image(g3)))
    hidedecorations!(ax)
    hidespines!(ax)
   f
end

# ╔═╡ 54218f22-6ee0-472e-9b6a-3479fbeb792f
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ a4d0c839-0573-4b90-9bc0-69af07babbc7
stan_5_5_draft = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
}
parameters {
 real a; // Intercept
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 1);           //Priors
  bN ~ normal(0, 1);
  sigma ~ exponential(1);
  mu = a + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ 171f3526-e629-4956-a2e6-59702d2d25cb
stan5_5_1 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
}

parameters {
 real a; // Intercept
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bN ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ fe6cb45e-ee90-473e-9efa-21f2907a093c
stan5_5_2 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] LM; // Predictor
}

parameters {
 real a; // Intercept
 real bLM; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bLM ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bLM * LM;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ badee763-de1f-4443-a39c-fae068074d7e
stan5_5 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
}

parameters {
 real a; // Intercept
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bN ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ 45b40b92-b265-4fc3-a811-1c2c78686426
stan5_6 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] M; // Predictor
}

parameters {
 real a; // Intercept
 real bM; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bM ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bM * M;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ 70f4adba-782d-405a-9eb4-f471948d5f9d
stan5_7 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] NC; // Predictor
 vector[N] M; // Predictor
}

parameters {
 real a; // Intercept
 real bM; // Slope (regression coefficients)
 real bN; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}

model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bN ~ normal(0, 0.5);
  bM ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bM * M + bN * NC;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ 5b0e82c4-840b-4343-94f5-b8ab04f3347c
stan5_7_A = "
data {
  int N;
  vector[N] K;
  vector[N] M;
  vector[N] NC;
}
parameters {
  real a;
  real bN;
  real bM;
  real aNC;
  real bMNC;
  real<lower=0> sigma;
  real<lower=0> sigma_NC;
}
model {
  // M -> K <- NC
  vector[N] mu = a + bN * NC + bM * M;
  a ~ normal( 0 , 0.2 );
  bN ~ normal( 0 , 0.5 );
  bM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  K ~ normal( mu , sigma );
  // M -> NC
  vector[N] mu_NC = aNC + bMNC * M;
  aNC ~ normal( 0 , 0.2 );
  bMNC ~ normal( 0 , 0.5 );
  sigma_NC ~ exponential( 1 );
  NC ~ normal( mu_NC , sigma_NC );
}
";

# ╔═╡ a22bcec0-9e26-4345-878e-74fc8cf00f8f
stan_models = [
	("m5.5_draft", stan_5_5_draft, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_draft_df),
	("m5.5.1", stan5_5_1, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_1_df),
	("m5.5.2", stan5_5_2, (N = 17, K = df.kcal_per_g_s, LM = df.lmass_s), post5_5_2_df),
	("m5.5", stan5_5, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_df),
	("m5.6", stan5_6, (N = 17, K = df.kcal_per_g_s, M = df.lmass_s), post5_6_df),
	("m5.7", stan5_7, (N = 17, K = df.kcal_per_g_s, M = df.lmass_s, NC = df.neocortex_perc_s), post5_7_df),
	("m5.7_A", stan5_7_A, (N = size(sim_data_df, 1), K = sim_data_df.K_s, M = sim_data_df.M_s, NC = sim_data_df.NC_s), post5_7_A_df),
]

# ╔═╡ 36e5d25c-1052-4e79-887d-94823054f49f
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 0dc85afe-ad3e-406c-947f-fc8b918a0926
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ a76afc87-42ab-4573-9c6a-12c8defe1282
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═a26f8e08-239a-4db8-a6b3-cc943ca524ca
# ╠═85e980c6-9e79-416b-94cc-2dd3ce5fe7b9
# ╠═314962c4-b709-4ead-986f-8f44d57ec0ec
# ╟─8a0a9b30-4e5d-4542-aa5b-99ee66d84fc5
# ╟─5e398f26-2631-4943-97b3-6255a75a8f75
# ╠═434fdd9b-5515-499f-b526-b8701a1ab6b3
# ╟─d028dee3-d054-47b9-b612-9d1811270bcf
# ╠═aac4bcec-9af9-4456-a8c3-c99a600b333f
# ╟─4fb7928a-1c50-4f62-a65e-e98d83607126
# ╟─468cdf1f-610c-4240-9797-197de4743839
# ╠═b5d10f58-f994-4e28-aa3b-532672e44087
# ╟─881dc248-0ad7-47bb-8420-fa0b4e7ee69f
# ╟─4fe7f2db-1fd5-479b-893e-09f6549555de
# ╟─d04ef9f9-050f-4cff-9a0a-2ef098c9423c
# ╟─93b5db2b-b71f-4674-94bb-08f07139b1b4
# ╠═74ba2fe5-9892-4ca4-8fc0-339d8232b8ed
# ╠═6331fd3a-0774-414e-8558-586414b9a60c
# ╟─2c7487ca-5dc6-431c-bff4-e6dcd708013d
# ╟─7bb00da0-36c8-4923-8cca-f9422c606ea9
# ╠═93b7c669-70f6-4a1f-952b-b6817a149c98
# ╟─1553f874-a584-4c80-b97b-3f9d24ce295b
# ╟─11231fe0-89f3-4e77-944d-a67a5792e632
# ╟─7387642d-e59d-48ed-a9d9-5cdb29022537
# ╠═4643e46b-e64b-417f-beaf-320b2833e7e9
# ╠═26d2ae30-f6af-4733-b01d-60d9d825a545
# ╟─a50df45d-3f56-43f3-b88b-50922daf69a4
# ╠═53a05eda-9430-4643-a867-5e528137ff83
# ╠═ce6b54d8-d2f2-4054-a6ab-d952030c110a
# ╟─5723b9e6-4c8b-403b-a80f-24cc023931e9
# ╠═692089f3-f8c7-42f6-bdee-0da518ed6af6
# ╠═6e7f06ee-c953-4cea-ae4f-b5804dfee7ca
# ╟─34bb145a-6163-4d17-be56-8993baa5c4a9
# ╠═952dad03-ff0c-4a6b-8e5f-ece288f50d96
# ╟─b4d59b96-dff7-482d-9951-069bc4a93fa8
# ╠═8292d4e1-dfb7-43d9-8bc6-b5871b1be011
# ╟─8c6908a6-287a-43e9-8339-2bd3c2076515
# ╠═0b874f29-2d4f-4357-8af9-8c7cec44337d
# ╟─74a956cd-ed7b-4f9a-99eb-d6cef826d263
# ╠═a3195c22-260c-41a3-843f-adce648842b7
# ╠═ad16903b-2806-41f6-904b-c133d1e9274f
# ╠═14e25e62-b56a-4e45-addf-6f8d61a00904
# ╠═a680af2c-a8d0-43c9-9730-292da51ee124
# ╠═5881bfd0-da03-4285-9baf-6e254d365c07
# ╠═ef52f50c-4b10-43d8-ba87-7b5481a70f43
# ╟─48705725-568e-4ab3-bfc0-af9df39f3ec2
# ╟─452b79f8-45fd-449d-b0fe-b95324f09022
# ╠═0b4fe8d6-62e4-424e-8d0e-6765ca450d0e
# ╠═305ddcc4-f5e8-43f4-bee8-e3c8e69c1cc4
# ╟─1a8a343d-3be4-49b5-ae02-3184db1078d7
# ╠═f3400f9c-6029-4683-9d74-65d3a001437b
# ╠═5a67e451-cc60-4026-8f5e-0caed25fbaf1
# ╟─7e35cb10-78ec-4b60-b87d-f218a604836a
# ╟─cf0b5b4a-9a00-4c60-bb06-97412d763b85
# ╠═c9c70f12-429f-400e-855d-6dda966d63b1
# ╠═ab8a1efa-3f01-4eee-9f09-4525c56e234e
# ╟─36dec6b5-2790-4320-8062-4df6e3499f4c
# ╠═62ab6e88-6e19-420d-9257-bc35f8c3b421
# ╟─bf5b4c4a-d6a9-4078-8253-4d7a2c1340cb
# ╠═fbcd3512-a48a-4c88-ab8a-9fc10e429fa9
# ╠═d4866cf6-b442-4cb0-b391-6d9ed3b45874
# ╟─5ec1bc47-5503-4fe7-bea8-c7033440e402
# ╠═282a02ec-ab36-412d-a9b0-7baefcb69223
# ╟─280fef73-0d08-4983-b2e2-2206c4483c1a
# ╠═92cd24b9-8546-4ebf-bbfe-4dd5436e2ab6
# ╠═7264cbf8-0c8c-43c4-ac27-7d845fd6b4af
# ╠═6351ac21-208b-463e-8b89-2d934b5a4f90
# ╟─cdff036c-e890-47b6-8b03-d58cd8190632
# ╠═8c56f90f-b522-4a7f-b913-d0b6be06dd0c
# ╠═3170b3db-91ce-479e-a6cd-5a94de3ebe7a
# ╠═f8520a86-2b02-4152-9c0b-49ea17789de1
# ╠═8b6cfb3b-3be1-4ee7-99ec-f4c598f5b354
# ╠═5703c45a-fa46-486f-8a04-0ba094b6eac3
# ╠═c2fe4c71-4cf5-45bf-8628-250af15dcb39
# ╠═307cf660-4939-42d3-89d7-3f788a7e12b5
# ╠═9d4a3ad0-6088-48a6-897d-6e66e55a6cb4
# ╠═4b48ac5f-4add-427b-abd8-30206aca3135
# ╠═04f34c1c-812e-4978-bd69-d8b5be11e2a8
# ╠═c92a5964-41df-41fd-afee-5cc9fd99d6e2
# ╠═082eb1a3-3dd3-4eaa-94fd-9828115d9c8a
# ╠═bfde8ce7-7b22-4817-8dc4-849ca1b93a0f
# ╠═9ca303df-d182-463d-9b8a-68af907d0b18
# ╠═b198a1b4-ae0d-4b7d-9b00-383ad3e413e0
# ╠═008afb1e-278d-4e86-84ed-7a5570c40180
# ╠═66b3a29b-f6cf-4366-9f02-c3da9a16638b
# ╠═a7eabde9-8d07-40da-b1ee-24687f81e31c
# ╠═7d21b879-5f60-4f68-9b2c-e021bad9e318
# ╠═80ea3e50-140f-46f8-a0db-4e7357b07a91
# ╟─54218f22-6ee0-472e-9b6a-3479fbeb792f
# ╠═a4d0c839-0573-4b90-9bc0-69af07babbc7
# ╠═171f3526-e629-4956-a2e6-59702d2d25cb
# ╠═fe6cb45e-ee90-473e-9efa-21f2907a093c
# ╠═badee763-de1f-4443-a39c-fae068074d7e
# ╠═45b40b92-b265-4fc3-a811-1c2c78686426
# ╠═70f4adba-782d-405a-9eb4-f471948d5f9d
# ╠═5b0e82c4-840b-4343-94f5-b8ab04f3347c
# ╠═a22bcec0-9e26-4345-878e-74fc8cf00f8f
# ╠═36e5d25c-1052-4e79-887d-94823054f49f
# ╟─0dc85afe-ad3e-406c-947f-fc8b918a0926
# ╠═a76afc87-42ab-4573-9c6a-12c8defe1282
