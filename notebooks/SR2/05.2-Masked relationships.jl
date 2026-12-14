### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 3cea192c-dacd-4bf8-ae9a-ab686264b0e6
using Pkg

# ╔═╡ 2ed39914-eedb-483d-95f7-babad2f93053
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 8de69352-f351-4fea-b7c9-dec465dd2fef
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

# ╔═╡ 75b66a8f-d3b3-4d7b-aa2f-ef1eafd9ba0b
md" ## 5.2 - Masked relationships (DynamicHMC)."

# ╔═╡ cf5d1be5-374e-49e3-a524-86a2f708773f
md" ##### Set page layout for notebook."

# ╔═╡ 4cc51b44-daf3-400d-96db-3a8399f2d4ca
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

# ╔═╡ c9efac08-f62e-4f3e-8bea-643614116234
md" #### Julia code snippets 5.28 - 5.29 and 5.32"

# ╔═╡ 806d3722-b2f1-4ed5-ae29-b26f25d95cae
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

# ╔═╡ 655a0a19-1dff-477d-805e-c4034dce7ad2
md" #### Julia code snippet 5.31"

# ╔═╡ 5b8fa0fa-b169-4f94-b7e0-31a68d2967a2
md" The raw `neocortex_perc` column has missing values (`NA`). As in the book, the cell above standardizes each variable over all 29 rows and then keeps only the 17 complete cases (snippet 5.32), so the standardized columns of `df` don't have mean 0."

# ╔═╡ 4435d077-b217-4013-a855-0713b0b9e9b0
CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';').neocortex_perc

# ╔═╡ 19bfc4cf-18d6-4fde-9261-6f736069c4f5
md" #### Julia code snippets 5.30 and 5.33"

# ╔═╡ 551a06be-5cbb-4d07-8589-43a2ad9b9f41
md" The draft model m5.5_draft, fitted to the complete cases."

# ╔═╡ be7b76a2-86aa-4079-a904-02b9ae21df4f
md"""
##### The DynamicHMC models

Except m5.7_A, the Stan models of this notebook are Gaussian regressions of the form introduced in the 05.1 notebook, so they use `Regression` from the support package: `Regression(y, (bN = NC,), a_sd, b_sd)` is the model with outcome `y`, intercept `a ~ Normal(0, a_sd)`, slope `bN ~ Normal(0, b_sd)` on predictor `NC`, and `sigma ~ Exponential(1)`. `transformation(m)` gives its transformation.
"""

# ╔═╡ 63b67ebd-8387-45d0-af2a-2516b84cf240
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

# ╔═╡ 131c90a1-9e8d-4f4a-b4be-330e7748b1e6
begin
	m5_5_draft = Regression(df.kcal_per_g_s, (bN = df.neocortex_perc_s,), 1.0, 1.0)
	r5_5_draft = dhmc_sample(m5_5_draft, transformation(m5_5_draft); rng = Xoshiro(550))
	dhmc_summary(r5_5_draft)
end

# ╔═╡ d6011372-0291-4183-a7a0-a55fc8333b0f
begin
	post5_5_draft_df = posterior_df(r5_5_draft)
	model_summary(post5_5_draft_df, [:a, :bN, :sigma])
end

# ╔═╡ e20fcd00-363e-4110-a7d7-6f0209e11580
md" #### Julia code snippet 5.34"

# ╔═╡ 6266182e-609a-47a6-a058-719aaab6ff6a
md" Lines drawn from the priors of m5.5_draft: with `a ~ Normal(0, 1)` and `bN ~ Normal(0, 1)` many are impossibly steep."

# ╔═╡ 826021b9-4cf5-4f5f-8f43-613fb6f36b7e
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

# ╔═╡ 8692ab90-ce2f-4ff7-bfed-c60875235c15
md" #### Julia code snippet 5.35"

# ╔═╡ 188393c6-aa72-4c83-a3b1-e8cbb9672459
md" #### Julia code snippet 5.36"

# ╔═╡ 553744b7-1070-4128-822f-1c32674ea465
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

# ╔═╡ 2ae77f19-fe86-42bf-8c99-0316acefa0b4
begin
	m5_5_1 = Regression(df.kcal_per_g_s, (bN = df.neocortex_perc_s,), 0.2, 0.5)
	r5_5_1 = dhmc_sample(m5_5_1, transformation(m5_5_1); rng = Xoshiro(551))
	dhmc_summary(r5_5_1)
end

# ╔═╡ 43779514-e411-4e11-9bf8-2b6bacce01aa
begin
	post5_5_1_df = posterior_df(r5_5_1)
	ms5_5_1 = model_summary(post5_5_1_df, [:a, :bN, :sigma])
end

# ╔═╡ 863c1cf1-aad7-4ec3-ba20-3d8804dd9d31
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

# ╔═╡ ada074bb-9d7b-4ae3-bdf0-78677ec6388f
begin
	m5_5_2 = Regression(df.kcal_per_g_s, (bLM = df.lmass_s,), 0.2, 0.5)
	r5_5_2 = dhmc_sample(m5_5_2, transformation(m5_5_2); rng = Xoshiro(552))
	dhmc_summary(r5_5_2)
end

# ╔═╡ 964edce2-7640-43d4-a597-4fec35a102df
begin
	post5_5_2_df = posterior_df(r5_5_2)
	ms5_5_2 = model_summary(post5_5_2_df, [:a, :bLM, :sigma])
end

# ╔═╡ 09561050-3d75-4e7d-813f-19440263a089
md" #### Julia code snippet 5.37"

# ╔═╡ 65c86169-d05a-45ce-953d-b87c248c585a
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

# ╔═╡ ed9dadb1-8a18-4b18-8148-8350b96861dc
md" #### Julia code snippet 5.38"

# ╔═╡ 3c723cf1-96c4-4893-ba1e-914cd2f8f9a2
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

# ╔═╡ a54bc31c-0431-41eb-8ce4-3a328f072b42
begin
	m5_5 = Regression(df.kcal_per_g_s, (bN = df.neocortex_perc_s,), 0.2, 0.5)
	r5_5 = dhmc_sample(m5_5, transformation(m5_5); rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ bef669e8-071d-41a5-8b03-b5306d434c53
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

# ╔═╡ ef45a172-8681-49f5-bcda-f41b9b60950c
begin
	m5_6 = Regression(df.kcal_per_g_s, (bM = df.lmass_s,), 0.2, 0.5)
	r5_6 = dhmc_sample(m5_6, transformation(m5_6); rng = Xoshiro(56))
	dhmc_summary(r5_6)
end

# ╔═╡ 29ee80e0-39db-4893-9706-b302039ae624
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

# ╔═╡ b6676ef1-ea72-40d9-91f5-a961f6e1f296
begin
	m5_7 = Regression(df.kcal_per_g_s, (bM = df.lmass_s, bN = df.neocortex_perc_s), 0.2, 0.5)
	r5_7 = dhmc_sample(m5_7, transformation(m5_7); rng = Xoshiro(57))
	dhmc_summary(r5_7)
end

# ╔═╡ 3ce7d094-edb2-427d-bfdb-6eb4b8ed4719
md" #### Julia code snippet 5.39"

# ╔═╡ 2df5589a-abc3-415f-ae7e-698d645eaa33
begin
	(s1, p1) = plot_model_coef(["m5.5" => posterior_df(r5_5), "m5.6" => posterior_df(r5_6), "m5.7" => posterior_df(r5_7)], [:a, :bN, :bM];
		title="Masked relationships: bN & bM Normal estimates")
	p1
end

# ╔═╡ 3dafced9-a85a-4b0e-aa7c-729daec94df7
s1

# ╔═╡ f6399686-75d3-46b2-8003-287b58082d9f
begin
	data_df = DataFrame(M=df[!, :lmass_s])
	data_df.N = df[!, :neocortex_perc_s]
	data_df.K = df[:, :kcal_per_g_s]
	data_df
end

# ╔═╡ b093dd93-c9e1-4d88-b7e2-c7de546749c5
dag5_7_1 = create_fci_dag("dag5_7_1", data_df, "DiGraph dag5_7 {M -> K; M -> N; N -> K;}");

# ╔═╡ 18191c26-c852-4e61-8de6-95ca1c019514
gvplot(dag5_7_1; title_g="Assumed generational model")

# ╔═╡ 6a7debb9-5d9a-4d57-aaae-813323cce037
begin
	dag5_7_2 = create_fci_dag("dag5_7_2", data_df, "DiGraph dag5_7 {M -> K; N -> M; N -> K;}")
	gvplot(dag5_7_2; title_g="Assumed generational model")
end

# ╔═╡ 6773a8dd-dfc7-4754-bbd0-1f2fabbdb475
md" #### Julia code snippet 5.44"

# ╔═╡ 5f65dadc-3fa0-42fb-8954-ebf77013fec7
md" All DAGs that imply the same conditional independencies, so data alone can't tell them apart:"

# ╔═╡ d4749905-700b-4e7e-b308-3f2739eaa0cc
begin
	dag5_7 = DAG("dag{ M -> K <- N; M -> N }")
	MElist = equivalent_dags(dag5_7)
end

# ╔═╡ 46488d48-fc79-4fb3-94e8-5b899d6fea8d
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

# ╔═╡ 0608dc2e-f398-4473-ad45-844cd9ffb983
md" #### Julia code snippet 5.40"

# ╔═╡ 46cc649d-54e8-43d8-8d5b-b87fe29741af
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

# ╔═╡ 1a139663-b477-45c3-83f8-1fc4c768cdb0
begin
	n = 100
	sim_data_df = DataFrame(:M => rand(Normal(), n),)
	sim_data_df.NC = [rand(Normal(sim_data_df[i, :M]), 1)[1] for i in 1:n]
	sim_data_df.K = [rand(Normal(sim_data_df[i, :NC] - sim_data_df[i, :M]), 1)[1] for i in 1:n]
	scale_df_cols!(sim_data_df, [:K, :M, :NC])
end;

# ╔═╡ 400399d6-28ca-4c78-a548-c2690b2de043
md"""
m5.7_A has two outcomes, K and NC, each with its own regression, so it is written out rather than built from `Regression`:
"""

# ╔═╡ 00cc46d5-145b-4751-935e-508067cf2c79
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

# ╔═╡ 6ce18487-8374-44c6-bfdd-0931485d58f7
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

# ╔═╡ 0fdef37b-e563-4c45-9b0b-48d0b68b2f49
begin
	m5_7_A = M5_7_A(sim_data_df.K_s, sim_data_df.M_s, sim_data_df.NC_s)
	r5_7_A = dhmc_sample(m5_7_A, t5_7_A; rng = Xoshiro(571))
	dhmc_summary(r5_7_A)
end

# ╔═╡ 1ed63133-ba1b-4747-b797-6412521a8e9f
md" #### Julia code snippet 5.40"

# ╔═╡ 55394cd4-c60d-464d-8ae9-0ff8eecd8375
a_seq = range(-2, stop=2, length=100);

# ╔═╡ c05cea24-415d-4b08-b569-94916f59191e
md" #### Julia code snippet 5.41"

# ╔═╡ 60a50e30-690e-47f6-b4b6-eb59366d0dcb
post5_7_A_df = posterior_df(r5_7_A)

# ╔═╡ ac977979-1bc2-4c50-915a-8be0f4f47330
m_sim, d_sim = simulate(post5_7_A_df, [:aNC, :bMNC, :sigma_NC], a_seq, [:a, :bM, :bN, :sigma]);

# ╔═╡ 92dac3d4-fb28-498e-910d-cb2fcc34bc35
md" #### Julia code snippet 5.42"

# ╔═╡ 724804f7-4a27-4cb7-afda-375787a54ce0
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

# ╔═╡ a59f6678-4bda-4df4-84b5-f16929afa76c
md" ##### NC -> K"

# ╔═╡ 8063e349-4dec-4bc3-b484-4abffc44a91c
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

# ╔═╡ 2112bc06-f305-4fcb-8189-f35ff51e158e
nc_k_sim

# ╔═╡ 64b7a3ec-1c4d-4be2-b851-ce2afa6f4c81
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

# ╔═╡ 05c3bbe6-4a7a-46f2-a2cf-10877533f63d
md" #### Julia code snippet 5.41-42"

# ╔═╡ 412be029-bf22-4106-ada9-21f22b5af97c
Nobs = 10000;

# ╔═╡ 8a50b7ec-91ca-4ad1-becd-7f9006058133
let
	# M -> K <- N
	# M -> N
	M = rand(Normal(), Nobs)
	N = [rand(Normal(x), 1)[1] for x in M]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global dfMN = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ 82b88cc0-b2ad-4ed1-9b1e-e0d84395e74a
let
	# M -> K <- N
	# N -> M
	N = rand(Normal(), Nobs)
	M = [rand(Normal(x), 1)[1] for x in N]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global dfNM = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ 2279f4c2-0a1a-4054-9105-cb21707177a7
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

# ╔═╡ 1b401f8a-55b3-4571-b9f3-7f70dff6197e
begin
	d1_str = "DiGraph d1 {M->K; M->N; N->K;}"
	d1 = create_pcalg_gauss_dag("d1", dfMN, d1_str)
end;

# ╔═╡ 783e0c81-323b-4bb9-8c6a-52286698913e
g_MN = pcalg(dfMN, 0.25, gausscitest)

# ╔═╡ c9c55609-0357-4bd0-aee7-db254bdd33d6
g_oracle_MN = fcialg(3, dseporacle, d1.g)

# ╔═╡ 421c48be-e356-4141-b80e-e892f47c0223
g_gauss_MN = fcialg(dfMN, 0.05, gausscitest)

# ╔═╡ 13396ea8-0d64-4263-b65f-8f69f19ccb05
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

# ╔═╡ 0e180dd1-3cee-4134-834e-e243dd842805
begin
	d2_str = "DiGraph d2 {M->K; N->M; N->K;}"
	d2 = create_pcalg_gauss_dag("d2", dfNM, d2_str)
end;

# ╔═╡ 3a7c9974-2c45-42e2-bff4-f84a7a14c005
g_NM = pcalg(dfNM, 0.25, gausscitest)

# ╔═╡ 9812f6b8-5710-4142-abe8-5cfe7ac17d8a
g_oracle_NM = fcialg(3, dseporacle, d2.g)

# ╔═╡ e4c3f6c5-c04a-4609-b1b5-274a71a19837
g_gauss_NM = fcialg(dfNM, 0.05, gausscitest)

# ╔═╡ 5c0b512b-906f-447e-8955-0e9e9c077525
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

# ╔═╡ 67d3a5ed-b0cb-4cb9-9640-fc1bcb5c2415
begin
	d3_str = "DiGraph d1 {M->K; M->N; N->K;}"
	d3 = create_pcalg_gauss_dag("d3", dfMUN, d1_str)
end;

# ╔═╡ fbe5faac-d099-418b-aa9b-115d48b4c9f3
g_MUN = pcalg(dfMUN, 0.25, gausscitest)

# ╔═╡ 029cfaec-802f-4d92-b219-32942e671740
g_oracle_MUN = fcialg(3, dseporacle, d3.g)

# ╔═╡ 3a7500e0-43a2-49dd-9cb9-168d67bdda93
g_gauss_MUN = fcialg(dfMUN, 0.05, gausscitest)

# ╔═╡ b3220e3d-e468-4bf5-9818-46fd07450c8c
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

# ╔═╡ 4fc28455-e954-4367-834a-748ca9f1c80e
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

# ╔═╡ 1b24b88a-fa8c-41d7-ab24-746a0ea85010
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ b41f67ae-49a0-4d74-8da6-b8eef4c1198e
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

# ╔═╡ c84e57e7-4720-458c-ada3-e8cac82d5038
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

# ╔═╡ e331c0b0-4e7f-44cc-a0cc-372716ff11a5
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

# ╔═╡ 4c8fd3b1-2234-4845-9e6a-fbd2ab32567b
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

# ╔═╡ cf0bdd4b-d5f4-44da-8af3-0abe2753c65e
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

# ╔═╡ b1ee8117-6781-4f2d-a1e5-cfb8eac0b3d5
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

# ╔═╡ 30b0bfb8-a3c0-4949-83e3-4f6a5cf703d7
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

# ╔═╡ d3af0d16-f501-4810-b034-ba5d378ecde0
stan_models = [
	("m5.5_draft", stan_5_5_draft, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_draft_df),
	("m5.5.1", stan5_5_1, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_1_df),
	("m5.5.2", stan5_5_2, (N = 17, K = df.kcal_per_g_s, LM = df.lmass_s), post5_5_2_df),
	("m5.5", stan5_5, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_df),
	("m5.6", stan5_6, (N = 17, K = df.kcal_per_g_s, M = df.lmass_s), post5_6_df),
	("m5.7", stan5_7, (N = 17, K = df.kcal_per_g_s, M = df.lmass_s, NC = df.neocortex_perc_s), post5_7_df),
	("m5.7_A", stan5_7_A, (N = size(sim_data_df, 1), K = sim_data_df.K_s, M = sim_data_df.M_s, NC = sim_data_df.NC_s), post5_7_A_df),
]

# ╔═╡ 9cf3a430-d6de-4964-9791-a4f0c25c779e
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ c85ca1e3-814c-4290-82f8-0ad2e729e909
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 0cdba9e9-3368-49b3-9716-5faab3bdb6f2
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═3cea192c-dacd-4bf8-ae9a-ab686264b0e6
# ╠═2ed39914-eedb-483d-95f7-babad2f93053
# ╠═8de69352-f351-4fea-b7c9-dec465dd2fef
# ╟─75b66a8f-d3b3-4d7b-aa2f-ef1eafd9ba0b
# ╟─cf5d1be5-374e-49e3-a524-86a2f708773f
# ╠═4cc51b44-daf3-400d-96db-3a8399f2d4ca
# ╟─c9efac08-f62e-4f3e-8bea-643614116234
# ╠═806d3722-b2f1-4ed5-ae29-b26f25d95cae
# ╟─655a0a19-1dff-477d-805e-c4034dce7ad2
# ╟─5b8fa0fa-b169-4f94-b7e0-31a68d2967a2
# ╠═4435d077-b217-4013-a855-0713b0b9e9b0
# ╟─19bfc4cf-18d6-4fde-9261-6f736069c4f5
# ╟─551a06be-5cbb-4d07-8589-43a2ad9b9f41
# ╟─be7b76a2-86aa-4079-a904-02b9ae21df4f
# ╟─63b67ebd-8387-45d0-af2a-2516b84cf240
# ╠═131c90a1-9e8d-4f4a-b4be-330e7748b1e6
# ╠═d6011372-0291-4183-a7a0-a55fc8333b0f
# ╟─e20fcd00-363e-4110-a7d7-6f0209e11580
# ╟─6266182e-609a-47a6-a058-719aaab6ff6a
# ╠═826021b9-4cf5-4f5f-8f43-613fb6f36b7e
# ╟─8692ab90-ce2f-4ff7-bfed-c60875235c15
# ╟─188393c6-aa72-4c83-a3b1-e8cbb9672459
# ╟─553744b7-1070-4128-822f-1c32674ea465
# ╠═2ae77f19-fe86-42bf-8c99-0316acefa0b4
# ╠═43779514-e411-4e11-9bf8-2b6bacce01aa
# ╟─863c1cf1-aad7-4ec3-ba20-3d8804dd9d31
# ╠═ada074bb-9d7b-4ae3-bdf0-78677ec6388f
# ╠═964edce2-7640-43d4-a597-4fec35a102df
# ╟─09561050-3d75-4e7d-813f-19440263a089
# ╠═65c86169-d05a-45ce-953d-b87c248c585a
# ╠═ed9dadb1-8a18-4b18-8148-8350b96861dc
# ╟─3c723cf1-96c4-4893-ba1e-914cd2f8f9a2
# ╠═a54bc31c-0431-41eb-8ce4-3a328f072b42
# ╟─bef669e8-071d-41a5-8b03-b5306d434c53
# ╠═ef45a172-8681-49f5-bcda-f41b9b60950c
# ╟─29ee80e0-39db-4893-9706-b302039ae624
# ╠═b6676ef1-ea72-40d9-91f5-a961f6e1f296
# ╟─3ce7d094-edb2-427d-bfdb-6eb4b8ed4719
# ╠═2df5589a-abc3-415f-ae7e-698d645eaa33
# ╠═3dafced9-a85a-4b0e-aa7c-729daec94df7
# ╠═f6399686-75d3-46b2-8003-287b58082d9f
# ╠═b093dd93-c9e1-4d88-b7e2-c7de546749c5
# ╠═18191c26-c852-4e61-8de6-95ca1c019514
# ╠═6a7debb9-5d9a-4d57-aaae-813323cce037
# ╟─6773a8dd-dfc7-4754-bbd0-1f2fabbdb475
# ╟─5f65dadc-3fa0-42fb-8954-ebf77013fec7
# ╠═d4749905-700b-4e7e-b308-3f2739eaa0cc
# ╠═46488d48-fc79-4fb3-94e8-5b899d6fea8d
# ╟─0608dc2e-f398-4473-ad45-844cd9ffb983
# ╠═46cc649d-54e8-43d8-8d5b-b87fe29741af
# ╠═1a139663-b477-45c3-83f8-1fc4c768cdb0
# ╟─400399d6-28ca-4c78-a548-c2690b2de043
# ╟─00cc46d5-145b-4751-935e-508067cf2c79
# ╠═6ce18487-8374-44c6-bfdd-0931485d58f7
# ╠═0fdef37b-e563-4c45-9b0b-48d0b68b2f49
# ╟─1ed63133-ba1b-4747-b797-6412521a8e9f
# ╠═55394cd4-c60d-464d-8ae9-0ff8eecd8375
# ╟─c05cea24-415d-4b08-b569-94916f59191e
# ╠═60a50e30-690e-47f6-b4b6-eb59366d0dcb
# ╠═ac977979-1bc2-4c50-915a-8be0f4f47330
# ╟─92dac3d4-fb28-498e-910d-cb2fcc34bc35
# ╠═724804f7-4a27-4cb7-afda-375787a54ce0
# ╟─a59f6678-4bda-4df4-84b5-f16929afa76c
# ╠═8063e349-4dec-4bc3-b484-4abffc44a91c
# ╠═2112bc06-f305-4fcb-8189-f35ff51e158e
# ╠═64b7a3ec-1c4d-4be2-b851-ce2afa6f4c81
# ╟─05c3bbe6-4a7a-46f2-a2cf-10877533f63d
# ╠═412be029-bf22-4106-ada9-21f22b5af97c
# ╠═8a50b7ec-91ca-4ad1-becd-7f9006058133
# ╠═82b88cc0-b2ad-4ed1-9b1e-e0d84395e74a
# ╠═2279f4c2-0a1a-4054-9105-cb21707177a7
# ╠═1b401f8a-55b3-4571-b9f3-7f70dff6197e
# ╠═783e0c81-323b-4bb9-8c6a-52286698913e
# ╠═c9c55609-0357-4bd0-aee7-db254bdd33d6
# ╠═421c48be-e356-4141-b80e-e892f47c0223
# ╠═13396ea8-0d64-4263-b65f-8f69f19ccb05
# ╠═0e180dd1-3cee-4134-834e-e243dd842805
# ╠═3a7c9974-2c45-42e2-bff4-f84a7a14c005
# ╠═9812f6b8-5710-4142-abe8-5cfe7ac17d8a
# ╠═e4c3f6c5-c04a-4609-b1b5-274a71a19837
# ╠═5c0b512b-906f-447e-8955-0e9e9c077525
# ╠═67d3a5ed-b0cb-4cb9-9640-fc1bcb5c2415
# ╠═fbe5faac-d099-418b-aa9b-115d48b4c9f3
# ╠═029cfaec-802f-4d92-b219-32942e671740
# ╠═3a7500e0-43a2-49dd-9cb9-168d67bdda93
# ╠═b3220e3d-e468-4bf5-9818-46fd07450c8c
# ╠═4fc28455-e954-4367-834a-748ca9f1c80e
# ╟─1b24b88a-fa8c-41d7-ab24-746a0ea85010
# ╠═b41f67ae-49a0-4d74-8da6-b8eef4c1198e
# ╠═c84e57e7-4720-458c-ada3-e8cac82d5038
# ╠═e331c0b0-4e7f-44cc-a0cc-372716ff11a5
# ╠═4c8fd3b1-2234-4845-9e6a-fbd2ab32567b
# ╠═cf0bdd4b-d5f4-44da-8af3-0abe2753c65e
# ╠═b1ee8117-6781-4f2d-a1e5-cfb8eac0b3d5
# ╠═30b0bfb8-a3c0-4949-83e3-4f6a5cf703d7
# ╠═d3af0d16-f501-4810-b034-ba5d378ecde0
# ╠═9cf3a430-d6de-4964-9791-a4f0c25c779e
# ╟─c85ca1e3-814c-4290-82f8-0ad2e729e909
# ╠═0cdba9e9-3368-49b3-9716-5faab3bdb6f2
