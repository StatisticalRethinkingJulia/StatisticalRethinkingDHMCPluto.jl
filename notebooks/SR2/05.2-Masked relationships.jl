### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 36d8ab9e-e470-58d4-bf1a-3d58bcc93a30
using Pkg

# ╔═╡ aeecc298-77de-5ee8-b918-44d431d5ef5f
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ afc51039-2b3d-5811-a157-c7bf78f743d2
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
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 6d412a58-e9b3-54fc-b33d-6608d624c9ce
md" ## 5.2 - Masked relationships (DynamicHMC)."

# ╔═╡ b2127533-abb9-5a61-a44a-33149fce8536
md" ##### Set page layout for notebook."

# ╔═╡ dd7b059b-5ad3-5379-adad-3386bb43935b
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

# ╔═╡ f03eec94-cf3e-539c-8644-de19e785fc0e
md" #### Julia code snippets 5.28 - 5.29 and 5.32"

# ╔═╡ 1853c2d6-7d92-5763-83e0-da24b101d1c2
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

# ╔═╡ 04fac6f5-061d-57e9-baba-60cb2944c06e
md" #### Julia code snippet 5.31"

# ╔═╡ 526d81da-1f98-5177-8d68-67313be6e644
md" The raw `neocortex_perc` column has missing values (`NA`). As in the book, the cell above standardizes each variable over all 29 rows and then keeps only the 17 complete cases (snippet 5.32), so the standardized columns of `df` don't have mean 0."

# ╔═╡ 23c9fb23-1da9-5a19-a41e-da09c442b417
CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';').neocortex_perc

# ╔═╡ c10a524e-f17b-5ed1-abd0-f08d85719a89
md" #### Julia code snippets 5.30 and 5.33"

# ╔═╡ 030109d5-ac0c-5ec9-a8bc-ec66ed6cd825
md" The draft model m5.5_draft, fitted to the complete cases."

# ╔═╡ 5939fc75-b3a1-51f9-832c-775a79612f7a
md"""
##### The DynamicHMC models

Each Stan model of the CmdStan notebook is directly followed by its DynamicHMC version, as in the 05.1 notebook.
"""

# ╔═╡ 27081760-a584-54ea-b94f-0cc0a1a4656f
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

# ╔═╡ 0cdc9de4-2c5d-4784-842f-30092efb69d7
begin
	struct M5_5_draft
		K::Vector{Float64}
		NC::Vector{Float64}
	end

	function (m::M5_5_draft)(θ)
		(; a, bN, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), bN) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bN * m.NC[i], sigma), m.K[i])
		end
		lp
	end

	t5_5_draft = as((a = asℝ, bN = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 19e10296-fc4a-5b8b-ab18-092bd66d4f20
begin
	m5_5_draft = M5_5_draft(df.kcal_per_g_s, df.neocortex_perc_s)
	r5_5_draft = dhmc_sample(m5_5_draft, t5_5_draft; rng = Xoshiro(550))
	dhmc_summary(r5_5_draft)
end

# ╔═╡ 45e70102-8e7a-529b-b690-4a8563d5873e
begin
	post5_5_draft_df = posterior_df(r5_5_draft)
	model_summary(post5_5_draft_df, [:a, :bN, :sigma])
end

# ╔═╡ b19ace58-b9d2-53c6-9ae5-0a68831f10b7
md" #### Julia code snippet 5.34"

# ╔═╡ c1900d8c-a432-53cd-82d1-1f56f45fb6b7
md" Lines drawn from the priors of m5.5_draft: with `a ~ Normal(0, 1)` and `bN ~ Normal(0, 1)` many are impossibly steep."

# ╔═╡ 214eac6a-a188-5348-9852-9c4fda19c10c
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

# ╔═╡ 3ce646d6-3ab3-551f-b966-5ff49fe24798
md" #### Julia code snippet 5.35"

# ╔═╡ 18b46c78-b231-5f82-a1f4-cdcfc791afa6
md" #### Julia code snippet 5.36"

# ╔═╡ 62853034-5b6f-55b9-9f6a-5630fb7a163a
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

# ╔═╡ 99dd6fcc-424e-4c2b-8315-5de1a6ae3335
begin
	struct M5_5_1
		K::Vector{Float64}
		NC::Vector{Float64}
	end

	function (m::M5_5_1)(θ)
		(; a, bN, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bN) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bN * m.NC[i], sigma), m.K[i])
		end
		lp
	end

	t5_5_1 = as((a = asℝ, bN = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 1513b2b9-3f9d-5a3b-8b90-475d7b40aa0c
begin
	m5_5_1 = M5_5_1(df.kcal_per_g_s, df.neocortex_perc_s)
	r5_5_1 = dhmc_sample(m5_5_1, t5_5_1; rng = Xoshiro(551))
	dhmc_summary(r5_5_1)
end

# ╔═╡ 75a43957-a856-51c3-a64e-51aceb25a55f
begin
	post5_5_1_df = posterior_df(r5_5_1)
	ms5_5_1 = model_summary(post5_5_1_df, [:a, :bN, :sigma])
end

# ╔═╡ 2086217c-9644-592b-b654-282f18b16638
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

# ╔═╡ 06199ce1-9634-4e82-97db-94d18aa290e6
begin
	struct M5_5_2
		K::Vector{Float64}
		LM::Vector{Float64}
	end

	function (m::M5_5_2)(θ)
		(; a, bLM, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bLM) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bLM * m.LM[i], sigma), m.K[i])
		end
		lp
	end

	t5_5_2 = as((a = asℝ, bLM = asℝ, sigma = asℝ₊))
end;

# ╔═╡ a53a727d-5c02-5113-8ae4-fcb0081f4aae
begin
	m5_5_2 = M5_5_2(df.kcal_per_g_s, df.lmass_s)
	r5_5_2 = dhmc_sample(m5_5_2, t5_5_2; rng = Xoshiro(552))
	dhmc_summary(r5_5_2)
end

# ╔═╡ 4f933d96-de11-523c-829d-bd2b304ca207
begin
	post5_5_2_df = posterior_df(r5_5_2)
	ms5_5_2 = model_summary(post5_5_2_df, [:a, :bLM, :sigma])
end

# ╔═╡ 806f1a82-b735-5ac1-abed-aef2a9c63995
md" #### Julia code snippet 5.37"

# ╔═╡ f9182311-4a6f-553a-9f2f-59a086977db9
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

# ╔═╡ 0f0fe84b-844e-5832-b93e-e3d46e3dc915
md" #### Julia code snippet 5.38"

# ╔═╡ 411257d7-5826-584f-8c6c-4f82a5fda623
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

# ╔═╡ 8d43605e-3fc2-49c0-9d53-e71ff0497dd5
begin
	struct M5_5
		K::Vector{Float64}
		NC::Vector{Float64}
	end

	function (m::M5_5)(θ)
		(; a, bN, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bN) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bN * m.NC[i], sigma), m.K[i])
		end
		lp
	end

	t5_5 = as((a = asℝ, bN = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 770b08fc-5768-539a-be0a-ba242d6dafb0
begin
	m5_5 = M5_5(df.kcal_per_g_s, df.neocortex_perc_s)
	r5_5 = dhmc_sample(m5_5, t5_5; rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ c6facf85-60e2-541e-82e6-7d06ebb607e3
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

# ╔═╡ afb2f4f8-8aed-4a75-b5d9-c1afbd80abe2
begin
	struct M5_6
		K::Vector{Float64}
		M::Vector{Float64}
	end

	function (m::M5_6)(θ)
		(; a, bM, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bM) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bM * m.M[i], sigma), m.K[i])
		end
		lp
	end

	t5_6 = as((a = asℝ, bM = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 832b2547-5114-5e73-8424-590a2bd9f516
begin
	m5_6 = M5_6(df.kcal_per_g_s, df.lmass_s)
	r5_6 = dhmc_sample(m5_6, t5_6; rng = Xoshiro(56))
	dhmc_summary(r5_6)
end

# ╔═╡ de35e1ad-91a2-5a64-bcad-d017b19a5048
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

# ╔═╡ fda0e506-a905-4b59-9e52-24ced0aef7c1
begin
	struct M5_7
		K::Vector{Float64}
		M::Vector{Float64}
		NC::Vector{Float64}
	end

	function (m::M5_7)(θ)
		(; a, bM, bN, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bM) +
			logpdf(Normal(0, 0.5), bN) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bM * m.M[i] + bN * m.NC[i], sigma), m.K[i])
		end
		lp
	end

	t5_7 = as((a = asℝ, bM = asℝ, bN = asℝ, sigma = asℝ₊))
end;

# ╔═╡ e8e6e0f5-c3ce-5160-af10-0b2a88c2c435
begin
	m5_7 = M5_7(df.kcal_per_g_s, df.lmass_s, df.neocortex_perc_s)
	r5_7 = dhmc_sample(m5_7, t5_7; rng = Xoshiro(57))
	dhmc_summary(r5_7)
end

# ╔═╡ c04113f6-c96e-5a7d-97e4-cf61625e0d69
md" #### Julia code snippet 5.39"

# ╔═╡ 778ca38d-7164-5d9d-a1e7-a163112a8168
begin
	(s1, p1) = plot_model_coef(["m5.5" => posterior_df(r5_5), "m5.6" => posterior_df(r5_6), "m5.7" => posterior_df(r5_7)], [:a, :bN, :bM];
		title="Masked relationships: bN & bM Normal estimates")
	p1
end

# ╔═╡ 306169cb-c8a1-5330-a09d-b0b184cd8b4a
s1

# ╔═╡ 78b64534-3098-5192-9a0e-2975d9bfd79a
begin
	data_df = DataFrame(M=df[!, :lmass_s])
	data_df.N = df[!, :neocortex_perc_s]
	data_df.K = df[:, :kcal_per_g_s]
	data_df
end

# ╔═╡ 45a5e976-1679-50ce-8e4d-ea59dd6340c6
dag5_7_1 = create_fci_dag("dag5_7_1", data_df, "DiGraph dag5_7 {M -> K; M -> N; N -> K;}");

# ╔═╡ 40d5c987-de96-5ad2-819f-318e2030a7ce
gvplot(dag5_7_1; title_g="Assumed generational model")

# ╔═╡ f2bf32ee-13bb-57cd-87a0-11f3bddcb44b
begin
	dag5_7_2 = create_fci_dag("dag5_7_2", data_df, "DiGraph dag5_7 {M -> K; N -> M; N -> K;}")
	gvplot(dag5_7_2; title_g="Assumed generational model")
end

# ╔═╡ a033b142-a586-56fb-979d-aeae093b9110
md" #### Julia code snippet 5.44"

# ╔═╡ 38c3a4d1-4fb7-57c5-8428-9db9e3e4ee01
md" All DAGs that imply the same conditional independencies, so data alone can't tell them apart:"

# ╔═╡ bf3a184f-f744-50c0-b0ec-5b69770b13ad
begin
	dag5_7 = DAG("dag{ M -> K <- N; M -> N }")
	MElist = equivalent_dags(dag5_7)
end

# ╔═╡ dc7805dc-d519-5b40-8c03-6cb3b21abbe6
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

# ╔═╡ 5fd4a9e8-6479-57b5-8811-6066692be961
md" #### Julia code snippet 5.40"

# ╔═╡ 44d2734c-33e3-5f5d-8d06-5338d3ab11bf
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

# ╔═╡ 4dc8ba38-6bac-501c-af4f-523c80650502
begin
	n = 100
	sim_data_df = DataFrame(:M => rand(Normal(), n),)
	sim_data_df.NC = [rand(Normal(sim_data_df[i, :M]), 1)[1] for i in 1:n]
	sim_data_df.K = [rand(Normal(sim_data_df[i, :NC] - sim_data_df[i, :M]), 1)[1] for i in 1:n]
	scale_df_cols!(sim_data_df, [:K, :M, :NC])
end;

# ╔═╡ 29750d1f-1c31-5caa-a2de-cee333afd1b2
md"""
m5.7_A has two outcomes, K and NC, each with its own regression:
"""

# ╔═╡ 4589812d-990f-59f3-a7a2-08818f49bb7c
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

# ╔═╡ ebf1ec3e-05ab-5d11-8963-12609d0892ab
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

# ╔═╡ 88810212-671e-5224-915b-cf3cec94d865
begin
	m5_7_A = M5_7_A(sim_data_df.K_s, sim_data_df.M_s, sim_data_df.NC_s)
	r5_7_A = dhmc_sample(m5_7_A, t5_7_A; rng = Xoshiro(571))
	dhmc_summary(r5_7_A)
end

# ╔═╡ f93dd593-2948-5207-b55f-30a6b3fd3d68
md" #### Julia code snippet 5.40"

# ╔═╡ da6f3251-60ce-5aa1-a08e-1f9dd977235a
a_seq = range(-2, stop=2, length=100);

# ╔═╡ 7ed1c8bd-4d3c-53bc-9187-3cc9c93e20db
md" #### Julia code snippet 5.41"

# ╔═╡ 83896fef-b9bc-5ef7-8675-7ac4fc9b00b4
post5_7_A_df = posterior_df(r5_7_A)

# ╔═╡ e026563a-bd07-568d-a683-407afe4bc295
m_sim, d_sim = simulate(post5_7_A_df, [:aNC, :bMNC, :sigma_NC], a_seq, [:a, :bM, :bN, :sigma]);

# ╔═╡ ca508ec8-c0bd-5a30-98c6-c41cf774fde0
md" #### Julia code snippet 5.42"

# ╔═╡ db1820eb-0be1-5a0c-a974-f93044e4b421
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

# ╔═╡ ba234a73-c40e-51af-8ad8-c229b9c74664
md" ##### NC -> K"

# ╔═╡ 18b512d7-0a9e-59cb-92f8-4ab6c8c72735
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

# ╔═╡ 00f2ed9f-74c1-5331-8845-b39f0f4bf67a
nc_k_sim

# ╔═╡ 775bed18-420c-5e1d-957e-a8fd18f3bbab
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

# ╔═╡ cc39ce37-2573-5317-80b2-5d8157ea35b0
md" #### Julia code snippet 5.41-42"

# ╔═╡ a23f2aa8-2b02-5164-b5de-b87ef6f47416
Nobs = 10000;

# ╔═╡ 3f043a51-dfa6-5469-b8e5-f395657a0f96
let
	# M -> K <- N
	# M -> N
	M = rand(Normal(), Nobs)
	N = [rand(Normal(x), 1)[1] for x in M]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global dfMN = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ a07ddd10-9c30-549a-9f78-3fe8b58a9346
let
	# M -> K <- N
	# N -> M
	N = rand(Normal(), Nobs)
	M = [rand(Normal(x), 1)[1] for x in N]
	K = [rand(Normal(x), 1)[1] for x in N .- M]
	global dfNM = DataFrame(:N => N, :M => M, :K => K)
end

# ╔═╡ bb556840-7cb8-561b-a465-d214e17bee79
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

# ╔═╡ aefb2060-7af8-5d90-9ba7-70910876a1fb
begin
	d1_str = "DiGraph d1 {M->K; M->N; N->K;}"
	d1 = create_pcalg_gauss_dag("d1", dfMN, d1_str)
end;

# ╔═╡ 6becc40d-5a71-5c27-8036-54727b70136f
g_MN = pcalg(dfMN, 0.25, gausscitest)

# ╔═╡ a59f9130-5b4f-5d6e-97d0-ef3bbe0e8d1d
g_oracle_MN = fcialg(3, dseporacle, d1.g)

# ╔═╡ ccb47616-fef2-5941-8953-5db8e618a58a
g_gauss_MN = fcialg(dfMN, 0.05, gausscitest)

# ╔═╡ 5b1cfd1f-812a-5b39-aba7-bf318d105820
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

# ╔═╡ 72eb5169-9bfd-5327-82a1-01c94e6d456d
begin
	d2_str = "DiGraph d2 {M->K; N->M; N->K;}"
	d2 = create_pcalg_gauss_dag("d2", dfNM, d2_str)
end;

# ╔═╡ df16e953-b16a-535e-877e-ba75a9988d93
g_NM = pcalg(dfNM, 0.25, gausscitest)

# ╔═╡ ca64eadb-8ae1-5842-9587-ee688de0dcc1
g_oracle_NM = fcialg(3, dseporacle, d2.g)

# ╔═╡ 1de711dc-a197-5dd0-b4b0-0a1a748a74d1
g_gauss_NM = fcialg(dfNM, 0.05, gausscitest)

# ╔═╡ fad70f15-d42e-5344-834e-cd2fbbec1096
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

# ╔═╡ 8f319bdd-182e-5aa9-901f-ec5b53a7e7f9
begin
	d3_str = "DiGraph d1 {M->K; M->N; N->K;}"
	d3 = create_pcalg_gauss_dag("d3", dfMUN, d1_str)
end;

# ╔═╡ 42e1db21-470f-5e52-892b-2f0340f7090a
g_MUN = pcalg(dfMUN, 0.25, gausscitest)

# ╔═╡ da3ac01a-59c6-5315-a777-0b1fef8be5e4
g_oracle_MUN = fcialg(3, dseporacle, d3.g)

# ╔═╡ 437ae203-2613-5895-ae38-6c8fcbb250ce
g_gauss_MUN = fcialg(dfMUN, 0.05, gausscitest)

# ╔═╡ 27dc174d-823f-5aba-80a9-cfa3a84624a8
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

# ╔═╡ 1da48bb9-e400-5714-9335-b23806958c10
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

# ╔═╡ 1f87ee10-436a-5019-bd2e-069f278c0dd8
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ cdaee5ca-97fc-4491-9ed9-583b333a7788
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ d24b1a5f-7e1d-41a5-aa7c-81aaa2782dcc
if compare_stan
	using CmdStan
end

# ╔═╡ 68aa1b0b-ab31-5634-a0a0-71aa70ea23f9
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

# ╔═╡ f5bb66ac-11a4-57f0-8923-e159982c6178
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

# ╔═╡ 1fabbf3c-a72e-5342-9904-1f4b7c781f81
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

# ╔═╡ 77d3cebc-19d3-55cf-8aa5-7f36b2166e55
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

# ╔═╡ 4babf529-64e3-5381-8bee-08f29ccf4489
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

# ╔═╡ 58c986ae-6cba-52e5-af5e-5b3be9796ae0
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

# ╔═╡ 129d2415-dfcc-55a6-b8e6-caf4b7aed859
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

# ╔═╡ c1b90e06-0262-5f87-8397-5c222873f50a
if compare_stan
	stan_models = [
		("m5.5_draft", stan_5_5_draft, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_draft_df),
		("m5.5.1", stan5_5_1, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_1_df),
		("m5.5.2", stan5_5_2, (N = 17, K = df.kcal_per_g_s, LM = df.lmass_s), post5_5_2_df),
		("m5.5", stan5_5, (N = 17, K = df.kcal_per_g_s, NC = df.neocortex_perc_s), post5_5_df),
		("m5.6", stan5_6, (N = 17, K = df.kcal_per_g_s, M = df.lmass_s), post5_6_df),
		("m5.7", stan5_7, (N = 17, K = df.kcal_per_g_s, M = df.lmass_s, NC = df.neocortex_perc_s), post5_7_df),
		("m5.7_A", stan5_7_A, (N = size(sim_data_df, 1), K = sim_data_df.K_s, M = sim_data_df.M_s, NC = sim_data_df.NC_s), post5_7_A_df),
	]
end

# ╔═╡ 760e721f-b62a-5cb4-9d10-33c9272dc312
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ 4a68ecce-c1a7-5239-8180-9051fffa0fac
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 057bd269-5492-559e-a608-e80f619899cd
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ e0b8e784-7235-5eaf-8a18-155a042e1c3f
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ f5ea1d03-443f-54d8-a79f-b70a3bc6dcfe
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 0322370b-8ee3-5fb8-a371-1915b58efbc2
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═36d8ab9e-e470-58d4-bf1a-3d58bcc93a30
# ╠═aeecc298-77de-5ee8-b918-44d431d5ef5f
# ╠═afc51039-2b3d-5811-a157-c7bf78f743d2
# ╟─6d412a58-e9b3-54fc-b33d-6608d624c9ce
# ╟─b2127533-abb9-5a61-a44a-33149fce8536
# ╠═dd7b059b-5ad3-5379-adad-3386bb43935b
# ╟─f03eec94-cf3e-539c-8644-de19e785fc0e
# ╠═1853c2d6-7d92-5763-83e0-da24b101d1c2
# ╟─04fac6f5-061d-57e9-baba-60cb2944c06e
# ╟─526d81da-1f98-5177-8d68-67313be6e644
# ╠═23c9fb23-1da9-5a19-a41e-da09c442b417
# ╟─c10a524e-f17b-5ed1-abd0-f08d85719a89
# ╟─030109d5-ac0c-5ec9-a8bc-ec66ed6cd825
# ╟─5939fc75-b3a1-51f9-832c-775a79612f7a
# ╟─27081760-a584-54ea-b94f-0cc0a1a4656f
# ╠═0cdc9de4-2c5d-4784-842f-30092efb69d7
# ╠═19e10296-fc4a-5b8b-ab18-092bd66d4f20
# ╠═45e70102-8e7a-529b-b690-4a8563d5873e
# ╟─b19ace58-b9d2-53c6-9ae5-0a68831f10b7
# ╟─c1900d8c-a432-53cd-82d1-1f56f45fb6b7
# ╠═214eac6a-a188-5348-9852-9c4fda19c10c
# ╟─3ce646d6-3ab3-551f-b966-5ff49fe24798
# ╟─18b46c78-b231-5f82-a1f4-cdcfc791afa6
# ╟─62853034-5b6f-55b9-9f6a-5630fb7a163a
# ╠═99dd6fcc-424e-4c2b-8315-5de1a6ae3335
# ╠═1513b2b9-3f9d-5a3b-8b90-475d7b40aa0c
# ╠═75a43957-a856-51c3-a64e-51aceb25a55f
# ╟─2086217c-9644-592b-b654-282f18b16638
# ╠═06199ce1-9634-4e82-97db-94d18aa290e6
# ╠═a53a727d-5c02-5113-8ae4-fcb0081f4aae
# ╠═4f933d96-de11-523c-829d-bd2b304ca207
# ╟─806f1a82-b735-5ac1-abed-aef2a9c63995
# ╠═f9182311-4a6f-553a-9f2f-59a086977db9
# ╠═0f0fe84b-844e-5832-b93e-e3d46e3dc915
# ╟─411257d7-5826-584f-8c6c-4f82a5fda623
# ╠═8d43605e-3fc2-49c0-9d53-e71ff0497dd5
# ╠═770b08fc-5768-539a-be0a-ba242d6dafb0
# ╟─c6facf85-60e2-541e-82e6-7d06ebb607e3
# ╠═afb2f4f8-8aed-4a75-b5d9-c1afbd80abe2
# ╠═832b2547-5114-5e73-8424-590a2bd9f516
# ╟─de35e1ad-91a2-5a64-bcad-d017b19a5048
# ╠═fda0e506-a905-4b59-9e52-24ced0aef7c1
# ╠═e8e6e0f5-c3ce-5160-af10-0b2a88c2c435
# ╟─c04113f6-c96e-5a7d-97e4-cf61625e0d69
# ╠═778ca38d-7164-5d9d-a1e7-a163112a8168
# ╠═306169cb-c8a1-5330-a09d-b0b184cd8b4a
# ╠═78b64534-3098-5192-9a0e-2975d9bfd79a
# ╠═45a5e976-1679-50ce-8e4d-ea59dd6340c6
# ╠═40d5c987-de96-5ad2-819f-318e2030a7ce
# ╠═f2bf32ee-13bb-57cd-87a0-11f3bddcb44b
# ╟─a033b142-a586-56fb-979d-aeae093b9110
# ╟─38c3a4d1-4fb7-57c5-8428-9db9e3e4ee01
# ╠═bf3a184f-f744-50c0-b0ec-5b69770b13ad
# ╠═dc7805dc-d519-5b40-8c03-6cb3b21abbe6
# ╟─5fd4a9e8-6479-57b5-8811-6066692be961
# ╠═44d2734c-33e3-5f5d-8d06-5338d3ab11bf
# ╠═4dc8ba38-6bac-501c-af4f-523c80650502
# ╟─29750d1f-1c31-5caa-a2de-cee333afd1b2
# ╟─4589812d-990f-59f3-a7a2-08818f49bb7c
# ╠═ebf1ec3e-05ab-5d11-8963-12609d0892ab
# ╠═88810212-671e-5224-915b-cf3cec94d865
# ╟─f93dd593-2948-5207-b55f-30a6b3fd3d68
# ╠═da6f3251-60ce-5aa1-a08e-1f9dd977235a
# ╟─7ed1c8bd-4d3c-53bc-9187-3cc9c93e20db
# ╠═83896fef-b9bc-5ef7-8675-7ac4fc9b00b4
# ╠═e026563a-bd07-568d-a683-407afe4bc295
# ╟─ca508ec8-c0bd-5a30-98c6-c41cf774fde0
# ╠═db1820eb-0be1-5a0c-a974-f93044e4b421
# ╟─ba234a73-c40e-51af-8ad8-c229b9c74664
# ╠═18b512d7-0a9e-59cb-92f8-4ab6c8c72735
# ╠═00f2ed9f-74c1-5331-8845-b39f0f4bf67a
# ╠═775bed18-420c-5e1d-957e-a8fd18f3bbab
# ╟─cc39ce37-2573-5317-80b2-5d8157ea35b0
# ╠═a23f2aa8-2b02-5164-b5de-b87ef6f47416
# ╠═3f043a51-dfa6-5469-b8e5-f395657a0f96
# ╠═a07ddd10-9c30-549a-9f78-3fe8b58a9346
# ╠═bb556840-7cb8-561b-a465-d214e17bee79
# ╠═aefb2060-7af8-5d90-9ba7-70910876a1fb
# ╠═6becc40d-5a71-5c27-8036-54727b70136f
# ╠═a59f9130-5b4f-5d6e-97d0-ef3bbe0e8d1d
# ╠═ccb47616-fef2-5941-8953-5db8e618a58a
# ╠═5b1cfd1f-812a-5b39-aba7-bf318d105820
# ╠═72eb5169-9bfd-5327-82a1-01c94e6d456d
# ╠═df16e953-b16a-535e-877e-ba75a9988d93
# ╠═ca64eadb-8ae1-5842-9587-ee688de0dcc1
# ╠═1de711dc-a197-5dd0-b4b0-0a1a748a74d1
# ╠═fad70f15-d42e-5344-834e-cd2fbbec1096
# ╠═8f319bdd-182e-5aa9-901f-ec5b53a7e7f9
# ╠═42e1db21-470f-5e52-892b-2f0340f7090a
# ╠═da3ac01a-59c6-5315-a777-0b1fef8be5e4
# ╠═437ae203-2613-5895-ae38-6c8fcbb250ce
# ╠═27dc174d-823f-5aba-80a9-cfa3a84624a8
# ╠═1da48bb9-e400-5714-9335-b23806958c10
# ╟─1f87ee10-436a-5019-bd2e-069f278c0dd8
# ╠═cdaee5ca-97fc-4491-9ed9-583b333a7788
# ╠═d24b1a5f-7e1d-41a5-aa7c-81aaa2782dcc
# ╠═68aa1b0b-ab31-5634-a0a0-71aa70ea23f9
# ╠═f5bb66ac-11a4-57f0-8923-e159982c6178
# ╠═1fabbf3c-a72e-5342-9904-1f4b7c781f81
# ╠═77d3cebc-19d3-55cf-8aa5-7f36b2166e55
# ╠═4babf529-64e3-5381-8bee-08f29ccf4489
# ╠═58c986ae-6cba-52e5-af5e-5b3be9796ae0
# ╠═129d2415-dfcc-55a6-b8e6-caf4b7aed859
# ╠═c1b90e06-0262-5f87-8397-5c222873f50a
# ╠═760e721f-b62a-5cb4-9d10-33c9272dc312
# ╠═4a68ecce-c1a7-5239-8180-9051fffa0fac
# ╟─057bd269-5492-559e-a608-e80f619899cd
# ╠═e0b8e784-7235-5eaf-8a18-155a042e1c3f
# ╟─f5ea1d03-443f-54d8-a79f-b70a3bc6dcfe
# ╠═0322370b-8ee3-5fb8-a371-1915b58efbc2
