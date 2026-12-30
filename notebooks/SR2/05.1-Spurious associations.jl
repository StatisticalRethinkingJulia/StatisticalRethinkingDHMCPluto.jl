### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 69502c77-8b1e-54cd-99a2-23b88f36c051
using Pkg

# ╔═╡ 5e2a056e-86e7-5ed4-8ab6-61f406252e2d
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 8509a9b1-3713-5a59-9a24-a4aa908192a0
begin
	# Notebook specific
	using GLM

	# Graphics related
	using CairoMakie
	using LaTeXStrings

	# Causal inference support
	using CausalInference

	# DAG graphics support
	using GraphViz

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ d833d9e8-ea11-57ad-bc84-d5b0b8c8c571
md" ## 5.1 - Spurious associations (DynamicHMC)."

# ╔═╡ 15796b6f-08b8-5a73-b3fc-7b7a0f74907a
md" #### Julia code snippet 5.1"

# ╔═╡ 3f46193b-2efc-5147-bf9a-f88e634ff146
md" ##### Set page layout for notebook."

# ╔═╡ 21edd93f-b0a7-5213-aec7-ea09efe9d466
notebook_layout(left = "max(5px, 3%)", right = "max(5px, 6%)")

# ╔═╡ be279d40-ffec-563a-9b3a-800c3e8cf07a
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim=';');
	scale_df_cols!(waffles, [:Marriage, :MedianAgeMarriage, :Divorce])
	waffles.Whpm = waffles.WaffleHouses./waffles.Population
	waffles[:, [:Loc, :Population, :Marriage, :MedianAgeMarriage, :Divorce, :Divorce_s]]
end

# ╔═╡ dcc47353-cb91-5e78-81cf-6494815b7900
describe(waffles)

# ╔═╡ 13a90794-bdc9-58a9-a4af-207d51ae2f74
md"""
##### The DynamicHMC models

Each Stan model of the CmdStan notebook is directly followed by its DynamicHMC version. The `data` block becomes the fields of a struct, the `model` block its log density, and the `parameters` block a transformation: `asℝ` for an unconstrained parameter, `asℝ₊` for a positive one. Stan's `exponential(1)` is a rate; Julia's `Exponential` takes the scale, which is the same for a rate of 1.

Many models of chapters 5 and 6 have the same form: an outcome, an intercept `a`, one slope per predictor, and `sigma`. They are written out here to show each model next to its Stan version. For your own models of this form, StatisticalRethinking.jl has a shortcut, `Regression`. With it, m5.3 below would be:

```julia
m5_3 = Regression(D, (bA = A, bM = M), 0.2, 0.5)   # prior sds of a and of the slopes
r5_3 = dhmc_sample(m5_3, transformation(m5_3))
```
"""

# ╔═╡ d1f5d74b-8f13-51ce-8925-80aace39a98b
md"""
The Stan model `stan5_0` of the CmdStan notebook:

```stan
	data {
		int < lower = 1 > N; // Sample size
		vector[N] W; // Predictor WaffleHouse per million
		vector[N] D; // Outcome Divirce rate
	}

	parameters {
		real a; // Intercept
		real bW; // Slope (regression coefficients)
		real < lower = 0 > sigma; 
	}

	model {
		vector[N] mu;               // mu is a vector
		mu = a + bW * W;
		a ~ normal(0, 5);         // Priors
		bW ~ normal(0, 5);
		sigma ~ exponential(1);
		D ~ normal(mu, sigma);
	}
```
"""

# ╔═╡ 75bd4a66-71ff-4845-8344-dc3086867ac3
begin
	struct M5_0
		D::Vector{Float64}
		W::Vector{Float64}
	end

	function (m::M5_0)(θ)
		(; a, bW, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 5), a) + logpdf(Normal(0, 5), bW) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + bW * m.W[i], sigma), m.D[i])
		end
		lp
	end

	t5_0 = as((a = asℝ, bW = asℝ, sigma = asℝ₊))
end;

# ╔═╡ ab3228fe-424c-59a0-9d95-f8e2bc689b38
begin
	m5_0 = M5_0(waffles.Divorce, waffles.Whpm)
	r5_0 = dhmc_sample(m5_0, t5_0; rng = Xoshiro(50))
	dhmc_summary(r5_0)
end

# ╔═╡ c432a521-5f69-5493-830a-14456c4b0c97
begin
	post5_0_df = posterior_df(r5_0)
	ms5_0 = model_summary(post5_0_df, [:a, :bW, :sigma])
end

# ╔═╡ 0c1e93a4-e469-59ec-823a-52e1b22b8669
post5_0_df

# ╔═╡ 6addb0fc-5b2a-56e0-9be5-2dbce75e6633
md" #### Julia code snippet 5.2"

# ╔═╡ 02c22e09-3a71-511f-ad65-ed6477d5fc3c
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="WaffleHouses per million", ylabel="Divorce rate", title="Figure 5.1")
	x_range = 0:0.1:50
	lines!(x_range, summary_value(ms5_0, :a, :mean) .+ summary_value(ms5_0, :bW, :mean) .* x_range)
	res = link(post5_0_df, (r, x) -> r.a + r.bW * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	band!(x_range, l, u; color=(:grey, 0.3))
	scatter!(waffles.Whpm, waffles.Divorce)
	for state in ["AR", "AL", "GA", "SC", "ME", "NJ"]
		for row in eachrow(waffles[waffles.Loc .== state, : ])
			xpos = row.WaffleHouses/row.Population
			text!(row.Loc; position=(row.Whpm + 0.4, row.Divorce))
		end
	end
	f
end

# ╔═╡ ca2dc0e3-01a5-5a44-8a37-eb5ba0bf2b8b
waffles[waffles.Loc .== ["GA"], :]

# ╔═╡ 63ed142d-5484-52e3-95c8-a9befee8f57a
md" #### Julia code snippet 5.3-4"

# ╔═╡ 969f7cd8-0dc4-5801-b630-a17f0eddf56d
md"""
The Stan model `stan5_1_1` of the CmdStan notebook:

```stan
	data {
	 int < lower = 1 > N; // Sample size
	 vector[N] A; // Predictor
	}

	parameters {
	 real a; // Intercept
	 real bA; // Slope (regression coefficients)
	 real < lower = 0 > sigma;    // Error SD
	}

	model {
	  vector[N] mu;               // mu is a vector
	  mu = a + bA * A;
	  a ~ normal(0, 0.2);         // Priors
	  bA ~ normal(0, 0.5);
	  sigma ~ exponential(1);
	}
```
"""

# ╔═╡ e013a686-ff32-46b0-8e33-c0d20d986f6d
begin
	# No likelihood, so no data: the model samples the priors
	struct M5_1_1 end

	function (m::M5_1_1)(θ)
		(; a, bA, sigma) = θ
		# Priors
		logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bA) + logpdf(Exponential(1), sigma)
	end

	t5_1_1 = as((a = asℝ, bA = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 535e77eb-879b-5495-81f5-575b3d9d1268
begin
	m5_1_1 = M5_1_1()
	r5_1_1 = dhmc_sample(m5_1_1, t5_1_1; rng = Xoshiro(511))
	dhmc_summary(r5_1_1)
end

# ╔═╡ 5d1c1d39-2a61-54e6-ac6f-6aac8d3cea50
begin
	priors5_1_1_df = posterior_df(r5_1_1)
	ms5_1_1 = model_summary(priors5_1_1_df, [:a, :bA, :sigma])
end

# ╔═╡ f113f2dc-2abe-57f9-80a8-b6d4dc943de4
md" #### Julia code snippet 5.5"

# ╔═╡ a6ed07a5-b9d6-5f67-9eea-ae3637a9455e
md" ##### Plot priors of the intercept (`:a`) and the slope (`:bA`)."

# ╔═╡ 07299d9e-2f2e-5481-9733-870892c9b5df
let
	xi = -3.0:0.1:3.0

	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Medium age marriage (scaled)", ylabel="Divorce rate (scaled)",
		title="Showing 50 regression lines")

	for i in 1:50
		local yi = mean(priors5_1_1_df[i, :a]) .+ priors5_1_1_df[i, :bA] .* xi
		lines!(xi, yi, color=:lightgrey)
	end
	scatter!(waffles[:, :MedianAgeMarriage_s], waffles[!, :Divorce_s], color=:darkblue)

	f
end

# ╔═╡ 296c84f3-2d98-569c-a406-26b25c8e28a5
md"""
The Stan model `stan5_1` of the CmdStan notebook:

```stan
	data {
	 int < lower = 1 > N; // Sample size
	 vector[N] D; // Outcome
	 vector[N] A; // Predictor
	}

	parameters {
	 real a; // Intercept
	 real bA; // Slope (regression coefficients)
	 real < lower = 0 > sigma;    // Error SD
	}

	model {
	  vector[N] mu;               // mu is a vector
	  a ~ normal(0, 0.2);         // Priors
	  bA ~ normal(0, 0.5);
	  sigma ~ exponential(1);
	  mu = a + bA * A;
	  D ~ normal(mu , sigma);   // Likelihood
	}
```
"""

# ╔═╡ 71cd4605-0535-4b52-84e6-aa8edfdce2db
begin
	struct M5_1
		D::Vector{Float64}
		A::Vector{Float64}
	end

	function (m::M5_1)(θ)
		(; a, bA, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bA) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + bA * m.A[i], sigma), m.D[i])
		end
		lp
	end

	t5_1 = as((a = asℝ, bA = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 9845d571-f763-5cf6-bdf3-839ee8f546f9
begin
	m5_1 = M5_1(waffles.Divorce_s, waffles.MedianAgeMarriage_s)
	r5_1 = dhmc_sample(m5_1, t5_1; rng = Xoshiro(51))
	dhmc_summary(r5_1)
end

# ╔═╡ 2cd136c1-1e39-5186-aff6-fa954acbd5b8
begin
	post5_1_df = posterior_df(r5_1)
	ms5_1 = model_summary(post5_1_df, [:a, :bA, :sigma])
end

# ╔═╡ 7ff2c7bf-135e-5035-82b0-b01bb63a5e97
let
	xi = -3.0:0.1:3.0

	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Medium age marriage (scaled)", ylabel="Divorce rate (scaled)",
		title="Showing 50 regression lines")

	for i in 1:50
		local yi = mean(post5_1_df[i, :a]) .+ post5_1_df[i, :bA] .* xi
		lines!(xi, yi, color=:lightgrey)
	end
	scatter!(waffles[:, :MedianAgeMarriage_s], waffles[!, :Divorce_s], color=:darkblue)

	f
end

# ╔═╡ 8f70aba9-01da-5876-aadb-3ddff693acd0
md" #### Julia code snippet 5.6"

# ╔═╡ 8dc64906-9594-5af4-82d4-29c61c86eb37
md"""
The Stan model `stan5_2` of the CmdStan notebook:

```stan
	data {
	 int < lower = 1 > N; // Sample size
	 vector[N] D; // Outcome (Divorce rate standardized)
	 vector[N] M; // Predictor (Marriage rate standardized)
	}

	parameters {
	 real a; // Intercept
	 real bM; // Slope (regression coefficients)
	 real < lower = 0 > sigma;    // Error SD
	}

	model {
	  vector[N] mu;               // mu is a vector
	  a ~ normal(0, 0.2);         // Priors
	  bM ~ normal(0, 0.5);
	  sigma ~ exponential(1);
	  mu = a + bM * M;
	  D ~ normal(mu , sigma);   // Likelihood
	}
```
"""

# ╔═╡ 01287bb9-1903-473e-b6c9-72040fde5ec2
begin
	struct M5_2
		D::Vector{Float64}
		M::Vector{Float64}
	end

	function (m::M5_2)(θ)
		(; a, bM, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bM) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + bM * m.M[i], sigma), m.D[i])
		end
		lp
	end

	t5_2 = as((a = asℝ, bM = asℝ, sigma = asℝ₊))
end;

# ╔═╡ e6074ba6-ceb4-50f8-ae33-f50a19ac8324
begin
	m5_2 = M5_2(waffles.Divorce_s, waffles.Marriage_s)
	r5_2 = dhmc_sample(m5_2, t5_2; rng = Xoshiro(52))
	dhmc_summary(r5_2)
end

# ╔═╡ 7574095e-6356-5385-8a2c-f22345b0862f
begin
	post5_2_df = posterior_df(r5_2)
	ms5_2 = model_summary(post5_2_df, [:a, :bM, :sigma])
end

# ╔═╡ 0886bc2f-a0f4-5c71-a594-a327a4f6fa36
let
	xi = -2.0:0.1:3.0

	f = Figure(;size=default_figure_resolution)

	# Rescale axis
	scale_factor_x = [mu * std(waffles.Marriage) + mean(waffles.Marriage) for mu in -2:2:2]
	xtick_labels = string.(round.(scale_factor_x, digits=2))
	scale_factor_y = [mu * std(waffles.Divorce) + mean(waffles.Divorce) for mu in -2:1:2]
	ytick_labels = string.(round.(scale_factor_y, digits=2))

	ax = Axis(f[1, 1]; xlabel="Marriage rate (scaled)", ylabel="Divorce rate (scaled)",
		title="Showing 50 regression lines",
		xticks=(-2:2:2, xtick_labels), 
		yticks=(-2:1:2, ytick_labels))
	
	for i in 1:50
		local yi = post5_2_df[i, :a] .+ post5_2_df[i, :bM] .* xi
		lines!(xi, yi, color=:lightgrey)
	end
	lines!(xi, summary_value(ms5_2, :a, :mean) .+ summary_value(ms5_2, :bM, :mean) .* xi; color=:darkred)
	scatter!(waffles[:, :Marriage_s], waffles[!, :Divorce_s], color=:darkblue)

	xi = -2.5:0.1:3.0

	# Rescale axis
	scale_factor_x = [mu * std(waffles.MedianAgeMarriage) + mean(waffles.MedianAgeMarriage) for mu in -2:2:2]
	xtick_labels = string.(round.(scale_factor_x, digits=2))
	scale_factor_y = [mu * std(waffles.Divorce) + mean(waffles.Divorce) for mu in -2:1:2]
	ytick_labels = string.(round.(scale_factor_y, digits=2))
	
	ax = Axis(f[1, 2]; xlabel="Medium age marriage (scaled)", ylabel="Divorce rate (scaled)",
		title="Showing 50 regression lines",
		xticks=(-2:2:2, xtick_labels), 
		yticks=(-2:1:2, ytick_labels))


	for i in 1:50
		local yi = mean(post5_1_df[i, :a]) .+ post5_1_df[i, :bA] .* xi
		lines!(xi, yi, color=:lightgrey)
	end
	lines!(xi, summary_value(ms5_1, :a, :mean) .+ summary_value(ms5_1, :bA, :mean) .* xi; color=:darkred)
	scatter!(waffles[:, :MedianAgeMarriage_s], waffles[!, :Divorce_s], color=:darkblue)

	f
end

# ╔═╡ c2a423b9-ea90-5058-b2d9-e300fdc0e382
md" #### Julia code snippet 5.7"

# ╔═╡ 2cf55fe3-c445-55ad-b517-b920b7fa60c5
md" ### Using CausalInference.jl and Graphiz.jl"

# ╔═╡ 46b55380-eb7d-5718-abda-5987273f604a
let
	A = waffles.MedianAgeMarriage_s
	M = waffles.Marriage_s
	D = waffles.Divorce_s
	global p = 0.01
	global X = [A M D]
	global dfAMD = DataFrame(A=A, M=M, D=D)
end;

# ╔═╡ 03cd286f-cf74-5348-ac80-be4e21f44d83
begin
	dag_1_edges = "DiGraph DAG_1 {A -> M; M -> D; A -> D;}"
	dag_1 = create_fci_dag("DAG_1", dfAMD, dag_1_edges)
	gvplot(dag_1)
end

# ╔═╡ 34263245-dd90-5fe0-9d0a-ff1185683bca
dag_1.g.fadjlist

# ╔═╡ 9b495665-7d94-5987-aec0-982f81fb04fe
md" ##### Check d-separation between A, M and D"

# ╔═╡ 8840a262-c9bf-52c4-9c08-58227c745bd8
dsep(dag_1, :A, :M; verbose=true)

# ╔═╡ ea281f4f-7748-5f00-8226-b9746a7405e9
dsep(dag_1, :A, :M, [:D])

# ╔═╡ 8741d340-93ab-517c-87c9-fec66a8b0713
dsep(dag_1, :A, :D, [:M])

# ╔═╡ 4794eba6-b48e-5128-82e2-5a1593458c09
dsep(dag_1, :M, :D, [:A]; verbose=true)

# ╔═╡ 4b7cf115-4554-574a-9f0b-f3ccde670c73
begin
	dag_2_edges = "DiGraph DAG_2 {A -> M; A -> D;}"
	dag_2 = create_fci_dag("DAG_2", dfAMD, dag_2_edges)
	gvplot(dag_2)
end

# ╔═╡ 8c47b180-d9f1-5fe3-9c59-80f6d9806931
md" ##### Check d-separation between M and D in DAG_2."

# ╔═╡ 49f2cc23-63e5-57b2-9969-8da97ee94484
dsep(dag_2, :D, :M, Symbol[], verbose=true)

# ╔═╡ 5e0138e2-aa6e-5837-94da-dc85031ee35c
dsep(dag_2, :A, :M, [:D]; verbose=true)

# ╔═╡ 9ce0bf35-7f08-5125-916a-49a7a36542a8
md" ###### Check d-separation between M and D conditioned on A"

# ╔═╡ 8c5001c2-31b4-5b48-880e-1dcfdf384cc7
dsep(dag_2, :M, :D, [:A]; verbose=true)

# ╔═╡ bedf73f6-dd65-5494-a176-82a50b2f5ebd
md" #### Julia code snippet 5.8"

# ╔═╡ c23b8334-fef6-574c-8251-59161aa52ce8
md" The conditional independencies a DAG implies, as R's `impliedConditionalIndependencies()` lists them:"

# ╔═╡ f65546a9-4372-57a5-be6a-890348e65053
begin
	DMA_dag2 = DAG("dag{ D <- A -> M }")
	implied_independencies(DMA_dag2)
end

# ╔═╡ bed05a5a-1aae-511c-80fe-59755d314ea1
md" #### Julia code snippet 5.9"

# ╔═╡ 4e41ba30-c844-56d3-a7aa-95f73aeb3824
begin
	DMA_dag1 = DAG("dag{ D <- A -> M -> D }")
	implied_independencies(DMA_dag1)
end

# ╔═╡ 250b93bc-beec-52f3-b6cf-2d1ad56aa2e4
md" `DMA_dag1` implies no conditional independencies, so the data can't rule it out."

# ╔═╡ 7bbf1733-a312-515a-bb80-87bf3c71f068
md" #### Use WaffleHouses data"

# ╔═╡ fc14245a-1003-5002-9f59-c3e271c17ab5
dag_1.covm

# ╔═╡ 2a4ab498-0fcf-533e-a33d-1d6e47faacbb
@time est_g = pcalg(dfAMD, 0.01, gausscitest)

# ╔═╡ bc5be2bb-8f21-5d70-af62-f4d5b7930cf2
est_g

# ╔═╡ deb322bc-65b7-5b18-ab18-763305e58a9e
est_g.fadjlist

# ╔═╡ 150ec177-0fc0-58c3-b7c6-7e1d56215986
est_g_edges = [(:A, :M), (:A, :D), (:M, :A), (:D, :A)];

# ╔═╡ 44a4948a-d361-52af-8de9-8e78cebcc9d5
md" #### Julia code snippet 5.10"

# ╔═╡ ec89fffe-0d5e-57dd-9e33-c1f97c512417
md"""
The Stan model `stan5_3` of the CmdStan notebook:

```stan
data {
  int N;
  vector[N] D;
  vector[N] M;
  vector[N] A;
}
parameters {
  real a;
  real bA;
  real bM;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + + bA * A + bM * M;
  a ~ normal( 0 , 0.2 );
  bA ~ normal( 0 , 0.5 );
  bM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
```
"""

# ╔═╡ ae404399-17ef-40e7-9903-cc577f4d3f1b
begin
	struct M5_3
		D::Vector{Float64}
		A::Vector{Float64}
		M::Vector{Float64}
	end

	function (m::M5_3)(θ)
		(; a, bA, bM, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bA) +
			logpdf(Normal(0, 0.5), bM) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + bA * m.A[i] + bM * m.M[i], sigma), m.D[i])
		end
		lp
	end

	t5_3 = as((a = asℝ, bA = asℝ, bM = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 90ac4caf-8bb7-55d7-a8d0-051416a1b38d
begin
	m5_3 = M5_3(waffles.Divorce_s, waffles.MedianAgeMarriage_s, waffles.Marriage_s)
	r5_3 = dhmc_sample(m5_3, t5_3; rng = Xoshiro(53))
	dhmc_summary(r5_3)
end

# ╔═╡ 6c045f71-bd3e-5801-9598-929ab449a9a7
begin
	post5_3_df = posterior_df(r5_3)
	ms5_3 = model_summary(post5_3_df, [:a, :bA, :bM, :sigma])
end

# ╔═╡ 3710906b-bb63-5466-9c2d-d20f51706155
md" #### Julia code snippet 5.11"

# ╔═╡ 60013c87-e2a9-5a53-89af-3ce7ce8e8649
md"
!!! note
Once we know median age at marriage (A) for a State, there is limited or no additional predictive power in also knowing the rate of marriage (M) in that State. See above result for `dsep(dag_2, :M, :D, [:A]; verbose=true)`.
"

# ╔═╡ 15885334-af2e-5036-b922-6e37a7001974
begin
	(s1, f1) = plot_model_coef(["m5.1" => post5_1_df, "m5.2" => post5_2_df, "m5.3" => post5_3_df], [:bA, :bM, :sigma]; 
		title="Comparison of coefficient bA and bM locations and ranges for models m5.1, m5.2 and m5.3.")
	f1
end

# ╔═╡ 3d6bbc3d-7970-50bf-8f64-b0fdbb12130f
md" #### Julia code snippet 5.12"

# ╔═╡ 20bc21ae-e08c-5ad1-83e8-a571c56941d9
let
	N = 50
	age = rand(Normal(), N)
	global sim5_12 = DataFrame(
		age = age,
		mar = [rand(Normal(-a, 1), 1)[1] for a in age],
		div = [rand(Normal(a, 1), 1)[1] for a in age]
	)
end

# ╔═╡ 451e2990-d602-5edf-a56a-74c5e6d531dd
let
	mar = [rand(Normal(s, 1), 1)[1] for s in sim5_12.age .+ sim5_12.mar]
end

# ╔═╡ 2942e94e-7c1c-552b-a6f3-beb20085d698
md" #### Julia code snippet 5.13"

# ╔═╡ 7d7820c6-4edd-58c1-807b-d9ecc1b489e2
md"""
The Stan model `stan5_4` of the CmdStan notebook:

```stan
data {
  int N;
  vector[N] M;
  vector[N] A;
}
parameters {
  real a;
  real bAM;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + bAM * A;
  a ~ normal( 0 , 0.2 );
  bAM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  M ~ normal( mu , sigma );
}
```
"""

# ╔═╡ 3fa872b3-35f9-49d9-9a32-f348ccc77543
begin
	struct M5_4
		M::Vector{Float64}
		A::Vector{Float64}
	end

	function (m::M5_4)(θ)
		(; a, bAM, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bAM) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.M)
			lp += logpdf(Normal(a + bAM * m.A[i], sigma), m.M[i])
		end
		lp
	end

	t5_4 = as((a = asℝ, bAM = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 4db92bdf-9638-5831-a665-9945e90264f3
begin
	m5_4 = M5_4(waffles.Marriage_s, waffles.MedianAgeMarriage_s)
	r5_4 = dhmc_sample(m5_4, t5_4; rng = Xoshiro(54))
	dhmc_summary(r5_4)
end

# ╔═╡ 7e9a8a76-a372-59bd-92de-d206cc0e1e7a
begin
	post5_4_df = posterior_df(r5_4)
	ms5_4 = model_summary(post5_4_df, [:a, :bAM, :sigma])
end

# ╔═╡ fb2c0d65-dd80-5c64-87cd-eb1f9d6577b4
md"""
The Stan model `stan5_5` of the CmdStan notebook:

```stan
data {
  int N;
  vector[N] M;
  vector[N] A;
}
parameters {
  real a;
  real bMA;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + bMA * M;
  a ~ normal( 0 , 0.2 );
  bMA ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  A ~ normal( mu , sigma );
}
```
"""

# ╔═╡ 54f023ff-d577-4dc9-9230-75278bb45505
begin
	struct M5_5
		A::Vector{Float64}
		M::Vector{Float64}
	end

	function (m::M5_5)(θ)
		(; a, bMA, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bMA) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.A)
			lp += logpdf(Normal(a + bMA * m.M[i], sigma), m.A[i])
		end
		lp
	end

	t5_5 = as((a = asℝ, bMA = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 17aa93c9-4dc2-5bcc-b932-f6ac086e768d
begin
	m5_5 = M5_5(waffles.MedianAgeMarriage_s, waffles.Marriage_s)
	r5_5 = dhmc_sample(m5_5, t5_5; rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ f9408dc8-99ee-56dd-abe7-a6d8ae93a5cf
begin
	post5_5_df = posterior_df(r5_5)
	ms5_5 = model_summary(post5_5_df, [:a, :bMA, :sigma])
end

# ╔═╡ 15ffcb05-485c-562f-ac01-d191b6d58ec9
md" #### Julia code snipper 5.14"

# ╔═╡ b7a30682-2caa-5540-8145-e6a7c98262a1
let
	global res_df = DataFrame( L = waffles.Loc, D = waffles.Divorce_s,
		M = waffles.Marriage_s, A = waffles.MedianAgeMarriage_s)
	
	mean_a1, mean_bAM, _ = ms5_4[:, :mean]
	res_df.preds1 = mean_a1 .+ mean_bAM .* res_df.A
	res_df.AM_res = res_df.M .- res_df.preds1
	
	mean_a2, mean_bMA, _ = ms5_5[:, :mean]
	res_df.preds2 = mean_a2 .+ mean_bMA .* res_df.M
	res_df.MA_res = res_df.A .- res_df.preds2
	res_df
end

# ╔═╡ 7d15c9c2-97fe-5663-8900-0d6853d741c0
md"""
The Stan model `stan5_5a` of the CmdStan notebook:

```stan
data {
  int N;
  vector[N] M_res;
  vector[N] D;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + b * M_res;
  a ~ normal( 0 , 0.2 );
  b ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
```
"""

# ╔═╡ 041969a2-46b8-425d-96a7-3240d8f7fd50
begin
	struct M5_5a
		D::Vector{Float64}
		M_res::Vector{Float64}
	end

	function (m::M5_5a)(θ)
		(; a, b, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), b) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + b * m.M_res[i], sigma), m.D[i])
		end
		lp
	end

	t5_5a = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ c9ea0ccc-a957-582a-b52c-181e5e1c5080
begin
	m5_5a = M5_5a(res_df.D, res_df.AM_res)
	r5_5a = dhmc_sample(m5_5a, t5_5a; rng = Xoshiro(551))
	dhmc_summary(r5_5a)
end

# ╔═╡ 01380254-fc1b-584e-b275-d6e17013b7b0
begin
	post5_5a_df = posterior_df(r5_5a)
	ms5_5a = model_summary(post5_5a_df, [:a, :b, :sigma])
end

# ╔═╡ 10f57140-5265-5810-9ae6-cf9db97d7865
md"""
The Stan model `stan5_5b` of the CmdStan notebook:

```stan
data {
  int N;
  vector[N] MA_res;
  vector[N] D;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + b * MA_res;
  a ~ normal( 0 , 0.2 );
  b ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
```
"""

# ╔═╡ 2c48e25a-4a74-4943-bf6c-f45a49f836d4
begin
	struct M5_5b
		D::Vector{Float64}
		MA_res::Vector{Float64}
	end

	function (m::M5_5b)(θ)
		(; a, b, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), b) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + b * m.MA_res[i], sigma), m.D[i])
		end
		lp
	end

	t5_5b = as((a = asℝ, b = asℝ, sigma = asℝ₊))
end;

# ╔═╡ d3d6ada3-3369-50de-ad0e-ef0e38b2301f
begin
	m5_5b = M5_5b(res_df.D, res_df.MA_res)
	r5_5b = dhmc_sample(m5_5b, t5_5b; rng = Xoshiro(552))
	dhmc_summary(r5_5b)
end

# ╔═╡ d0e14fdf-4bcc-511d-a99c-51e1bdd3145a
begin
	post5_5b_df = posterior_df(r5_5b)
	ms5_5b = model_summary(post5_5b_df, [:a, :b, :sigma])
end

# ╔═╡ c757cb84-11c4-5765-aabf-68a3a089236f
let
	x = -2.4:0.1:3
	mean_a1, mean_bAM, mean_sigma = ms5_4[:, :mean]
	
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Age at marriage (std)", ylabel="Marriage rate (std)",
		title="Regression of M on A")
	
	preds = mean_a1 .+ mean_bAM .* x
	lines!(x, preds)
	
	for i in 1:size(res_df, 1)
		lines!([res_df.A[i], res_df.A[i]], 
			[mean_a1 .+ mean_bAM .* res_df.A[i], res_df.M[i]]; color=:lightgrey)
	end
	scatter!(res_df.A, res_df.M; marker=:circle)
	for state in ["ID", "ND", "ME", "HI", "WY", "DC"]
		for row in eachrow(res_df[res_df.L .== state, : ])
			text!(row.L; position=(row.A + 0.05, row.M - 0.5))
		end
	end

	ax = Axis(f[2, 1]; xlabel="Age at marriage residuals", ylabel="Divorce rate (std)",
		title="Regression of D on A residuals")
	scatter!(res_df.AM_res, res_df.D)
	for state in ["ID", "ND", "ME", "HI", "WY", "DC"]
		for row in eachrow(res_df[res_df.L .== state, : ])
			text!(row.L; position=(row.AM_res + 0.05, row.D - 0.1))
		end
	end
	x_range = -2:0.1:2
	lines!(x_range, summary_value(ms5_5a, :a, :mean) .+ summary_value(ms5_5a, :b, :mean) .* x_range)
	res = link(post5_5a_df, (r, x) -> r.a + r.b * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	band!(x_range, l, u; color=(:grey, 0.3))

		
	mean_a2, mean_bMA, mean_sigma = ms5_5[:, :mean]
	ax = Axis(f[1, 2]; xlabel="Marriage rate (std)", ylabel="Age at marriage (std)",
		title="Regression of A on M")
	
	preds = mean_a2 .+ mean_bMA .* x
	lines!(x, preds)
	
	for i in 1:size(res_df, 1)
		lines!([res_df.M[i], res_df.M[i]], 
			[mean_a2 .+ mean_bMA .* res_df.M[i], res_df.A[i]]; color=:lightgrey)
	end
	scatter!(res_df.M, res_df.A; marker=:circle)
	for state in ["ID", "ND", "ME", "HI", "WY", "DC"]
		for row in eachrow(res_df[res_df.L .== state, : ])
			text!(row.L; position=(row.M + 0.05, row.A - 0.5))
		end
	end
	ax = Axis(f[2, 2]; xlabel="Marriage rate residuals", ylabel="Divorce rate (std)",
		title="Regression of D on M residuals")
	scatter!(res_df.MA_res, res_df.D)
	for state in ["ID", "ND", "ME", "HI", "WY", "DC"]
		for row in eachrow(res_df[res_df.L .== state, : ])
			text!(row.L; position=(row.MA_res + 0.05, row.D - 0.5))
		end
	end
	x_range = -2:0.1:3
	lines!(x_range, summary_value(ms5_5b, :a, :mean) .+ summary_value(ms5_5b, :b, :mean) .* x_range)
	res = link(post5_5b_df, (r, x) -> r.a + r.b * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	band!(x_range, l, u; color=(:grey, 0.3))
	
	f
end

# ╔═╡ 7efbbb6b-9fac-5d42-90ca-8e8c0dff3346
md" #### Julia code snippet 5.15 (the `link` part)"

# ╔═╡ d282065e-1bba-58f4-baba-64dc229c1d7f
begin
	div_df = DataFrame( L = waffles.Loc, D = waffles.Divorce_s,
		M = waffles.Marriage_s, A = waffles.MedianAgeMarriage_s)
	res = link(post5_3_df, (r, x) -> r.a + r.bA * div_df.A[x] + r.bM * div_df.M[x], 1:50)
	res = hcat(res...)
	m, l, u = estimparam(res)
	div_df.m = m
	div_df.l = l
	div_df.u = u
	div_df
end

# ╔═╡ 25cf6ec3-c61c-5650-85e9-606deee975e8
md" #### Julia code snippet 5.15 (the `sim` part)"

# ╔═╡ d2579b7d-7de5-5fd3-95b6-0d0d525a6740
md" Simulate a divorce rate for each posterior draw and state, as `sim(m5.3)` does: the 89% prediction intervals are wider than those of `mu`, because they include `sigma`."

# ╔═╡ 31734d1f-25f5-5efe-87e8-3259622ca8bc
begin
	Random.seed!(1)
	D_sim = rand.(Normal.(res, post5_3_df.sigma))   # draws x states
	_, D_PI_lower, D_PI_upper = estimparam(D_sim)
	DataFrame(L = div_df.L, D = div_df.D, mu_lower = div_df.l, mu_upper = div_df.u,
		D_PI_lower = D_PI_lower, D_PI_upper = D_PI_upper)
end

# ╔═╡ 15dbb9c6-5c3c-5a8e-a216-552a686eea1c
md" #### Julia code snippets 5.16 - 5.17"

# ╔═╡ cc46d66a-a5c4-598f-9393-342c156ce4b3
md" Posterior predictions against the observed divorce rates; a few states are labelled, as `identify()` does in R."

# ╔═╡ 513702a2-63be-5f1b-83af-ecaaf8990f9b
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Observed values of D", ylabel="Predicted values of D",
		title="Prediction of D by state")
	scatter!(div_df.D, div_df.m)
	for state in ["ID", "ND", "ME", "HI", "UT", "WY", "DC"]
		for row in eachrow(div_df[div_df.L .== state, : ])
			text!(row.L; position=(row.D + 0.03, row.m - 0.1))
		end
	end
	for row in eachrow(div_df)
		lines!([row.D, row.D], [row.l, row.u]; color=:grey)
	end
	
	x = -2:0.1:2.1
	lm_model = lm(@formula(m ~ D), div_df)
	regr = lines!(x, coef(lm_model)[1] .+ coef(lm_model)[2] .* x)
	pred = lines!(x, x; color=:darkred, linestyle=:dash)
	
	Legend(f[1, 2],
	    [regr, pred],
	    ["Predicted ~ observed values", "Prediction == observed values"])

	f
end

# ╔═╡ c587913a-1309-5ae7-82c8-c7b4805d34b3
md" #### Julia code snippet 5.18"

# ╔═╡ 1153d3cb-e5f1-59e0-a06f-8b1f39ed718a
md" A spurious association: `x_spur` depends on `x_real`, and `y` depends only on `x_real`. On its own `x_spur` predicts `y`; together with `x_real` its coefficient goes to about zero."

# ╔═╡ 012507e8-368d-585e-8ded-c897da72ed7b
let
	Random.seed!(1)
	N = 100
	x_real = rand(Normal(), N)
	x_spur = rand.(Normal.(x_real))
	y = rand.(Normal.(x_real))
	d = DataFrame(; y, x_real, x_spur)
	(x_spur_alone = coef(lm(@formula(y ~ x_spur), d))[2],
	 both = coef(lm(@formula(y ~ x_real + x_spur), d))[2:3])
end

# ╔═╡ 4cbf4909-e777-5eb3-ac6e-2acc8819e177
md" #### Julia code snippet 5.19"

# ╔═╡ b6cbdf97-5f9e-5e85-8caf-e24ab70b53b9
md"""
m5.3_A has two outcomes, M and D, each with its own regression: a model of the whole DAG A → M → D, A → D.
"""

# ╔═╡ a465f4ec-e68b-5ba9-a40a-44e85c5af891
md"""
The Stan model `stan5_3_A` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] D;
	vector[N] M;
	vector[N] A;
}
parameters {
	// A->D + A->M->D
	real a;
	real bA;
	real bM;
	real<lower=0> sigma;
	// A-> M
	real aM;
	real bAM;
	real<lower=0> sigma_M;
}
model {
	// A -> M
	vector[N] mu_M = aM + bAM * A;
	aM ~ normal( 0 , 0.2 );
	bAM ~ normal( 0 , 0.5 );
	sigma_M ~ exponential( 1 );
	M ~ normal( mu_M , sigma_M );
	// A -> M -> D
	vector[N] mu = a + bA * A + bM * M;
	a ~ normal( 0 , 0.2 );
	bA ~ normal( 0 , 0.5 );
	bM ~ normal( 0 , 0.5 );
	sigma ~ exponential( 1 );
	D ~ normal( mu , sigma );
}
```
"""

# ╔═╡ 6a0296f3-584b-56c5-95d7-a0b9b85d6b04
begin
	struct M5_3_A
		D::Vector{Float64}
		M::Vector{Float64}
		A::Vector{Float64}
	end

	function (m::M5_3_A)(θ)
		(; a, bA, bM, sigma, aM, bAM, sigma_M) = θ
		# A -> M
		lp = logpdf(Normal(0, 0.2), aM) + logpdf(Normal(0, 0.5), bAM) + logpdf(Exponential(1), sigma_M)
		for i in eachindex(m.M)
			lp += logpdf(Normal(aM + bAM * m.A[i], sigma_M), m.M[i])
		end
		# A -> D and A -> M -> D
		lp += logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bA) + logpdf(Normal(0, 0.5), bM) +
			logpdf(Exponential(1), sigma)
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + bA * m.A[i] + bM * m.M[i], sigma), m.D[i])
		end
		lp
	end

	t5_3_A = as((a = asℝ, bA = asℝ, bM = asℝ, sigma = asℝ₊, aM = asℝ, bAM = asℝ, sigma_M = asℝ₊))
end;

# ╔═╡ ca4d7483-5d8f-51ed-9f63-6b45c7c8a51b
begin
	m5_3_A = M5_3_A(waffles.Divorce_s, waffles.Marriage_s, waffles.MedianAgeMarriage_s)
	r5_3_A = dhmc_sample(m5_3_A, t5_3_A; rng = Xoshiro(531))
	dhmc_summary(r5_3_A)
end

# ╔═╡ 16cdcfc5-3da7-54f7-ae6a-f450bb350bbb
begin
	post5_3_A_df = posterior_df(r5_3_A)
	ms5_3_A = model_summary(post5_3_A_df, [:a, :bA, :bM, :sigma, :aM, :bAM, :sigma_M])
end

# ╔═╡ c63e3a36-da8d-51f2-8059-ecc3091865bf
md" #### Julia code snippet 5.20"

# ╔═╡ 996227cb-67bb-567c-9c00-f9e5c4ba22a8
a_seq = range(-2, stop=2, length=30);

# ╔═╡ 1aea3653-1930-5b40-b866-725fc8a41548
md" #### Julia code snippet 5.21 (and 5.25 - 5.27)"

# ╔═╡ 77ed0824-40a0-5561-9f7e-abe772470a97
md" Simulate M from A, then D from A and the simulated M, for every posterior draw. This is what `sim(m5.3_A, data=sim_dat, vars=c(\"M\",\"D\"))` does, written out as in snippets 5.25 - 5.27."

# ╔═╡ c5a37918-0145-5d50-949d-93d783c5a9b3
begin
	Random.seed!(1)
	# A -> M
	m_sim = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a_seq]
	# A -> D and A -> M -> D
	d_sim = [rand(Normal(r.a + r.bA * a_seq[i] + r.bM * m_sim[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in eachindex(a_seq)]
end;

# ╔═╡ 51198a1e-823a-50a1-9066-8077731053a8
md" ##### Means of the simulated M and D for each value of A."

# ╔═╡ 5e00330c-d2da-5421-af92-783f73982b14
mean(m_sim; dims=1)

# ╔═╡ 02284a08-5ba2-5447-8327-1329ede81991
mean(d_sim; dims=1)

# ╔═╡ b4f87c9f-2340-5e94-b5df-4b2df4014d46
md" #### Julia code snippet 5.22"

# ╔═╡ 1c323e0e-97ac-5a35-a29b-cbfa83a7294b
let
	f = Figure(; size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Manipulated A", ylabel="Counterfactual D",
		title="Total counterfactual effect of A on D", yticks=-2:1:2)
	
	m, l, u = estimparam(d_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))

	ax = Axis(f[1, 2]; xlabel="Manipulated A", ylabel="Counterfactual M",
		title="Counterfactual effect of A on M")
	m, l, u = estimparam(m_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))
	
	f
end

# ╔═╡ 5ecb515f-b2fb-5b9d-81f1-50de11ae4fa3
md" #### Julia code snippet 5.23"

# ╔═╡ 29b1f888-d55e-5cff-b023-adc2b1706cf2
md" The expected effect on D of changing the median age of marriage from 20 to 30 (standardized with mean 26.1 and sd 1.24)."

# ╔═╡ b8750a44-f24e-5078-9908-5703f0581c9b
let
	a2 = ([20, 30] .- 26.1) ./ 1.24
	Random.seed!(2)
	m2 = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a2]
	d2 = [rand(Normal(r.a + r.bA * a2[i] + r.bM * m2[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in 1:2]
	mean(d2[:, 2] .- d2[:, 1])
end

# ╔═╡ 1a752342-9c0c-582c-b12e-43f74fb95586
md" #### Julia code snippet 5.24

Manipulating M (with A = 0): the effect of M on D."

# ╔═╡ d409b56c-5136-5100-aa31-e900e47bd166
let
	m_seq = range(-2, stop=2, length=30)

	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Manipulated A", ylabel="Counterfactual D",
		title="Total counterfactual effect of A on D")
	m, l, u = estimparam(d_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))
	
	md_sim = zeros(size(post5_3_A_df, 1), length(m_seq))
	for j in 1:size(post5_3_A_df, 1)
		for i in 1:length(m_seq)
			d = Normal(post5_3_A_df[j, :a] + post5_3_A_df[j, :bM] * m_seq[i],
				post5_3_A_df[j, :sigma])
			md_sim[j, i] = rand(d, 1)[1]
		end
	end
	ax = Axis(f[1, 2]; xlabel="Manipulated M", ylabel="Counterfactual D",
		title="Counterfactual effect of M on D")
	m, l, u = estimparam(md_sim)
	lines!(a_seq, m)
	band!(a_seq, l, u; color=(:grey, 0.3))

	f
end

# ╔═╡ 44f224b3-be5d-5a5d-9c69-94d97a719671
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ d487ce7f-37c4-4beb-9253-1bfe742319ad
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ b78c393f-439c-4eb5-a2db-fb678048b81f
if compare_stan
	using CmdStan
end

# ╔═╡ fe5c404d-4459-5a53-94e6-53ef760b6f02
stan5_0 = "
	data {
		int < lower = 1 > N; // Sample size
		vector[N] W; // Predictor WaffleHouse per million
		vector[N] D; // Outcome Divirce rate
	}

	parameters {
		real a; // Intercept
		real bW; // Slope (regression coefficients)
		real < lower = 0 > sigma; 
	}

	model {
		vector[N] mu;               // mu is a vector
		mu = a + bW * W;
		a ~ normal(0, 5);         // Priors
		bW ~ normal(0, 5);
		sigma ~ exponential(1);
		D ~ normal(mu, sigma);
	}
";

# ╔═╡ d1ca5c48-3a60-5e31-b47e-136bac867dd8
stan5_1_1 = "
	data {
	 int < lower = 1 > N; // Sample size
	 vector[N] A; // Predictor
	}

	parameters {
	 real a; // Intercept
	 real bA; // Slope (regression coefficients)
	 real < lower = 0 > sigma;    // Error SD
	}

	model {
	  vector[N] mu;               // mu is a vector
	  mu = a + bA * A;
	  a ~ normal(0, 0.2);         // Priors
	  bA ~ normal(0, 0.5);
	  sigma ~ exponential(1);
	}
";

# ╔═╡ 25b96881-4601-5231-9b76-9d355e78c276
stan5_1 = "
	data {
	 int < lower = 1 > N; // Sample size
	 vector[N] D; // Outcome
	 vector[N] A; // Predictor
	}

	parameters {
	 real a; // Intercept
	 real bA; // Slope (regression coefficients)
	 real < lower = 0 > sigma;    // Error SD
	}

	model {
	  vector[N] mu;               // mu is a vector
	  a ~ normal(0, 0.2);         // Priors
	  bA ~ normal(0, 0.5);
	  sigma ~ exponential(1);
	  mu = a + bA * A;
	  D ~ normal(mu , sigma);   // Likelihood
	}
";

# ╔═╡ a49cdf9a-dd51-5ed9-aa40-737117ad4b67
stan5_2 = "
	data {
	 int < lower = 1 > N; // Sample size
	 vector[N] D; // Outcome (Divorce rate standardized)
	 vector[N] M; // Predictor (Marriage rate standardized)
	}

	parameters {
	 real a; // Intercept
	 real bM; // Slope (regression coefficients)
	 real < lower = 0 > sigma;    // Error SD
	}

	model {
	  vector[N] mu;               // mu is a vector
	  a ~ normal(0, 0.2);         // Priors
	  bM ~ normal(0, 0.5);
	  sigma ~ exponential(1);
	  mu = a + bM * M;
	  D ~ normal(mu , sigma);   // Likelihood
	}
";

# ╔═╡ 7bfd8cda-2dbf-5c0d-9ea1-0da6a7b47705
stan5_3 = "
data {
  int N;
  vector[N] D;
  vector[N] M;
  vector[N] A;
}
parameters {
  real a;
  real bA;
  real bM;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + + bA * A + bM * M;
  a ~ normal( 0 , 0.2 );
  bA ~ normal( 0 , 0.5 );
  bM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
";

# ╔═╡ 1a466277-0d20-5f9d-8915-846462026c8b
stan5_4 = "
data {
  int N;
  vector[N] M;
  vector[N] A;
}
parameters {
  real a;
  real bAM;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + bAM * A;
  a ~ normal( 0 , 0.2 );
  bAM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  M ~ normal( mu , sigma );
}
";

# ╔═╡ 581971fd-9011-5b67-8a08-605aa41ab99a
stan5_5 = "
data {
  int N;
  vector[N] M;
  vector[N] A;
}
parameters {
  real a;
  real bMA;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + bMA * M;
  a ~ normal( 0 , 0.2 );
  bMA ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  A ~ normal( mu , sigma );
}
";

# ╔═╡ e6e2da3f-1c99-559d-8bed-256ee92ea0e0
stan5_5a = "
data {
  int N;
  vector[N] M_res;
  vector[N] D;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + b * M_res;
  a ~ normal( 0 , 0.2 );
  b ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
";

# ╔═╡ 2b0c27c9-8508-50c6-b8fd-f669edef3908
stan5_5b = "
data {
  int N;
  vector[N] MA_res;
  vector[N] D;
}
parameters {
  real a;
  real b;
  real<lower=0> sigma;
}
model {
  vector[N] mu = a + b * MA_res;
  a ~ normal( 0 , 0.2 );
  b ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
";

# ╔═╡ a1e0c1ae-9394-5c6e-b627-5ea1c573d00c
stan5_3_A = "
data {
	int N;
	vector[N] D;
	vector[N] M;
	vector[N] A;
}
parameters {
	// A->D + A->M->D
	real a;
	real bA;
	real bM;
	real<lower=0> sigma;
	// A-> M
	real aM;
	real bAM;
	real<lower=0> sigma_M;
}
model {
	// A -> M
	vector[N] mu_M = aM + bAM * A;
	aM ~ normal( 0 , 0.2 );
	bAM ~ normal( 0 , 0.5 );
	sigma_M ~ exponential( 1 );
	M ~ normal( mu_M , sigma_M );
	// A -> M -> D
	vector[N] mu = a + bA * A + bM * M;
	a ~ normal( 0 , 0.2 );
	bA ~ normal( 0 , 0.5 );
	bM ~ normal( 0 , 0.5 );
	sigma ~ exponential( 1 );
	D ~ normal( mu , sigma );
}
";

# ╔═╡ aef67685-a1e1-57b5-8a36-ceb6ae661227
if compare_stan
	stan_models = [
		("m5.0", stan5_0, (N = 50, D = waffles.Divorce, W = waffles.Whpm), post5_0_df),
		("m5.1.1", stan5_1_1, (N = 50, A = waffles.MedianAgeMarriage_s), priors5_1_1_df),
		("m5.1", stan5_1, (N = 50, D = waffles.Divorce_s, A = waffles.MedianAgeMarriage_s), post5_1_df),
		("m5.2", stan5_2, (N = 50, D = waffles.Divorce_s, M = waffles.Marriage_s), post5_2_df),
		("m5.3", stan5_3, (N = 50, D = waffles.Divorce_s, M = waffles.Marriage_s, A = waffles.MedianAgeMarriage_s), post5_3_df),
		("m5.4", stan5_4, (N = 50, M = waffles.Marriage_s, A = waffles.MedianAgeMarriage_s), post5_4_df),
		("m5.5", stan5_5, (N = 50, M = waffles.Marriage_s, A = waffles.MedianAgeMarriage_s), post5_5_df),
		("m5.5a", stan5_5a, (N = 50, M_res = res_df.AM_res, D = res_df.D), post5_5a_df),
		("m5.5b", stan5_5b, (N = 50, MA_res = res_df.MA_res, D = res_df.D), post5_5b_df),
		("m5.3_A", stan5_3_A, (N = 50, D = waffles.Divorce_s, M = waffles.Marriage_s, A = waffles.MedianAgeMarriage_s), post5_3_A_df),
	]
end

# ╔═╡ b1dbbb98-93d8-541d-9317-19ea1744755e
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ b69ae920-2bd9-5926-bc53-aab769b5803b
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ f70e8c6a-3e53-5e35-928d-38e5efd9fcdd
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 4f0345ad-ed68-5325-935e-216e3809bdb8
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ 9e52b5c5-678f-5cb7-9c36-f290bbf87c8b
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 535569be-6f27-5460-bdcf-83b24bc742eb
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═69502c77-8b1e-54cd-99a2-23b88f36c051
# ╠═5e2a056e-86e7-5ed4-8ab6-61f406252e2d
# ╠═8509a9b1-3713-5a59-9a24-a4aa908192a0
# ╟─d833d9e8-ea11-57ad-bc84-d5b0b8c8c571
# ╟─15796b6f-08b8-5a73-b3fc-7b7a0f74907a
# ╟─3f46193b-2efc-5147-bf9a-f88e634ff146
# ╠═21edd93f-b0a7-5213-aec7-ea09efe9d466
# ╠═be279d40-ffec-563a-9b3a-800c3e8cf07a
# ╠═dcc47353-cb91-5e78-81cf-6494815b7900
# ╟─13a90794-bdc9-58a9-a4af-207d51ae2f74
# ╟─d1f5d74b-8f13-51ce-8925-80aace39a98b
# ╠═75bd4a66-71ff-4845-8344-dc3086867ac3
# ╠═ab3228fe-424c-59a0-9d95-f8e2bc689b38
# ╠═c432a521-5f69-5493-830a-14456c4b0c97
# ╠═0c1e93a4-e469-59ec-823a-52e1b22b8669
# ╟─6addb0fc-5b2a-56e0-9be5-2dbce75e6633
# ╠═02c22e09-3a71-511f-ad65-ed6477d5fc3c
# ╠═ca2dc0e3-01a5-5a44-8a37-eb5ba0bf2b8b
# ╟─63ed142d-5484-52e3-95c8-a9befee8f57a
# ╟─969f7cd8-0dc4-5801-b630-a17f0eddf56d
# ╠═e013a686-ff32-46b0-8e33-c0d20d986f6d
# ╠═535e77eb-879b-5495-81f5-575b3d9d1268
# ╠═5d1c1d39-2a61-54e6-ac6f-6aac8d3cea50
# ╟─f113f2dc-2abe-57f9-80a8-b6d4dc943de4
# ╟─a6ed07a5-b9d6-5f67-9eea-ae3637a9455e
# ╠═07299d9e-2f2e-5481-9733-870892c9b5df
# ╟─296c84f3-2d98-569c-a406-26b25c8e28a5
# ╠═71cd4605-0535-4b52-84e6-aa8edfdce2db
# ╠═9845d571-f763-5cf6-bdf3-839ee8f546f9
# ╠═2cd136c1-1e39-5186-aff6-fa954acbd5b8
# ╠═7ff2c7bf-135e-5035-82b0-b01bb63a5e97
# ╟─8f70aba9-01da-5876-aadb-3ddff693acd0
# ╟─8dc64906-9594-5af4-82d4-29c61c86eb37
# ╠═01287bb9-1903-473e-b6c9-72040fde5ec2
# ╠═e6074ba6-ceb4-50f8-ae33-f50a19ac8324
# ╠═7574095e-6356-5385-8a2c-f22345b0862f
# ╠═0886bc2f-a0f4-5c71-a594-a327a4f6fa36
# ╟─c2a423b9-ea90-5058-b2d9-e300fdc0e382
# ╟─2cf55fe3-c445-55ad-b517-b920b7fa60c5
# ╠═46b55380-eb7d-5718-abda-5987273f604a
# ╠═03cd286f-cf74-5348-ac80-be4e21f44d83
# ╠═34263245-dd90-5fe0-9d0a-ff1185683bca
# ╟─9b495665-7d94-5987-aec0-982f81fb04fe
# ╠═8840a262-c9bf-52c4-9c08-58227c745bd8
# ╠═ea281f4f-7748-5f00-8226-b9746a7405e9
# ╠═8741d340-93ab-517c-87c9-fec66a8b0713
# ╠═4794eba6-b48e-5128-82e2-5a1593458c09
# ╠═4b7cf115-4554-574a-9f0b-f3ccde670c73
# ╟─8c47b180-d9f1-5fe3-9c59-80f6d9806931
# ╠═49f2cc23-63e5-57b2-9969-8da97ee94484
# ╠═5e0138e2-aa6e-5837-94da-dc85031ee35c
# ╟─9ce0bf35-7f08-5125-916a-49a7a36542a8
# ╠═8c5001c2-31b4-5b48-880e-1dcfdf384cc7
# ╟─bedf73f6-dd65-5494-a176-82a50b2f5ebd
# ╟─c23b8334-fef6-574c-8251-59161aa52ce8
# ╠═f65546a9-4372-57a5-be6a-890348e65053
# ╟─bed05a5a-1aae-511c-80fe-59755d314ea1
# ╠═4e41ba30-c844-56d3-a7aa-95f73aeb3824
# ╟─250b93bc-beec-52f3-b6cf-2d1ad56aa2e4
# ╟─7bbf1733-a312-515a-bb80-87bf3c71f068
# ╠═fc14245a-1003-5002-9f59-c3e271c17ab5
# ╠═2a4ab498-0fcf-533e-a33d-1d6e47faacbb
# ╠═bc5be2bb-8f21-5d70-af62-f4d5b7930cf2
# ╠═deb322bc-65b7-5b18-ab18-763305e58a9e
# ╠═150ec177-0fc0-58c3-b7c6-7e1d56215986
# ╟─44a4948a-d361-52af-8de9-8e78cebcc9d5
# ╟─ec89fffe-0d5e-57dd-9e33-c1f97c512417
# ╠═ae404399-17ef-40e7-9903-cc577f4d3f1b
# ╠═90ac4caf-8bb7-55d7-a8d0-051416a1b38d
# ╠═6c045f71-bd3e-5801-9598-929ab449a9a7
# ╟─3710906b-bb63-5466-9c2d-d20f51706155
# ╟─60013c87-e2a9-5a53-89af-3ce7ce8e8649
# ╠═15885334-af2e-5036-b922-6e37a7001974
# ╟─3d6bbc3d-7970-50bf-8f64-b0fdbb12130f
# ╠═20bc21ae-e08c-5ad1-83e8-a571c56941d9
# ╠═451e2990-d602-5edf-a56a-74c5e6d531dd
# ╟─2942e94e-7c1c-552b-a6f3-beb20085d698
# ╟─7d7820c6-4edd-58c1-807b-d9ecc1b489e2
# ╠═3fa872b3-35f9-49d9-9a32-f348ccc77543
# ╠═4db92bdf-9638-5831-a665-9945e90264f3
# ╠═7e9a8a76-a372-59bd-92de-d206cc0e1e7a
# ╟─fb2c0d65-dd80-5c64-87cd-eb1f9d6577b4
# ╠═54f023ff-d577-4dc9-9230-75278bb45505
# ╠═17aa93c9-4dc2-5bcc-b932-f6ac086e768d
# ╠═f9408dc8-99ee-56dd-abe7-a6d8ae93a5cf
# ╟─15ffcb05-485c-562f-ac01-d191b6d58ec9
# ╠═b7a30682-2caa-5540-8145-e6a7c98262a1
# ╟─7d15c9c2-97fe-5663-8900-0d6853d741c0
# ╠═041969a2-46b8-425d-96a7-3240d8f7fd50
# ╠═c9ea0ccc-a957-582a-b52c-181e5e1c5080
# ╠═01380254-fc1b-584e-b275-d6e17013b7b0
# ╟─10f57140-5265-5810-9ae6-cf9db97d7865
# ╠═2c48e25a-4a74-4943-bf6c-f45a49f836d4
# ╠═d3d6ada3-3369-50de-ad0e-ef0e38b2301f
# ╠═d0e14fdf-4bcc-511d-a99c-51e1bdd3145a
# ╠═c757cb84-11c4-5765-aabf-68a3a089236f
# ╟─7efbbb6b-9fac-5d42-90ca-8e8c0dff3346
# ╠═d282065e-1bba-58f4-baba-64dc229c1d7f
# ╟─25cf6ec3-c61c-5650-85e9-606deee975e8
# ╟─d2579b7d-7de5-5fd3-95b6-0d0d525a6740
# ╠═31734d1f-25f5-5efe-87e8-3259622ca8bc
# ╟─15dbb9c6-5c3c-5a8e-a216-552a686eea1c
# ╟─cc46d66a-a5c4-598f-9393-342c156ce4b3
# ╠═513702a2-63be-5f1b-83af-ecaaf8990f9b
# ╟─c587913a-1309-5ae7-82c8-c7b4805d34b3
# ╟─1153d3cb-e5f1-59e0-a06f-8b1f39ed718a
# ╠═012507e8-368d-585e-8ded-c897da72ed7b
# ╟─4cbf4909-e777-5eb3-ac6e-2acc8819e177
# ╟─b6cbdf97-5f9e-5e85-8caf-e24ab70b53b9
# ╟─a465f4ec-e68b-5ba9-a40a-44e85c5af891
# ╠═6a0296f3-584b-56c5-95d7-a0b9b85d6b04
# ╠═ca4d7483-5d8f-51ed-9f63-6b45c7c8a51b
# ╠═16cdcfc5-3da7-54f7-ae6a-f450bb350bbb
# ╟─c63e3a36-da8d-51f2-8059-ecc3091865bf
# ╠═996227cb-67bb-567c-9c00-f9e5c4ba22a8
# ╟─1aea3653-1930-5b40-b866-725fc8a41548
# ╟─77ed0824-40a0-5561-9f7e-abe772470a97
# ╠═c5a37918-0145-5d50-949d-93d783c5a9b3
# ╟─51198a1e-823a-50a1-9066-8077731053a8
# ╠═5e00330c-d2da-5421-af92-783f73982b14
# ╠═02284a08-5ba2-5447-8327-1329ede81991
# ╟─b4f87c9f-2340-5e94-b5df-4b2df4014d46
# ╠═1c323e0e-97ac-5a35-a29b-cbfa83a7294b
# ╟─5ecb515f-b2fb-5b9d-81f1-50de11ae4fa3
# ╟─29b1f888-d55e-5cff-b023-adc2b1706cf2
# ╠═b8750a44-f24e-5078-9908-5703f0581c9b
# ╠═1a752342-9c0c-582c-b12e-43f74fb95586
# ╠═d409b56c-5136-5100-aa31-e900e47bd166
# ╟─44f224b3-be5d-5a5d-9c69-94d97a719671
# ╠═d487ce7f-37c4-4beb-9253-1bfe742319ad
# ╠═b78c393f-439c-4eb5-a2db-fb678048b81f
# ╠═fe5c404d-4459-5a53-94e6-53ef760b6f02
# ╠═d1ca5c48-3a60-5e31-b47e-136bac867dd8
# ╠═25b96881-4601-5231-9b76-9d355e78c276
# ╠═a49cdf9a-dd51-5ed9-aa40-737117ad4b67
# ╠═7bfd8cda-2dbf-5c0d-9ea1-0da6a7b47705
# ╠═1a466277-0d20-5f9d-8915-846462026c8b
# ╠═581971fd-9011-5b67-8a08-605aa41ab99a
# ╠═e6e2da3f-1c99-559d-8bed-256ee92ea0e0
# ╠═2b0c27c9-8508-50c6-b8fd-f669edef3908
# ╠═a1e0c1ae-9394-5c6e-b627-5ea1c573d00c
# ╠═aef67685-a1e1-57b5-8a36-ceb6ae661227
# ╠═b1dbbb98-93d8-541d-9317-19ea1744755e
# ╠═b69ae920-2bd9-5926-bc53-aab769b5803b
# ╟─f70e8c6a-3e53-5e35-928d-38e5efd9fcdd
# ╠═4f0345ad-ed68-5325-935e-216e3809bdb8
# ╟─9e52b5c5-678f-5cb7-9c36-f290bbf87c8b
# ╠═535569be-6f27-5460-bdcf-83b24bc742eb
