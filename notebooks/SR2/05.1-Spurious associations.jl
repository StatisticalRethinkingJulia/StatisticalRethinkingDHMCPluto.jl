### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 90346504-dd5d-4aee-bd20-0d62e52ab548
using Pkg

# ╔═╡ 120436fa-918d-43bf-b76f-e1f3e43656d3
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 9c9dc0d6-602a-4187-a854-e95104e56766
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
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ f2d8d69d-e833-4e8a-81c5-ec279630c7ea
md" ## 5.1 - Spurious associations (DynamicHMC)."

# ╔═╡ 49d84a37-1254-44e7-90d3-9e8730accbbc
md" #### Julia code snippet 5.1"

# ╔═╡ bf909f93-b658-4c80-9716-a7d0111d980e
md" ##### Set page layout for notebook."

# ╔═╡ ec340439-69cf-4282-bb02-a4c6564e959c
notebook_layout(left = "max(5px, 3%)", right = "max(5px, 6%)")

# ╔═╡ a4a88953-75d5-40b6-96fd-dcaa2f658da2
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim=';');
	scale_df_cols!(waffles, [:Marriage, :MedianAgeMarriage, :Divorce])
	waffles.Whpm = waffles.WaffleHouses./waffles.Population
	waffles[:, [:Loc, :Population, :Marriage, :MedianAgeMarriage, :Divorce, :Divorce_s]]
end

# ╔═╡ ba7497c7-0398-46d8-acd4-63d2d743c1cd
describe(waffles)

# ╔═╡ d89e98a5-a2db-4025-b68d-233edaff2c2c
md"""
##### One DynamicHMC model for the regressions of this chapter

Most Stan models of the CmdStan notebook have the same form: an outcome, an intercept `a`, one slope per predictor, and `sigma`, with the priors `a ~ normal(0, a_sd)`, each slope `~ normal(0, b_sd)` and `sigma ~ exponential(1)`. For example m5.3:

```stan
model {
  vector[N] mu = a + bA * A + bM * M;
  a ~ normal( 0 , 0.2 );
  bA ~ normal( 0 , 0.5 );
  bM ~ normal( 0 , 0.5 );
  sigma ~ exponential( 1 );
  D ~ normal( mu , sigma );
}
```

So one struct serves them all: `Regression`, from the support package. Its predictors are a NamedTuple keyed by the name of their slope: `(bA = A, bM = M)` gives the parameters `a`, `bA`, `bM` and `sigma` of m5.3. `transformation(m)` builds the matching transformation: the slopes and `a` are unconstrained, `sigma` is positive. Stan's `exponential(1)` is a rate; Julia's `Exponential` takes the scale, which is the same for a rate of 1.

The definition, in the support package:

```julia
struct Regression{X <: NamedTuple}
    y::Vector{Float64}       # outcome (empty: sample the priors)
    x::X                     # predictors, keyed by the name of their slope
    a_prior::Normal{Float64}
    b_prior::Normal{Float64}
end

Regression(y, x::NamedTuple, a_sd::Real, b_sd::Real) =
    Regression(y, x, Normal(0, a_sd), Normal(0, b_sd))

function (m::Regression)(θ)
    lp = logpdf(m.a_prior, θ.a) + logpdf(Exponential(1), θ.sigma)
    for k in keys(m.x)
        lp += logpdf(m.b_prior, θ[k])
    end
    for i in eachindex(m.y)
        mu = θ.a + sum(θ[k] * m.x[k][i] for k in keys(m.x))
        lp += logpdf(Normal(mu, θ.sigma), m.y[i])
    end
    lp
end

transformation(m::Regression) =
    as(NamedTuple{(:a, keys(m.x)..., :sigma)}((asℝ, map(_ -> asℝ, values(m.x))..., asℝ₊)))
```
"""

# ╔═╡ 39880a42-b474-47ff-adc3-e8482840df8e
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

# ╔═╡ b90fd770-cd6c-4bb0-8b8a-e3ca79810f29
begin
	m5_0 = Regression(waffles.Divorce, (bW = waffles.Whpm,), 5.0, 5.0)
	r5_0 = dhmc_sample(m5_0, transformation(m5_0); rng = Xoshiro(50))
	dhmc_summary(r5_0)
end

# ╔═╡ 5569e9a0-4106-4687-b100-b7de11197475
begin
	post5_0_df = posterior_df(r5_0)
	ms5_0 = model_summary(post5_0_df, [:a, :bW, :sigma])
end

# ╔═╡ 55b77baf-e4dc-4b81-b0f1-47caa941d8e4
post5_0_df

# ╔═╡ dd77d11b-94d9-4ffd-9ec6-3e573c83ba81
md" #### Julia code snippet 5.2"

# ╔═╡ d64e2397-d283-4a03-9fb9-078e14b67b96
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

# ╔═╡ 8d665319-a7af-432e-a685-9e4595d18773
waffles[waffles.Loc .== ["GA"], :]

# ╔═╡ 68f174f1-49ab-40c4-99e0-a279dd292cc7
md" #### Julia code snippet 5.3-4"

# ╔═╡ 26b5917e-3410-41f3-a7a2-f2234aff9cb8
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

# ╔═╡ fbbec1f8-3067-4764-bebd-8e525366d76e
begin
	m5_1_1 = Regression(Float64[], (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1_1 = dhmc_sample(m5_1_1, transformation(m5_1_1); rng = Xoshiro(511))
	dhmc_summary(r5_1_1)
end

# ╔═╡ 0b04e207-4d5f-4e21-bdf6-baff41d7db09
begin
	priors5_1_1_df = posterior_df(r5_1_1)
	ms5_1_1 = model_summary(priors5_1_1_df, [:a, :bA, :sigma])
end

# ╔═╡ 124119d4-c276-4da7-a333-7733a44b835d
md" #### Julia code snippet 5.5"

# ╔═╡ c574b49b-528f-4737-9392-5fb477a7f537
md" ##### Plot priors of the intercept (`:a`) and the slope (`:bA`)."

# ╔═╡ f99713d2-6a30-4637-b726-91920a5d07b0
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

# ╔═╡ 7735fd73-9f4c-4913-adbb-37b68d9f4382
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

# ╔═╡ 38fd2ae0-f938-4699-8b3f-df8001841d70
begin
	m5_1 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1 = dhmc_sample(m5_1, transformation(m5_1); rng = Xoshiro(51))
	dhmc_summary(r5_1)
end

# ╔═╡ 0a7d5bd8-f7d6-4ac6-b2c3-9adee3452744
begin
	post5_1_df = posterior_df(r5_1)
	ms5_1 = model_summary(post5_1_df, [:a, :bA, :sigma])
end

# ╔═╡ 04acd8d5-2b94-4909-81c4-24bf210f8a92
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

# ╔═╡ ea64b140-9c55-4bb2-965d-475b3c9dd081
md" #### Julia code snippet 5.6"

# ╔═╡ 5d8c6ce4-1378-4e17-a5ff-61fffafa412f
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

# ╔═╡ 069bb84f-3338-4095-ae6a-724ebdb52aac
begin
	m5_2 = Regression(waffles.Divorce_s, (bM = waffles.Marriage_s,), 0.2, 0.5)
	r5_2 = dhmc_sample(m5_2, transformation(m5_2); rng = Xoshiro(52))
	dhmc_summary(r5_2)
end

# ╔═╡ 5e50b967-00bd-4681-94e4-587479e1930e
begin
	post5_2_df = posterior_df(r5_2)
	ms5_2 = model_summary(post5_2_df, [:a, :bM, :sigma])
end

# ╔═╡ d320a0a2-8454-438e-be38-ffb71e3fb3c8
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

# ╔═╡ 647307b7-501f-4e17-b940-77aa7e8d96fc
md" #### Julia code snippet 5.7"

# ╔═╡ 9cb59866-042e-48db-a09f-61993689a3d4
md" ### Using CausalInference.jl and Graphiz.jl"

# ╔═╡ a5134161-5384-4875-bcd6-5cddba77b370
let
	A = waffles.MedianAgeMarriage_s
	M = waffles.Marriage_s
	D = waffles.Divorce_s
	global p = 0.01
	global X = [A M D]
	global dfAMD = DataFrame(A=A, M=M, D=D)
end;

# ╔═╡ 6771147c-92e5-46cb-b198-d2cdf5f4ec22
begin
	dag_1_edges = "DiGraph DAG_1 {A -> M; M -> D; A -> D;}"
	dag_1 = create_fci_dag("DAG_1", dfAMD, dag_1_edges)
	gvplot(dag_1)
end

# ╔═╡ 8a739774-ab65-455a-9ee8-1d5b50ece15b
dag_1.g.fadjlist

# ╔═╡ d423a92f-d77f-4d4e-bfb8-b64e76ae54c7
md" ##### Check d-separation between A, M and D"

# ╔═╡ c703d0ca-dc01-451f-99d2-86e753f87419
dsep(dag_1, :A, :M; verbose=true)

# ╔═╡ 1051a913-0c6f-428b-9ad6-8f67e94ca198
dsep(dag_1, :A, :M, [:D])

# ╔═╡ 02112fd7-0d86-47cf-a241-0e300a786660
dsep(dag_1, :A, :D, [:M])

# ╔═╡ f45c80af-050d-47e6-9664-748d1f848054
dsep(dag_1, :M, :D, [:A]; verbose=true)

# ╔═╡ 939b6174-ca9a-4b36-8850-c5cd43c3a0b8
begin
	dag_2_edges = "DiGraph DAG_2 {A -> M; A -> D;}"
	dag_2 = create_fci_dag("DAG_2", dfAMD, dag_2_edges)
	gvplot(dag_2)
end

# ╔═╡ 5cc648d5-f62d-465f-84ae-92ef0c271f4e
md" ##### Check d-separation between M and D in DAG_2."

# ╔═╡ 176d6f44-8b03-47fe-9389-2dfd0dbb8f27
dsep(dag_2, :D, :M, Symbol[], verbose=true)

# ╔═╡ 299ccb5e-50da-4256-bbf6-5c183285b35b
dsep(dag_2, :A, :M, [:D]; verbose=true)

# ╔═╡ 8bcfbd44-2bdd-40b5-a347-9cd9f85f11c5
md" ###### Check d-separation between M and D conditioned on A"

# ╔═╡ a1550b5f-0d4e-42e4-8336-b39693985a4c
dsep(dag_2, :M, :D, [:A]; verbose=true)

# ╔═╡ e72703de-7b65-49de-a30b-3a5614cb4234
md" #### Julia code snippet 5.8"

# ╔═╡ 55b46f59-1fa0-4a9d-b91e-f2c3c1e94f23
md" The conditional independencies a DAG implies, as R's `impliedConditionalIndependencies()` lists them:"

# ╔═╡ 8c69359f-0850-48bc-8a9d-415ab37ff5f7
begin
	DMA_dag2 = DAG("dag{ D <- A -> M }")
	implied_independencies(DMA_dag2)
end

# ╔═╡ ac5e2357-90ca-4f5d-ae4a-f3d7088aab0b
md" #### Julia code snippet 5.9"

# ╔═╡ c800c764-2fa8-494c-94aa-f36abd5aeb80
begin
	DMA_dag1 = DAG("dag{ D <- A -> M -> D }")
	implied_independencies(DMA_dag1)
end

# ╔═╡ 1ef481fd-d689-4684-b4cc-f4fdb9dc6624
md" `DMA_dag1` implies no conditional independencies, so the data can't rule it out."

# ╔═╡ bed2ca48-53c2-4a08-9917-efd560b484ee
md" #### Use WaffleHouses data"

# ╔═╡ 64debfb9-3b2e-497b-93d2-2590a791f1bf
dag_1.covm

# ╔═╡ 0050ab67-4cd3-4f74-a8ce-00d04cc71ca7
@time est_g = pcalg(dfAMD, 0.01, gausscitest)

# ╔═╡ ca3887fc-11b0-4dc5-9a24-8e6626e29ef3
est_g

# ╔═╡ e03108b8-61fc-4d3d-9824-1cf7134374c9
est_g.fadjlist

# ╔═╡ a7ed1986-c6fb-4a88-8870-a629aa376659
est_g_edges = [(:A, :M), (:A, :D), (:M, :A), (:D, :A)];

# ╔═╡ f53b1507-f85d-4d8d-bf97-84eab4b155ba
md" #### Julia code snippet 5.10"

# ╔═╡ d0987a4f-e63b-4da7-a393-81055d1b0a42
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

# ╔═╡ 83dd7543-a253-4cfc-8b80-a0ef9d0c774b
begin
	m5_3 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s, bM = waffles.Marriage_s), 0.2, 0.5)
	r5_3 = dhmc_sample(m5_3, transformation(m5_3); rng = Xoshiro(53))
	dhmc_summary(r5_3)
end

# ╔═╡ f73432fe-a56b-4845-86af-30e84f285759
begin
	post5_3_df = posterior_df(r5_3)
	ms5_3 = model_summary(post5_3_df, [:a, :bA, :bM, :sigma])
end

# ╔═╡ eeda26fd-5e60-427c-8285-e447b950af20
md" #### Julia code snippet 5.11"

# ╔═╡ 9f68c585-e509-4870-a024-560fd9d42c11
md"
!!! note
Once we know median age at marriage (A) for a State, there is limited or no additional predictive power in also knowing the rate of marriage (M) in that State. See above result for `dsep(dag_2, :M, :D, [:A]; verbose=true)`.
"

# ╔═╡ 32a2a6ca-c92a-432a-8b7b-0a46859e4a55
begin
	(s1, f1) = plot_model_coef(["m5.1" => post5_1_df, "m5.2" => post5_2_df, "m5.3" => post5_3_df], [:bA, :bM, :sigma]; 
		title="Comparison of coefficient bA and bM locations and ranges for models m5.1, m5.2 and m5.3.")
	f1
end

# ╔═╡ 85c16546-edb1-4796-861e-49ad37e3f90d
md" #### Julia code snippet 5.12"

# ╔═╡ c2718f04-15f9-4dbe-ab99-96f05c452d74
let
	N = 50
	age = rand(Normal(), N)
	global sim5_12 = DataFrame(
		age = age,
		mar = [rand(Normal(-a, 1), 1)[1] for a in age],
		div = [rand(Normal(a, 1), 1)[1] for a in age]
	)
end

# ╔═╡ 046d93cc-351c-4016-a646-826d7422e545
let
	mar = [rand(Normal(s, 1), 1)[1] for s in sim5_12.age .+ sim5_12.mar]
end

# ╔═╡ afe96e37-0152-405d-90dc-465ff38b9e25
md" #### Julia code snippet 5.13"

# ╔═╡ 8f0c6b2c-113b-458f-bffa-f1ff707a46c7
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

# ╔═╡ 2876cc27-ff2f-41d8-bd1e-d49a8f1b53aa
begin
	m5_4 = Regression(waffles.Marriage_s, (bAM = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_4 = dhmc_sample(m5_4, transformation(m5_4); rng = Xoshiro(54))
	dhmc_summary(r5_4)
end

# ╔═╡ d42f804d-9e04-43f7-b778-979c3767c6c4
begin
	post5_4_df = posterior_df(r5_4)
	ms5_4 = model_summary(post5_4_df, [:a, :bAM, :sigma])
end

# ╔═╡ 9934118e-3b45-4b8b-963e-8bb855941e79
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

# ╔═╡ 338377ad-6caf-41a0-899f-2ac4878dc78e
begin
	m5_5 = Regression(waffles.MedianAgeMarriage_s, (bMA = waffles.Marriage_s,), 0.2, 0.5)
	r5_5 = dhmc_sample(m5_5, transformation(m5_5); rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ b5cb5fd0-ae5a-4184-b1d8-5c8a49e2f05c
begin
	post5_5_df = posterior_df(r5_5)
	ms5_5 = model_summary(post5_5_df, [:a, :bMA, :sigma])
end

# ╔═╡ 0631c07f-0293-43b3-9bfd-6d6a7ff4b812
md" #### Julia code snipper 5.14"

# ╔═╡ 3fb6c61b-1671-4a6f-9ba4-2a6b18f73777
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

# ╔═╡ 07ad1b50-3f60-496d-8f86-d749f39bd15c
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

# ╔═╡ 1edd49dc-83ac-4c1d-8f76-b8b07066c9f6
begin
	m5_5a = Regression(res_df.D, (b = res_df.AM_res,), 0.2, 0.5)
	r5_5a = dhmc_sample(m5_5a, transformation(m5_5a); rng = Xoshiro(551))
	dhmc_summary(r5_5a)
end

# ╔═╡ 307f4a5f-6358-461b-bb7a-7da7581a39eb
begin
	post5_5a_df = posterior_df(r5_5a)
	ms5_5a = model_summary(post5_5a_df, [:a, :b, :sigma])
end

# ╔═╡ 982df0fa-a955-499d-9cc9-fded96db6872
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

# ╔═╡ 9789ae2e-03ed-4322-83da-ac17a9436799
begin
	m5_5b = Regression(res_df.D, (b = res_df.MA_res,), 0.2, 0.5)
	r5_5b = dhmc_sample(m5_5b, transformation(m5_5b); rng = Xoshiro(552))
	dhmc_summary(r5_5b)
end

# ╔═╡ ca78c39c-19c2-45aa-8cdf-b73b9f9271fa
begin
	post5_5b_df = posterior_df(r5_5b)
	ms5_5b = model_summary(post5_5b_df, [:a, :b, :sigma])
end

# ╔═╡ e2bdda2c-a108-4bef-af34-e492cc6c11e1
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

# ╔═╡ d633fd57-8dcc-415f-b115-5b01d0703006
md" #### Julia code snippet 5.15 (the `link` part)"

# ╔═╡ 39fb82f8-06a2-4786-a67a-c9af70e1a86e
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

# ╔═╡ 46b38380-ec62-4c81-b8ae-7fe16f5518ab
md" #### Julia code snippet 5.15 (the `sim` part)"

# ╔═╡ 34dd7862-68c9-4f4c-bf8c-68d6a995a84e
md" Simulate a divorce rate for each posterior draw and state, as `sim(m5.3)` does: the 89% prediction intervals are wider than those of `mu`, because they include `sigma`."

# ╔═╡ 3b8b170b-1f1f-452c-b62e-a457e84eb51a
begin
	Random.seed!(1)
	D_sim = rand.(Normal.(res, post5_3_df.sigma))   # draws x states
	_, D_PI_lower, D_PI_upper = estimparam(D_sim)
	DataFrame(L = div_df.L, D = div_df.D, mu_lower = div_df.l, mu_upper = div_df.u,
		D_PI_lower = D_PI_lower, D_PI_upper = D_PI_upper)
end

# ╔═╡ f8204d26-8acf-4fcd-bdcd-40d49b767c8c
md" #### Julia code snippets 5.16 - 5.17"

# ╔═╡ 9ca5a44f-3327-437c-a2df-3affabdd101c
md" Posterior predictions against the observed divorce rates; a few states are labelled, as `identify()` does in R."

# ╔═╡ 878511e3-518d-47a5-8d70-b133f9f95e4a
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

# ╔═╡ 893cbc13-16a7-4526-b8fb-f24a2f552f2b
md" #### Julia code snippet 5.18"

# ╔═╡ 2f3eb18a-48da-4ef2-8bbe-fad1fc93ee64
md" A spurious association: `x_spur` depends on `x_real`, and `y` depends only on `x_real`. On its own `x_spur` predicts `y`; together with `x_real` its coefficient goes to about zero."

# ╔═╡ 1522cc74-1b48-4c9c-a968-cc05bcf67116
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

# ╔═╡ 2124c416-af6f-4bc5-9157-a7a5e8a2fe32
md" #### Julia code snippet 5.19"

# ╔═╡ fc7b3d05-c9d5-40ed-b241-73ec72f1b720
md"""
m5.3_A has two outcomes, M and D, each with its own regression: a model of the whole DAG A → M → D, A → D. The generic `Regression` has one outcome, so this model is written out:
"""

# ╔═╡ f6715564-d192-4952-80ed-34518787a5c5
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

# ╔═╡ 154c9a14-d574-4247-b609-2561e4d8f999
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

# ╔═╡ 09bd5b54-8be8-4cdd-ba6e-cb0a1c2b53ad
begin
	m5_3_A = M5_3_A(waffles.Divorce_s, waffles.Marriage_s, waffles.MedianAgeMarriage_s)
	r5_3_A = dhmc_sample(m5_3_A, t5_3_A; rng = Xoshiro(531))
	dhmc_summary(r5_3_A)
end

# ╔═╡ 8e77310e-b991-4b29-ba8d-8035d3dd06cf
begin
	post5_3_A_df = posterior_df(r5_3_A)
	ms5_3_A = model_summary(post5_3_A_df, [:a, :bA, :bM, :sigma, :aM, :bAM, :sigma_M])
end

# ╔═╡ bacf6d23-7e9e-4b50-8584-f452b340c042
md" #### Julia code snippet 5.20"

# ╔═╡ 00f364e5-b567-4fc5-9b62-603ae5a7b6de
a_seq = range(-2, stop=2, length=30);

# ╔═╡ 1f028d3c-b7a1-4e6b-a489-46c7974057cb
md" #### Julia code snippet 5.21 (and 5.25 - 5.27)"

# ╔═╡ 957f5f74-07cf-4e84-a3a1-93bdb62b95b4
md" Simulate M from A, then D from A and the simulated M, for every posterior draw. This is what `sim(m5.3_A, data=sim_dat, vars=c(\"M\",\"D\"))` does, written out as in snippets 5.25 - 5.27."

# ╔═╡ d70e4e4a-b10c-4786-83a5-41099007a543
begin
	Random.seed!(1)
	# A -> M
	m_sim = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a_seq]
	# A -> D and A -> M -> D
	d_sim = [rand(Normal(r.a + r.bA * a_seq[i] + r.bM * m_sim[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in eachindex(a_seq)]
end;

# ╔═╡ b4c4b3ac-7b0e-45f5-9057-ed00b932b222
md" ##### Means of the simulated M and D for each value of A."

# ╔═╡ 3ed326b9-bf8e-4ec1-b121-cba4b50b136d
mean(m_sim; dims=1)

# ╔═╡ e2238afb-07a0-4c0f-b7aa-b36d986846a0
mean(d_sim; dims=1)

# ╔═╡ ed5ad262-7dcc-42ff-a0db-4dc5d5fe36c3
md" #### Julia code snippet 5.22"

# ╔═╡ b7ac440d-3601-4aed-b00f-87d7fa9e4bdf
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

# ╔═╡ 0cbe4d5d-fb7b-4127-bb90-542ab07b5a89
md" #### Julia code snippet 5.23"

# ╔═╡ 7d7889d4-2e54-4b98-94eb-908eee44b0be
md" The expected effect on D of changing the median age of marriage from 20 to 30 (standardized with mean 26.1 and sd 1.24)."

# ╔═╡ d985969c-ad17-4796-8679-739656f9fd51
let
	a2 = ([20, 30] .- 26.1) ./ 1.24
	Random.seed!(2)
	m2 = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a2]
	d2 = [rand(Normal(r.a + r.bA * a2[i] + r.bM * m2[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in 1:2]
	mean(d2[:, 2] .- d2[:, 1])
end

# ╔═╡ 1ead56c5-90f8-4991-93ef-6fd577c4c362
md" #### Julia code snippet 5.24

Manipulating M (with A = 0): the effect of M on D."

# ╔═╡ 8f9d208c-b9b2-48e4-a4d8-8903e14cf55d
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

# ╔═╡ 49e5ea90-8ec7-49e3-998c-d40823962630
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ bd031ac4-4973-43f8-9c3f-9030ab085218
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

# ╔═╡ e77c6927-d734-44c8-826a-624d9d277777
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

# ╔═╡ af6d9b1a-fa21-49ad-b2c9-68d45e97d6de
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

# ╔═╡ e146c19f-dfcd-4110-bf93-341663ca83d0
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

# ╔═╡ 51e284a7-b613-48ce-87d9-d6d12fd8d607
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

# ╔═╡ b81b2f46-aede-48a4-9192-e030ae3da7db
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

# ╔═╡ c75ce86f-28ab-4836-8213-0611be32fd2a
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

# ╔═╡ 6e301264-ea8f-4dfd-8b9a-ea5360cc7639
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

# ╔═╡ 7b0bdd7d-def7-4aba-af62-c517b1521590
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

# ╔═╡ deab0ae4-8521-4bab-bd6c-61505be82076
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

# ╔═╡ b1d02aa8-6f03-473b-8ec1-037a771a9579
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

# ╔═╡ e1f94f40-e0f1-4d0f-aa76-f527c4f4f302
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 8cfcb833-952e-4a10-aa17-87e943a5894d
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 88b94773-33f9-4610-ad30-622c22885bc9
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═90346504-dd5d-4aee-bd20-0d62e52ab548
# ╠═120436fa-918d-43bf-b76f-e1f3e43656d3
# ╠═9c9dc0d6-602a-4187-a854-e95104e56766
# ╟─f2d8d69d-e833-4e8a-81c5-ec279630c7ea
# ╟─49d84a37-1254-44e7-90d3-9e8730accbbc
# ╟─bf909f93-b658-4c80-9716-a7d0111d980e
# ╠═ec340439-69cf-4282-bb02-a4c6564e959c
# ╠═a4a88953-75d5-40b6-96fd-dcaa2f658da2
# ╠═ba7497c7-0398-46d8-acd4-63d2d743c1cd
# ╟─d89e98a5-a2db-4025-b68d-233edaff2c2c
# ╟─39880a42-b474-47ff-adc3-e8482840df8e
# ╠═b90fd770-cd6c-4bb0-8b8a-e3ca79810f29
# ╠═5569e9a0-4106-4687-b100-b7de11197475
# ╠═55b77baf-e4dc-4b81-b0f1-47caa941d8e4
# ╟─dd77d11b-94d9-4ffd-9ec6-3e573c83ba81
# ╠═d64e2397-d283-4a03-9fb9-078e14b67b96
# ╠═8d665319-a7af-432e-a685-9e4595d18773
# ╟─68f174f1-49ab-40c4-99e0-a279dd292cc7
# ╟─26b5917e-3410-41f3-a7a2-f2234aff9cb8
# ╠═fbbec1f8-3067-4764-bebd-8e525366d76e
# ╠═0b04e207-4d5f-4e21-bdf6-baff41d7db09
# ╟─124119d4-c276-4da7-a333-7733a44b835d
# ╟─c574b49b-528f-4737-9392-5fb477a7f537
# ╠═f99713d2-6a30-4637-b726-91920a5d07b0
# ╟─7735fd73-9f4c-4913-adbb-37b68d9f4382
# ╠═38fd2ae0-f938-4699-8b3f-df8001841d70
# ╠═0a7d5bd8-f7d6-4ac6-b2c3-9adee3452744
# ╠═04acd8d5-2b94-4909-81c4-24bf210f8a92
# ╟─ea64b140-9c55-4bb2-965d-475b3c9dd081
# ╟─5d8c6ce4-1378-4e17-a5ff-61fffafa412f
# ╠═069bb84f-3338-4095-ae6a-724ebdb52aac
# ╠═5e50b967-00bd-4681-94e4-587479e1930e
# ╠═d320a0a2-8454-438e-be38-ffb71e3fb3c8
# ╟─647307b7-501f-4e17-b940-77aa7e8d96fc
# ╟─9cb59866-042e-48db-a09f-61993689a3d4
# ╠═a5134161-5384-4875-bcd6-5cddba77b370
# ╠═6771147c-92e5-46cb-b198-d2cdf5f4ec22
# ╠═8a739774-ab65-455a-9ee8-1d5b50ece15b
# ╟─d423a92f-d77f-4d4e-bfb8-b64e76ae54c7
# ╠═c703d0ca-dc01-451f-99d2-86e753f87419
# ╠═1051a913-0c6f-428b-9ad6-8f67e94ca198
# ╠═02112fd7-0d86-47cf-a241-0e300a786660
# ╠═f45c80af-050d-47e6-9664-748d1f848054
# ╠═939b6174-ca9a-4b36-8850-c5cd43c3a0b8
# ╟─5cc648d5-f62d-465f-84ae-92ef0c271f4e
# ╠═176d6f44-8b03-47fe-9389-2dfd0dbb8f27
# ╠═299ccb5e-50da-4256-bbf6-5c183285b35b
# ╟─8bcfbd44-2bdd-40b5-a347-9cd9f85f11c5
# ╠═a1550b5f-0d4e-42e4-8336-b39693985a4c
# ╟─e72703de-7b65-49de-a30b-3a5614cb4234
# ╟─55b46f59-1fa0-4a9d-b91e-f2c3c1e94f23
# ╠═8c69359f-0850-48bc-8a9d-415ab37ff5f7
# ╟─ac5e2357-90ca-4f5d-ae4a-f3d7088aab0b
# ╠═c800c764-2fa8-494c-94aa-f36abd5aeb80
# ╟─1ef481fd-d689-4684-b4cc-f4fdb9dc6624
# ╟─bed2ca48-53c2-4a08-9917-efd560b484ee
# ╠═64debfb9-3b2e-497b-93d2-2590a791f1bf
# ╠═0050ab67-4cd3-4f74-a8ce-00d04cc71ca7
# ╠═ca3887fc-11b0-4dc5-9a24-8e6626e29ef3
# ╠═e03108b8-61fc-4d3d-9824-1cf7134374c9
# ╠═a7ed1986-c6fb-4a88-8870-a629aa376659
# ╟─f53b1507-f85d-4d8d-bf97-84eab4b155ba
# ╟─d0987a4f-e63b-4da7-a393-81055d1b0a42
# ╠═83dd7543-a253-4cfc-8b80-a0ef9d0c774b
# ╠═f73432fe-a56b-4845-86af-30e84f285759
# ╟─eeda26fd-5e60-427c-8285-e447b950af20
# ╟─9f68c585-e509-4870-a024-560fd9d42c11
# ╠═32a2a6ca-c92a-432a-8b7b-0a46859e4a55
# ╟─85c16546-edb1-4796-861e-49ad37e3f90d
# ╠═c2718f04-15f9-4dbe-ab99-96f05c452d74
# ╠═046d93cc-351c-4016-a646-826d7422e545
# ╟─afe96e37-0152-405d-90dc-465ff38b9e25
# ╟─8f0c6b2c-113b-458f-bffa-f1ff707a46c7
# ╠═2876cc27-ff2f-41d8-bd1e-d49a8f1b53aa
# ╠═d42f804d-9e04-43f7-b778-979c3767c6c4
# ╟─9934118e-3b45-4b8b-963e-8bb855941e79
# ╠═338377ad-6caf-41a0-899f-2ac4878dc78e
# ╠═b5cb5fd0-ae5a-4184-b1d8-5c8a49e2f05c
# ╟─0631c07f-0293-43b3-9bfd-6d6a7ff4b812
# ╠═3fb6c61b-1671-4a6f-9ba4-2a6b18f73777
# ╟─07ad1b50-3f60-496d-8f86-d749f39bd15c
# ╠═1edd49dc-83ac-4c1d-8f76-b8b07066c9f6
# ╠═307f4a5f-6358-461b-bb7a-7da7581a39eb
# ╟─982df0fa-a955-499d-9cc9-fded96db6872
# ╠═9789ae2e-03ed-4322-83da-ac17a9436799
# ╠═ca78c39c-19c2-45aa-8cdf-b73b9f9271fa
# ╠═e2bdda2c-a108-4bef-af34-e492cc6c11e1
# ╟─d633fd57-8dcc-415f-b115-5b01d0703006
# ╠═39fb82f8-06a2-4786-a67a-c9af70e1a86e
# ╟─46b38380-ec62-4c81-b8ae-7fe16f5518ab
# ╟─34dd7862-68c9-4f4c-bf8c-68d6a995a84e
# ╠═3b8b170b-1f1f-452c-b62e-a457e84eb51a
# ╟─f8204d26-8acf-4fcd-bdcd-40d49b767c8c
# ╟─9ca5a44f-3327-437c-a2df-3affabdd101c
# ╠═878511e3-518d-47a5-8d70-b133f9f95e4a
# ╟─893cbc13-16a7-4526-b8fb-f24a2f552f2b
# ╟─2f3eb18a-48da-4ef2-8bbe-fad1fc93ee64
# ╠═1522cc74-1b48-4c9c-a968-cc05bcf67116
# ╟─2124c416-af6f-4bc5-9157-a7a5e8a2fe32
# ╟─fc7b3d05-c9d5-40ed-b241-73ec72f1b720
# ╟─f6715564-d192-4952-80ed-34518787a5c5
# ╠═154c9a14-d574-4247-b609-2561e4d8f999
# ╠═09bd5b54-8be8-4cdd-ba6e-cb0a1c2b53ad
# ╠═8e77310e-b991-4b29-ba8d-8035d3dd06cf
# ╟─bacf6d23-7e9e-4b50-8584-f452b340c042
# ╠═00f364e5-b567-4fc5-9b62-603ae5a7b6de
# ╟─1f028d3c-b7a1-4e6b-a489-46c7974057cb
# ╟─957f5f74-07cf-4e84-a3a1-93bdb62b95b4
# ╠═d70e4e4a-b10c-4786-83a5-41099007a543
# ╟─b4c4b3ac-7b0e-45f5-9057-ed00b932b222
# ╠═3ed326b9-bf8e-4ec1-b121-cba4b50b136d
# ╠═e2238afb-07a0-4c0f-b7aa-b36d986846a0
# ╟─ed5ad262-7dcc-42ff-a0db-4dc5d5fe36c3
# ╠═b7ac440d-3601-4aed-b00f-87d7fa9e4bdf
# ╟─0cbe4d5d-fb7b-4127-bb90-542ab07b5a89
# ╟─7d7889d4-2e54-4b98-94eb-908eee44b0be
# ╠═d985969c-ad17-4796-8679-739656f9fd51
# ╠═1ead56c5-90f8-4991-93ef-6fd577c4c362
# ╠═8f9d208c-b9b2-48e4-a4d8-8903e14cf55d
# ╟─49e5ea90-8ec7-49e3-998c-d40823962630
# ╠═bd031ac4-4973-43f8-9c3f-9030ab085218
# ╠═e77c6927-d734-44c8-826a-624d9d277777
# ╠═af6d9b1a-fa21-49ad-b2c9-68d45e97d6de
# ╠═e146c19f-dfcd-4110-bf93-341663ca83d0
# ╠═51e284a7-b613-48ce-87d9-d6d12fd8d607
# ╠═b81b2f46-aede-48a4-9192-e030ae3da7db
# ╠═c75ce86f-28ab-4836-8213-0611be32fd2a
# ╠═6e301264-ea8f-4dfd-8b9a-ea5360cc7639
# ╠═7b0bdd7d-def7-4aba-af62-c517b1521590
# ╠═deab0ae4-8521-4bab-bd6c-61505be82076
# ╠═b1d02aa8-6f03-473b-8ec1-037a771a9579
# ╠═e1f94f40-e0f1-4d0f-aa76-f527c4f4f302
# ╟─8cfcb833-952e-4a10-aa17-87e943a5894d
# ╠═88b94773-33f9-4610-ad30-622c22885bc9
