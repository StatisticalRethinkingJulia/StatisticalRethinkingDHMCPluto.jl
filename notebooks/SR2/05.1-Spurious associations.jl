### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 9c0a7851-2718-44b5-b7f2-93110b3e684d
using Pkg

# ╔═╡ db78dc17-e1f0-4395-9be8-88a87be98499
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 187d5879-7389-4140-9be3-516365a6c045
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

# ╔═╡ da8c40e6-b05e-4d75-aca4-6dc4a654d19c
md" ## 5.1 - Spurious associations (DynamicHMC)."

# ╔═╡ 3f955130-e7c3-408b-bc83-e6aebfeb0f29
md" #### Julia code snippet 5.1"

# ╔═╡ e72a7f79-93e8-430e-a313-6fdbac4fe09b
md" ##### Set page layout for notebook."

# ╔═╡ b0ba7f27-0203-41ac-8f59-3896121448b9
notebook_layout(left = "max(5px, 3%)", right = "max(5px, 6%)")

# ╔═╡ 747addbd-0a93-4d2b-96b6-b14908e92f85
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim=';');
	scale_df_cols!(waffles, [:Marriage, :MedianAgeMarriage, :Divorce])
	waffles.Whpm = waffles.WaffleHouses./waffles.Population
	waffles[:, [:Loc, :Population, :Marriage, :MedianAgeMarriage, :Divorce, :Divorce_s]]
end

# ╔═╡ 0bc522fc-7fa4-4a73-be43-f4d7669a79e2
describe(waffles)

# ╔═╡ ec529e5e-3ed9-4451-b7e2-42123a8eda51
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
    a_sd::Float64
    b_sd::Float64
end

function (m::Regression)(θ)
    lp = logpdf(Normal(0, m.a_sd), θ.a) + logpdf(Exponential(1), θ.sigma)
    for k in keys(m.x)
        lp += logpdf(Normal(0, m.b_sd), θ[k])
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

# ╔═╡ 7c96d57f-b3c1-4758-b383-d951e2a33e2a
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

# ╔═╡ 7a0416db-64a2-4ff3-9c9f-adc4ff97b9e9
begin
	m5_0 = Regression(waffles.Divorce, (bW = waffles.Whpm,), 5.0, 5.0)
	r5_0 = dhmc_sample(m5_0, transformation(m5_0); rng = Xoshiro(50))
	dhmc_summary(r5_0)
end

# ╔═╡ cea52b87-777d-4c70-aa00-af510c823928
begin
	post5_0_df = posterior_df(r5_0)
	ms5_0 = model_summary(post5_0_df, [:a, :bW, :sigma])
end

# ╔═╡ 9b60ffa3-abb6-4f12-a4d4-c0db09cdc139
post5_0_df

# ╔═╡ fd7201ae-2954-4bab-a1f3-a137ec12fd4d
md" #### Julia code snippet 5.2"

# ╔═╡ a02a97e1-f2c8-4266-8e18-f266a316c1af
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

# ╔═╡ 3f6dc61a-66b4-41f3-becc-cd16167bbee6
waffles[waffles.Loc .== ["GA"], :]

# ╔═╡ 03417ce2-79d8-4dda-8d00-374a312e1da5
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

# ╔═╡ 662ffc9d-7322-42e4-a316-34fe324a649a
md" #### Julia code snippet 5.3-4"

# ╔═╡ 266cacac-57ac-42f5-ae28-785ffdc71e0c
begin
	m5_1_1 = Regression(Float64[], (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1_1 = dhmc_sample(m5_1_1, transformation(m5_1_1); rng = Xoshiro(511))
	dhmc_summary(r5_1_1)
end

# ╔═╡ 1875186d-e76f-433d-85aa-819b56eb9c0d
begin
	priors5_1_1_df = posterior_df(r5_1_1)
	ms5_1_1 = model_summary(priors5_1_1_df, [:a, :bA, :sigma])
end

# ╔═╡ 719c5655-b27d-4c8c-99f9-bab6a0f6c7fe
md" #### Julia code snippet 5.5"

# ╔═╡ ad0383eb-b9e3-4f60-bd71-c124e401bc96
md" ##### Plot priors of the intercept (`:a`) and the slope (`:bA`)."

# ╔═╡ 7d40a8d9-43bc-4bd4-8daf-9fe7caf0f6fc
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

# ╔═╡ acbe6f67-a5c5-43ba-a896-e27da950fc97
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

# ╔═╡ e5d4000e-bb45-4e57-974d-53b636fa5767
begin
	m5_1 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1 = dhmc_sample(m5_1, transformation(m5_1); rng = Xoshiro(51))
	dhmc_summary(r5_1)
end

# ╔═╡ 21a07044-38d8-45f5-821e-e1441d322f28
begin
	post5_1_df = posterior_df(r5_1)
	ms5_1 = model_summary(post5_1_df, [:a, :bA, :sigma])
end

# ╔═╡ aade3019-99b9-4817-9228-81dd580b33c0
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

# ╔═╡ d45ed2cc-6c51-44bb-ab64-d5b8c69bdf44
md" #### Julia code snippet 5.6"

# ╔═╡ 59059b4d-3275-4858-a5ca-2f13239a2103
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

# ╔═╡ f8c6be90-8409-4822-9c09-a070a2174cac
begin
	m5_2 = Regression(waffles.Divorce_s, (bM = waffles.Marriage_s,), 0.2, 0.5)
	r5_2 = dhmc_sample(m5_2, transformation(m5_2); rng = Xoshiro(52))
	dhmc_summary(r5_2)
end

# ╔═╡ d4809cdd-afb8-4630-a34f-7bb7f3bac17a
begin
	post5_2_df = posterior_df(r5_2)
	ms5_2 = model_summary(post5_2_df, [:a, :bM, :sigma])
end

# ╔═╡ 0342835c-6ba9-4195-82d0-759915f93edf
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

# ╔═╡ 37c1786a-1efd-41a9-be99-0c004a1f9b11
md" #### Julia code snippet 5.7"

# ╔═╡ bc5dcd05-d72c-41eb-aea8-e648da19ff03
md" ### Using CausalInference.jl and Graphiz.jl"

# ╔═╡ c9347a9a-8226-4aab-954e-ca01f894c45c
let
	A = waffles.MedianAgeMarriage_s
	M = waffles.Marriage_s
	D = waffles.Divorce_s
	global p = 0.01
	global X = [A M D]
	global dfAMD = DataFrame(A=A, M=M, D=D)
end;

# ╔═╡ 6173d162-4c90-423c-9489-4df31bba9085
begin
	dag_1_edges = "DiGraph DAG_1 {A -> M; M -> D; A -> D;}"
	dag_1 = create_fci_dag("DAG_1", dfAMD, dag_1_edges)
	gvplot(dag_1)
end

# ╔═╡ ba7a9340-7c7c-4012-af7d-3873b7e37c0f
dag_1.g.fadjlist

# ╔═╡ 32468c91-2546-47d7-b519-98ddd8d63743
md" ##### Check d-separation between A, M and D"

# ╔═╡ 732698fc-6fbd-479c-a9b2-7bdec9377343
dsep(dag_1, :A, :M; verbose=true)

# ╔═╡ 100b023a-efb5-4a10-ba02-42995081037e
dsep(dag_1, :A, :M, [:D])

# ╔═╡ d6d785af-1bcf-4b0e-abc2-7676228c02db
dsep(dag_1, :A, :D, [:M])

# ╔═╡ 14b809cb-3265-4ce3-a874-34fbee567af5
dsep(dag_1, :M, :D, [:A]; verbose=true)

# ╔═╡ bfa16259-ce4d-482e-9ec6-d812d5664065
begin
	dag_2_edges = "DiGraph DAG_2 {A -> M; A -> D;}"
	dag_2 = create_fci_dag("DAG_2", dfAMD, dag_2_edges)
	gvplot(dag_2)
end

# ╔═╡ e60c73ae-4a93-4f19-a0d2-f44356631126
md" ##### Check d-separation between M and D in DAG_2."

# ╔═╡ 8d96dc74-c17f-4333-bf67-0652e28701c2
dsep(dag_2, :D, :M, Symbol[], verbose=true)

# ╔═╡ e66921fb-2071-4da2-9060-84257516b191
dsep(dag_2, :A, :M, [:D]; verbose=true)

# ╔═╡ ef5fd702-7216-4876-a837-fdb3c0e39f15
md" ###### Check d-separation between M and D conditioned on A"

# ╔═╡ c2112f4d-050b-4730-a13e-e810a57fd55b
dsep(dag_2, :M, :D, [:A]; verbose=true)

# ╔═╡ fb58f7be-7bf7-44c1-ba5b-5b849caec6e2
md" #### Julia code snippet 5.8"

# ╔═╡ 8288c194-379a-49dc-92f9-83ffdd20fdad
md" The conditional independencies a DAG implies, as R's `impliedConditionalIndependencies()` lists them:"

# ╔═╡ 1f368266-fd84-44f1-b0b2-df957c8f00cf
begin
	DMA_dag2 = DAG("dag{ D <- A -> M }")
	implied_independencies(DMA_dag2)
end

# ╔═╡ 0b4297fc-8603-4d83-9240-8c0d785f81ad
md" #### Julia code snippet 5.9"

# ╔═╡ c911e824-0fcf-4820-8838-79600cb45bff
begin
	DMA_dag1 = DAG("dag{ D <- A -> M -> D }")
	implied_independencies(DMA_dag1)
end

# ╔═╡ 9e699559-268e-4ce4-ba93-f470412027f9
md" `DMA_dag1` implies no conditional independencies, so the data can't rule it out."

# ╔═╡ e6bcd86a-0adb-4b84-985f-48e160817caa
md" #### Use WaffleHouses data"

# ╔═╡ 277d604e-101c-4f44-b5f8-d6989ba28eb3
dag_1.covm

# ╔═╡ a491a7dd-0233-4b35-a6fe-4151c38b51e8
@time est_g = pcalg(dfAMD, 0.01, gausscitest)

# ╔═╡ ec97e633-6bba-4b54-8c24-63f8672d75bc
est_g

# ╔═╡ 34d79b0c-193c-45d9-8258-0cf9618362ce
est_g.fadjlist

# ╔═╡ c4ab07b7-691b-46ff-88d4-654e07dbaed1
est_g_edges = [(:A, :M), (:A, :D), (:M, :A), (:D, :A)];

# ╔═╡ 80d645af-470f-4456-b873-98292757b335
md" #### Julia code snippet 5.10"

# ╔═╡ 51038ee8-dc8a-4e4b-b5ed-68b173e24b56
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

# ╔═╡ 716e5f6d-3508-4256-a901-22c237421778
begin
	m5_3 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s, bM = waffles.Marriage_s), 0.2, 0.5)
	r5_3 = dhmc_sample(m5_3, transformation(m5_3); rng = Xoshiro(53))
	dhmc_summary(r5_3)
end

# ╔═╡ 9a81ce10-0450-4963-afcc-be69e3ea08b0
begin
	post5_3_df = posterior_df(r5_3)
	ms5_3 = model_summary(post5_3_df, [:a, :bA, :bM, :sigma])
end

# ╔═╡ c8a8006e-0b4f-4080-a160-de947f9c5339
md" #### Julia code snippet 5.11"

# ╔═╡ aa83ac9d-91f8-48b4-bd6a-9d3dff00d9ee
md"
!!! note
Once we know median age at marriage (A) for a State, there is limited or no additional predictive power in also knowing the rate of marriage (M) in that State. See above result for `dsep(dag_2, :M, :D, [:A]; verbose=true)`.
"

# ╔═╡ fa686163-bbb0-4276-a078-f1d48614e21e
begin
	(s1, f1) = plot_model_coef(["m5.1" => post5_1_df, "m5.2" => post5_2_df, "m5.3" => post5_3_df], [:bA, :bM, :sigma]; 
		title="Comparison of coefficient bA and bM locations and ranges for models m5.1, m5.2 and m5.3.")
	f1
end

# ╔═╡ b836152c-b4e3-45bb-a87d-958d8ce0383b
md" #### Julia code snippet 5.12"

# ╔═╡ 45d0a0f2-ff75-45bf-b589-d3397a6b79eb
let
	N = 50
	age = rand(Normal(), N)
	global sim5_12 = DataFrame(
		age = age,
		mar = [rand(Normal(-a, 1), 1)[1] for a in age],
		div = [rand(Normal(a, 1), 1)[1] for a in age]
	)
end

# ╔═╡ 3b21ca98-5fe8-49d6-bd66-a73fe0a2cfed
let
	mar = [rand(Normal(s, 1), 1)[1] for s in sim5_12.age .+ sim5_12.mar]
end

# ╔═╡ 96e86d92-525e-4a1b-b83e-d3045598538d
md" #### Julia code snippet 5.13"

# ╔═╡ 041d765c-4b2e-4ca1-8aec-508ebe80c315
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

# ╔═╡ e345932f-2e26-4568-b00a-21fbc1923c4f
begin
	m5_4 = Regression(waffles.Marriage_s, (bAM = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_4 = dhmc_sample(m5_4, transformation(m5_4); rng = Xoshiro(54))
	dhmc_summary(r5_4)
end

# ╔═╡ 5168b5e5-5e38-4e3c-b499-4f77ba80c418
begin
	post5_4_df = posterior_df(r5_4)
	ms5_4 = model_summary(post5_4_df, [:a, :bAM, :sigma])
end

# ╔═╡ eca9f2da-4551-4485-be59-374e20ab0d84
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

# ╔═╡ b595098a-00b4-4bee-97a4-4f2b19f8bd38
begin
	m5_5 = Regression(waffles.MedianAgeMarriage_s, (bMA = waffles.Marriage_s,), 0.2, 0.5)
	r5_5 = dhmc_sample(m5_5, transformation(m5_5); rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ 7de7022e-7cc5-4296-b506-18cafe1aac13
begin
	post5_5_df = posterior_df(r5_5)
	ms5_5 = model_summary(post5_5_df, [:a, :bMA, :sigma])
end

# ╔═╡ 04583176-2a3f-4f42-a0f4-333f41c70e36
md" #### Julia code snipper 5.14"

# ╔═╡ b0b96bed-cbab-4ce6-8a01-7bcafed93940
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

# ╔═╡ c590ec39-1dc2-4e7c-b08d-957e6bd97687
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

# ╔═╡ a4429e95-04e0-4330-af8f-a5aefe379c37
begin
	m5_5a = Regression(res_df.D, (b = res_df.AM_res,), 0.2, 0.5)
	r5_5a = dhmc_sample(m5_5a, transformation(m5_5a); rng = Xoshiro(551))
	dhmc_summary(r5_5a)
end

# ╔═╡ 60ae5f49-6d00-4344-8176-ca9adcdf73fb
begin
	post5_5a_df = posterior_df(r5_5a)
	ms5_5a = model_summary(post5_5a_df, [:a, :b, :sigma])
end

# ╔═╡ ffe2406c-13a4-4699-a865-8ddf09842138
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

# ╔═╡ 647f3586-8970-4f76-87ef-9d33ec672fe1
begin
	m5_5b = Regression(res_df.D, (b = res_df.MA_res,), 0.2, 0.5)
	r5_5b = dhmc_sample(m5_5b, transformation(m5_5b); rng = Xoshiro(552))
	dhmc_summary(r5_5b)
end

# ╔═╡ 6d287e9e-c0b8-4200-875e-a76cd36d46ce
begin
	post5_5b_df = posterior_df(r5_5b)
	ms5_5b = model_summary(post5_5b_df, [:a, :b, :sigma])
end

# ╔═╡ 2ba263fe-5def-43cc-a654-4513508ef9c5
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

# ╔═╡ 5adf5533-81aa-4ea4-8d7e-087b0fd9e2f3
md" #### Julia code snippet 5.15 (the `link` part)"

# ╔═╡ 265fea0a-50f7-4880-857a-3bd941c7492c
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

# ╔═╡ 2d05b578-a42e-48e3-b9a8-bb4cc84a27d5
md" #### Julia code snippet 5.15 (the `sim` part)"

# ╔═╡ 1f4a785f-e583-496f-aa40-57cf56150ba5
md" Simulate a divorce rate for each posterior draw and state, as `sim(m5.3)` does: the 89% prediction intervals are wider than those of `mu`, because they include `sigma`."

# ╔═╡ df80c4e2-c46d-495c-b1bd-72891da658d1
begin
	Random.seed!(1)
	D_sim = rand.(Normal.(res, post5_3_df.sigma))   # draws x states
	_, D_PI_lower, D_PI_upper = estimparam(D_sim)
	DataFrame(L = div_df.L, D = div_df.D, mu_lower = div_df.l, mu_upper = div_df.u,
		D_PI_lower = D_PI_lower, D_PI_upper = D_PI_upper)
end

# ╔═╡ 354cfb28-3782-4e1c-929b-0ea5992141e2
md" #### Julia code snippets 5.16 - 5.17"

# ╔═╡ ac20c665-935e-4f57-8387-fd4588d050eb
md" Posterior predictions against the observed divorce rates; a few states are labelled, as `identify()` does in R."

# ╔═╡ b7993463-a7c2-4115-82a0-7767381866bf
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

# ╔═╡ 667cddc5-74fa-4745-9861-1883f08e05e4
md" #### Julia code snippet 5.18"

# ╔═╡ 61128c12-50f1-435c-80e6-4fee71d09414
md" A spurious association: `x_spur` depends on `x_real`, and `y` depends only on `x_real`. On its own `x_spur` predicts `y`; together with `x_real` its coefficient goes to about zero."

# ╔═╡ 6073f4c1-e7b8-4e58-8d90-3a6d34c7e342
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

# ╔═╡ 724a8490-d70f-411d-bc3a-e0cd4638025b
md" #### Julia code snippet 5.19"

# ╔═╡ 9ac40a4d-147e-4e88-a9a7-f20ab19eef4a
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

# ╔═╡ 8a7de4bb-6140-4b14-9cb6-ada2df66ca0d
md"""
m5.3_A has two outcomes, M and D, each with its own regression: a model of the whole DAG A → M → D, A → D. The generic `Regression` has one outcome, so this model is written out:
"""

# ╔═╡ 421f19b4-bbfc-4bf5-8555-2c7e140f5467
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

# ╔═╡ 45fe95e0-2222-47a8-b1e8-3c7124dc9b78
begin
	m5_3_A = M5_3_A(waffles.Divorce_s, waffles.Marriage_s, waffles.MedianAgeMarriage_s)
	r5_3_A = dhmc_sample(m5_3_A, t5_3_A; rng = Xoshiro(531))
	dhmc_summary(r5_3_A)
end

# ╔═╡ d892eba8-b86f-4fe2-9fbb-f9d076c79d02
begin
	post5_3_A_df = posterior_df(r5_3_A)
	ms5_3_A = model_summary(post5_3_A_df, [:a, :bA, :bM, :sigma, :aM, :bAM, :sigma_M])
end

# ╔═╡ 7a663bb3-518b-4cd8-abee-3fb42177084b
md" #### Julia code snippet 5.20"

# ╔═╡ 418c9488-cc8c-412c-8b66-86d5b6b80df7
a_seq = range(-2, stop=2, length=30);

# ╔═╡ cd27345f-c4ac-4105-9bc0-cb335d87b63d
md" #### Julia code snippet 5.21 (and 5.25 - 5.27)"

# ╔═╡ 5328a681-a3b4-4bce-ae5e-77b00ff52ae7
md" Simulate M from A, then D from A and the simulated M, for every posterior draw. This is what `sim(m5.3_A, data=sim_dat, vars=c(\"M\",\"D\"))` does, written out as in snippets 5.25 - 5.27."

# ╔═╡ 8ffa1bf0-345a-4af4-97a4-f6e80f0309c5
begin
	Random.seed!(1)
	# A -> M
	m_sim = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a_seq]
	# A -> D and A -> M -> D
	d_sim = [rand(Normal(r.a + r.bA * a_seq[i] + r.bM * m_sim[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in eachindex(a_seq)]
end;

# ╔═╡ 1f724e86-70ed-4c91-bbdd-f6485bad1026
md" ##### Means of the simulated M and D for each value of A."

# ╔═╡ 89a91a57-1558-4967-956d-1febc32a5d11
mean(m_sim; dims=1)

# ╔═╡ 46ed21e5-a1c2-46fb-b2e6-17f51f766034
mean(d_sim; dims=1)

# ╔═╡ b7762d7f-ccb9-4116-b811-f525d991f827
md" #### Julia code snippet 5.22"

# ╔═╡ 4fee959d-54c5-43f3-b781-ba8bb1d6b481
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

# ╔═╡ e87dd766-e9da-4da4-bd2f-d79b2a4da45f
md" #### Julia code snippet 5.23"

# ╔═╡ 56f7cd7b-3cdb-40d9-a747-aac537811ec9
md" The expected effect on D of changing the median age of marriage from 20 to 30 (standardized with mean 26.1 and sd 1.24)."

# ╔═╡ 48e873a9-b968-4814-acac-5a57b399f03a
let
	a2 = ([20, 30] .- 26.1) ./ 1.24
	Random.seed!(2)
	m2 = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a2]
	d2 = [rand(Normal(r.a + r.bA * a2[i] + r.bM * m2[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in 1:2]
	mean(d2[:, 2] .- d2[:, 1])
end

# ╔═╡ df8373c0-0c42-4ee8-9ac0-987e9cea94a2
md" #### Julia code snippet 5.24

Manipulating M (with A = 0): the effect of M on D."

# ╔═╡ 81bff94a-2b4e-45b6-b9b4-2bab9bb83c7c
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

# ╔═╡ 2398a1c3-621d-4407-a1b2-011bb9332e8d
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 0c22cbf1-f0c1-4a1b-b726-1e40344cc8bb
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

# ╔═╡ 2c643245-b841-49df-976f-0dd991a7943c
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

# ╔═╡ d351b5f5-ff45-41c6-a1d0-535ba9259807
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

# ╔═╡ cf792824-061a-4a9d-abd7-1387e8ad1547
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

# ╔═╡ ed8d6646-7236-43c4-8f0e-024d2a09a1ae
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

# ╔═╡ bbf64f76-4fd2-4ad1-a772-6e8c79c87b82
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

# ╔═╡ 8980fa17-761f-49fc-bf77-2d4809ccf808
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

# ╔═╡ d2da241c-986d-4bf1-be5e-3029d4dde107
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

# ╔═╡ 655aef66-79e4-47ab-a1f4-d14f1c202262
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

# ╔═╡ 17775829-88c0-40af-b874-2d50b87bf8b6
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

# ╔═╡ 46ab1630-0d54-4f24-979e-01e6aed4f4cb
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

# ╔═╡ 242a66aa-c838-4082-8ee2-7900a64c4fe0
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 060f8b93-9677-4ac3-bc1a-d94e21796287
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 3b033f14-efbc-49cb-a46d-9d30d9508e29
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═9c0a7851-2718-44b5-b7f2-93110b3e684d
# ╠═db78dc17-e1f0-4395-9be8-88a87be98499
# ╠═187d5879-7389-4140-9be3-516365a6c045
# ╟─da8c40e6-b05e-4d75-aca4-6dc4a654d19c
# ╟─3f955130-e7c3-408b-bc83-e6aebfeb0f29
# ╟─e72a7f79-93e8-430e-a313-6fdbac4fe09b
# ╠═b0ba7f27-0203-41ac-8f59-3896121448b9
# ╠═747addbd-0a93-4d2b-96b6-b14908e92f85
# ╠═0bc522fc-7fa4-4a73-be43-f4d7669a79e2
# ╟─ec529e5e-3ed9-4451-b7e2-42123a8eda51
# ╟─7c96d57f-b3c1-4758-b383-d951e2a33e2a
# ╠═7a0416db-64a2-4ff3-9c9f-adc4ff97b9e9
# ╠═cea52b87-777d-4c70-aa00-af510c823928
# ╠═9b60ffa3-abb6-4f12-a4d4-c0db09cdc139
# ╟─fd7201ae-2954-4bab-a1f3-a137ec12fd4d
# ╠═a02a97e1-f2c8-4266-8e18-f266a316c1af
# ╠═3f6dc61a-66b4-41f3-becc-cd16167bbee6
# ╟─03417ce2-79d8-4dda-8d00-374a312e1da5
# ╟─662ffc9d-7322-42e4-a316-34fe324a649a
# ╠═266cacac-57ac-42f5-ae28-785ffdc71e0c
# ╠═1875186d-e76f-433d-85aa-819b56eb9c0d
# ╟─719c5655-b27d-4c8c-99f9-bab6a0f6c7fe
# ╟─ad0383eb-b9e3-4f60-bd71-c124e401bc96
# ╠═7d40a8d9-43bc-4bd4-8daf-9fe7caf0f6fc
# ╟─acbe6f67-a5c5-43ba-a896-e27da950fc97
# ╠═e5d4000e-bb45-4e57-974d-53b636fa5767
# ╠═21a07044-38d8-45f5-821e-e1441d322f28
# ╠═aade3019-99b9-4817-9228-81dd580b33c0
# ╟─d45ed2cc-6c51-44bb-ab64-d5b8c69bdf44
# ╟─59059b4d-3275-4858-a5ca-2f13239a2103
# ╠═f8c6be90-8409-4822-9c09-a070a2174cac
# ╠═d4809cdd-afb8-4630-a34f-7bb7f3bac17a
# ╠═0342835c-6ba9-4195-82d0-759915f93edf
# ╟─37c1786a-1efd-41a9-be99-0c004a1f9b11
# ╟─bc5dcd05-d72c-41eb-aea8-e648da19ff03
# ╠═c9347a9a-8226-4aab-954e-ca01f894c45c
# ╠═6173d162-4c90-423c-9489-4df31bba9085
# ╠═ba7a9340-7c7c-4012-af7d-3873b7e37c0f
# ╟─32468c91-2546-47d7-b519-98ddd8d63743
# ╠═732698fc-6fbd-479c-a9b2-7bdec9377343
# ╠═100b023a-efb5-4a10-ba02-42995081037e
# ╠═d6d785af-1bcf-4b0e-abc2-7676228c02db
# ╠═14b809cb-3265-4ce3-a874-34fbee567af5
# ╠═bfa16259-ce4d-482e-9ec6-d812d5664065
# ╟─e60c73ae-4a93-4f19-a0d2-f44356631126
# ╠═8d96dc74-c17f-4333-bf67-0652e28701c2
# ╠═e66921fb-2071-4da2-9060-84257516b191
# ╟─ef5fd702-7216-4876-a837-fdb3c0e39f15
# ╠═c2112f4d-050b-4730-a13e-e810a57fd55b
# ╟─fb58f7be-7bf7-44c1-ba5b-5b849caec6e2
# ╟─8288c194-379a-49dc-92f9-83ffdd20fdad
# ╠═1f368266-fd84-44f1-b0b2-df957c8f00cf
# ╟─0b4297fc-8603-4d83-9240-8c0d785f81ad
# ╠═c911e824-0fcf-4820-8838-79600cb45bff
# ╟─9e699559-268e-4ce4-ba93-f470412027f9
# ╟─e6bcd86a-0adb-4b84-985f-48e160817caa
# ╠═277d604e-101c-4f44-b5f8-d6989ba28eb3
# ╠═a491a7dd-0233-4b35-a6fe-4151c38b51e8
# ╠═ec97e633-6bba-4b54-8c24-63f8672d75bc
# ╠═34d79b0c-193c-45d9-8258-0cf9618362ce
# ╠═c4ab07b7-691b-46ff-88d4-654e07dbaed1
# ╟─80d645af-470f-4456-b873-98292757b335
# ╟─51038ee8-dc8a-4e4b-b5ed-68b173e24b56
# ╠═716e5f6d-3508-4256-a901-22c237421778
# ╠═9a81ce10-0450-4963-afcc-be69e3ea08b0
# ╟─c8a8006e-0b4f-4080-a160-de947f9c5339
# ╟─aa83ac9d-91f8-48b4-bd6a-9d3dff00d9ee
# ╠═fa686163-bbb0-4276-a078-f1d48614e21e
# ╟─b836152c-b4e3-45bb-a87d-958d8ce0383b
# ╠═45d0a0f2-ff75-45bf-b589-d3397a6b79eb
# ╠═3b21ca98-5fe8-49d6-bd66-a73fe0a2cfed
# ╟─96e86d92-525e-4a1b-b83e-d3045598538d
# ╟─041d765c-4b2e-4ca1-8aec-508ebe80c315
# ╠═e345932f-2e26-4568-b00a-21fbc1923c4f
# ╠═5168b5e5-5e38-4e3c-b499-4f77ba80c418
# ╟─eca9f2da-4551-4485-be59-374e20ab0d84
# ╠═b595098a-00b4-4bee-97a4-4f2b19f8bd38
# ╠═7de7022e-7cc5-4296-b506-18cafe1aac13
# ╟─04583176-2a3f-4f42-a0f4-333f41c70e36
# ╠═b0b96bed-cbab-4ce6-8a01-7bcafed93940
# ╟─c590ec39-1dc2-4e7c-b08d-957e6bd97687
# ╠═a4429e95-04e0-4330-af8f-a5aefe379c37
# ╠═60ae5f49-6d00-4344-8176-ca9adcdf73fb
# ╟─ffe2406c-13a4-4699-a865-8ddf09842138
# ╠═647f3586-8970-4f76-87ef-9d33ec672fe1
# ╠═6d287e9e-c0b8-4200-875e-a76cd36d46ce
# ╠═2ba263fe-5def-43cc-a654-4513508ef9c5
# ╟─5adf5533-81aa-4ea4-8d7e-087b0fd9e2f3
# ╠═265fea0a-50f7-4880-857a-3bd941c7492c
# ╟─2d05b578-a42e-48e3-b9a8-bb4cc84a27d5
# ╟─1f4a785f-e583-496f-aa40-57cf56150ba5
# ╠═df80c4e2-c46d-495c-b1bd-72891da658d1
# ╟─354cfb28-3782-4e1c-929b-0ea5992141e2
# ╟─ac20c665-935e-4f57-8387-fd4588d050eb
# ╠═b7993463-a7c2-4115-82a0-7767381866bf
# ╟─667cddc5-74fa-4745-9861-1883f08e05e4
# ╟─61128c12-50f1-435c-80e6-4fee71d09414
# ╠═6073f4c1-e7b8-4e58-8d90-3a6d34c7e342
# ╟─724a8490-d70f-411d-bc3a-e0cd4638025b
# ╟─9ac40a4d-147e-4e88-a9a7-f20ab19eef4a
# ╟─8a7de4bb-6140-4b14-9cb6-ada2df66ca0d
# ╠═421f19b4-bbfc-4bf5-8555-2c7e140f5467
# ╠═45fe95e0-2222-47a8-b1e8-3c7124dc9b78
# ╠═d892eba8-b86f-4fe2-9fbb-f9d076c79d02
# ╟─7a663bb3-518b-4cd8-abee-3fb42177084b
# ╠═418c9488-cc8c-412c-8b66-86d5b6b80df7
# ╟─cd27345f-c4ac-4105-9bc0-cb335d87b63d
# ╟─5328a681-a3b4-4bce-ae5e-77b00ff52ae7
# ╠═8ffa1bf0-345a-4af4-97a4-f6e80f0309c5
# ╟─1f724e86-70ed-4c91-bbdd-f6485bad1026
# ╠═89a91a57-1558-4967-956d-1febc32a5d11
# ╠═46ed21e5-a1c2-46fb-b2e6-17f51f766034
# ╟─b7762d7f-ccb9-4116-b811-f525d991f827
# ╠═4fee959d-54c5-43f3-b781-ba8bb1d6b481
# ╟─e87dd766-e9da-4da4-bd2f-d79b2a4da45f
# ╟─56f7cd7b-3cdb-40d9-a747-aac537811ec9
# ╠═48e873a9-b968-4814-acac-5a57b399f03a
# ╠═df8373c0-0c42-4ee8-9ac0-987e9cea94a2
# ╠═81bff94a-2b4e-45b6-b9b4-2bab9bb83c7c
# ╟─2398a1c3-621d-4407-a1b2-011bb9332e8d
# ╠═0c22cbf1-f0c1-4a1b-b726-1e40344cc8bb
# ╠═2c643245-b841-49df-976f-0dd991a7943c
# ╠═d351b5f5-ff45-41c6-a1d0-535ba9259807
# ╠═cf792824-061a-4a9d-abd7-1387e8ad1547
# ╠═ed8d6646-7236-43c4-8f0e-024d2a09a1ae
# ╠═bbf64f76-4fd2-4ad1-a772-6e8c79c87b82
# ╠═8980fa17-761f-49fc-bf77-2d4809ccf808
# ╠═d2da241c-986d-4bf1-be5e-3029d4dde107
# ╠═655aef66-79e4-47ab-a1f4-d14f1c202262
# ╠═17775829-88c0-40af-b874-2d50b87bf8b6
# ╠═46ab1630-0d54-4f24-979e-01e6aed4f4cb
# ╠═242a66aa-c838-4082-8ee2-7900a64c4fe0
# ╟─060f8b93-9677-4ac3-bc1a-d94e21796287
# ╠═3b033f14-efbc-49cb-a46d-9d30d9508e29
