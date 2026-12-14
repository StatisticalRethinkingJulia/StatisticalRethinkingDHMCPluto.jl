### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 9dcf1339-2405-48cf-90fe-681cd6481456
using Pkg

# ╔═╡ 7291a740-1b36-4531-9c00-dd583d05a917
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ e7133ef8-9886-450f-9a75-bf0230ae7a46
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

# ╔═╡ f15c46f8-85e3-46e8-b52c-6c83cb94a40d
md" ## 5.1 - Spurious associations (DynamicHMC)."

# ╔═╡ 1e75f3df-d5a5-4f07-94d5-8774ea5a8020
md" #### Julia code snippet 5.1"

# ╔═╡ 9e69f765-322d-4098-afce-f9b22f342788
md" ##### Set page layout for notebook."

# ╔═╡ dee8cd9a-c9a7-4b95-b80c-32f65f82f4f1
notebook_layout(left = "max(5px, 3%)", right = "max(5px, 6%)")

# ╔═╡ bb6dcac8-d6c8-4bae-b360-451b7413e139
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim=';');
	scale_df_cols!(waffles, [:Marriage, :MedianAgeMarriage, :Divorce])
	waffles.Whpm = waffles.WaffleHouses./waffles.Population
	waffles[:, [:Loc, :Population, :Marriage, :MedianAgeMarriage, :Divorce, :Divorce_s]]
end

# ╔═╡ 8d23a05f-88fc-4be8-bf31-e88121645488
describe(waffles)

# ╔═╡ 9dc77951-5566-48c8-afd5-eb5fbf113abe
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

# ╔═╡ 70587e1b-74ab-416b-9b43-c1eb8437a45f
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

# ╔═╡ e748a2ab-329f-4ec6-807f-93eb0dae1194
begin
	m5_0 = Regression(waffles.Divorce, (bW = waffles.Whpm,), 5.0, 5.0)
	r5_0 = dhmc_sample(m5_0, transformation(m5_0); rng = Xoshiro(50))
	dhmc_summary(r5_0)
end

# ╔═╡ 91c7c1d5-e743-4031-888a-5e30f503d82b
begin
	post5_0_df = posterior_df(r5_0)
	ms5_0 = model_summary(post5_0_df, [:a, :bW, :sigma])
end

# ╔═╡ e2cf84ac-549a-49ff-9d55-c350eb466237
post5_0_df

# ╔═╡ e9bbb7b1-4bb4-4985-a123-862dac016e34
md" #### Julia code snippet 5.2"

# ╔═╡ 12782c15-8e09-4fc0-9c87-b421f6543b4d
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

# ╔═╡ af9ecba6-1d04-4441-af9c-a30d3ab0c34a
waffles[waffles.Loc .== ["GA"], :]

# ╔═╡ 52c93bea-3408-4943-8a61-d9bf55b10fc6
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

# ╔═╡ c469af0b-53a4-4e1c-a493-5efb6dd79894
md" #### Julia code snippet 5.3-4"

# ╔═╡ eb9d7fcf-a64a-4ea9-92ca-e4aad98aac9a
begin
	m5_1_1 = Regression(Float64[], (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1_1 = dhmc_sample(m5_1_1, transformation(m5_1_1); rng = Xoshiro(511))
	dhmc_summary(r5_1_1)
end

# ╔═╡ eccdc940-0a74-4872-91ca-01110a5ee347
begin
	priors5_1_1_df = posterior_df(r5_1_1)
	ms5_1_1 = model_summary(priors5_1_1_df, [:a, :bA, :sigma])
end

# ╔═╡ 5a7b17d7-21f9-415c-a747-c66d686ec176
md" #### Julia code snippet 5.5"

# ╔═╡ 8133e8ec-a515-4b2f-a535-efee023b6c59
md" ##### Plot priors of the intercept (`:a`) and the slope (`:bA`)."

# ╔═╡ 1a874a3e-6d02-41bd-ae09-1143c3df1470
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

# ╔═╡ 40af9632-eab8-4a18-a4bf-ea6e0a50d634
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

# ╔═╡ 055d7d2d-c72b-4801-8333-bc4b020c8887
begin
	m5_1 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1 = dhmc_sample(m5_1, transformation(m5_1); rng = Xoshiro(51))
	dhmc_summary(r5_1)
end

# ╔═╡ c27803b4-5488-49a5-abc6-59ea18469051
begin
	post5_1_df = posterior_df(r5_1)
	ms5_1 = model_summary(post5_1_df, [:a, :bA, :sigma])
end

# ╔═╡ cb7982bd-0f5d-4edb-bc52-3c0310a03e40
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

# ╔═╡ 022d12b9-fab7-439e-aadf-80052afbe208
md" #### Julia code snippet 5.6"

# ╔═╡ fa9d6e9c-8454-40b2-b01f-7ceb8421316c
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

# ╔═╡ 68a39bac-64eb-4c6b-a3b1-196113c93329
begin
	m5_2 = Regression(waffles.Divorce_s, (bM = waffles.Marriage_s,), 0.2, 0.5)
	r5_2 = dhmc_sample(m5_2, transformation(m5_2); rng = Xoshiro(52))
	dhmc_summary(r5_2)
end

# ╔═╡ 5810fda9-bef7-40cd-83de-55d75878cc51
begin
	post5_2_df = posterior_df(r5_2)
	ms5_2 = model_summary(post5_2_df, [:a, :bM, :sigma])
end

# ╔═╡ 649ef9be-51c2-4626-a463-19791b4f5cda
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

# ╔═╡ 0375d517-b9f7-4a1d-bcc9-527895d51c4c
md" #### Julia code snippet 5.7"

# ╔═╡ 9282fb4a-d1ed-4376-b29f-9f597afbe0f5
md" ### Using CausalInference.jl and Graphiz.jl"

# ╔═╡ a010d6be-90bf-4f1f-9282-9dd134930372
let
	A = waffles.MedianAgeMarriage_s
	M = waffles.Marriage_s
	D = waffles.Divorce_s
	global p = 0.01
	global X = [A M D]
	global dfAMD = DataFrame(A=A, M=M, D=D)
end;

# ╔═╡ aee931e2-865f-44d4-9c25-9250b7182cf0
begin
	dag_1_edges = "DiGraph DAG_1 {A -> M; M -> D; A -> D;}"
	dag_1 = create_fci_dag("DAG_1", dfAMD, dag_1_edges)
	gvplot(dag_1)
end

# ╔═╡ 49822b44-b62e-4a85-a98e-dcae7ef1ba08
dag_1.g.fadjlist

# ╔═╡ 354bd518-d601-4928-816b-5536c85b9b49
md" ##### Check d-separation between A, M and D"

# ╔═╡ 25316c8a-1211-4066-85cd-8050e0a12705
dsep(dag_1, :A, :M; verbose=true)

# ╔═╡ 57cc0f65-d5ac-4dae-aeae-6c83d3269b4a
dsep(dag_1, :A, :M, [:D])

# ╔═╡ 04048648-e1db-4d7c-b8ee-84ca23bd626c
dsep(dag_1, :A, :D, [:M])

# ╔═╡ 2dff407e-e6af-4d5b-b619-af25f10ed648
dsep(dag_1, :M, :D, [:A]; verbose=true)

# ╔═╡ 8788d439-1d41-41af-9b84-92e638c7de5f
begin
	dag_2_edges = "DiGraph DAG_2 {A -> M; A -> D;}"
	dag_2 = create_fci_dag("DAG_2", dfAMD, dag_2_edges)
	gvplot(dag_2)
end

# ╔═╡ 1080af64-83dd-4aeb-a94f-17f997ba8b6a
md" ##### Check d-separation between M and D in DAG_2."

# ╔═╡ c12770fa-bebd-447c-8c33-29ddd09f8ba5
dsep(dag_2, :D, :M, Symbol[], verbose=true)

# ╔═╡ 5a179658-d5d5-4600-830f-428b23c944e8
dsep(dag_2, :A, :M, [:D]; verbose=true)

# ╔═╡ 1aea3e79-74e8-4c39-9c1e-1cb6acee40d1
md" ###### Check d-separation between M and D conditioned on A"

# ╔═╡ ccd08271-13ca-4ef3-8374-1bcf68ef15fc
dsep(dag_2, :M, :D, [:A]; verbose=true)

# ╔═╡ 59162e5f-d512-4833-a25f-9d309199fcc8
md" #### Julia code snippet 5.8"

# ╔═╡ 2a858d1c-cbea-424f-8118-8b00fcef30a2
md" The conditional independencies a DAG implies, as R's `impliedConditionalIndependencies()` lists them:"

# ╔═╡ 76fd73cb-ab8e-4cf6-b026-f39903c479e6
begin
	DMA_dag2 = DAG("dag{ D <- A -> M }")
	implied_independencies(DMA_dag2)
end

# ╔═╡ 2938595f-a71b-46b9-8a08-c5910ef2f876
md" #### Julia code snippet 5.9"

# ╔═╡ 6cb0910b-6021-4aa0-b083-6aef8915d391
begin
	DMA_dag1 = DAG("dag{ D <- A -> M -> D }")
	implied_independencies(DMA_dag1)
end

# ╔═╡ bb88452d-bbcb-4961-9267-b736edd9a0bb
md" `DMA_dag1` implies no conditional independencies, so the data can't rule it out."

# ╔═╡ d4a39aff-a58f-4ce0-a347-f9cf23904ebc
md" #### Use WaffleHouses data"

# ╔═╡ 215988af-dd78-481b-8ca4-81424ca8af7d
dag_1.covm

# ╔═╡ 98b61c41-a491-4b8c-9596-f82f52e9377f
@time est_g = pcalg(dfAMD, 0.01, gausscitest)

# ╔═╡ 3930b7bf-871f-4d56-b890-e2ff26e6514f
est_g

# ╔═╡ 7cea4030-111c-472e-8443-5d07ae857689
est_g.fadjlist

# ╔═╡ 1d282e6b-4515-4c93-aedc-7ee84d135d8e
est_g_edges = [(:A, :M), (:A, :D), (:M, :A), (:D, :A)];

# ╔═╡ 8ca52a59-91a9-4b2f-a6e0-69c97876d323
md" #### Julia code snippet 5.10"

# ╔═╡ 2c4b7e82-9f29-47a0-8f2e-b5a2bd31560e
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

# ╔═╡ eed53c3f-a574-42b0-9509-67e30d971b31
begin
	m5_3 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s, bM = waffles.Marriage_s), 0.2, 0.5)
	r5_3 = dhmc_sample(m5_3, transformation(m5_3); rng = Xoshiro(53))
	dhmc_summary(r5_3)
end

# ╔═╡ 9ce80e09-b32c-4717-8aa8-a504ba50f93d
begin
	post5_3_df = posterior_df(r5_3)
	ms5_3 = model_summary(post5_3_df, [:a, :bA, :bM, :sigma])
end

# ╔═╡ 3305c2c9-cad4-4559-904f-331eb80f05a0
md" #### Julia code snippet 5.11"

# ╔═╡ 809c5307-e58d-4be7-924e-62c31d0bc8e6
md"
!!! note
Once we know median age at marriage (A) for a State, there is limited or no additional predictive power in also knowing the rate of marriage (M) in that State. See above result for `dsep(dag_2, :M, :D, [:A]; verbose=true)`.
"

# ╔═╡ 7230f0aa-0437-42f3-9c6e-f0e7e7f45ff8
begin
	(s1, f1) = plot_model_coef(["m5.1" => post5_1_df, "m5.2" => post5_2_df, "m5.3" => post5_3_df], [:bA, :bM, :sigma]; 
		title="Comparison of coefficient bA and bM locations and ranges for models m5.1, m5.2 and m5.3.")
	f1
end

# ╔═╡ c1bd2dc0-d298-4c60-b854-9d5c1e563530
md" #### Julia code snippet 5.12"

# ╔═╡ 0d808f31-4856-4bea-b60d-9ca8acc315df
let
	N = 50
	age = rand(Normal(), N)
	global sim5_12 = DataFrame(
		age = age,
		mar = [rand(Normal(-a, 1), 1)[1] for a in age],
		div = [rand(Normal(a, 1), 1)[1] for a in age]
	)
end

# ╔═╡ db7294fd-d00d-4857-936e-49c0c4a01c7f
let
	mar = [rand(Normal(s, 1), 1)[1] for s in sim5_12.age .+ sim5_12.mar]
end

# ╔═╡ 69920d6c-58e0-4801-b8c3-c0e2810149fc
md" #### Julia code snippet 5.13"

# ╔═╡ 03a95cd6-f690-4db8-9592-9bbeadfa3e1e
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

# ╔═╡ 50dc481b-ad70-4127-a654-4884059a3672
begin
	m5_4 = Regression(waffles.Marriage_s, (bAM = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_4 = dhmc_sample(m5_4, transformation(m5_4); rng = Xoshiro(54))
	dhmc_summary(r5_4)
end

# ╔═╡ eca4087b-0d2b-4947-bb12-a0da92664e62
begin
	post5_4_df = posterior_df(r5_4)
	ms5_4 = model_summary(post5_4_df, [:a, :bAM, :sigma])
end

# ╔═╡ 869cca0b-bcc8-47da-95f6-a5481ad63c17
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

# ╔═╡ e4011cc2-4cfb-4717-9ef9-1c59b52e036f
begin
	m5_5 = Regression(waffles.MedianAgeMarriage_s, (bMA = waffles.Marriage_s,), 0.2, 0.5)
	r5_5 = dhmc_sample(m5_5, transformation(m5_5); rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ a6f7bee4-8034-4bc9-82f4-3f0df7544f95
begin
	post5_5_df = posterior_df(r5_5)
	ms5_5 = model_summary(post5_5_df, [:a, :bMA, :sigma])
end

# ╔═╡ f9421598-5b1e-411a-990c-4d5d10a22c83
md" #### Julia code snipper 5.14"

# ╔═╡ b2d2432f-aa4c-4b22-9bcf-b95dd86a8bf7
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

# ╔═╡ 1176842e-4e2f-4be7-bf73-e9349d8ba33a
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

# ╔═╡ 267f7dcb-c331-481e-ab51-3e95c7f878d8
begin
	m5_5a = Regression(res_df.D, (b = res_df.AM_res,), 0.2, 0.5)
	r5_5a = dhmc_sample(m5_5a, transformation(m5_5a); rng = Xoshiro(551))
	dhmc_summary(r5_5a)
end

# ╔═╡ 0ff05b7f-5ae2-4249-b2f6-818e3713e04a
begin
	post5_5a_df = posterior_df(r5_5a)
	ms5_5a = model_summary(post5_5a_df, [:a, :b, :sigma])
end

# ╔═╡ 1c2af112-1059-41ed-9e54-578d663d737d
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

# ╔═╡ 21934542-b14a-4ab4-b79d-cfd43dd1e2ae
begin
	m5_5b = Regression(res_df.D, (b = res_df.MA_res,), 0.2, 0.5)
	r5_5b = dhmc_sample(m5_5b, transformation(m5_5b); rng = Xoshiro(552))
	dhmc_summary(r5_5b)
end

# ╔═╡ d2784d0a-fac1-4126-8845-b4754461920e
begin
	post5_5b_df = posterior_df(r5_5b)
	ms5_5b = model_summary(post5_5b_df, [:a, :b, :sigma])
end

# ╔═╡ 515f0906-8930-43fe-8488-58b0989be141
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

# ╔═╡ 2d0948ac-b0d9-4d19-9952-0f6debe1f47b
md" #### Julia code snippet 5.15 (the `link` part)"

# ╔═╡ bb810f74-b8c2-443e-ada8-222d8fce6e8a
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

# ╔═╡ 149962b9-303b-4116-8dbc-c2c77c8cd601
md" #### Julia code snippet 5.15 (the `sim` part)"

# ╔═╡ 8df11045-8e5a-4b16-9f13-5a2a155fddcf
md" Simulate a divorce rate for each posterior draw and state, as `sim(m5.3)` does: the 89% prediction intervals are wider than those of `mu`, because they include `sigma`."

# ╔═╡ 7b6bdcd6-5323-4bce-ad87-8fa253ece4b5
begin
	Random.seed!(1)
	D_sim = rand.(Normal.(res, post5_3_df.sigma))   # draws x states
	_, D_PI_lower, D_PI_upper = estimparam(D_sim)
	DataFrame(L = div_df.L, D = div_df.D, mu_lower = div_df.l, mu_upper = div_df.u,
		D_PI_lower = D_PI_lower, D_PI_upper = D_PI_upper)
end

# ╔═╡ 0357c60c-e75e-418d-bbcd-a2d139059f22
md" #### Julia code snippets 5.16 - 5.17"

# ╔═╡ be04ed83-7f44-4db8-92da-ef737917d15c
md" Posterior predictions against the observed divorce rates; a few states are labelled, as `identify()` does in R."

# ╔═╡ e7929b0f-c64b-4249-8e3e-b1db1b0afcac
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

# ╔═╡ 3d551494-1a28-43ac-b0a1-5961d7c7f6c9
md" #### Julia code snippet 5.18"

# ╔═╡ 2680cdfe-500c-4a4d-8142-0cf5c2b76653
md" A spurious association: `x_spur` depends on `x_real`, and `y` depends only on `x_real`. On its own `x_spur` predicts `y`; together with `x_real` its coefficient goes to about zero."

# ╔═╡ cfacb39f-0d6b-48c6-95b6-d9fa80e57abb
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

# ╔═╡ f21c2c87-4661-4b48-8480-db2d94d41770
md" #### Julia code snippet 5.19"

# ╔═╡ 33dc2bb0-c9d5-4651-80a2-7633f9a05dff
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

# ╔═╡ fd9ceecb-65b3-41bc-831c-4b98283e950a
md"""
m5.3_A has two outcomes, M and D, each with its own regression: a model of the whole DAG A → M → D, A → D. The generic `Regression` has one outcome, so this model is written out:
"""

# ╔═╡ f25bccc3-7966-47f8-b70d-434676bb3180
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

# ╔═╡ 8fb26ef5-1ae7-47eb-bf02-c21ed5cc5bb0
begin
	m5_3_A = M5_3_A(waffles.Divorce_s, waffles.Marriage_s, waffles.MedianAgeMarriage_s)
	r5_3_A = dhmc_sample(m5_3_A, t5_3_A; rng = Xoshiro(531))
	dhmc_summary(r5_3_A)
end

# ╔═╡ bb18fd37-fd68-4e3e-ae57-280f985e2472
begin
	post5_3_A_df = posterior_df(r5_3_A)
	ms5_3_A = model_summary(post5_3_A_df, [:a, :bA, :bM, :sigma, :aM, :bAM, :sigma_M])
end

# ╔═╡ 0752daef-cf61-4ae3-a14b-6211e08bc466
md" #### Julia code snippet 5.20"

# ╔═╡ 55b67c59-4622-4161-9df5-b9c34413414b
a_seq = range(-2, stop=2, length=30);

# ╔═╡ 8ad47f50-b1bf-4864-bba8-704441f64c03
md" #### Julia code snippet 5.21 (and 5.25 - 5.27)"

# ╔═╡ 3672310e-f3c3-46c4-a907-d3829d977190
md" Simulate M from A, then D from A and the simulated M, for every posterior draw. This is what `sim(m5.3_A, data=sim_dat, vars=c(\"M\",\"D\"))` does, written out as in snippets 5.25 - 5.27."

# ╔═╡ bee41882-8789-4670-805b-b1ef19b54bcd
begin
	Random.seed!(1)
	# A -> M
	m_sim = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a_seq]
	# A -> D and A -> M -> D
	d_sim = [rand(Normal(r.a + r.bA * a_seq[i] + r.bM * m_sim[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in eachindex(a_seq)]
end;

# ╔═╡ 42b1e32a-3539-4fda-8869-c5e7b7b889c3
md" ##### Means of the simulated M and D for each value of A."

# ╔═╡ e37daed0-342b-45de-a680-00b45c3ab191
mean(m_sim; dims=1)

# ╔═╡ 5ef26915-5ca0-4ad6-b634-1dd1056c6833
mean(d_sim; dims=1)

# ╔═╡ 32a9e0d8-40c2-44d4-8749-6188cb630109
md" #### Julia code snippet 5.22"

# ╔═╡ 867bc5ea-5d57-4c7d-b0b5-0ab65fb85fa6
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

# ╔═╡ 0acd0ef0-1ead-4562-9641-35e73a940c07
md" #### Julia code snippet 5.23"

# ╔═╡ 30faea3c-087e-4434-b0a9-cce6ba26514e
md" The expected effect on D of changing the median age of marriage from 20 to 30 (standardized with mean 26.1 and sd 1.24)."

# ╔═╡ 5c0e0aae-4571-445e-926f-34707b11793b
let
	a2 = ([20, 30] .- 26.1) ./ 1.24
	Random.seed!(2)
	m2 = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a2]
	d2 = [rand(Normal(r.a + r.bA * a2[i] + r.bM * m2[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in 1:2]
	mean(d2[:, 2] .- d2[:, 1])
end

# ╔═╡ d5f4f26e-57eb-4019-a20f-6594ed8c0a7a
md" #### Julia code snippet 5.24

Manipulating M (with A = 0): the effect of M on D."

# ╔═╡ 75672407-e56b-48d2-b9b5-d40bc95b2e25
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

# ╔═╡ 464fbd2d-a8e6-4bce-ad0f-965010f225b1
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 6e0ac61b-6a55-41da-bec0-30a91c0bc8a7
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

# ╔═╡ 61baa92f-267d-49ab-8415-547c51b515c8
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

# ╔═╡ 1d8bca5d-6660-4dca-ab78-2a6d933f1c60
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

# ╔═╡ 2caf6c9f-4875-4a8b-81d6-c674f9b4d324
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

# ╔═╡ 8af8fdce-b596-451c-ad57-c49c42870e74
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

# ╔═╡ 99073aba-a90b-4fca-9ea7-865fd5058114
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

# ╔═╡ 601afac5-865d-4574-a62b-7721c2c574da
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

# ╔═╡ 54045451-d1ae-42d4-8a90-33cbeb4ea779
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

# ╔═╡ 4bc5928b-7dea-466e-8806-4face9f0eea8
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

# ╔═╡ 8d570cd2-6353-49c8-b36e-244687b9ca1f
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

# ╔═╡ a5a85c8e-853f-4cf7-8907-1f7eef3fe774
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

# ╔═╡ 84389000-932d-4680-bd56-b2602b7e8475
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ f417a421-f288-4496-a847-9b206e4bea6e
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 95bf46ab-ac90-4b4b-b2a4-267f733726c3
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═9dcf1339-2405-48cf-90fe-681cd6481456
# ╠═7291a740-1b36-4531-9c00-dd583d05a917
# ╠═e7133ef8-9886-450f-9a75-bf0230ae7a46
# ╟─f15c46f8-85e3-46e8-b52c-6c83cb94a40d
# ╟─1e75f3df-d5a5-4f07-94d5-8774ea5a8020
# ╟─9e69f765-322d-4098-afce-f9b22f342788
# ╠═dee8cd9a-c9a7-4b95-b80c-32f65f82f4f1
# ╠═bb6dcac8-d6c8-4bae-b360-451b7413e139
# ╠═8d23a05f-88fc-4be8-bf31-e88121645488
# ╟─9dc77951-5566-48c8-afd5-eb5fbf113abe
# ╟─70587e1b-74ab-416b-9b43-c1eb8437a45f
# ╠═e748a2ab-329f-4ec6-807f-93eb0dae1194
# ╠═91c7c1d5-e743-4031-888a-5e30f503d82b
# ╠═e2cf84ac-549a-49ff-9d55-c350eb466237
# ╟─e9bbb7b1-4bb4-4985-a123-862dac016e34
# ╠═12782c15-8e09-4fc0-9c87-b421f6543b4d
# ╠═af9ecba6-1d04-4441-af9c-a30d3ab0c34a
# ╟─52c93bea-3408-4943-8a61-d9bf55b10fc6
# ╟─c469af0b-53a4-4e1c-a493-5efb6dd79894
# ╠═eb9d7fcf-a64a-4ea9-92ca-e4aad98aac9a
# ╠═eccdc940-0a74-4872-91ca-01110a5ee347
# ╟─5a7b17d7-21f9-415c-a747-c66d686ec176
# ╟─8133e8ec-a515-4b2f-a535-efee023b6c59
# ╠═1a874a3e-6d02-41bd-ae09-1143c3df1470
# ╟─40af9632-eab8-4a18-a4bf-ea6e0a50d634
# ╠═055d7d2d-c72b-4801-8333-bc4b020c8887
# ╠═c27803b4-5488-49a5-abc6-59ea18469051
# ╠═cb7982bd-0f5d-4edb-bc52-3c0310a03e40
# ╟─022d12b9-fab7-439e-aadf-80052afbe208
# ╟─fa9d6e9c-8454-40b2-b01f-7ceb8421316c
# ╠═68a39bac-64eb-4c6b-a3b1-196113c93329
# ╠═5810fda9-bef7-40cd-83de-55d75878cc51
# ╠═649ef9be-51c2-4626-a463-19791b4f5cda
# ╟─0375d517-b9f7-4a1d-bcc9-527895d51c4c
# ╟─9282fb4a-d1ed-4376-b29f-9f597afbe0f5
# ╠═a010d6be-90bf-4f1f-9282-9dd134930372
# ╠═aee931e2-865f-44d4-9c25-9250b7182cf0
# ╠═49822b44-b62e-4a85-a98e-dcae7ef1ba08
# ╟─354bd518-d601-4928-816b-5536c85b9b49
# ╠═25316c8a-1211-4066-85cd-8050e0a12705
# ╠═57cc0f65-d5ac-4dae-aeae-6c83d3269b4a
# ╠═04048648-e1db-4d7c-b8ee-84ca23bd626c
# ╠═2dff407e-e6af-4d5b-b619-af25f10ed648
# ╠═8788d439-1d41-41af-9b84-92e638c7de5f
# ╟─1080af64-83dd-4aeb-a94f-17f997ba8b6a
# ╠═c12770fa-bebd-447c-8c33-29ddd09f8ba5
# ╠═5a179658-d5d5-4600-830f-428b23c944e8
# ╟─1aea3e79-74e8-4c39-9c1e-1cb6acee40d1
# ╠═ccd08271-13ca-4ef3-8374-1bcf68ef15fc
# ╟─59162e5f-d512-4833-a25f-9d309199fcc8
# ╟─2a858d1c-cbea-424f-8118-8b00fcef30a2
# ╠═76fd73cb-ab8e-4cf6-b026-f39903c479e6
# ╟─2938595f-a71b-46b9-8a08-c5910ef2f876
# ╠═6cb0910b-6021-4aa0-b083-6aef8915d391
# ╟─bb88452d-bbcb-4961-9267-b736edd9a0bb
# ╟─d4a39aff-a58f-4ce0-a347-f9cf23904ebc
# ╠═215988af-dd78-481b-8ca4-81424ca8af7d
# ╠═98b61c41-a491-4b8c-9596-f82f52e9377f
# ╠═3930b7bf-871f-4d56-b890-e2ff26e6514f
# ╠═7cea4030-111c-472e-8443-5d07ae857689
# ╠═1d282e6b-4515-4c93-aedc-7ee84d135d8e
# ╟─8ca52a59-91a9-4b2f-a6e0-69c97876d323
# ╟─2c4b7e82-9f29-47a0-8f2e-b5a2bd31560e
# ╠═eed53c3f-a574-42b0-9509-67e30d971b31
# ╠═9ce80e09-b32c-4717-8aa8-a504ba50f93d
# ╟─3305c2c9-cad4-4559-904f-331eb80f05a0
# ╟─809c5307-e58d-4be7-924e-62c31d0bc8e6
# ╠═7230f0aa-0437-42f3-9c6e-f0e7e7f45ff8
# ╟─c1bd2dc0-d298-4c60-b854-9d5c1e563530
# ╠═0d808f31-4856-4bea-b60d-9ca8acc315df
# ╠═db7294fd-d00d-4857-936e-49c0c4a01c7f
# ╟─69920d6c-58e0-4801-b8c3-c0e2810149fc
# ╟─03a95cd6-f690-4db8-9592-9bbeadfa3e1e
# ╠═50dc481b-ad70-4127-a654-4884059a3672
# ╠═eca4087b-0d2b-4947-bb12-a0da92664e62
# ╟─869cca0b-bcc8-47da-95f6-a5481ad63c17
# ╠═e4011cc2-4cfb-4717-9ef9-1c59b52e036f
# ╠═a6f7bee4-8034-4bc9-82f4-3f0df7544f95
# ╟─f9421598-5b1e-411a-990c-4d5d10a22c83
# ╠═b2d2432f-aa4c-4b22-9bcf-b95dd86a8bf7
# ╟─1176842e-4e2f-4be7-bf73-e9349d8ba33a
# ╠═267f7dcb-c331-481e-ab51-3e95c7f878d8
# ╠═0ff05b7f-5ae2-4249-b2f6-818e3713e04a
# ╟─1c2af112-1059-41ed-9e54-578d663d737d
# ╠═21934542-b14a-4ab4-b79d-cfd43dd1e2ae
# ╠═d2784d0a-fac1-4126-8845-b4754461920e
# ╠═515f0906-8930-43fe-8488-58b0989be141
# ╟─2d0948ac-b0d9-4d19-9952-0f6debe1f47b
# ╠═bb810f74-b8c2-443e-ada8-222d8fce6e8a
# ╟─149962b9-303b-4116-8dbc-c2c77c8cd601
# ╟─8df11045-8e5a-4b16-9f13-5a2a155fddcf
# ╠═7b6bdcd6-5323-4bce-ad87-8fa253ece4b5
# ╟─0357c60c-e75e-418d-bbcd-a2d139059f22
# ╟─be04ed83-7f44-4db8-92da-ef737917d15c
# ╠═e7929b0f-c64b-4249-8e3e-b1db1b0afcac
# ╟─3d551494-1a28-43ac-b0a1-5961d7c7f6c9
# ╟─2680cdfe-500c-4a4d-8142-0cf5c2b76653
# ╠═cfacb39f-0d6b-48c6-95b6-d9fa80e57abb
# ╟─f21c2c87-4661-4b48-8480-db2d94d41770
# ╟─33dc2bb0-c9d5-4651-80a2-7633f9a05dff
# ╟─fd9ceecb-65b3-41bc-831c-4b98283e950a
# ╠═f25bccc3-7966-47f8-b70d-434676bb3180
# ╠═8fb26ef5-1ae7-47eb-bf02-c21ed5cc5bb0
# ╠═bb18fd37-fd68-4e3e-ae57-280f985e2472
# ╟─0752daef-cf61-4ae3-a14b-6211e08bc466
# ╠═55b67c59-4622-4161-9df5-b9c34413414b
# ╟─8ad47f50-b1bf-4864-bba8-704441f64c03
# ╟─3672310e-f3c3-46c4-a907-d3829d977190
# ╠═bee41882-8789-4670-805b-b1ef19b54bcd
# ╟─42b1e32a-3539-4fda-8869-c5e7b7b889c3
# ╠═e37daed0-342b-45de-a680-00b45c3ab191
# ╠═5ef26915-5ca0-4ad6-b634-1dd1056c6833
# ╟─32a9e0d8-40c2-44d4-8749-6188cb630109
# ╠═867bc5ea-5d57-4c7d-b0b5-0ab65fb85fa6
# ╟─0acd0ef0-1ead-4562-9641-35e73a940c07
# ╟─30faea3c-087e-4434-b0a9-cce6ba26514e
# ╠═5c0e0aae-4571-445e-926f-34707b11793b
# ╠═d5f4f26e-57eb-4019-a20f-6594ed8c0a7a
# ╠═75672407-e56b-48d2-b9b5-d40bc95b2e25
# ╟─464fbd2d-a8e6-4bce-ad0f-965010f225b1
# ╠═6e0ac61b-6a55-41da-bec0-30a91c0bc8a7
# ╠═61baa92f-267d-49ab-8415-547c51b515c8
# ╠═1d8bca5d-6660-4dca-ab78-2a6d933f1c60
# ╠═2caf6c9f-4875-4a8b-81d6-c674f9b4d324
# ╠═8af8fdce-b596-451c-ad57-c49c42870e74
# ╠═99073aba-a90b-4fca-9ea7-865fd5058114
# ╠═601afac5-865d-4574-a62b-7721c2c574da
# ╠═54045451-d1ae-42d4-8a90-33cbeb4ea779
# ╠═4bc5928b-7dea-466e-8806-4face9f0eea8
# ╠═8d570cd2-6353-49c8-b36e-244687b9ca1f
# ╠═a5a85c8e-853f-4cf7-8907-1f7eef3fe774
# ╠═84389000-932d-4680-bd56-b2602b7e8475
# ╟─f417a421-f288-4496-a847-9b206e4bea6e
# ╠═95bf46ab-ac90-4b4b-b2a4-267f733726c3
