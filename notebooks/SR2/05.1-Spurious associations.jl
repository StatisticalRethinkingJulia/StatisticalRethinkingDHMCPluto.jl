### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 98f60ba8-8575-4a77-9b6a-296f6d3bd1d6
using Pkg

# ╔═╡ 22e1157f-a1b5-4ce3-a49e-73999395acf9
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 9e730537-d9d1-47e0-a638-1d17011160d6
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

# ╔═╡ a0b6cf3c-af3e-4e7d-9380-1dcfb2704b54
md" ## 5.1 - Spurious associations (DynamicHMC)."

# ╔═╡ 09215f59-d38b-4b5c-a4ad-a07a2cb55574
md" #### Julia code snippet 5.1"

# ╔═╡ 38fc8012-ca79-47df-a03c-d88c624367b4
md" ##### Set page layout for notebook."

# ╔═╡ a4898dc0-8c22-4ff4-9bae-e5c0706df234
notebook_layout(left = "max(5px, 3%)", right = "max(5px, 6%)")

# ╔═╡ cafc9819-06d3-4a2d-bd0b-15b57639e037
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim=';');
	scale_df_cols!(waffles, [:Marriage, :MedianAgeMarriage, :Divorce])
	waffles.Whpm = waffles.WaffleHouses./waffles.Population
	waffles[:, [:Loc, :Population, :Marriage, :MedianAgeMarriage, :Divorce, :Divorce_s]]
end

# ╔═╡ 8255836b-5e67-42d3-a988-22998713bad0
describe(waffles)

# ╔═╡ abe90637-788a-44a8-a2cd-a7d272b50b68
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

So one struct serves them all. The predictors are a NamedTuple keyed by the name of their slope: `(bA = A, bM = M)` gives the parameters `a`, `bA`, `bM` and `sigma` of m5.3. `transformation(m)` builds the matching transformation: the slopes and `a` are unconstrained, `sigma` is positive. Stan's `exponential(1)` is a rate; Julia's `Exponential` takes the scale, which is the same for a rate of 1.
"""

# ╔═╡ fb9d23fb-58f4-47c2-8b67-4c87cd581814
begin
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
end;

# ╔═╡ 46a88003-2c6c-4884-8092-c051b0ad0069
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

# ╔═╡ edc045ca-cd7e-4756-9077-1208a05cce4d
begin
	m5_0 = Regression(waffles.Divorce, (bW = waffles.Whpm,), 5.0, 5.0)
	r5_0 = dhmc_sample(m5_0, transformation(m5_0); rng = Xoshiro(50))
	dhmc_summary(r5_0)
end

# ╔═╡ 46aee9f7-aa1b-4a38-b776-00acff4c1968
begin
	post5_0_df = posterior_df(r5_0)
	ms5_0 = model_summary(post5_0_df, [:a, :bW, :sigma])
end

# ╔═╡ 68005aab-6590-4613-890b-3a07308d509f
post5_0_df

# ╔═╡ e0aa5b0d-7afc-4194-a30f-31b00c36646e
md" #### Julia code snippet 5.2"

# ╔═╡ ae6cb713-4387-48d1-89b6-ba5facc59ecf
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

# ╔═╡ 5856d843-7b1a-44f6-a3c2-dc0d2d92d2e2
waffles[waffles.Loc .== ["GA"], :]

# ╔═╡ b6c7d469-33d2-4709-b443-44ad8559c010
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

# ╔═╡ 44bc280a-49ea-4cb9-886f-b4f491254e80
md" #### Julia code snippet 5.3-4"

# ╔═╡ f5435bcc-053f-42d3-b22a-ed8a297661fa
begin
	m5_1_1 = Regression(Float64[], (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1_1 = dhmc_sample(m5_1_1, transformation(m5_1_1); rng = Xoshiro(511))
	dhmc_summary(r5_1_1)
end

# ╔═╡ 4e872dc5-1325-40df-8541-f67e675beb21
begin
	priors5_1_1_df = posterior_df(r5_1_1)
	ms5_1_1 = model_summary(priors5_1_1_df, [:a, :bA, :sigma])
end

# ╔═╡ ed1d4131-e17d-4e68-b2d1-3fc094e9fed7
md" #### Julia code snippet 5.5"

# ╔═╡ 6391ee28-58fe-4991-a4e2-74893ee8871a
md" ##### Plot priors of the intercept (`:a`) and the slope (`:bA`)."

# ╔═╡ 88ffdf0b-2d2b-4d6f-b799-f9018df6de6e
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

# ╔═╡ a226b6cb-4393-4d32-8bca-fc661d234b64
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

# ╔═╡ 6ac150e9-ebb5-4e16-b5af-38059da4c968
begin
	m5_1 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_1 = dhmc_sample(m5_1, transformation(m5_1); rng = Xoshiro(51))
	dhmc_summary(r5_1)
end

# ╔═╡ ed21d454-029f-41e9-b755-0d261a3f06ce
begin
	post5_1_df = posterior_df(r5_1)
	ms5_1 = model_summary(post5_1_df, [:a, :bA, :sigma])
end

# ╔═╡ da4594d2-26a1-4e0e-9159-b33bae09bc7d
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

# ╔═╡ 63d59b5c-7f7b-4a4d-9e7a-763fba87e8e9
md" #### Julia code snippet 5.6"

# ╔═╡ 707f4bb8-eea3-4f6b-a0aa-f035914ed2f0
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

# ╔═╡ 9b754255-0d7e-4cae-be79-53163d6db317
begin
	m5_2 = Regression(waffles.Divorce_s, (bM = waffles.Marriage_s,), 0.2, 0.5)
	r5_2 = dhmc_sample(m5_2, transformation(m5_2); rng = Xoshiro(52))
	dhmc_summary(r5_2)
end

# ╔═╡ a3363b26-d7e1-4b03-b43d-58161591a7c3
begin
	post5_2_df = posterior_df(r5_2)
	ms5_2 = model_summary(post5_2_df, [:a, :bM, :sigma])
end

# ╔═╡ f1deb67e-10c9-42f5-bbda-41647f5331ff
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

# ╔═╡ 15d9d219-6598-4120-8358-b1f517bec302
md" #### Julia code snippet 5.7"

# ╔═╡ 524acd66-b371-4fbd-a406-9e55a746bbb7
md" ### Using CausalInference.jl and Graphiz.jl"

# ╔═╡ 16567c27-b72c-4a45-bbee-f6760244dc10
let
	A = waffles.MedianAgeMarriage_s
	M = waffles.Marriage_s
	D = waffles.Divorce_s
	global p = 0.01
	global X = [A M D]
	global dfAMD = DataFrame(A=A, M=M, D=D)
end;

# ╔═╡ 04f2710e-5edd-4a5f-b206-43faa0bb976b
begin
	dag_1_edges = "DiGraph DAG_1 {A -> M; M -> D; A -> D;}"
	dag_1 = create_fci_dag("DAG_1", dfAMD, dag_1_edges)
	gvplot(dag_1)
end

# ╔═╡ a77a83d9-a1a2-4e08-8bb1-467e45b02491
dag_1.g.fadjlist

# ╔═╡ da0d0bf7-dedb-407c-9e74-988cceb7c3d6
md" ##### Check d-separation between A, M and D"

# ╔═╡ 440528da-8b64-43b5-944a-014df944fc02
dsep(dag_1, :A, :M; verbose=true)

# ╔═╡ 9e60c5ae-4782-4424-850d-35cd15f8b5c6
dsep(dag_1, :A, :M, [:D])

# ╔═╡ 71532811-1cb8-408b-abe5-0980ab2f16b5
dsep(dag_1, :A, :D, [:M])

# ╔═╡ af727c5e-96bd-4815-9f4c-2377fe550984
dsep(dag_1, :M, :D, [:A]; verbose=true)

# ╔═╡ e8e9368e-ffd1-4f02-a829-83e95afcb08a
begin
	dag_2_edges = "DiGraph DAG_2 {A -> M; A -> D;}"
	dag_2 = create_fci_dag("DAG_2", dfAMD, dag_2_edges)
	gvplot(dag_2)
end

# ╔═╡ aa20c047-6cf0-47ac-bafb-63d400fdf68d
md" ##### Check d-separation between M and D in DAG_2."

# ╔═╡ 0ba91efa-3cde-44cd-8eb8-5ec7bac786e3
dsep(dag_2, :D, :M, Symbol[], verbose=true)

# ╔═╡ 8ee4758d-25f7-4c92-8bdd-c283c36aee74
dsep(dag_2, :A, :M, [:D]; verbose=true)

# ╔═╡ 2bb99065-3bb1-48e4-9e7a-d9be02baf720
md" ###### Check d-separation between M and D conditioned on A"

# ╔═╡ dca6a747-b012-40d5-8793-d6deb8fc8646
dsep(dag_2, :M, :D, [:A]; verbose=true)

# ╔═╡ 55ad6ca3-98a9-4639-a25b-d3c2788ed11e
md" #### Julia code snippet 5.8"

# ╔═╡ ef559237-f19a-4a7a-95c1-bb2761e83613
md" The conditional independencies a DAG implies, as R's `impliedConditionalIndependencies()` lists them:"

# ╔═╡ 97213694-18d1-42ec-abc7-59badf7d5190
begin
	DMA_dag2 = DAG("dag{ D <- A -> M }")
	implied_independencies(DMA_dag2)
end

# ╔═╡ 3555785b-1ad9-4d6c-994e-e8ac99628bdf
md" #### Julia code snippet 5.9"

# ╔═╡ 2548da49-53f1-4942-ac4f-a93a972f0cc8
begin
	DMA_dag1 = DAG("dag{ D <- A -> M -> D }")
	implied_independencies(DMA_dag1)
end

# ╔═╡ e10d0a01-45ee-4a40-956a-56a0ae901825
md" `DMA_dag1` implies no conditional independencies, so the data can't rule it out."

# ╔═╡ b66ffe86-e189-40aa-9a3f-b98c5ca98ea8
md" #### Use WaffleHouses data"

# ╔═╡ b63e50aa-79aa-474f-a248-3658a798c60c
dag_1.covm

# ╔═╡ 52608a5c-2b53-4269-a170-24df2d606986
@time est_g = pcalg(dfAMD, 0.01, gausscitest)

# ╔═╡ 1183d511-03b6-47df-8307-84a3f3a8af90
est_g

# ╔═╡ f29e7d84-9467-40ef-a389-3a58de38dec9
est_g.fadjlist

# ╔═╡ b15c7cec-639c-44fe-ae26-52f8cc86323c
est_g_edges = [(:A, :M), (:A, :D), (:M, :A), (:D, :A)];

# ╔═╡ dd62cfde-868d-4b88-b666-2fd11a17cbc0
md" #### Julia code snippet 5.10"

# ╔═╡ ee5cdea8-b4e0-4def-9864-bee2a99f9709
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

# ╔═╡ a0c45672-4a4b-4509-aa0e-610464d08ece
begin
	m5_3 = Regression(waffles.Divorce_s, (bA = waffles.MedianAgeMarriage_s, bM = waffles.Marriage_s), 0.2, 0.5)
	r5_3 = dhmc_sample(m5_3, transformation(m5_3); rng = Xoshiro(53))
	dhmc_summary(r5_3)
end

# ╔═╡ 40e5e04f-197d-4696-9042-ceb72c27128c
begin
	post5_3_df = posterior_df(r5_3)
	ms5_3 = model_summary(post5_3_df, [:a, :bA, :bM, :sigma])
end

# ╔═╡ c8863a43-2c24-49c6-a334-2bc37e9d3808
md" #### Julia code snippet 5.11"

# ╔═╡ a8fa4788-c26e-4fb1-9450-a65d632807e6
md"
!!! note
Once we know median age at marriage (A) for a State, there is limited or no additional predictive power in also knowing the rate of marriage (M) in that State. See above result for `dsep(dag_2, :M, :D, [:A]; verbose=true)`.
"

# ╔═╡ 9fe65ee6-d3d6-4541-b50c-86a2f5dd1d81
begin
	(s1, f1) = plot_model_coef(["m5.1" => post5_1_df, "m5.2" => post5_2_df, "m5.3" => post5_3_df], [:bA, :bM, :sigma]; 
		title="Comparison of coefficient bA and bM locations and ranges for models m5.1, m5.2 and m5.3.")
	f1
end

# ╔═╡ c9a8dfef-cc5b-4aa5-92d3-cc634f58bd31
md" #### Julia code snippet 5.12"

# ╔═╡ 036afb4f-8321-45ed-926d-ba336aca0449
let
	N = 50
	age = rand(Normal(), N)
	global sim5_12 = DataFrame(
		age = age,
		mar = [rand(Normal(-a, 1), 1)[1] for a in age],
		div = [rand(Normal(a, 1), 1)[1] for a in age]
	)
end

# ╔═╡ 3157654a-d160-4e17-8400-6d69d1b3fbf1
let
	mar = [rand(Normal(s, 1), 1)[1] for s in sim5_12.age .+ sim5_12.mar]
end

# ╔═╡ e515c722-3651-4f84-94a9-0435feac6a30
md" #### Julia code snippet 5.13"

# ╔═╡ 0dfa9120-1bfa-4cb3-b3ce-635d52ee276d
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

# ╔═╡ cfdf8f7d-0143-46b4-8fc1-e2a032500d1e
begin
	m5_4 = Regression(waffles.Marriage_s, (bAM = waffles.MedianAgeMarriage_s,), 0.2, 0.5)
	r5_4 = dhmc_sample(m5_4, transformation(m5_4); rng = Xoshiro(54))
	dhmc_summary(r5_4)
end

# ╔═╡ 5a4b64b5-ecea-4fa0-903f-9773f30ea2fa
begin
	post5_4_df = posterior_df(r5_4)
	ms5_4 = model_summary(post5_4_df, [:a, :bAM, :sigma])
end

# ╔═╡ 2cebec12-840f-4b0b-b2e0-7952f61358ff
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

# ╔═╡ 04d86be7-83e6-4fec-a256-e40375ee8682
begin
	m5_5 = Regression(waffles.MedianAgeMarriage_s, (bMA = waffles.Marriage_s,), 0.2, 0.5)
	r5_5 = dhmc_sample(m5_5, transformation(m5_5); rng = Xoshiro(55))
	dhmc_summary(r5_5)
end

# ╔═╡ 7ab371e7-580f-40b9-8ce0-98515c751632
begin
	post5_5_df = posterior_df(r5_5)
	ms5_5 = model_summary(post5_5_df, [:a, :bMA, :sigma])
end

# ╔═╡ 886e5989-0406-44c4-a4ca-87d0d093b3dd
md" #### Julia code snipper 5.14"

# ╔═╡ 848f00fb-3ed4-4988-a6b2-d7b4a8dfc1ee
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

# ╔═╡ eac95955-9c59-457f-8f59-dd8104c77c9a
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

# ╔═╡ 27df9338-ecda-46ec-adc5-f4102a5f223a
begin
	m5_5a = Regression(res_df.D, (b = res_df.AM_res,), 0.2, 0.5)
	r5_5a = dhmc_sample(m5_5a, transformation(m5_5a); rng = Xoshiro(551))
	dhmc_summary(r5_5a)
end

# ╔═╡ 1e904064-6561-4ef6-a937-f42a44b11d26
begin
	post5_5a_df = posterior_df(r5_5a)
	ms5_5a = model_summary(post5_5a_df, [:a, :b, :sigma])
end

# ╔═╡ fe0feba8-9bdb-4b73-a53e-4f0a9f452e48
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

# ╔═╡ 4ae38756-ec92-456e-ae13-bebf5e131691
begin
	m5_5b = Regression(res_df.D, (b = res_df.MA_res,), 0.2, 0.5)
	r5_5b = dhmc_sample(m5_5b, transformation(m5_5b); rng = Xoshiro(552))
	dhmc_summary(r5_5b)
end

# ╔═╡ e33bd1c8-0f0c-433a-b60e-6b8af903d520
begin
	post5_5b_df = posterior_df(r5_5b)
	ms5_5b = model_summary(post5_5b_df, [:a, :b, :sigma])
end

# ╔═╡ 1b30abc0-6d24-4cb6-9f2e-ee9556f571da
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

# ╔═╡ be225216-603c-458a-897e-08f8934f7339
md" #### Julia code snippet 5.15 (the `link` part)"

# ╔═╡ 21e877d0-82e8-4461-92c6-969f98ef16a0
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

# ╔═╡ 0792794c-b183-4d9b-9205-18c8d8235c9e
md" #### Julia code snippet 5.15 (the `sim` part)"

# ╔═╡ 962f97d1-dc43-4f96-86b7-146b63aa6649
md" Simulate a divorce rate for each posterior draw and state, as `sim(m5.3)` does: the 89% prediction intervals are wider than those of `mu`, because they include `sigma`."

# ╔═╡ e2939a84-86c5-4662-bcc8-4e6bfe86aa15
begin
	Random.seed!(1)
	D_sim = rand.(Normal.(res, post5_3_df.sigma))   # draws x states
	_, D_PI_lower, D_PI_upper = estimparam(D_sim)
	DataFrame(L = div_df.L, D = div_df.D, mu_lower = div_df.l, mu_upper = div_df.u,
		D_PI_lower = D_PI_lower, D_PI_upper = D_PI_upper)
end

# ╔═╡ 0cf797e8-f7af-4954-83ce-24e2b065ba34
md" #### Julia code snippets 5.16 - 5.17"

# ╔═╡ e7ba69ff-956b-487d-ac31-b4b8adc0bf63
md" Posterior predictions against the observed divorce rates; a few states are labelled, as `identify()` does in R."

# ╔═╡ 7635fb1d-a5f7-4894-a4b7-c023f1089ba0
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

# ╔═╡ 57c0d87b-4b98-4df6-bbf0-932ec81a363f
md" #### Julia code snippet 5.18"

# ╔═╡ 52505cbf-0b5a-4398-8f7b-ce5f3e62f9fc
md" A spurious association: `x_spur` depends on `x_real`, and `y` depends only on `x_real`. On its own `x_spur` predicts `y`; together with `x_real` its coefficient goes to about zero."

# ╔═╡ 4e8ee7f5-7d9c-4ce7-ab04-30df81ce6b48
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

# ╔═╡ 67b5939c-4bcd-45f7-ac72-e0b524b8b3a9
md" #### Julia code snippet 5.19"

# ╔═╡ 9d70f877-b19c-4015-a09e-54d123cf8c85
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

# ╔═╡ f3751506-b200-4eb9-b065-db5febd74d84
md"""
m5.3_A has two outcomes, M and D, each with its own regression: a model of the whole DAG A → M → D, A → D. The generic `Regression` has one outcome, so this model is written out:
"""

# ╔═╡ a23d30b1-52ed-4952-913e-d1de12d9b538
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

# ╔═╡ 5cfbdfe5-6c84-40e6-a837-d69bdf8928cf
begin
	m5_3_A = M5_3_A(waffles.Divorce_s, waffles.Marriage_s, waffles.MedianAgeMarriage_s)
	r5_3_A = dhmc_sample(m5_3_A, t5_3_A; rng = Xoshiro(531))
	dhmc_summary(r5_3_A)
end

# ╔═╡ c1c76bf0-ac43-45c1-b06e-b4bfadcd278c
begin
	post5_3_A_df = posterior_df(r5_3_A)
	ms5_3_A = model_summary(post5_3_A_df, [:a, :bA, :bM, :sigma, :aM, :bAM, :sigma_M])
end

# ╔═╡ 4b8981ef-f809-4fa7-9c27-25c87440be3b
md" #### Julia code snippet 5.20"

# ╔═╡ efcc4cbe-0148-4680-8bf2-4da318ee1686
a_seq = range(-2, stop=2, length=30);

# ╔═╡ f0675a6b-432b-49ad-99ce-9a715b1f236a
md" #### Julia code snippet 5.21 (and 5.25 - 5.27)"

# ╔═╡ c58955e1-c976-4ffb-8d18-e9f84952714a
md" Simulate M from A, then D from A and the simulated M, for every posterior draw. This is what `sim(m5.3_A, data=sim_dat, vars=c(\"M\",\"D\"))` does, written out as in snippets 5.25 - 5.27."

# ╔═╡ 3956e7ba-334b-4e78-bf2f-53c47da3d39c
begin
	Random.seed!(1)
	# A -> M
	m_sim = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a_seq]
	# A -> D and A -> M -> D
	d_sim = [rand(Normal(r.a + r.bA * a_seq[i] + r.bM * m_sim[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in eachindex(a_seq)]
end;

# ╔═╡ 8c5b034c-6e93-4fbb-8e1f-b5443d82760d
md" ##### Means of the simulated M and D for each value of A."

# ╔═╡ d1d64a5a-2bad-48bb-bd8c-bff01fd8bc11
mean(m_sim; dims=1)

# ╔═╡ 85171740-9338-462c-bc9c-0f0f600f4558
mean(d_sim; dims=1)

# ╔═╡ b9766e7f-a925-4f29-8ea5-2e82b6625b31
md" #### Julia code snippet 5.22"

# ╔═╡ 46545b61-5e6c-4263-8215-def709725fd3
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

# ╔═╡ 76a725a3-35ec-4183-b733-a7933a7f16f8
md" #### Julia code snippet 5.23"

# ╔═╡ 3cc590e8-c836-48c1-81a6-7bad60e96060
md" The expected effect on D of changing the median age of marriage from 20 to 30 (standardized with mean 26.1 and sd 1.24)."

# ╔═╡ f92e3a00-a3b1-49e5-9f14-d0b47c7e0a8b
let
	a2 = ([20, 30] .- 26.1) ./ 1.24
	Random.seed!(2)
	m2 = [rand(Normal(r.aM + r.bAM * a, r.sigma_M)) for r in eachrow(post5_3_A_df), a in a2]
	d2 = [rand(Normal(r.a + r.bA * a2[i] + r.bM * m2[j, i], r.sigma))
		for (j, r) in enumerate(eachrow(post5_3_A_df)), i in 1:2]
	mean(d2[:, 2] .- d2[:, 1])
end

# ╔═╡ 3bc08323-b928-4e05-865a-0bd64af12162
md" #### Julia code snippet 5.24

Manipulating M (with A = 0): the effect of M on D."

# ╔═╡ 07d460e3-eb69-42d2-b3a2-018a3e8e951d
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

# ╔═╡ 8c3c90a8-321d-479a-8919-95fa6460baf3
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ be35c1c5-eb9b-4da4-9ba2-643c10ad0551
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

# ╔═╡ 81ea3ea5-5528-4253-9d84-04e1a7ed8c45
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

# ╔═╡ 072e36e6-c95c-4cd9-a821-6aad614b413e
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

# ╔═╡ f96a22a8-0138-4522-a1fe-1df9db3b21b5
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

# ╔═╡ b04f802f-1bd0-4c67-a8ab-dcfa8d54e4be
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

# ╔═╡ 59e96112-40d8-4045-92e6-cfd1a9e60a1c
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

# ╔═╡ ea363571-1ff0-41d4-83cd-4750719079d3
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

# ╔═╡ 28204065-68b6-42f3-9af8-5a72f21db872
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

# ╔═╡ 3eb840df-7e34-489d-a3dd-d578bb771b65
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

# ╔═╡ 5920fcbf-86a1-4e2f-9334-3f1ded6e8e77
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

# ╔═╡ 78d221d9-e4f0-40e2-bdeb-0a83d680f33b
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

# ╔═╡ dd37b0c9-fff4-4ff8-bb83-a91509b97bb0
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 81b627cb-9371-4c17-8d5f-d74a498e9827
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 542a44c9-a0ee-47c4-8fe7-dd138c071f0b
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═98f60ba8-8575-4a77-9b6a-296f6d3bd1d6
# ╠═22e1157f-a1b5-4ce3-a49e-73999395acf9
# ╠═9e730537-d9d1-47e0-a638-1d17011160d6
# ╟─a0b6cf3c-af3e-4e7d-9380-1dcfb2704b54
# ╟─09215f59-d38b-4b5c-a4ad-a07a2cb55574
# ╟─38fc8012-ca79-47df-a03c-d88c624367b4
# ╠═a4898dc0-8c22-4ff4-9bae-e5c0706df234
# ╠═cafc9819-06d3-4a2d-bd0b-15b57639e037
# ╠═8255836b-5e67-42d3-a988-22998713bad0
# ╟─abe90637-788a-44a8-a2cd-a7d272b50b68
# ╠═fb9d23fb-58f4-47c2-8b67-4c87cd581814
# ╟─46a88003-2c6c-4884-8092-c051b0ad0069
# ╠═edc045ca-cd7e-4756-9077-1208a05cce4d
# ╠═46aee9f7-aa1b-4a38-b776-00acff4c1968
# ╠═68005aab-6590-4613-890b-3a07308d509f
# ╟─e0aa5b0d-7afc-4194-a30f-31b00c36646e
# ╠═ae6cb713-4387-48d1-89b6-ba5facc59ecf
# ╠═5856d843-7b1a-44f6-a3c2-dc0d2d92d2e2
# ╟─b6c7d469-33d2-4709-b443-44ad8559c010
# ╟─44bc280a-49ea-4cb9-886f-b4f491254e80
# ╠═f5435bcc-053f-42d3-b22a-ed8a297661fa
# ╠═4e872dc5-1325-40df-8541-f67e675beb21
# ╟─ed1d4131-e17d-4e68-b2d1-3fc094e9fed7
# ╟─6391ee28-58fe-4991-a4e2-74893ee8871a
# ╠═88ffdf0b-2d2b-4d6f-b799-f9018df6de6e
# ╟─a226b6cb-4393-4d32-8bca-fc661d234b64
# ╠═6ac150e9-ebb5-4e16-b5af-38059da4c968
# ╠═ed21d454-029f-41e9-b755-0d261a3f06ce
# ╠═da4594d2-26a1-4e0e-9159-b33bae09bc7d
# ╟─63d59b5c-7f7b-4a4d-9e7a-763fba87e8e9
# ╟─707f4bb8-eea3-4f6b-a0aa-f035914ed2f0
# ╠═9b754255-0d7e-4cae-be79-53163d6db317
# ╠═a3363b26-d7e1-4b03-b43d-58161591a7c3
# ╠═f1deb67e-10c9-42f5-bbda-41647f5331ff
# ╟─15d9d219-6598-4120-8358-b1f517bec302
# ╟─524acd66-b371-4fbd-a406-9e55a746bbb7
# ╠═16567c27-b72c-4a45-bbee-f6760244dc10
# ╠═04f2710e-5edd-4a5f-b206-43faa0bb976b
# ╠═a77a83d9-a1a2-4e08-8bb1-467e45b02491
# ╟─da0d0bf7-dedb-407c-9e74-988cceb7c3d6
# ╠═440528da-8b64-43b5-944a-014df944fc02
# ╠═9e60c5ae-4782-4424-850d-35cd15f8b5c6
# ╠═71532811-1cb8-408b-abe5-0980ab2f16b5
# ╠═af727c5e-96bd-4815-9f4c-2377fe550984
# ╠═e8e9368e-ffd1-4f02-a829-83e95afcb08a
# ╟─aa20c047-6cf0-47ac-bafb-63d400fdf68d
# ╠═0ba91efa-3cde-44cd-8eb8-5ec7bac786e3
# ╠═8ee4758d-25f7-4c92-8bdd-c283c36aee74
# ╟─2bb99065-3bb1-48e4-9e7a-d9be02baf720
# ╠═dca6a747-b012-40d5-8793-d6deb8fc8646
# ╟─55ad6ca3-98a9-4639-a25b-d3c2788ed11e
# ╟─ef559237-f19a-4a7a-95c1-bb2761e83613
# ╠═97213694-18d1-42ec-abc7-59badf7d5190
# ╟─3555785b-1ad9-4d6c-994e-e8ac99628bdf
# ╠═2548da49-53f1-4942-ac4f-a93a972f0cc8
# ╟─e10d0a01-45ee-4a40-956a-56a0ae901825
# ╟─b66ffe86-e189-40aa-9a3f-b98c5ca98ea8
# ╠═b63e50aa-79aa-474f-a248-3658a798c60c
# ╠═52608a5c-2b53-4269-a170-24df2d606986
# ╠═1183d511-03b6-47df-8307-84a3f3a8af90
# ╠═f29e7d84-9467-40ef-a389-3a58de38dec9
# ╠═b15c7cec-639c-44fe-ae26-52f8cc86323c
# ╟─dd62cfde-868d-4b88-b666-2fd11a17cbc0
# ╟─ee5cdea8-b4e0-4def-9864-bee2a99f9709
# ╠═a0c45672-4a4b-4509-aa0e-610464d08ece
# ╠═40e5e04f-197d-4696-9042-ceb72c27128c
# ╟─c8863a43-2c24-49c6-a334-2bc37e9d3808
# ╟─a8fa4788-c26e-4fb1-9450-a65d632807e6
# ╠═9fe65ee6-d3d6-4541-b50c-86a2f5dd1d81
# ╟─c9a8dfef-cc5b-4aa5-92d3-cc634f58bd31
# ╠═036afb4f-8321-45ed-926d-ba336aca0449
# ╠═3157654a-d160-4e17-8400-6d69d1b3fbf1
# ╟─e515c722-3651-4f84-94a9-0435feac6a30
# ╟─0dfa9120-1bfa-4cb3-b3ce-635d52ee276d
# ╠═cfdf8f7d-0143-46b4-8fc1-e2a032500d1e
# ╠═5a4b64b5-ecea-4fa0-903f-9773f30ea2fa
# ╟─2cebec12-840f-4b0b-b2e0-7952f61358ff
# ╠═04d86be7-83e6-4fec-a256-e40375ee8682
# ╠═7ab371e7-580f-40b9-8ce0-98515c751632
# ╟─886e5989-0406-44c4-a4ca-87d0d093b3dd
# ╠═848f00fb-3ed4-4988-a6b2-d7b4a8dfc1ee
# ╟─eac95955-9c59-457f-8f59-dd8104c77c9a
# ╠═27df9338-ecda-46ec-adc5-f4102a5f223a
# ╠═1e904064-6561-4ef6-a937-f42a44b11d26
# ╟─fe0feba8-9bdb-4b73-a53e-4f0a9f452e48
# ╠═4ae38756-ec92-456e-ae13-bebf5e131691
# ╠═e33bd1c8-0f0c-433a-b60e-6b8af903d520
# ╠═1b30abc0-6d24-4cb6-9f2e-ee9556f571da
# ╟─be225216-603c-458a-897e-08f8934f7339
# ╠═21e877d0-82e8-4461-92c6-969f98ef16a0
# ╟─0792794c-b183-4d9b-9205-18c8d8235c9e
# ╟─962f97d1-dc43-4f96-86b7-146b63aa6649
# ╠═e2939a84-86c5-4662-bcc8-4e6bfe86aa15
# ╟─0cf797e8-f7af-4954-83ce-24e2b065ba34
# ╟─e7ba69ff-956b-487d-ac31-b4b8adc0bf63
# ╠═7635fb1d-a5f7-4894-a4b7-c023f1089ba0
# ╟─57c0d87b-4b98-4df6-bbf0-932ec81a363f
# ╟─52505cbf-0b5a-4398-8f7b-ce5f3e62f9fc
# ╠═4e8ee7f5-7d9c-4ce7-ab04-30df81ce6b48
# ╟─67b5939c-4bcd-45f7-ac72-e0b524b8b3a9
# ╟─9d70f877-b19c-4015-a09e-54d123cf8c85
# ╟─f3751506-b200-4eb9-b065-db5febd74d84
# ╠═a23d30b1-52ed-4952-913e-d1de12d9b538
# ╠═5cfbdfe5-6c84-40e6-a837-d69bdf8928cf
# ╠═c1c76bf0-ac43-45c1-b06e-b4bfadcd278c
# ╟─4b8981ef-f809-4fa7-9c27-25c87440be3b
# ╠═efcc4cbe-0148-4680-8bf2-4da318ee1686
# ╟─f0675a6b-432b-49ad-99ce-9a715b1f236a
# ╟─c58955e1-c976-4ffb-8d18-e9f84952714a
# ╠═3956e7ba-334b-4e78-bf2f-53c47da3d39c
# ╟─8c5b034c-6e93-4fbb-8e1f-b5443d82760d
# ╠═d1d64a5a-2bad-48bb-bd8c-bff01fd8bc11
# ╠═85171740-9338-462c-bc9c-0f0f600f4558
# ╟─b9766e7f-a925-4f29-8ea5-2e82b6625b31
# ╠═46545b61-5e6c-4263-8215-def709725fd3
# ╟─76a725a3-35ec-4183-b733-a7933a7f16f8
# ╟─3cc590e8-c836-48c1-81a6-7bad60e96060
# ╠═f92e3a00-a3b1-49e5-9f14-d0b47c7e0a8b
# ╠═3bc08323-b928-4e05-865a-0bd64af12162
# ╠═07d460e3-eb69-42d2-b3a2-018a3e8e951d
# ╟─8c3c90a8-321d-479a-8919-95fa6460baf3
# ╠═be35c1c5-eb9b-4da4-9ba2-643c10ad0551
# ╠═81ea3ea5-5528-4253-9d84-04e1a7ed8c45
# ╠═072e36e6-c95c-4cd9-a821-6aad614b413e
# ╠═f96a22a8-0138-4522-a1fe-1df9db3b21b5
# ╠═b04f802f-1bd0-4c67-a8ab-dcfa8d54e4be
# ╠═59e96112-40d8-4045-92e6-cfd1a9e60a1c
# ╠═ea363571-1ff0-41d4-83cd-4750719079d3
# ╠═28204065-68b6-42f3-9af8-5a72f21db872
# ╠═3eb840df-7e34-489d-a3dd-d578bb771b65
# ╠═5920fcbf-86a1-4e2f-9334-3f1ded6e8e77
# ╠═78d221d9-e4f0-40e2-bdeb-0a83d680f33b
# ╠═dd37b0c9-fff4-4ff8-bb83-a91509b97bb0
# ╟─81b627cb-9371-4c17-8d5f-d74a498e9827
# ╠═542a44c9-a0ee-47c4-8fe7-dd138c071f0b
