### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 26b36807-f16e-474a-8b1f-d8ba84d9968a
md" ## 6.4 Confronting confounding (DynamicHMC)."

# ╔═╡ 7f067896-4af7-433e-aec4-a5880346fb39
md" ### Shutting the backdoor."

# ╔═╡ 88859dd0-37e3-4231-9432-d604a761b12f
md" ##### Set page layout for notebook."

# ╔═╡ a02731fa-c7f6-4365-8fc2-fec95e137a1c
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 3500px;
    	padding-left: max(5px, 3%);
    	padding-right: max(5px, 38%);
	}
</style>
"""

# ╔═╡ 392e6830-e915-406e-aa6d-be234910126f
using Pkg

# ╔═╡ f51a6a20-a1df-4936-a0af-a2508867e7dd
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 2c9ef458-f015-45c8-8f33-885f9caaac65
begin
	# Notebook specific
	using GLM
	
	# Graphics related
	using CairoMakie

	# Causal inference support
	using GraphViz
	using CausalInference

	# Stan specific
	
	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ ff9162e5-7a9c-44dc-aba2-6e3fb134732b
begin
	b_AC = 1.0
	b_AU = 1.0
	b_CB = 1.0
	b_CY = 1.0
	b_UX = 1.0
	b_UB = 1.0
	b_XY = 1.0
end

# ╔═╡ ebbe6b85-3109-480c-bade-784efde4907c
let
	N = 1000
	c = 0.25
	A = randn(N)
	U = c .* randn(N) + b_AU * A
	C = c .* randn(N) + b_AC * A
	B = c .* randn(N) + b_UB * U + b_CB * C
	X = c .* randn(N) + b_UX * U
	Y = c .* randn(N) + b_CY * C + b_XY * X
	global df1 = DataFrame(A=A, B=B, C=C, X=X, Y=Y, U=U)
	global data = Dict(:N => nrow(df1), :A => df1.A, :B => df1.B, :C => df1.C, :X => df1.X, 
		:Y => df1.Y, :U => df1.U)
	df1
end

# ╔═╡ 42ff5867-3fdf-4ea8-a8aa-4ec9d2c2d2a7
let
	g_dot_str = "Digraph unobserved {A->C; A->U; U->B; C->B; U->X; C->Y; X->Y;}"
	global d1 = create_fci_dag("d1", df1, g_dot_str)
	gvplot(d1)
end

# ╔═╡ bf8038bf-1375-4e8c-b6f3-f45dfe7b91b5
md" ##### Check if there are no backdoor_paths?"

# ╔═╡ 070d9f3d-ea9c-4b9f-8f7b-6ef0875f4d80
backdoor_criterion(d1, :X, :Y)

# ╔═╡ b6a4c3e1-6691-443e-9afc-b048906851af
md" ##### There are. What are possible backdoor paths between X and Y."

# ╔═╡ 00257154-dfbb-4667-a9ec-a0c09bcd516c
all_paths(d1, :X, :Y)

# ╔═╡ ed809990-1334-4a0e-8fcc-1c322d50f375
md" ##### We need to make sure both paths are closed."

# ╔═╡ d290763c-543a-4aa1-a6d8-b1e254620b77
md" ##### The first path is already closed by collider `B` (`U -> B <- C`):"

# ╔═╡ 61b95cab-f5f2-4fea-89bb-230ef3d09832
is_collider(d1, :U, :B, :C)

# ╔═╡ fbb7f66f-a821-48bd-98e9-7a63877e53a1
md" #####  Conditioning on `B` will in fact open that path:"

# ╔═╡ b155043c-9389-4173-9e77-166ea3bc38c6
backdoor_criterion(d1, :X, :Y, [:A, :B])

# ╔═╡ bf95df6f-48b9-4848-95f4-3dd550892463
md" ##### To close the second path, we can't condition on `U` as it is not observed. We can close the path by conditioning on either `A` or `C`:"

# ╔═╡ 16883948-b875-49f9-a8b6-386e6760b0a4
backdoor_criterion(d1, :X, :Y, [:A])

# ╔═╡ 74bf9844-df0f-45c1-a6df-7799395f7607
backdoor_criterion(d1, :X, :Y, [:C])

# ╔═╡ 0e02138b-f7d3-489c-9a32-9792d23f4758
md" ##### Note that conditioning on `C` will keep both paths closed:"

# ╔═╡ 9a3a8f5f-15f7-48f1-83d8-752e1230391d
backdoor_criterion(d1, :X, :Y, [:C, :B])

# ╔═╡ b245e961-1317-4add-af4d-575a274b358d
md" #### Julia code snippet 6.29"

# ╔═╡ b72b3289-13ee-4b84-b325-84133a270c58
md" `adjustment_sets()` finds the minimal sets to condition on, as R's `adjustmentSets()` does. `U` isn't observed, so it can't be in them:"

# ╔═╡ 9be107e7-4758-456c-a9be-5de969892c11
begin
	dag_6_1 = DAG("dag {
		U [unobserved]
		X -> Y
		X <- U <- A -> C -> Y
		U -> B <- C
	}")
	adjustment_sets(dag_6_1, :X, :Y)
end

# ╔═╡ 9a3d373c-6553-4669-83bc-8cff3fe0d2d9
md"""
##### The DynamicHMC models

All Stan models of this notebook are Gaussian regressions, so each is a `Regression` from the support package (see the 05.1 notebook), directly under its Stan model. The intercept and the slopes share one prior: `Regression(Y, (b_CB = B, b_CY = C, b_XY = X), 2.0, 2.0)` is m6.13, with `a` and the slopes `~ Normal(0, 2)` and `sigma ~ Exponential(1)`.
"""

# ╔═╡ 7596e5ce-c876-4bb3-a8b2-12c9bbc1a08e
md"""
The Stan model `stan6_13` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] B;
	vector[N] C;
	vector[N] X;
	vector[N] Y;
}
parameters {
	real a;
	real b_CB;
	real b_CY;
	real b_XY;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 2);
	b_CB ~ normal(0, 2);
	b_CY ~ normal(0, 2);
	b_XY ~ normal(0, 2);
	sigma ~ exponential(1);
	mu = a + b_CB * B + b_CY * C + b_XY * X;
	Y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 35877ed1-ad88-4549-b4ef-d0fba28ec528
begin
	m6_13 = Regression(df1.Y, (b_CB = df1.B, b_CY = df1.C, b_XY = df1.X), 2.0, 2.0)
	r6_13 = dhmc_sample(m6_13, transformation(m6_13); rng = Xoshiro(613))
	dhmc_summary(r6_13)
end

# ╔═╡ c36b4500-b9b2-4f22-8e58-df153214b4cf
md"""
The Stan model `stan6_14` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] C;
	vector[N] X;
	vector[N] Y;
}
parameters {
	real a;
	real b_CY;
	real b_XY;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_CY ~ normal(0, 1);
	b_XY ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_CY * C + b_XY * X;
	Y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 90584d8d-b1ed-4e87-8e35-410387051026
begin
	m6_14 = Regression(df1.Y, (b_CY = df1.C, b_XY = df1.X), 1.0, 1.0)
	r6_14 = dhmc_sample(m6_14, transformation(m6_14); rng = Xoshiro(614))
	dhmc_summary(r6_14)
end

# ╔═╡ 373747f1-372b-4d12-9e19-65d82a5538eb
md"""
The Stan model `stan6_15` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] A;
	vector[N] X;
	vector[N] Y;
}
parameters {
	real a;
	real b_AC;
	real b_XY;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_AC ~ normal(0, 1);
	b_XY ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_AC * A + b_XY * X;
	Y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ bcff6ad9-e78c-4165-8951-8ab61c6b5c01
begin
	m6_15 = Regression(df1.Y, (b_AC = df1.A, b_XY = df1.X), 1.0, 1.0)
	r6_15 = dhmc_sample(m6_15, transformation(m6_15); rng = Xoshiro(615))
	dhmc_summary(r6_15)
end

# ╔═╡ 5142df2b-8106-4dbc-bf34-2c33d4fecea9
let
	begin
		(s1, p1) = plot_model_coef(["m6.13" => posterior_df(r6_13), "m6.14" => posterior_df(r6_14), "m6.15" => posterior_df(r6_15)], [:a, :b_AC, :b_CY, :b_CB, :b_XY, :sigma])
		p1
	end
end

# ╔═╡ 29217292-8c46-4289-b980-df3d2aa630c5
md" ### Backdoor waffles."

# ╔═╡ e5bb0075-4df9-4c71-a098-1acfa2248fdc
begin
	waffles = CSV.read(sr_datadir("WaffleDivorce.csv"), DataFrame; delim=';');
	scale_df_cols!(waffles, [:Marriage, :MedianAgeMarriage, :Divorce])
	waffles.Whpm = waffles.WaffleHouses./waffles.Population
	waffles[:, [:Marriage, :MedianAgeMarriage, :Divorce, :WaffleHouses, :South]]
	df2 = DataFrame(S=waffles.South, W=waffles.WaffleHouses, A=waffles.MedianAgeMarriage,
		M=waffles.Marriage, D=waffles.Divorce)
	scale_df_cols!(df2, [:S, :W, :A, :M, :D])
	df2
end

# ╔═╡ 94b7adfe-0781-44b2-b753-67a38f391c5b
let
	g_dot_str = "Digraph d2 {S->W; W->D; S->M; S->A; A->M; M->D; A->D;}"
	global d2 = create_fci_dag("d2", df2, g_dot_str)
end;

# ╔═╡ 1634f559-8cea-47ca-a0c4-cb500e955194
g_oracle2 = fcialg(5, dseporacle, d2.g)

# ╔═╡ b43f4239-6065-446b-b786-c4644be0ca07
let
	fci_oracle_dot_str = to_gv(g_oracle2, d2.vars)
	g1 = GraphViz.Graph(d2.g_dot_str)
	g2 = GraphViz.Graph(fci_oracle_dot_str)
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; aspect=DataAspect(), title="True (generational) DAG")
	CairoMakie.image!(rotr90(create_png_image(g1)))
	hidedecorations!(ax)
	hidespines!(ax)
	ax = Axis(f[1, 2]; aspect=DataAspect(), title="FCI oracle estimated DAG")
	CairoMakie.image!(rotr90(create_png_image(g2)))
	hidedecorations!(ax)
	hidespines!(ax)
	f
end

# ╔═╡ 603a69fe-5197-4769-a8d0-030725293180
md" ##### Check if there are no backdoor_paths?"

# ╔═╡ fb0c918d-4ddf-4075-aaf4-ead137118450
backdoor_criterion(d2, :W, :D)

# ╔═╡ 3ea2cf42-ea44-4cc1-815d-10cc8dbaba0a
md" ##### There are:"

# ╔═╡ fa301df7-4e2d-4429-a784-d985e3452ee2
all_paths(d2, :W, :D)

# ╔═╡ 4c452889-3625-41ce-9ad5-749c205ad88c
md" ##### Looking at the left (generational) graph we can verify that 3 of these 4 paths are open. `W <- S -> M <- A -> D` is already closed by the collider `M`:"

# ╔═╡ edce20e4-63ad-487a-9673-046876286dac
md" ##### We need to make sure all 4 paths are closed."

# ╔═╡ 66933b5f-ea35-4c67-8613-f5cdc9ff663c
md" ##### Notice that all 4 paths go through `S`, conditioning on `S` will suffice:"

# ╔═╡ fb1f41ce-cb09-43c2-9963-e6c81da77582
backdoor_criterion(d2, :W, :D, [:S])

# ╔═╡ 2b74e76b-660f-4208-ac13-9ce2e737c644
md" ##### Conditioning on just `A` or `M` is not sufficient:"

# ╔═╡ a8850d79-5f90-453e-b3a5-f204bac0b99a
backdoor_criterion(d2, :W, :D, [:A])

# ╔═╡ 5fc3a5b9-f10d-4674-91f4-3d5947537ae5
backdoor_criterion(d2, :W, :D, [:M])

# ╔═╡ ad87e5db-376d-4777-83a5-9395d9a0ceb7
md" ##### Conditioning on both [`A`, `M`] also closes all backdoor paths:"

# ╔═╡ 577cc520-ddb3-4163-8fdd-f29879cc2e3b
backdoor_criterion(d2, :W, :D, [:A, :M])

# ╔═╡ 2d4dd146-a538-4473-84c7-3635b780eaaa
md" #### Julia code snippet 6.30"

# ╔═╡ d15b385c-2de4-4435-a054-8f2d5bf7653b
begin
	dag_6_2 = DAG("dag {
		A -> D
		A -> M -> D
		A <- S -> M
		S -> W -> D
	}")
	adjustment_sets(dag_6_2, :W, :D)
end

# ╔═╡ f1e3d84c-cfd4-4cf3-85a2-09c8861ef68c
md" #### Julia code snippet 6.31"

# ╔═╡ f3a9a841-57c1-4b45-bbbf-c2e1cbb56f4c
implied_independencies(dag_6_2)

# ╔═╡ fe0f3a51-133b-4f98-8f77-3cf2e23fd710
md" Not in the book: the effect of W on D estimated with each adjustment set of 6.30, `{S}` (m6.17) and `{A, M}` (m6.18), with the priors of chapter 5. Both should show (almost) no effect of waffle houses on divorce."

# ╔═╡ 5079f2f0-37d1-45e1-86cb-feb0e28addc1
md"""
The Stan model `stan6_17` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] W;
	vector[N] D;
	vector[N] S;
}
parameters {
	real a;
	real b_SW;
	real b_WD;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 0.2);
	b_SW ~ normal(0, 0.5);
	b_WD ~ normal(0, 0.5);
	sigma ~ exponential(1);
	mu = a + b_SW * S + b_WD * W;
	D ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 02a4f898-8724-4fad-aebc-f2618ddba210
begin
	m6_17 = Regression(df2.D_s, (b_SW = df2.S_s, b_WD = df2.W_s), 0.2, 0.5)
	r6_17 = dhmc_sample(m6_17, transformation(m6_17); rng = Xoshiro(617))
	dhmc_summary(r6_17)
end

# ╔═╡ 394ece85-7af3-4dcf-8608-e79ede8706f3
md"""
The Stan model `stan6_18` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] W;
	vector[N] D;
	vector[N] M;
	vector[N] A;
}
parameters {
	real a;
	real b_MD;
	real b_AD;
	real b_WD;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 0.2);
	b_MD ~ normal(0, 0.5);
	b_AD ~ normal(0, 0.5);
	b_WD ~ normal(0, 0.5);
	sigma ~ exponential(1);
	mu = a + b_MD * M + b_AD * A + b_WD * W;
	D ~ normal(mu, sigma);
}
```
"""

# ╔═╡ babb8806-8c6f-45f3-a314-3de20a955b56
begin
	m6_18 = Regression(df2.D_s, (b_MD = df2.M_s, b_AD = df2.A_s, b_WD = df2.W_s), 0.2, 0.5)
	r6_18 = dhmc_sample(m6_18, transformation(m6_18); rng = Xoshiro(618))
	dhmc_summary(r6_18)
end

# ╔═╡ ed13d392-34fb-4f63-b2b0-297f00de2ca3
let
	begin
		(s1, p1) = plot_model_coef(["m6.17" => posterior_df(r6_17), "m6.18" => posterior_df(r6_18)], [:a, :b_SW, :b_MD, :b_AD, :b_WD, :sigma];
			title = "W -> D, adjusting for {S} (m6.17) or {A, M} (m6.18)")
		p1
	end
end

# ╔═╡ c8a1bcc0-93ae-41a3-bcd7-cc4436f07799
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 912e41e3-21a6-49d7-9e9f-4e8203b6b310
stan6_13 = "
data {
	int N;
	vector[N] B;
	vector[N] C;
	vector[N] X;
	vector[N] Y;
}
parameters {
	real a;
	real b_CB;
	real b_CY;
	real b_XY;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 2);
	b_CB ~ normal(0, 2);
	b_CY ~ normal(0, 2);
	b_XY ~ normal(0, 2);
	sigma ~ exponential(1);
	mu = a + b_CB * B + b_CY * C + b_XY * X;
	Y ~ normal(mu, sigma);
}
";

# ╔═╡ fe205c9b-586c-44bc-9c43-af199133ab53
stan6_14 = "
data {
	int N;
	vector[N] C;
	vector[N] X;
	vector[N] Y;
}
parameters {
	real a;
	real b_CY;
	real b_XY;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_CY ~ normal(0, 1);
	b_XY ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_CY * C + b_XY * X;
	Y ~ normal(mu, sigma);
}
";

# ╔═╡ d006b135-b959-4562-b346-698f69ecba62
stan6_15 = "
data {
	int N;
	vector[N] A;
	vector[N] X;
	vector[N] Y;
}
parameters {
	real a;
	real b_AC;
	real b_XY;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_AC ~ normal(0, 1);
	b_XY ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_AC * A + b_XY * X;
	Y ~ normal(mu, sigma);
}
";

# ╔═╡ 4b748adc-0451-4eec-9076-19ab0baf6388
stan6_17 = "
data {
	int N;
	vector[N] W;
	vector[N] D;
	vector[N] S;
}
parameters {
	real a;
	real b_SW;
	real b_WD;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 0.2);
	b_SW ~ normal(0, 0.5);
	b_WD ~ normal(0, 0.5);
	sigma ~ exponential(1);
	mu = a + b_SW * S + b_WD * W;
	D ~ normal(mu, sigma);
}
";

# ╔═╡ 4b3793f4-1cd8-407c-894c-70b583abb7f0
stan6_18 = "
data {
	int N;
	vector[N] W;
	vector[N] D;
	vector[N] M;
	vector[N] A;
}
parameters {
	real a;
	real b_MD;
	real b_AD;
	real b_WD;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 0.2);
	b_MD ~ normal(0, 0.5);
	b_AD ~ normal(0, 0.5);
	b_WD ~ normal(0, 0.5);
	sigma ~ exponential(1);
	mu = a + b_MD * M + b_AD * A + b_WD * W;
	D ~ normal(mu, sigma);
}
";

# ╔═╡ fb2480db-f440-4fe6-956c-ed6b99bcc1ec
stan_models = let
	data2 = (N = nrow(df2), S = df2.S_s, W = df2.W_s, D = df2.D_s, A = df2.A_s, M = df2.M_s)
	[("m6.13", stan6_13, data, posterior_df(r6_13)),
	 ("m6.14", stan6_14, data, posterior_df(r6_14)),
	 ("m6.15", stan6_15, data, posterior_df(r6_15)),
	 ("m6.17", stan6_17, data2, posterior_df(r6_17)),
	 ("m6.18", stan6_18, data2, posterior_df(r6_18))]
end;

# ╔═╡ 0479e908-c258-42f7-9500-478232778e15
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 8ac17cc4-965f-49f5-a2f3-55006b5de1d3
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ a6f7bcdb-be2a-476b-8797-b3c06cee1d30
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╟─26b36807-f16e-474a-8b1f-d8ba84d9968a
# ╟─7f067896-4af7-433e-aec4-a5880346fb39
# ╟─88859dd0-37e3-4231-9432-d604a761b12f
# ╠═a02731fa-c7f6-4365-8fc2-fec95e137a1c
# ╠═392e6830-e915-406e-aa6d-be234910126f
# ╠═f51a6a20-a1df-4936-a0af-a2508867e7dd
# ╠═2c9ef458-f015-45c8-8f33-885f9caaac65
# ╠═ff9162e5-7a9c-44dc-aba2-6e3fb134732b
# ╠═ebbe6b85-3109-480c-bade-784efde4907c
# ╠═42ff5867-3fdf-4ea8-a8aa-4ec9d2c2d2a7
# ╟─bf8038bf-1375-4e8c-b6f3-f45dfe7b91b5
# ╠═070d9f3d-ea9c-4b9f-8f7b-6ef0875f4d80
# ╟─b6a4c3e1-6691-443e-9afc-b048906851af
# ╠═00257154-dfbb-4667-a9ec-a0c09bcd516c
# ╟─ed809990-1334-4a0e-8fcc-1c322d50f375
# ╟─d290763c-543a-4aa1-a6d8-b1e254620b77
# ╠═61b95cab-f5f2-4fea-89bb-230ef3d09832
# ╟─fbb7f66f-a821-48bd-98e9-7a63877e53a1
# ╠═b155043c-9389-4173-9e77-166ea3bc38c6
# ╟─bf95df6f-48b9-4848-95f4-3dd550892463
# ╠═16883948-b875-49f9-a8b6-386e6760b0a4
# ╠═74bf9844-df0f-45c1-a6df-7799395f7607
# ╟─0e02138b-f7d3-489c-9a32-9792d23f4758
# ╠═9a3a8f5f-15f7-48f1-83d8-752e1230391d
# ╟─b245e961-1317-4add-af4d-575a274b358d
# ╟─b72b3289-13ee-4b84-b325-84133a270c58
# ╠═9be107e7-4758-456c-a9be-5de969892c11
# ╟─9a3d373c-6553-4669-83bc-8cff3fe0d2d9
# ╟─7596e5ce-c876-4bb3-a8b2-12c9bbc1a08e
# ╠═35877ed1-ad88-4549-b4ef-d0fba28ec528
# ╟─c36b4500-b9b2-4f22-8e58-df153214b4cf
# ╠═90584d8d-b1ed-4e87-8e35-410387051026
# ╟─373747f1-372b-4d12-9e19-65d82a5538eb
# ╠═bcff6ad9-e78c-4165-8951-8ab61c6b5c01
# ╠═5142df2b-8106-4dbc-bf34-2c33d4fecea9
# ╟─29217292-8c46-4289-b980-df3d2aa630c5
# ╠═e5bb0075-4df9-4c71-a098-1acfa2248fdc
# ╠═94b7adfe-0781-44b2-b753-67a38f391c5b
# ╠═1634f559-8cea-47ca-a0c4-cb500e955194
# ╠═b43f4239-6065-446b-b786-c4644be0ca07
# ╟─603a69fe-5197-4769-a8d0-030725293180
# ╠═fb0c918d-4ddf-4075-aaf4-ead137118450
# ╟─3ea2cf42-ea44-4cc1-815d-10cc8dbaba0a
# ╠═fa301df7-4e2d-4429-a784-d985e3452ee2
# ╟─4c452889-3625-41ce-9ad5-749c205ad88c
# ╟─edce20e4-63ad-487a-9673-046876286dac
# ╟─66933b5f-ea35-4c67-8613-f5cdc9ff663c
# ╠═fb1f41ce-cb09-43c2-9963-e6c81da77582
# ╟─2b74e76b-660f-4208-ac13-9ce2e737c644
# ╠═a8850d79-5f90-453e-b3a5-f204bac0b99a
# ╠═5fc3a5b9-f10d-4674-91f4-3d5947537ae5
# ╟─ad87e5db-376d-4777-83a5-9395d9a0ceb7
# ╠═577cc520-ddb3-4163-8fdd-f29879cc2e3b
# ╟─2d4dd146-a538-4473-84c7-3635b780eaaa
# ╠═d15b385c-2de4-4435-a054-8f2d5bf7653b
# ╟─f1e3d84c-cfd4-4cf3-85a2-09c8861ef68c
# ╠═f3a9a841-57c1-4b45-bbbf-c2e1cbb56f4c
# ╟─fe0f3a51-133b-4f98-8f77-3cf2e23fd710
# ╟─5079f2f0-37d1-45e1-86cb-feb0e28addc1
# ╠═02a4f898-8724-4fad-aebc-f2618ddba210
# ╟─394ece85-7af3-4dcf-8608-e79ede8706f3
# ╠═babb8806-8c6f-45f3-a314-3de20a955b56
# ╠═ed13d392-34fb-4f63-b2b0-297f00de2ca3
# ╟─c8a1bcc0-93ae-41a3-bcd7-cc4436f07799
# ╠═912e41e3-21a6-49d7-9e9f-4e8203b6b310
# ╠═fe205c9b-586c-44bc-9c43-af199133ab53
# ╠═d006b135-b959-4562-b346-698f69ecba62
# ╠═4b748adc-0451-4eec-9076-19ab0baf6388
# ╠═4b3793f4-1cd8-407c-894c-70b583abb7f0
# ╠═fb2480db-f440-4fe6-956c-ed6b99bcc1ec
# ╠═0479e908-c258-42f7-9500-478232778e15
# ╟─8ac17cc4-965f-49f5-a2f3-55006b5de1d3
# ╠═a6f7bcdb-be2a-476b-8797-b3c06cee1d30
