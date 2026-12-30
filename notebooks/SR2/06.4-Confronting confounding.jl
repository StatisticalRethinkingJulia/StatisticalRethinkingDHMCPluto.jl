### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 194366ba-8c6c-51b0-9f9d-9738257dce8f
using Pkg

# ╔═╡ e285a6b8-7e60-57d3-95f6-62028cd350c3
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 827e5a82-8dd8-5a47-908f-147a7de7dfef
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
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ f0496e00-0efe-5987-a3e9-ea0615d35473
md" ## 6.4 Confronting confounding (DynamicHMC)."

# ╔═╡ 408dba44-8b33-5302-b792-8324ca73eb62
md" ### Shutting the backdoor."

# ╔═╡ 7da91a1b-f5b7-5cd6-a1cf-e0ab7991cc8b
md" ##### Set page layout for notebook."

# ╔═╡ 755ac0b0-1c56-55c9-b585-b6e303b9303d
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

# ╔═╡ 2e817550-5e10-50b9-88e1-568c2648e26b
begin
	b_AC = 1.0
	b_AU = 1.0
	b_CB = 1.0
	b_CY = 1.0
	b_UX = 1.0
	b_UB = 1.0
	b_XY = 1.0
end

# ╔═╡ 980335c2-b833-575a-a88f-52b682f851c3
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

# ╔═╡ 3e064ca0-90bf-522f-8d6c-c3f81e45dfc8
let
	g_dot_str = "Digraph unobserved {A->C; A->U; U->B; C->B; U->X; C->Y; X->Y;}"
	global d1 = create_fci_dag("d1", df1, g_dot_str)
	gvplot(d1)
end

# ╔═╡ 80679b26-64a3-5631-9c5f-14a6a94d6847
md" ##### Check if there are no backdoor_paths?"

# ╔═╡ e24f3d97-124b-5ae8-8c65-4b8bc39591d0
backdoor_criterion(d1, :X, :Y)

# ╔═╡ 79bd8448-c8a2-587e-ba93-fbe53e08bda2
md" ##### There are. What are possible backdoor paths between X and Y."

# ╔═╡ 89b9d5c7-fcb9-516a-aa70-442cd3e11340
all_paths(d1, :X, :Y)

# ╔═╡ c58034bc-d44e-5e12-9fe7-603bca650cbd
md" ##### We need to make sure both paths are closed."

# ╔═╡ 97647fb2-0fdc-5763-bfb9-6b4758a39bd7
md" ##### The first path is already closed by collider `B` (`U -> B <- C`):"

# ╔═╡ c51b0f31-6469-59cc-8f3b-bda4f897eca0
is_collider(d1, :U, :B, :C)

# ╔═╡ 6f58f5d9-a806-5b59-bef9-ed4995124538
md" #####  Conditioning on `B` will in fact open that path:"

# ╔═╡ 2391e6b3-ce86-5158-9273-b888b7d26a0a
backdoor_criterion(d1, :X, :Y, [:A, :B])

# ╔═╡ 2289f495-bc4e-5d36-86a3-dfaf3628b5d2
md" ##### To close the second path, we can't condition on `U` as it is not observed. We can close the path by conditioning on either `A` or `C`:"

# ╔═╡ 53948138-1e7f-5210-924a-2ea7d65ee62c
backdoor_criterion(d1, :X, :Y, [:A])

# ╔═╡ 7f79968c-d120-5209-b045-ccee9440cfa2
backdoor_criterion(d1, :X, :Y, [:C])

# ╔═╡ bf0dd184-5da6-50aa-b999-30110a0255ca
md" ##### Note that conditioning on `C` will keep both paths closed:"

# ╔═╡ 36600cf7-a797-596a-b3f4-f7caa7cdc14d
backdoor_criterion(d1, :X, :Y, [:C, :B])

# ╔═╡ f78644f7-f562-561d-b4aa-b77d83ed08e2
md" #### Julia code snippet 6.29"

# ╔═╡ 7dced18e-aecc-5e0b-8edd-3b687efd3bb8
md" `adjustment_sets()` finds the minimal sets to condition on, as R's `adjustmentSets()` does. `U` isn't observed, so it can't be in them:"

# ╔═╡ 4c519158-b87f-57eb-a761-33399d5675fa
begin
	dag_6_1 = DAG("dag {
		U [unobserved]
		X -> Y
		X <- U <- A -> C -> Y
		U -> B <- C
	}")
	adjustment_sets(dag_6_1, :X, :Y)
end

# ╔═╡ f8b73543-ac82-5401-bb59-2dc05d86b5c0
md"""
##### The DynamicHMC models

Each Stan model of the CmdStan notebook is directly followed by its DynamicHMC version, as in the 05.1 notebook.
"""

# ╔═╡ 592a5370-b61d-513a-8759-f45bc080b3b4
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

# ╔═╡ 388d301e-2d50-447e-a146-db044f48214c
begin
	struct M6_13
		Y::Vector{Float64}
		B::Vector{Float64}
		C::Vector{Float64}
		X::Vector{Float64}
	end

	function (m::M6_13)(θ)
		(; a, b_CB, b_CY, b_XY, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 2), a) + logpdf(Normal(0, 2), b_CB) +
			logpdf(Normal(0, 2), b_CY) + logpdf(Normal(0, 2), b_XY) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.Y)
			lp += logpdf(Normal(a + b_CB * m.B[i] + b_CY * m.C[i] + b_XY * m.X[i], sigma), m.Y[i])
		end
		lp
	end

	t6_13 = as((a = asℝ, b_CB = asℝ, b_CY = asℝ, b_XY = asℝ, sigma = asℝ₊))
end;

# ╔═╡ e7a83732-3a75-5d7f-a7ad-10a8df69e582
begin
	m6_13 = M6_13(df1.Y, df1.B, df1.C, df1.X)
	r6_13 = dhmc_sample(m6_13, t6_13; rng = Xoshiro(613))
	dhmc_summary(r6_13)
end

# ╔═╡ 8438dd46-0509-50ff-be9b-ec85b97131c7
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

# ╔═╡ 625b8762-066b-4c49-b43c-dc2bd14335c7
begin
	struct M6_14
		Y::Vector{Float64}
		C::Vector{Float64}
		X::Vector{Float64}
	end

	function (m::M6_14)(θ)
		(; a, b_CY, b_XY, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b_CY) +
			logpdf(Normal(0, 1), b_XY) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.Y)
			lp += logpdf(Normal(a + b_CY * m.C[i] + b_XY * m.X[i], sigma), m.Y[i])
		end
		lp
	end

	t6_14 = as((a = asℝ, b_CY = asℝ, b_XY = asℝ, sigma = asℝ₊))
end;

# ╔═╡ e75cdf43-12d6-55a8-8726-5e0f3cf8528e
begin
	m6_14 = M6_14(df1.Y, df1.C, df1.X)
	r6_14 = dhmc_sample(m6_14, t6_14; rng = Xoshiro(614))
	dhmc_summary(r6_14)
end

# ╔═╡ 869e1cc2-376b-544c-8345-b70003318ac7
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

# ╔═╡ c44fccb0-989e-4a52-b274-a1d745a0f5ba
begin
	struct M6_15
		Y::Vector{Float64}
		A::Vector{Float64}
		X::Vector{Float64}
	end

	function (m::M6_15)(θ)
		(; a, b_AC, b_XY, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b_AC) +
			logpdf(Normal(0, 1), b_XY) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.Y)
			lp += logpdf(Normal(a + b_AC * m.A[i] + b_XY * m.X[i], sigma), m.Y[i])
		end
		lp
	end

	t6_15 = as((a = asℝ, b_AC = asℝ, b_XY = asℝ, sigma = asℝ₊))
end;

# ╔═╡ b0eb7fc5-c9c8-5304-81ef-36596fc15d40
begin
	m6_15 = M6_15(df1.Y, df1.A, df1.X)
	r6_15 = dhmc_sample(m6_15, t6_15; rng = Xoshiro(615))
	dhmc_summary(r6_15)
end

# ╔═╡ 27a8d6a1-4eeb-5e4c-acb6-f6583e44cf39
let
	begin
		(s1, p1) = plot_model_coef(["m6.13" => posterior_df(r6_13), "m6.14" => posterior_df(r6_14), "m6.15" => posterior_df(r6_15)], [:a, :b_AC, :b_CY, :b_CB, :b_XY, :sigma])
		p1
	end
end

# ╔═╡ 64736eae-ceb1-57ae-8d8a-c546fda77eb8
md" ### Backdoor waffles."

# ╔═╡ 370fe4a7-d11a-597e-a9ac-b8909ad011eb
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

# ╔═╡ fae2001a-a879-507e-813f-5078302ecf9e
let
	g_dot_str = "Digraph d2 {S->W; W->D; S->M; S->A; A->M; M->D; A->D;}"
	global d2 = create_fci_dag("d2", df2, g_dot_str)
end;

# ╔═╡ 263bdca6-0ecf-5090-afb0-7420e6d927ed
g_oracle2 = fcialg(5, dseporacle, d2.g)

# ╔═╡ 4a1fbae8-949b-5ed9-b7a4-3f9ac9414c34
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

# ╔═╡ 457b8564-9c89-5415-851b-98226c047081
md" ##### Check if there are no backdoor_paths?"

# ╔═╡ 99774d0d-6604-5abf-a670-3fa8db7ccfba
backdoor_criterion(d2, :W, :D)

# ╔═╡ 6483e034-3205-596c-a585-2d2a03d3082d
md" ##### There are:"

# ╔═╡ 7ab8354e-6405-56aa-aac6-27bba64942b2
all_paths(d2, :W, :D)

# ╔═╡ e84ccfd8-98e8-5c9c-b43a-a17ddc0850f5
md" ##### Looking at the left (generational) graph we can verify that 3 of these 4 paths are open. `W <- S -> M <- A -> D` is already closed by the collider `M`:"

# ╔═╡ cac4399a-2fd9-5628-ac22-e2138d04474e
md" ##### We need to make sure all 4 paths are closed."

# ╔═╡ 6533b6e6-0b08-55c2-a28d-dd8bd7d228c1
md" ##### Notice that all 4 paths go through `S`, conditioning on `S` will suffice:"

# ╔═╡ 00278101-140d-55cd-ba7a-046433a02345
backdoor_criterion(d2, :W, :D, [:S])

# ╔═╡ 5349f685-4ad9-580e-a12f-b4db91558971
md" ##### Conditioning on just `A` or `M` is not sufficient:"

# ╔═╡ 01b71677-14c0-58bb-b4f4-e6c3b84e4b45
backdoor_criterion(d2, :W, :D, [:A])

# ╔═╡ ef5fde44-32d8-5dd8-90ef-b2f26d61835f
backdoor_criterion(d2, :W, :D, [:M])

# ╔═╡ 74a4f66a-a90a-55be-86ab-5c54dd5c183b
md" ##### Conditioning on both [`A`, `M`] also closes all backdoor paths:"

# ╔═╡ f88a3770-536f-5028-9794-701def9dba16
backdoor_criterion(d2, :W, :D, [:A, :M])

# ╔═╡ ccc91c13-47b2-504f-814e-31b645822a88
md" #### Julia code snippet 6.30"

# ╔═╡ 7cdb04b0-0c8f-5843-bdce-8b332ad3a75a
begin
	dag_6_2 = DAG("dag {
		A -> D
		A -> M -> D
		A <- S -> M
		S -> W -> D
	}")
	adjustment_sets(dag_6_2, :W, :D)
end

# ╔═╡ a5fbfb16-eef8-54f9-8850-6630b01f853b
md" #### Julia code snippet 6.31"

# ╔═╡ dd280e83-c65e-5124-8540-8ec18cb60312
implied_independencies(dag_6_2)

# ╔═╡ acb00724-6393-57d7-a7b7-09f50ab07324
md" Not in the book: the effect of W on D estimated with each adjustment set of 6.30, `{S}` (m6.17) and `{A, M}` (m6.18), with the priors of chapter 5. Both should show (almost) no effect of waffle houses on divorce."

# ╔═╡ 936f0151-4cad-5bb1-960e-2373b9710ea9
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

# ╔═╡ 2ba0a2ff-9411-4179-8e93-2db76f23b9df
begin
	struct M6_17
		D::Vector{Float64}
		S::Vector{Float64}
		W::Vector{Float64}
	end

	function (m::M6_17)(θ)
		(; a, b_SW, b_WD, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), b_SW) +
			logpdf(Normal(0, 0.5), b_WD) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + b_SW * m.S[i] + b_WD * m.W[i], sigma), m.D[i])
		end
		lp
	end

	t6_17 = as((a = asℝ, b_SW = asℝ, b_WD = asℝ, sigma = asℝ₊))
end;

# ╔═╡ cf65033b-ec82-53d7-b401-fc38e731e90d
begin
	m6_17 = M6_17(df2.D_s, df2.S_s, df2.W_s)
	r6_17 = dhmc_sample(m6_17, t6_17; rng = Xoshiro(617))
	dhmc_summary(r6_17)
end

# ╔═╡ 80212b28-b1c1-5bf1-840b-aadfb590296a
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

# ╔═╡ c366b252-4704-4eab-b4ab-c0687b1f77d9
begin
	struct M6_18
		D::Vector{Float64}
		M::Vector{Float64}
		A::Vector{Float64}
		W::Vector{Float64}
	end

	function (m::M6_18)(θ)
		(; a, b_MD, b_AD, b_WD, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), b_MD) +
			logpdf(Normal(0, 0.5), b_AD) + logpdf(Normal(0, 0.5), b_WD) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.D)
			lp += logpdf(Normal(a + b_MD * m.M[i] + b_AD * m.A[i] + b_WD * m.W[i], sigma), m.D[i])
		end
		lp
	end

	t6_18 = as((a = asℝ, b_MD = asℝ, b_AD = asℝ, b_WD = asℝ, sigma = asℝ₊))
end;

# ╔═╡ eb1df5d6-3b45-53a3-8f57-4313a1909b63
begin
	m6_18 = M6_18(df2.D_s, df2.M_s, df2.A_s, df2.W_s)
	r6_18 = dhmc_sample(m6_18, t6_18; rng = Xoshiro(618))
	dhmc_summary(r6_18)
end

# ╔═╡ 7d178e20-2f4d-55c3-9b3b-19b08878b646
let
	begin
		(s1, p1) = plot_model_coef(["m6.17" => posterior_df(r6_17), "m6.18" => posterior_df(r6_18)], [:a, :b_SW, :b_MD, :b_AD, :b_WD, :sigma];
			title = "W -> D, adjusting for {S} (m6.17) or {A, M} (m6.18)")
		p1
	end
end

# ╔═╡ 9d81788d-25c7-513f-a744-bd852419105d
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ cd8f357a-d964-4c05-a10d-df6604035c8d
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 7976a4db-4c98-457f-9547-aab42bf8309b
if compare_stan
	using CmdStan
end

# ╔═╡ 2cd8eeaf-904e-5ebf-9393-cb46f815081a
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

# ╔═╡ 790221e2-819a-5478-93bc-b1fea41febe2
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

# ╔═╡ 67fa9766-fa46-5887-8cb0-c5b034b9e540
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

# ╔═╡ 33d77f40-b7c3-5f15-a1f8-3e62db489c42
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

# ╔═╡ 8ef7596f-3155-59bf-ad29-8145e5444c56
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

# ╔═╡ 958626a0-f8f2-52d6-a7af-2b1e5b07c14c
if compare_stan
	stan_models = let
		data2 = (N = nrow(df2), S = df2.S_s, W = df2.W_s, D = df2.D_s, A = df2.A_s, M = df2.M_s)
		[("m6.13", stan6_13, data, posterior_df(r6_13)),
		 ("m6.14", stan6_14, data, posterior_df(r6_14)),
		 ("m6.15", stan6_15, data, posterior_df(r6_15)),
		 ("m6.17", stan6_17, data2, posterior_df(r6_17)),
		 ("m6.18", stan6_18, data2, posterior_df(r6_18))]
	end
end;

# ╔═╡ 3ffb3c38-dbd0-572c-8988-54a69a7ef850
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ 9521c5e3-eef4-58b4-a19f-b5dd5c625b22
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ dfc5ba8f-8818-54dc-a3dc-1d9c784e6721
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ c89c7ce9-d7d3-5db9-b66c-94ffae568006
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ b47761cd-5537-5bc9-8472-12da8a664951
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ f8f6e7a2-d085-5f70-bf14-5a1220e564ab
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╟─f0496e00-0efe-5987-a3e9-ea0615d35473
# ╟─408dba44-8b33-5302-b792-8324ca73eb62
# ╟─7da91a1b-f5b7-5cd6-a1cf-e0ab7991cc8b
# ╠═755ac0b0-1c56-55c9-b585-b6e303b9303d
# ╠═194366ba-8c6c-51b0-9f9d-9738257dce8f
# ╠═e285a6b8-7e60-57d3-95f6-62028cd350c3
# ╠═827e5a82-8dd8-5a47-908f-147a7de7dfef
# ╠═2e817550-5e10-50b9-88e1-568c2648e26b
# ╠═980335c2-b833-575a-a88f-52b682f851c3
# ╠═3e064ca0-90bf-522f-8d6c-c3f81e45dfc8
# ╟─80679b26-64a3-5631-9c5f-14a6a94d6847
# ╠═e24f3d97-124b-5ae8-8c65-4b8bc39591d0
# ╟─79bd8448-c8a2-587e-ba93-fbe53e08bda2
# ╠═89b9d5c7-fcb9-516a-aa70-442cd3e11340
# ╟─c58034bc-d44e-5e12-9fe7-603bca650cbd
# ╟─97647fb2-0fdc-5763-bfb9-6b4758a39bd7
# ╠═c51b0f31-6469-59cc-8f3b-bda4f897eca0
# ╟─6f58f5d9-a806-5b59-bef9-ed4995124538
# ╠═2391e6b3-ce86-5158-9273-b888b7d26a0a
# ╟─2289f495-bc4e-5d36-86a3-dfaf3628b5d2
# ╠═53948138-1e7f-5210-924a-2ea7d65ee62c
# ╠═7f79968c-d120-5209-b045-ccee9440cfa2
# ╟─bf0dd184-5da6-50aa-b999-30110a0255ca
# ╠═36600cf7-a797-596a-b3f4-f7caa7cdc14d
# ╟─f78644f7-f562-561d-b4aa-b77d83ed08e2
# ╟─7dced18e-aecc-5e0b-8edd-3b687efd3bb8
# ╠═4c519158-b87f-57eb-a761-33399d5675fa
# ╟─f8b73543-ac82-5401-bb59-2dc05d86b5c0
# ╟─592a5370-b61d-513a-8759-f45bc080b3b4
# ╠═388d301e-2d50-447e-a146-db044f48214c
# ╠═e7a83732-3a75-5d7f-a7ad-10a8df69e582
# ╟─8438dd46-0509-50ff-be9b-ec85b97131c7
# ╠═625b8762-066b-4c49-b43c-dc2bd14335c7
# ╠═e75cdf43-12d6-55a8-8726-5e0f3cf8528e
# ╟─869e1cc2-376b-544c-8345-b70003318ac7
# ╠═c44fccb0-989e-4a52-b274-a1d745a0f5ba
# ╠═b0eb7fc5-c9c8-5304-81ef-36596fc15d40
# ╠═27a8d6a1-4eeb-5e4c-acb6-f6583e44cf39
# ╟─64736eae-ceb1-57ae-8d8a-c546fda77eb8
# ╠═370fe4a7-d11a-597e-a9ac-b8909ad011eb
# ╠═fae2001a-a879-507e-813f-5078302ecf9e
# ╠═263bdca6-0ecf-5090-afb0-7420e6d927ed
# ╠═4a1fbae8-949b-5ed9-b7a4-3f9ac9414c34
# ╟─457b8564-9c89-5415-851b-98226c047081
# ╠═99774d0d-6604-5abf-a670-3fa8db7ccfba
# ╟─6483e034-3205-596c-a585-2d2a03d3082d
# ╠═7ab8354e-6405-56aa-aac6-27bba64942b2
# ╟─e84ccfd8-98e8-5c9c-b43a-a17ddc0850f5
# ╟─cac4399a-2fd9-5628-ac22-e2138d04474e
# ╟─6533b6e6-0b08-55c2-a28d-dd8bd7d228c1
# ╠═00278101-140d-55cd-ba7a-046433a02345
# ╟─5349f685-4ad9-580e-a12f-b4db91558971
# ╠═01b71677-14c0-58bb-b4f4-e6c3b84e4b45
# ╠═ef5fde44-32d8-5dd8-90ef-b2f26d61835f
# ╟─74a4f66a-a90a-55be-86ab-5c54dd5c183b
# ╠═f88a3770-536f-5028-9794-701def9dba16
# ╟─ccc91c13-47b2-504f-814e-31b645822a88
# ╠═7cdb04b0-0c8f-5843-bdce-8b332ad3a75a
# ╟─a5fbfb16-eef8-54f9-8850-6630b01f853b
# ╠═dd280e83-c65e-5124-8540-8ec18cb60312
# ╟─acb00724-6393-57d7-a7b7-09f50ab07324
# ╟─936f0151-4cad-5bb1-960e-2373b9710ea9
# ╠═2ba0a2ff-9411-4179-8e93-2db76f23b9df
# ╠═cf65033b-ec82-53d7-b401-fc38e731e90d
# ╟─80212b28-b1c1-5bf1-840b-aadfb590296a
# ╠═c366b252-4704-4eab-b4ab-c0687b1f77d9
# ╠═eb1df5d6-3b45-53a3-8f57-4313a1909b63
# ╠═7d178e20-2f4d-55c3-9b3b-19b08878b646
# ╟─9d81788d-25c7-513f-a744-bd852419105d
# ╠═cd8f357a-d964-4c05-a10d-df6604035c8d
# ╠═7976a4db-4c98-457f-9547-aab42bf8309b
# ╠═2cd8eeaf-904e-5ebf-9393-cb46f815081a
# ╠═790221e2-819a-5478-93bc-b1fea41febe2
# ╠═67fa9766-fa46-5887-8cb0-c5b034b9e540
# ╠═33d77f40-b7c3-5f15-a1f8-3e62db489c42
# ╠═8ef7596f-3155-59bf-ad29-8145e5444c56
# ╠═958626a0-f8f2-52d6-a7af-2b1e5b07c14c
# ╠═3ffb3c38-dbd0-572c-8988-54a69a7ef850
# ╠═9521c5e3-eef4-58b4-a19f-b5dd5c625b22
# ╟─dfc5ba8f-8818-54dc-a3dc-1d9c784e6721
# ╠═c89c7ce9-d7d3-5db9-b66c-94ffae568006
# ╟─b47761cd-5537-5bc9-8472-12da8a664951
# ╠═f8f6e7a2-d085-5f70-bf14-5a1220e564ab
