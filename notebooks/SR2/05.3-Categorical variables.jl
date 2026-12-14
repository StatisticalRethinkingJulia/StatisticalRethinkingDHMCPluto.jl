### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 4804668d-d906-4c5f-bda4-bcb02f8115fa
using Pkg

# ╔═╡ 03fd067d-ee68-4eec-b2cd-913bc81b0e35
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ f945fcba-74dc-4592-9eee-60d6ff0d97c9
begin
	# Notebook specific
	using LaTeXStrings

	# Graphics related
	using CairoMakie

	# Causal inference support
	using Graphs
	using GraphViz
	using CausalInference

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 76cf84db-52af-4baf-b76d-076c355a4867
md" ## 5.3 - Categorical variables (DynamicHMC)."

# ╔═╡ 7ade4170-5cfe-4c24-a8a9-6ba9ccc289d5
md" ##### Set page layout for notebook."

# ╔═╡ 3b5a45f7-dd6e-4cb4-8cd2-c102d13f7de9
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

# ╔═╡ 8a8f301f-881c-4078-8c9d-09fccdeb1ae0
md" #### Julia code snippet 5.45"

# ╔═╡ e45ebef6-fdb3-4d09-880e-3d36718710cf
begin
	# As in the book: all rows, heights in cm
	df = CSV.read(sr_datadir("Howell1.csv"), DataFrame; delim=';')
	describe(df)
end

# ╔═╡ 7a12e5f6-8142-474a-895f-421250491a34
md" #### Julia code snippet 5.46"

# ╔═╡ 951a0e11-b1c5-4d8e-832d-afa889e0cca5
md" Prior simulation: with an indicator variable for `male`, the prior for men is less certain than the prior for women."

# ╔═╡ 93c0ab7b-3b37-45c1-af79-25bd93bedc90
let
	Random.seed!(1)
	mu_female = rand(Normal(178, 20), 10_000)
	mu_male = rand(Normal(178, 20), 10_000) .+ rand(Normal(0, 10), 10_000)
	model_summary(DataFrame(; mu_female, mu_male), [:mu_female, :mu_male])
end

# ╔═╡ b5b285ed-8b70-472c-b78e-c1c38d794a36
md"""
#### Julia code snippets 5.47 - 5.48

The Stan model of the CmdStan notebook:

```stan
data{
    int N;
    array[N] int male;
    vector[N] age;
    vector[N] weight;
    vector[N] height;
    array[N] int sex;
}
parameters{
    vector[2] a;
    real<lower=0, upper=50> sigma;
}
model{
    vector[N] mu;
    sigma ~ uniform(0, 50);
    a ~ normal( 178 , 20 );
    for ( i in 1:N ) {
        mu[i] = a[sex[i]];
    }
    height ~ normal( mu , sigma );
}
```

An index variable: `sex` is 1 for women and 2 for men, and `a[sex[i]]` picks the intercept of person `i`. In Julia `a` is a vector parameter, `as(Vector, 2)`, indexed the same way. The DynamicHMC model only needs the data the model block uses; the draws of `a` are named `a.1` and `a.2`, as in Stan's `posterior_df`.
"""

# ╔═╡ 63eb85f1-6fe3-4ec7-8b71-5722918b32a5
begin
	struct M5_8
		height::Vector{Float64}
		sex::Vector{Int}          # 1: female, 2: male
	end

	function (m::M5_8)(θ)
		(; a, sigma) = θ
		lp = logpdf(Uniform(0, 50), sigma) + sum(ai -> logpdf(Normal(178, 20), ai), a)
		for i in eachindex(m.height)
			lp += logpdf(Normal(a[m.sex[i]], sigma), m.height[i])
		end
		lp
	end

	t5_8 = as((a = as(Vector, 2), sigma = as(Real, 0, 50)))
end;

# ╔═╡ b6d894ea-ecc0-4a06-9017-8ef94705757e
begin
	howell1 = copy(df)
	howell1[!, :sex] = [howell1[i, :male] == 1 ? 2 : 1 for i in 1:size(howell1, 1)]
	r5_8 = dhmc_sample(M5_8(howell1.height, howell1.sex), t5_8; rng = Xoshiro(58))
	dhmc_summary(r5_8)
end

# ╔═╡ 3a6a34ea-fddd-45fd-85eb-18b51565cb0a
begin
	post5_8 = posterior_df(r5_8)
	ms5_8 = model_summary(post5_8, [Symbol("a.1"), Symbol("a.2"), :sigma])
end

# ╔═╡ fd3e5812-b29b-431b-926e-a0424bef9679
md" R: `a[1]` 134.91 (sd 1.61), `a[2]` 142.58 (sd 1.70), `sigma` 27.31 (sd 0.83)."

# ╔═╡ 4150ada8-44be-4650-bc19-91351edc952b
md" #### Julia code snippet 5.49"

# ╔═╡ bc2a805f-da91-4593-87f3-95fdd64dd3a4
md" The expected difference between the heights of women and men (the contrast)."

# ╔═╡ 27764d0b-0c36-4444-a2a0-dbffe56f5edb
let
	post = copy(post5_8)
	post.diff_fm = post[:, "a.1"] .- post[:, "a.2"]
	model_summary(post, [Symbol("a.1"), Symbol("a.2"), :sigma, :diff_fm])
end

# ╔═╡ 83b724c6-3240-473f-bca0-83dc9af7c0ea
md" #### Many categories."

# ╔═╡ dae5c1d7-43e1-41ad-adb8-2edffe7939a4
begin
	milk = CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';')
	# As R's `as.integer(d$clade)`: clades numbered in alphabetical order
	clades = sort(unique(milk.clade))
	milk[!, :clade_id] = Int.(indexin(milk.clade, clades))
	scale_df_cols!(milk, [:kcal_per_g])
	milk
end

# ╔═╡ 41074eca-88c3-4953-bba4-930382d3fddf
milk[:, [:clade_id, :kcal_per_g]]

# ╔═╡ bfd7f385-72a2-4f1e-a497-7bd28e7fb7c1
md" #### Many categories."

# ╔═╡ cf51cb00-ee1d-4263-8f34-f15910650b89
begin
	milk = CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';')
	# As R's `as.integer(d$clade)`: clades numbered in alphabetical order
	clades = sort(unique(milk.clade))
	milk[!, :clade_id] = Int.(indexin(milk.clade, clades))
	scale_df_cols!(milk, [:kcal_per_g])
	milk
end

# ╔═╡ bf3f13fc-7a3a-4d5e-a86e-a883bc86e508
milk[:, [:clade_id, :kcal_per_g]]

# ╔═╡ ab60e2c2-94f8-442e-976d-216277356c94
md"""
The Stan model m5.9 of the CmdStan notebook, with one intercept per clade:

```stan
data{
  int <lower=1> N;              // Sample size
  int <lower=1> k;
  vector[N] K;
  array[N] int clade_id;
}
parameters{
  vector[k] a;
  real<lower=0> sigma;
}
model{
  vector[N] mu;
  sigma ~ exponential( 1 );
  a ~ normal( 0 , 0.5 );
  for ( i in 1:N ) {
      mu[i] = a[clade_id[i]];
  }
  K ~ normal( mu , sigma );
}
```
"""

# ╔═╡ 512d22d2-31c7-47ec-8e98-5e3f414be384
begin
	struct M5_9
		K::Vector{Float64}
		clade_id::Vector{Int}
	end

	function (m::M5_9)(θ)
		(; a, sigma) = θ
		lp = logpdf(Exponential(1), sigma) + sum(ai -> logpdf(Normal(0, 0.5), ai), a)
		for i in eachindex(m.K)
			lp += logpdf(Normal(a[m.clade_id[i]], sigma), m.K[i])
		end
		lp
	end
end;

# ╔═╡ 09ae40a0-d5ed-4b0f-aa42-304b9df44dfe
begin
	t5_9 = as((a = as(Vector, length(clades)), sigma = asℝ₊))
	r5_9 = dhmc_sample(M5_9(milk.kcal_per_g_s, milk.clade_id), t5_9; rng = Xoshiro(59))
	dhmc_summary(r5_9)
end

# ╔═╡ b45e58ce-1cb6-4193-9e62-400e1bc65b4f
begin
	post5_9_df = posterior_df(r5_9)
	post5_9_df
end

# ╔═╡ db62b570-aeba-4c90-bec2-3afac2754f1d
model_summary(post5_9_df, [Symbol("a.1"), Symbol("a.2"), Symbol("a.3"), Symbol("a.4"), :sigma])

# ╔═╡ aff53c98-e3ff-40c5-a410-59612c05b7f9
md" ##### Julia code snippet 5.52: coefficient plot with the clade names."

# ╔═╡ 4339fa8d-6f20-4d40-8475-1aa6ad6b545a
let
	labels = ["a[$i]: $(clades[i])" for i in 1:4]
	s, f = plot_model_coef(["m5.9" => post5_9_df], Symbol.("a.", 1:4); labels, title = "m5.9")
	f
end

# ╔═╡ 64bc92db-ef70-430e-a000-dbfa17331017
md" #### Julia code snippet 5.53"

# ╔═╡ b4c478c7-e890-4927-9a91-c53fb42cbf8c
md" Assign each species to one of 4 \"houses\" (Gryffindor, Hufflepuff, Ravenclaw and Slytherin), 8 per house. Julia's random numbers differ from R's, so the houses below are copied from R."

# ╔═╡ e1bcb69a-c086-47e8-b87a-692f8bde83cd
begin
	# The houses R 4.6 gives for `set.seed(63); sample(rep(1:4, each=8), size=nrow(d))`
	milk.house = [1, 2, 3, 1, 3, 2, 1, 3, 4, 1, 4, 3, 3, 3, 1, 4, 4, 4, 2, 1, 1, 2, 3, 2, 3, 2, 1, 2, 4]
	countmap(milk.house)
end

# ╔═╡ 35d6f5a3-3e97-4d69-8a8d-e8ae03933a5b
md" #### Julia code snippet 5.54"

# ╔═╡ 9ab9aa7d-9e24-49f3-9f1d-e1823a949291
md"""
The Stan model m5.10 of the CmdStan notebook: two index variables, so two vector parameters.

```stan
data {
    int N;
    vector[N] K;
    array[N] int clade_id;
    array[N] int house;
}
parameters {
    vector[4] a;
    vector[4] h;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 0.5);
    h ~ normal(0, 0.5);
    sigma ~ exponential(1);
    K ~ normal(a[clade_id] + h[house], sigma);
}
```
"""

# ╔═╡ 70024bb5-d2fc-4512-8c0a-98f5b51bd5b3
begin
	struct M5_10
		K::Vector{Float64}
		clade_id::Vector{Int}
		house::Vector{Int}
	end

	function (m::M5_10)(θ)
		(; a, h, sigma) = θ
		lp = sum(ai -> logpdf(Normal(0, 0.5), ai), a) + sum(hi -> logpdf(Normal(0, 0.5), hi), h) +
			logpdf(Exponential(1), sigma)
		for i in eachindex(m.K)
			lp += logpdf(Normal(a[m.clade_id[i]] + h[m.house[i]], sigma), m.K[i])
		end
		lp
	end

	t5_10 = as((a = as(Vector, 4), h = as(Vector, 4), sigma = asℝ₊))
end;

# ╔═╡ 5bc66d53-324d-42e3-8810-d6dd40356512
begin
	r5_10 = dhmc_sample(M5_10(milk.kcal_per_g_s, milk.clade_id, milk.house), t5_10; rng = Xoshiro(510))
	post5_10_df = posterior_df(r5_10)
	dhmc_summary(r5_10)
end

# ╔═╡ e54379bb-2240-46e7-9657-19aa5cf1669d
let
	houses = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
	labels = [["a[$i]: $(clades[i])" for i in 1:4]; ["h[$i]: $(houses[i])" for i in 1:4]]
	s, f = plot_model_coef(["m5.10" => post5_10_df], [Symbol.("a.", 1:4); Symbol.("h.", 1:4)]; labels,
		title = "m5.10: clade (a) and house (h) coefficients")
	f
end

# ╔═╡ 0ddc72f8-6c04-4278-a460-af0db2f55e62
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 7c0f9ab9-d095-402d-9c4b-7299ab7a24fb
stan5_8 = "
data{
    int N;
    array[N] int male;
    vector[N] age;
    vector[N] weight;
    vector[N] height;
    array[N] int sex;
}
parameters{
    vector[2] a;
    real<lower=0, upper=50> sigma;
}
model{
    vector[N] mu;
    sigma ~ uniform(0, 50);
    a ~ normal( 178 , 20 );
    for ( i in 1:N ) {
        mu[i] = a[sex[i]];
    }
    height ~ normal( mu , sigma );
}
";

# ╔═╡ 79485bda-bcd3-450f-806b-e1b0ce60a44f
stan5_9 = "
data{
  int <lower=1> N;              // Sample size
  int <lower=1> k;
  vector[N] K;
  array[N] int clade_id;
}
parameters{
  vector[k] a;
  real<lower=0> sigma;
}
model{
  vector[N] mu;
  sigma ~ exponential( 1 );
  a ~ normal( 0 , 0.5 );
  for ( i in 1:N ) {
      mu[i] = a[clade_id[i]];
  }
  K ~ normal( mu , sigma );
}
";

# ╔═╡ dd3b3f89-1441-4458-b342-c74a0f5935fe
stan5_10 = "
data {
    int N;
    vector[N] K;
    array[N] int clade_id;
    array[N] int house;
}
parameters {
    vector[4] a;
    vector[4] h;
    real<lower=0> sigma;
}
model {
    a ~ normal(0, 0.5);
    h ~ normal(0, 0.5);
    sigma ~ exponential(1);
    K ~ normal(a[clade_id] + h[house], sigma);
}
";

# ╔═╡ 8bb893ea-7710-4f69-bcab-7769054f29dd
stan_models = [
	("m5.8", stan5_8, (N = size(howell1, 1), male = howell1.male, weight = howell1.weight,
		height = howell1.height, age = howell1.age, sex = howell1.sex), post5_8),
	("m5.9", stan5_9, (N = size(milk, 1), clade_id = milk.clade_id, K = milk.kcal_per_g_s,
		k = length(clades)), post5_9_df),
	("m5.10", stan5_10, (N = nrow(milk), K = milk.kcal_per_g_s, clade_id = milk.clade_id,
		house = milk.house), post5_10_df),
]

# ╔═╡ fa6da093-c1cc-40c0-a479-290f40dde407
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 8886e762-4951-4362-862d-d55585363987
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 9700fdcc-2972-49ed-97aa-7c3215581597
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═4804668d-d906-4c5f-bda4-bcb02f8115fa
# ╠═03fd067d-ee68-4eec-b2cd-913bc81b0e35
# ╠═f945fcba-74dc-4592-9eee-60d6ff0d97c9
# ╟─76cf84db-52af-4baf-b76d-076c355a4867
# ╠═7ade4170-5cfe-4c24-a8a9-6ba9ccc289d5
# ╠═3b5a45f7-dd6e-4cb4-8cd2-c102d13f7de9
# ╟─8a8f301f-881c-4078-8c9d-09fccdeb1ae0
# ╠═e45ebef6-fdb3-4d09-880e-3d36718710cf
# ╟─7a12e5f6-8142-474a-895f-421250491a34
# ╟─951a0e11-b1c5-4d8e-832d-afa889e0cca5
# ╠═93c0ab7b-3b37-45c1-af79-25bd93bedc90
# ╟─b5b285ed-8b70-472c-b78e-c1c38d794a36
# ╠═63eb85f1-6fe3-4ec7-8b71-5722918b32a5
# ╠═b6d894ea-ecc0-4a06-9017-8ef94705757e
# ╠═3a6a34ea-fddd-45fd-85eb-18b51565cb0a
# ╟─fd3e5812-b29b-431b-926e-a0424bef9679
# ╟─4150ada8-44be-4650-bc19-91351edc952b
# ╟─bc2a805f-da91-4593-87f3-95fdd64dd3a4
# ╠═27764d0b-0c36-4444-a2a0-dbffe56f5edb
# ╟─83b724c6-3240-473f-bca0-83dc9af7c0ea
# ╠═dae5c1d7-43e1-41ad-adb8-2edffe7939a4
# ╠═41074eca-88c3-4953-bba4-930382d3fddf
# ╟─bfd7f385-72a2-4f1e-a497-7bd28e7fb7c1
# ╠═cf51cb00-ee1d-4263-8f34-f15910650b89
# ╠═bf3f13fc-7a3a-4d5e-a86e-a883bc86e508
# ╟─ab60e2c2-94f8-442e-976d-216277356c94
# ╠═512d22d2-31c7-47ec-8e98-5e3f414be384
# ╠═09ae40a0-d5ed-4b0f-aa42-304b9df44dfe
# ╠═b45e58ce-1cb6-4193-9e62-400e1bc65b4f
# ╠═db62b570-aeba-4c90-bec2-3afac2754f1d
# ╟─aff53c98-e3ff-40c5-a410-59612c05b7f9
# ╠═4339fa8d-6f20-4d40-8475-1aa6ad6b545a
# ╟─64bc92db-ef70-430e-a000-dbfa17331017
# ╟─b4c478c7-e890-4927-9a91-c53fb42cbf8c
# ╠═e1bcb69a-c086-47e8-b87a-692f8bde83cd
# ╟─35d6f5a3-3e97-4d69-8a8d-e8ae03933a5b
# ╟─9ab9aa7d-9e24-49f3-9f1d-e1823a949291
# ╠═70024bb5-d2fc-4512-8c0a-98f5b51bd5b3
# ╠═5bc66d53-324d-42e3-8810-d6dd40356512
# ╠═e54379bb-2240-46e7-9657-19aa5cf1669d
# ╟─0ddc72f8-6c04-4278-a460-af0db2f55e62
# ╠═7c0f9ab9-d095-402d-9c4b-7299ab7a24fb
# ╠═79485bda-bcd3-450f-806b-e1b0ce60a44f
# ╠═dd3b3f89-1441-4458-b342-c74a0f5935fe
# ╠═8bb893ea-7710-4f69-bcab-7769054f29dd
# ╠═fa6da093-c1cc-40c0-a479-290f40dde407
# ╟─8886e762-4951-4362-862d-d55585363987
# ╠═9700fdcc-2972-49ed-97aa-7c3215581597
