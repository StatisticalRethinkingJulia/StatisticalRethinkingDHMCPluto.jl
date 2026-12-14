### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 76c82c01-5575-5d03-a1a5-dd292d9c6965
using Pkg

# ╔═╡ d2b51403-3e46-59ed-a6c7-922506b9e272
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ bc37d85c-1b61-5322-9d5a-f4efee1f82e4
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

# ╔═╡ 0477fd0b-1d35-5f02-8d5a-bddeb071f2a3
md" ## 5.3 - Categorical variables (DynamicHMC)."

# ╔═╡ a0679015-91d5-58b1-82ac-b41362289efa
md" ##### Set page layout for notebook."

# ╔═╡ 8bf4cea7-affb-5672-9769-ace3cb12126e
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

# ╔═╡ 626462fb-76f7-5fb4-b32f-289dd09742a7
md" #### Julia code snippet 5.45"

# ╔═╡ 35da5e13-93f2-597d-b50e-21c9ac2d4831
begin
	# As in the book: all rows, heights in cm
	df = CSV.read(sr_datadir("Howell1.csv"), DataFrame; delim=';')
	describe(df)
end

# ╔═╡ 69dfca9a-9c8b-5988-bd85-6bbd3dc28fb1
md" #### Julia code snippet 5.46"

# ╔═╡ 3bdbbffb-8c4e-57ce-92e8-66689773f759
md" Prior simulation: with an indicator variable for `male`, the prior for men is less certain than the prior for women."

# ╔═╡ 66aa0b23-84b3-5791-8569-8f5d99ed1b70
let
	Random.seed!(1)
	mu_female = rand(Normal(178, 20), 10_000)
	mu_male = rand(Normal(178, 20), 10_000) .+ rand(Normal(0, 10), 10_000)
	model_summary(DataFrame(; mu_female, mu_male), [:mu_female, :mu_male])
end

# ╔═╡ aec0b662-8631-5913-8883-ff9c09e064f4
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

# ╔═╡ 66d01a7f-b62a-5b2d-99dc-20f994e094a0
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

# ╔═╡ 581052b7-9652-53bd-aba8-550e17bef9b1
begin
	howell1 = copy(df)
	howell1[!, :sex] = [howell1[i, :male] == 1 ? 2 : 1 for i in 1:size(howell1, 1)]
	r5_8 = dhmc_sample(M5_8(howell1.height, howell1.sex), t5_8; rng = Xoshiro(58))
	dhmc_summary(r5_8)
end

# ╔═╡ babfcb14-2337-54c0-9feb-df4b2e2a5e4c
begin
	post5_8 = posterior_df(r5_8)
	ms5_8 = model_summary(post5_8, [Symbol("a.1"), Symbol("a.2"), :sigma])
end

# ╔═╡ ec59eba7-1d4a-5829-956e-dc3ff8947f03
md" R: `a[1]` 134.91 (sd 1.61), `a[2]` 142.58 (sd 1.70), `sigma` 27.31 (sd 0.83)."

# ╔═╡ 0fff3334-7202-5727-9a8d-64585f609a83
md" #### Julia code snippet 5.49"

# ╔═╡ 2eb97a44-2f43-5390-abbe-d00ab628298d
md" The expected difference between the heights of women and men (the contrast)."

# ╔═╡ d5707288-4d84-5197-ad87-6fd48348363e
let
	post = copy(post5_8)
	post.diff_fm = post[:, "a.1"] .- post[:, "a.2"]
	model_summary(post, [Symbol("a.1"), Symbol("a.2"), :sigma, :diff_fm])
end

# ╔═╡ 356795df-dce2-504d-9717-e3f521649b41
md" #### Many categories."

# ╔═╡ 73530d3e-edbf-56e9-b0a9-887adc5de04d
begin
	milk = CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';')
	# As R's `as.integer(d$clade)`: clades numbered in alphabetical order
	clades = sort(unique(milk.clade))
	milk[!, :clade_id] = Int.(indexin(milk.clade, clades))
	scale_df_cols!(milk, [:kcal_per_g])
	milk
end

# ╔═╡ b2ef3e76-1efd-5d3a-943f-5d250bf1395a
milk[:, [:clade_id, :kcal_per_g]]

# ╔═╡ b01c0b8f-393a-5bbc-a2ea-e563a9c1df38
md" #### Many categories."

# ╔═╡ 3d23d057-d996-5883-85b4-662e8263d577
begin
	milk = CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';')
	# As R's `as.integer(d$clade)`: clades numbered in alphabetical order
	clades = sort(unique(milk.clade))
	milk[!, :clade_id] = Int.(indexin(milk.clade, clades))
	scale_df_cols!(milk, [:kcal_per_g])
	milk
end

# ╔═╡ 04a0716a-1711-5de4-80fe-a45af46c5879
milk[:, [:clade_id, :kcal_per_g]]

# ╔═╡ d9fda400-8671-5b08-a1be-7889285ea607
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

# ╔═╡ 08c9fac3-4e70-5dd5-9d26-67bf89c9322d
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

# ╔═╡ 2a969b75-ebdb-5208-b735-600fa417cf0a
begin
	t5_9 = as((a = as(Vector, length(clades)), sigma = asℝ₊))
	r5_9 = dhmc_sample(M5_9(milk.kcal_per_g_s, milk.clade_id), t5_9; rng = Xoshiro(59))
	dhmc_summary(r5_9)
end

# ╔═╡ 90b4a977-adba-5b3c-8c33-1cc15e3289d2
begin
	post5_9_df = posterior_df(r5_9)
	post5_9_df
end

# ╔═╡ d105b897-7449-58b4-aae1-38d7abb4ca80
model_summary(post5_9_df, [Symbol("a.1"), Symbol("a.2"), Symbol("a.3"), Symbol("a.4"), :sigma])

# ╔═╡ 7042dd34-5d25-531a-b901-ff9ec4939f8e
md" ##### Julia code snippet 5.52: coefficient plot with the clade names."

# ╔═╡ cf219337-1c89-5610-8114-d55dc31f1ddb
let
	labels = ["a[$i]: $(clades[i])" for i in 1:4]
	s, f = plot_model_coef(["m5.9" => post5_9_df], Symbol.("a.", 1:4); labels, title = "m5.9")
	f
end

# ╔═╡ 03549698-c15c-5e29-a89e-6c6ef1ec708e
md" #### Julia code snippet 5.53"

# ╔═╡ a1752755-36d9-5be8-a4a9-c44ee4235d6c
md" Assign each species to one of 4 \"houses\" (Gryffindor, Hufflepuff, Ravenclaw and Slytherin), 8 per house. Julia's random numbers differ from R's, so the houses below are copied from R."

# ╔═╡ e6372d29-f9b7-553a-9a96-5526ed52c466
begin
	# The houses R 4.6 gives for `set.seed(63); sample(rep(1:4, each=8), size=nrow(d))`
	milk.house = [1, 2, 3, 1, 3, 2, 1, 3, 4, 1, 4, 3, 3, 3, 1, 4, 4, 4, 2, 1, 1, 2, 3, 2, 3, 2, 1, 2, 4]
	countmap(milk.house)
end

# ╔═╡ 76f38129-5636-5e96-9382-896c41890cf8
md" #### Julia code snippet 5.54"

# ╔═╡ a0964eb8-fa28-5f03-add5-ad4652c1e2b1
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

# ╔═╡ 114b7a6b-2ca0-5ac9-86f7-de2312f970a9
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

# ╔═╡ 648a7e1c-690a-5561-8344-0303f0162333
begin
	r5_10 = dhmc_sample(M5_10(milk.kcal_per_g_s, milk.clade_id, milk.house), t5_10; rng = Xoshiro(510))
	post5_10_df = posterior_df(r5_10)
	dhmc_summary(r5_10)
end

# ╔═╡ a8ad67f2-5799-5ee5-972d-45be049885f9
let
	houses = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
	labels = [["a[$i]: $(clades[i])" for i in 1:4]; ["h[$i]: $(houses[i])" for i in 1:4]]
	s, f = plot_model_coef(["m5.10" => post5_10_df], [Symbol.("a.", 1:4); Symbol.("h.", 1:4)]; labels,
		title = "m5.10: clade (a) and house (h) coefficients")
	f
end

# ╔═╡ 1c4f8d6a-9657-57ae-87ed-43527136fc06
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ d217263b-abfc-579e-827f-598bc33628f6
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

# ╔═╡ f945d861-210f-5000-891f-e6fa1287dc5d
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

# ╔═╡ d91492a8-4724-5b67-9905-f78e63645040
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

# ╔═╡ 5a3f0e8e-5fd1-4036-a3c7-61699354f9ff
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ f2602a70-37bf-448f-b499-23eba056a081
if compare_stan
	using CmdStan
end

# ╔═╡ 413baebd-569c-585c-ab42-09ca2b557cbb
if compare_stan
	stan_models = [
		("m5.8", stan5_8, (N = size(howell1, 1), male = howell1.male, weight = howell1.weight,
			height = howell1.height, age = howell1.age, sex = howell1.sex), post5_8),
		("m5.9", stan5_9, (N = size(milk, 1), clade_id = milk.clade_id, K = milk.kcal_per_g_s,
			k = length(clades)), post5_9_df),
		("m5.10", stan5_10, (N = nrow(milk), K = milk.kcal_per_g_s, clade_id = milk.clade_id,
			house = milk.house), post5_10_df),
	]
end

# ╔═╡ 45b6815b-6978-5c89-921e-545b12da17d5
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ d66b87da-0d68-5b6a-9565-dc2f5277821e
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 682d1e48-787c-5892-acad-75c3fd77bd08
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 77042f4e-6919-5ada-8576-1b64de2b0a8f
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ a8bb72a1-d686-5057-9c12-be36ccce3678
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 6047891c-26c7-5f8c-b751-6b90a2833ea3
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═76c82c01-5575-5d03-a1a5-dd292d9c6965
# ╠═d2b51403-3e46-59ed-a6c7-922506b9e272
# ╠═bc37d85c-1b61-5322-9d5a-f4efee1f82e4
# ╟─0477fd0b-1d35-5f02-8d5a-bddeb071f2a3
# ╠═a0679015-91d5-58b1-82ac-b41362289efa
# ╠═8bf4cea7-affb-5672-9769-ace3cb12126e
# ╟─626462fb-76f7-5fb4-b32f-289dd09742a7
# ╠═35da5e13-93f2-597d-b50e-21c9ac2d4831
# ╟─69dfca9a-9c8b-5988-bd85-6bbd3dc28fb1
# ╟─3bdbbffb-8c4e-57ce-92e8-66689773f759
# ╠═66aa0b23-84b3-5791-8569-8f5d99ed1b70
# ╟─aec0b662-8631-5913-8883-ff9c09e064f4
# ╠═66d01a7f-b62a-5b2d-99dc-20f994e094a0
# ╠═581052b7-9652-53bd-aba8-550e17bef9b1
# ╠═babfcb14-2337-54c0-9feb-df4b2e2a5e4c
# ╟─ec59eba7-1d4a-5829-956e-dc3ff8947f03
# ╟─0fff3334-7202-5727-9a8d-64585f609a83
# ╟─2eb97a44-2f43-5390-abbe-d00ab628298d
# ╠═d5707288-4d84-5197-ad87-6fd48348363e
# ╟─356795df-dce2-504d-9717-e3f521649b41
# ╠═73530d3e-edbf-56e9-b0a9-887adc5de04d
# ╠═b2ef3e76-1efd-5d3a-943f-5d250bf1395a
# ╟─b01c0b8f-393a-5bbc-a2ea-e563a9c1df38
# ╠═3d23d057-d996-5883-85b4-662e8263d577
# ╠═04a0716a-1711-5de4-80fe-a45af46c5879
# ╟─d9fda400-8671-5b08-a1be-7889285ea607
# ╠═08c9fac3-4e70-5dd5-9d26-67bf89c9322d
# ╠═2a969b75-ebdb-5208-b735-600fa417cf0a
# ╠═90b4a977-adba-5b3c-8c33-1cc15e3289d2
# ╠═d105b897-7449-58b4-aae1-38d7abb4ca80
# ╟─7042dd34-5d25-531a-b901-ff9ec4939f8e
# ╠═cf219337-1c89-5610-8114-d55dc31f1ddb
# ╟─03549698-c15c-5e29-a89e-6c6ef1ec708e
# ╟─a1752755-36d9-5be8-a4a9-c44ee4235d6c
# ╠═e6372d29-f9b7-553a-9a96-5526ed52c466
# ╟─76f38129-5636-5e96-9382-896c41890cf8
# ╟─a0964eb8-fa28-5f03-add5-ad4652c1e2b1
# ╠═114b7a6b-2ca0-5ac9-86f7-de2312f970a9
# ╠═648a7e1c-690a-5561-8344-0303f0162333
# ╠═a8ad67f2-5799-5ee5-972d-45be049885f9
# ╟─1c4f8d6a-9657-57ae-87ed-43527136fc06
# ╠═5a3f0e8e-5fd1-4036-a3c7-61699354f9ff
# ╠═f2602a70-37bf-448f-b499-23eba056a081
# ╠═d217263b-abfc-579e-827f-598bc33628f6
# ╠═f945d861-210f-5000-891f-e6fa1287dc5d
# ╠═d91492a8-4724-5b67-9905-f78e63645040
# ╠═413baebd-569c-585c-ab42-09ca2b557cbb
# ╠═45b6815b-6978-5c89-921e-545b12da17d5
# ╠═d66b87da-0d68-5b6a-9565-dc2f5277821e
# ╟─682d1e48-787c-5892-acad-75c3fd77bd08
# ╠═77042f4e-6919-5ada-8576-1b64de2b0a8f
# ╟─a8bb72a1-d686-5057-9c12-be36ccce3678
# ╠═6047891c-26c7-5f8c-b751-6b90a2833ea3
