### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ d78172ed-2f55-4cc8-ae1e-90624d3af8cf
using Pkg

# ╔═╡ fde6bfca-94a5-4689-8fed-a33b17416a84
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 32d7dbb9-5e63-469d-9d7d-0e04dfb7cdaf
begin
	# Notebook specific
	using GLM

	# Graphics related
	using CairoMakie

	# Causal inference support
	using Graphs
	using GraphViz
	using CausalInference

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ dc195e6c-a888-468e-b439-ab0951734cd5
md" ## 6.2 Post-treatment bias (DynamicHMC)."

# ╔═╡ 0b96067a-0bd8-4991-9fa9-5e4ffc0356a5
md" ##### Set page layout for notebook."

# ╔═╡ e28b82a2-c0ab-4f98-ae5b-e73292106adc
html"""
<style>
	main {
		margin: 0 auto;
		max-width: 3500px;
    	padding-left: max(5px, 3%);
    	padding-right: max(5px, 30%);
	}
</style>
"""

# ╔═╡ bb336e11-4a64-4c3d-abcd-8574a853527c
md" ## Julia code snippet 6.13"

# ╔═╡ eff37885-854d-4247-b64e-c61683961101
let
	# The data of R's 6.13, copied from R 4.6 (set.seed(71) can't be reproduced in Julia)
	# R: set.seed(71); h0 <- rnorm(N, 10, 2); fungus <- rbinom(N, 1, 0.5 - treatment*0.4); h1 <- h0 + rnorm(N, 5 - 3*fungus)
	N_plants = 100
	h0 = [
		9.136316, 9.105626, 9.042855, 10.834291, 9.164199, 7.625672, 7.855429, 12.006568, 7.783043, 12.526861,
		10.585901, 11.096550, 8.266690, 9.579474, 8.945670, 6.757244, 11.657870, 11.562659, 9.782177, 9.848021,
		9.370316, 6.427792, 9.519831, 10.236252, 6.486194, 6.035933, 10.525574, 13.348238, 9.879829, 10.812460,
		10.801174, 7.007481, 9.123739, 10.139669, 9.978441, 9.441272, 12.970572, 12.886556, 12.380928, 10.414104,
		8.934501, 11.738026, 5.592808, 8.018580, 9.564466, 7.545683, 10.249442, 9.475606, 7.982438, 9.932372,
		7.514281, 14.179036, 12.472595, 9.540242, 9.095851, 12.758704, 11.851902, 12.671088, 10.448354, 7.584858,
		14.182318, 10.335658, 12.486711, 16.251765, 13.909934, 9.530831, 8.773060, 9.706493, 9.609992, 12.288041,
		10.783307, 11.935213, 8.932954, 8.235359, 11.186016, 7.211482, 9.171769, 12.164331, 8.688027, 10.028956,
		8.601324, 12.362746, 10.071638, 12.026649, 9.338934, 12.588285, 10.562037, 11.036701, 9.555400, 13.165464,
		9.227042, 6.675259, 5.818838, 9.724274, 11.944584, 6.781211, 9.015878, 5.811263, 8.209360, 9.948589]
	treatment = repeat([0, 1]; inner = N_plants ÷ 2)
	fungus = [
		0, 0, 0, 0, 1, 0, 1, 0, 1, 0,
		1, 0, 1, 0, 0, 0, 1, 0, 1, 1,
		0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
		1, 1, 0, 0, 1, 0, 0, 1, 1, 0,
		0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
		0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
	h1 = [
		14.345788, 15.623924, 14.386665, 15.837422, 11.469124, 11.107757, 10.719927, 17.860526, 9.647720, 16.472809,
		12.500246, 15.689399, 10.779174, 15.978794, 13.689700, 12.274612, 14.612659, 15.746473, 11.419430, 11.260161,
		13.764445, 11.071513, 14.866884, 14.804618, 10.923358, 10.551913, 11.066042, 18.521596, 15.492026, 16.408409,
		12.446595, 9.157068, 13.158071, 14.098734, 10.751478, 16.434371, 17.410952, 16.737634, 14.347588, 15.632942,
		13.390932, 13.600482, 6.057598, 10.700429, 12.211672, 7.936819, 14.425274, 13.921112, 12.447915, 15.617196,
		13.128628, 17.958292, 14.950532, 16.240725, 14.788849, 16.181501, 17.455585, 15.896264, 17.626031, 11.690800,
		17.702500, 17.300716, 18.056423, 21.979133, 18.448249, 15.777977, 13.765626, 15.268086, 12.248596, 17.805365,
		15.469561, 16.178844, 15.213742, 12.823000, 16.444509, 12.212834, 14.381935, 17.000799, 13.992590, 13.187817,
		13.842718, 17.769125, 14.237424, 18.300570, 14.808016, 17.273129, 15.476398, 17.298185, 15.878521, 17.903015,
		16.381273, 13.632934, 9.213313, 16.921325, 16.351148, 12.058563, 13.764293, 11.799564, 12.804295, 13.653099]
	global df = DataFrame(; h0, h1, treatment, fungus)
	describe(df)
end

# ╔═╡ 52590f06-180c-4d16-b366-af5b00bd5e1e
md" ## Julia code snippet 6.14"

# ╔═╡ 0786e5dd-ae72-4495-8c67-c9e33ce7a2bf
let
	sim_p = rand(LogNormal(0, 0.25), 10000)
	describe(DataFrame(sim_p = sim_p))
end

# ╔═╡ f6f70ee6-3afa-4923-9546-5327bdf13029
md" ## Julia code snippet 6.15"

# ╔═╡ 6b29a6d4-6b30-4422-9e2f-55646c3eccb7
md"""
The Stan model m6.6 of the CmdStan notebook: the height after treatment is the height before times a proportion `p`.

```stan
data {
	int <lower=1> N;
	vector[N] h0;
	vector[N] h1;
}
parameters{
	real<lower=0> p;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	p ~ lognormal(0, 0.25);
	sigma ~ exponential(1);
	mu = h0 * p;
	h1 ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 133a27c1-504e-432b-81bf-d8be2baf0f34
begin
	struct M6_6
		h0::Vector{Float64}
		h1::Vector{Float64}
	end

	function (m::M6_6)(θ)
		(; p, sigma) = θ
		lp = logpdf(LogNormal(0, 0.25), p) + logpdf(Exponential(1), sigma)
		for i in eachindex(m.h1)
			lp += logpdf(Normal(m.h0[i] * p, sigma), m.h1[i])
		end
		lp
	end

	r6_6 = dhmc_sample(M6_6(df.h0, df.h1), as((p = asℝ₊, sigma = asℝ₊)); rng = Xoshiro(66))
	dhmc_summary(r6_6)
end

# ╔═╡ becfd910-4e08-4422-9930-05fe5ec401fd
md" ## Julia code snippet 6.16"

# ╔═╡ e4915f4b-86a9-4477-ba91-bd4220239909
md"""
The Stan model m6.7 of the CmdStan notebook: the proportion depends on the treatment and on the fungus.

`a` is declared `real`, but its `lognormal` prior makes Stan reject negative values, so its transformation is `asℝ₊`.

```stan
data {
  int <lower=1> N;
  vector[N] h0;
  vector[N] h1;
  vector[N] treatment;
  vector[N] fungus;
}
parameters{
  real a;
  real bt;
  real bf;
  real<lower=0> sigma;
}
model {
  vector[N] mu;
  vector[N] p;
  a ~ lognormal(0, 0.2);
  bt ~ normal(0, 0.5);
  bf ~ normal(0, 0.5);
  sigma ~ exponential(1);
  for ( i in 1:N ) {
    p[i] = a + bt*treatment[i] + bf*fungus[i];
    mu[i] = h0[i] * p[i];
  }
  h1 ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 3bdc2fe7-bf7c-4837-9de0-0dede22afa91
begin
	struct M6_7
		h0::Vector{Float64}
		h1::Vector{Float64}
		treatment::Vector{Float64}
		fungus::Vector{Float64}
	end

	function (m::M6_7)(θ)
		(; a, bt, bf, sigma) = θ
		lp = logpdf(LogNormal(0, 0.2), a) + logpdf(Normal(0, 0.5), bt) + logpdf(Normal(0, 0.5), bf) +
			logpdf(Exponential(1), sigma)
		for i in eachindex(m.h1)
			p = a + bt * m.treatment[i] + bf * m.fungus[i]
			lp += logpdf(Normal(m.h0[i] * p, sigma), m.h1[i])
		end
		lp
	end

	r6_7 = dhmc_sample(M6_7(df.h0, df.h1, df.treatment, df.fungus),
		as((a = asℝ₊, bt = asℝ, bf = asℝ, sigma = asℝ₊)); rng = Xoshiro(67))
	dhmc_summary(r6_7)
end

# ╔═╡ aaee2ce9-42db-44ee-996a-b7ca63cff7aa
begin
	post6_7_df = posterior_df(r6_7)
	ms6_7 = model_summary(post6_7_df, [:a, :bt, :bf, :sigma])
end

# ╔═╡ dbab43c8-55c9-4f08-a0b4-25d99dd31392
md" The treatment seems to have no effect: the model conditions on fungus, a consequence of the treatment."

# ╔═╡ 8bf7aeb7-2b49-47ac-9e46-f69944b93278
begin
	(s1, p1) = plot_model_coef(["m6.7" => post6_7_df], [:a, :bt, :bf, :sigma])
	p1
end

# ╔═╡ f78d94c5-2476-4a9f-a783-9ee77249ddc4
md" ## Julia code snippet 6.17"

# ╔═╡ 38c10391-aa00-4cdb-89ca-9876d66e4f01
md"""
The Stan model m6.8 of the CmdStan notebook, without the post-treatment variable fungus:

```stan
data {
  int <lower=1> N;
  vector[N] h0;
  vector[N] h1;
  vector[N] treatment;
}
parameters{
  real a;
  real bt;
  real<lower=0> sigma;
}
model {
  vector[N] mu;
  vector[N] p;
  a ~ lognormal(0, 0.2);
  bt ~ normal(0, 0.5);
  sigma ~ exponential(1);
  for ( i in 1:N ) {
    p[i] = a + bt*treatment[i];
    mu[i] = h0[i] * p[i];
  }
  h1 ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 099a9372-b195-4bd2-8254-978af3806329
begin
	struct M6_8
		h0::Vector{Float64}
		h1::Vector{Float64}
		treatment::Vector{Float64}
	end

	function (m::M6_8)(θ)
		(; a, bt, sigma) = θ
		lp = logpdf(LogNormal(0, 0.2), a) + logpdf(Normal(0, 0.5), bt) + logpdf(Exponential(1), sigma)
		for i in eachindex(m.h1)
			p = a + bt * m.treatment[i]
			lp += logpdf(Normal(m.h0[i] * p, sigma), m.h1[i])
		end
		lp
	end

	r6_8 = dhmc_sample(M6_8(df.h0, df.h1, df.treatment), as((a = asℝ₊, bt = asℝ, sigma = asℝ₊));
		rng = Xoshiro(68))
	dhmc_summary(r6_8)
end

# ╔═╡ 704c2ef4-6cf5-4eb2-8bd7-c85691a2fec9
begin
	post6_8_df = posterior_df(r6_8)
	ms6_8 = model_summary(post6_8_df, [:a, :bt, :sigma])
end

# ╔═╡ 6da82286-8866-4f0b-8502-3fbdf1e64a39
md" Without fungus in the model the treatment helps."

# ╔═╡ 78349553-6a80-4b63-b6d4-603141668e35
let
	begin
		(s1, p1) = plot_model_coef(["m6.7" => post6_7_df, "m6.8" => post6_8_df], [:a, :bt, :bf, :sigma])
		p1
	end
end

# ╔═╡ 92b29939-b685-4c9e-ac06-0ee33971919d
md" ## Julia code snippet 6.18"

# ╔═╡ 22946ce1-743f-4a40-b991-2d38b0d480eb
begin
	df_plants = copy(df)
	rename_dict = Dict(:treatment => :t, :fungus => :f)
	rename!(df_plants, rename_dict)
end

# ╔═╡ 8fd5a4ad-77ac-43fc-a5e4-1e530bafa62e
let
	g_dot_str = "DiGraph plant {h0 -> h1; f -> h1; t -> f;}"
	global dag_plants_1 = create_fci_dag("dag_plants", df_plants, g_dot_str)
	gvplot(dag_plants_1)
end

# ╔═╡ 62f60757-2463-4c62-903e-69a24659efa7
md" ## Julia code snippet 6.19"

# ╔═╡ 53755151-3605-44c6-a198-91ec8f353865
implied_independencies(DAG("dag{ H_0 -> H_1; F -> H_1; T -> F }"))

# ╔═╡ a1f96e6d-9689-44bc-b4f2-65544b31c21a
md" The same, one by one with `dsep()`:"

# ╔═╡ 6f505fa9-795c-4472-abdf-1222ad082399
dsep(dag_plants_1, :f, :h0)

# ╔═╡ a5ee30f3-7e34-445d-9caa-573c1797fc3a
dsep(dag_plants_1, :t, :h0)

# ╔═╡ 9e58145f-c241-4178-8e1e-b908cc76fe2d
dsep(dag_plants_1, :t, :h1)

# ╔═╡ ff267202-056d-4905-83e5-8886c6b83993
dsep(dag_plants_1, :t, :h1, [:f])

# ╔═╡ 893efbef-ed68-497a-8fc6-75a496be832f
md" ## Julia code snippet 6.20"

# ╔═╡ 0c4b8690-0ae2-432a-9e63-b8537267293d
let
	N = 1000
	global df2 = DataFrame(
	  :h0 => rand(Normal(10, 2), N),
	  :t => vcat(zeros(Int, Int(N/2)), ones(Int, Int(N/2)))
	);
	m = rand(Bernoulli(), N)
	df2.m = [x == true ? 1 : 0 for x in m]
	df2.f = [rand(Binomial(1, 0.5 - 0.4 * df2[i, :t] + 0.4 * df2[i, :m]), 1)[1] for i in 1:N]
	df2.h1 = [df2[i, :h0] + rand(Normal(5 - 3 * df2[i, :m]), 1)[1] for i in 1:N]
	describe(df2)
end

# ╔═╡ 636a0926-da17-4ea3-ad71-46de85f4eee7
let
	g_dot_str = "DiGraph plant_2 {h0 -> h1; t -> f;}"
	dag_plants_2 = create_fci_dag("dag_plants_2", df2, g_dot_str);
	gvplot(dag_plants_2; title_g="Observed model")
end

# ╔═╡ 8dab3c5f-8480-4102-8632-a5af58943f82
let
	g_dot_str = "DiGraph plant_2 {h0 -> h1; t -> f;}"
	dag_plants_2 = create_pcalg_gauss_dag("dag_plants_2", df2, g_dot_str);
	gvplot(dag_plants_2; title_g="Observed model")
end

# ╔═╡ f84a9289-1da8-485a-a592-bbf34d09b437
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 6e2a6166-a2cb-4b46-aa7f-d536517d80f1
stan6_6 = "
data {
	int <lower=1> N;
	vector[N] h0;
	vector[N] h1;
}
parameters{
	real<lower=0> p;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	p ~ lognormal(0, 0.25);
	sigma ~ exponential(1);
	mu = h0 * p;
	h1 ~ normal(mu, sigma);
}
";

# ╔═╡ 416a8e60-32bb-4501-8201-4993b1cf8b19
stan6_7 = "
data {
  int <lower=1> N;
  vector[N] h0;
  vector[N] h1;
  vector[N] treatment;
  vector[N] fungus;
}
parameters{
  real a;
  real bt;
  real bf;
  real<lower=0> sigma;
}
model {
  vector[N] mu;
  vector[N] p;
  a ~ lognormal(0, 0.2);
  bt ~ normal(0, 0.5);
  bf ~ normal(0, 0.5);
  sigma ~ exponential(1);
  for ( i in 1:N ) {
    p[i] = a + bt*treatment[i] + bf*fungus[i];
    mu[i] = h0[i] * p[i];
  }
  h1 ~ normal(mu, sigma);
}
";

# ╔═╡ 20136616-ae08-48de-b558-0b1e4c224373
stan6_8 = "
data {
  int <lower=1> N;
  vector[N] h0;
  vector[N] h1;
  vector[N] treatment;
}
parameters{
  real a;
  real bt;
  real<lower=0> sigma;
}
model {
  vector[N] mu;
  vector[N] p;
  a ~ lognormal(0, 0.2);
  bt ~ normal(0, 0.5);
  sigma ~ exponential(1);
  for ( i in 1:N ) {
    p[i] = a + bt*treatment[i];
    mu[i] = h0[i] * p[i];
  }
  h1 ~ normal(mu, sigma);
}
";

# ╔═╡ 47c027bc-8f92-4835-bd57-1b00a960785e
stan_models = let
	data = (N = nrow(df), h0 = df.h0, h1 = df.h1, treatment = df.treatment, fungus = df.fungus)
	[("m6.6", stan6_6, data, posterior_df(r6_6)),
	 ("m6.7", stan6_7, data, post6_7_df),
	 ("m6.8", stan6_8, data, post6_8_df)]
end;

# ╔═╡ 07078925-8927-4bc1-9e9c-4175ab28eb19
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 11729c19-18d4-43ca-bd1b-043df02bebe3
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 624c47e2-14c3-4a4a-aca3-4410f339eff3
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═d78172ed-2f55-4cc8-ae1e-90624d3af8cf
# ╠═fde6bfca-94a5-4689-8fed-a33b17416a84
# ╠═32d7dbb9-5e63-469d-9d7d-0e04dfb7cdaf
# ╟─dc195e6c-a888-468e-b439-ab0951734cd5
# ╟─0b96067a-0bd8-4991-9fa9-5e4ffc0356a5
# ╠═e28b82a2-c0ab-4f98-ae5b-e73292106adc
# ╟─bb336e11-4a64-4c3d-abcd-8574a853527c
# ╠═eff37885-854d-4247-b64e-c61683961101
# ╟─52590f06-180c-4d16-b366-af5b00bd5e1e
# ╠═0786e5dd-ae72-4495-8c67-c9e33ce7a2bf
# ╟─f6f70ee6-3afa-4923-9546-5327bdf13029
# ╟─6b29a6d4-6b30-4422-9e2f-55646c3eccb7
# ╠═133a27c1-504e-432b-81bf-d8be2baf0f34
# ╟─becfd910-4e08-4422-9930-05fe5ec401fd
# ╟─e4915f4b-86a9-4477-ba91-bd4220239909
# ╠═3bdc2fe7-bf7c-4837-9de0-0dede22afa91
# ╠═aaee2ce9-42db-44ee-996a-b7ca63cff7aa
# ╟─dbab43c8-55c9-4f08-a0b4-25d99dd31392
# ╠═8bf7aeb7-2b49-47ac-9e46-f69944b93278
# ╟─f78d94c5-2476-4a9f-a783-9ee77249ddc4
# ╟─38c10391-aa00-4cdb-89ca-9876d66e4f01
# ╠═099a9372-b195-4bd2-8254-978af3806329
# ╠═704c2ef4-6cf5-4eb2-8bd7-c85691a2fec9
# ╟─6da82286-8866-4f0b-8502-3fbdf1e64a39
# ╠═78349553-6a80-4b63-b6d4-603141668e35
# ╟─92b29939-b685-4c9e-ac06-0ee33971919d
# ╠═22946ce1-743f-4a40-b991-2d38b0d480eb
# ╠═8fd5a4ad-77ac-43fc-a5e4-1e530bafa62e
# ╟─62f60757-2463-4c62-903e-69a24659efa7
# ╠═53755151-3605-44c6-a198-91ec8f353865
# ╟─a1f96e6d-9689-44bc-b4f2-65544b31c21a
# ╠═6f505fa9-795c-4472-abdf-1222ad082399
# ╠═a5ee30f3-7e34-445d-9caa-573c1797fc3a
# ╠═9e58145f-c241-4178-8e1e-b908cc76fe2d
# ╠═ff267202-056d-4905-83e5-8886c6b83993
# ╟─893efbef-ed68-497a-8fc6-75a496be832f
# ╠═0c4b8690-0ae2-432a-9e63-b8537267293d
# ╠═636a0926-da17-4ea3-ad71-46de85f4eee7
# ╠═8dab3c5f-8480-4102-8632-a5af58943f82
# ╟─f84a9289-1da8-485a-a592-bbf34d09b437
# ╠═6e2a6166-a2cb-4b46-aa7f-d536517d80f1
# ╠═416a8e60-32bb-4501-8201-4993b1cf8b19
# ╠═20136616-ae08-48de-b558-0b1e4c224373
# ╠═47c027bc-8f92-4835-bd57-1b00a960785e
# ╠═07078925-8927-4bc1-9e9c-4175ab28eb19
# ╟─11729c19-18d4-43ca-bd1b-043df02bebe3
# ╠═624c47e2-14c3-4a4a-aca3-4410f339eff3
