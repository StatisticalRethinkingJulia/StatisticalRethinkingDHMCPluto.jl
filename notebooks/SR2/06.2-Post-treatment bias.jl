### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 298cd18e-d888-5d0c-b075-7aa12b32bf16
using Pkg

# ╔═╡ 89133a31-8734-5dc0-a2fb-7f5a0d9ad461
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 91158284-b2e3-55ef-a39e-c4387e73b0de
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
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 748b9025-5f45-5b99-8a18-63bc5bd452be
md" ## 6.2 Post-treatment bias (DynamicHMC)."

# ╔═╡ 8ba9ba6d-bdd7-5d8a-9e57-3f4a5d69de07
md" ##### Set page layout for notebook."

# ╔═╡ d3bbb39b-98c6-5897-8324-1f39b6b34edd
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

# ╔═╡ d37f9f28-0a27-56f2-8a04-83cffe30e17e
md" ## Julia code snippet 6.13"

# ╔═╡ 9d7ee7f8-a7c4-50b0-8211-bac798b9a4fb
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

# ╔═╡ 0d48154d-45cd-5fda-ae5a-aedba066aa1d
md" ## Julia code snippet 6.14"

# ╔═╡ d35e161d-36ee-56f2-b747-874b76423bab
let
	sim_p = rand(LogNormal(0, 0.25), 10000)
	describe(DataFrame(sim_p = sim_p))
end

# ╔═╡ c41f7bfd-90c4-5291-b246-10582a8d7312
md" ## Julia code snippet 6.15"

# ╔═╡ 2752de8a-c24b-56f1-aa04-869a1104f343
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

# ╔═╡ f909d079-4f02-5eb2-b325-ffcc5b48207e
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

# ╔═╡ cbcb8351-ebd5-5580-bfd1-fe8ebbf95f5a
md" ## Julia code snippet 6.16"

# ╔═╡ dce1538d-6076-5146-974b-a20f23d81e18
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

# ╔═╡ 24c626b0-9f2f-5bad-9fab-732003bbcb60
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

# ╔═╡ 80fbebcc-8145-5a66-bcb7-72f4ff2e892f
begin
	post6_7_df = posterior_df(r6_7)
	ms6_7 = model_summary(post6_7_df, [:a, :bt, :bf, :sigma])
end

# ╔═╡ 60e80a0d-ea08-5696-859e-7e28035d4482
md" The treatment seems to have no effect: the model conditions on fungus, a consequence of the treatment."

# ╔═╡ e222f019-ca3e-5302-89fd-bed14185de7e
begin
	(s1, p1) = plot_model_coef(["m6.7" => post6_7_df], [:a, :bt, :bf, :sigma])
	p1
end

# ╔═╡ df932ec3-3b0b-5210-afff-d1a645b82ec1
md" ## Julia code snippet 6.17"

# ╔═╡ 18f453bd-238b-5a24-9ee8-3a700ce093aa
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

# ╔═╡ 7fbbcbe7-c91a-5fd4-9083-f84bca257605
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

# ╔═╡ 1c4e63ba-32d6-5bdc-acec-b70cfc8a4d9a
begin
	post6_8_df = posterior_df(r6_8)
	ms6_8 = model_summary(post6_8_df, [:a, :bt, :sigma])
end

# ╔═╡ 6d9690e8-340a-5d52-ae73-5cc4bead940d
md" Without fungus in the model the treatment helps."

# ╔═╡ d1bd0fbb-247f-5fd4-9b5a-53627c29ba54
let
	begin
		(s1, p1) = plot_model_coef(["m6.7" => post6_7_df, "m6.8" => post6_8_df], [:a, :bt, :bf, :sigma])
		p1
	end
end

# ╔═╡ f01fba8f-4cb7-5546-8965-ae0dc4e157c0
md" ## Julia code snippet 6.18"

# ╔═╡ 87257ce0-e48b-5229-b2af-b837fa4e300d
begin
	df_plants = copy(df)
	rename_dict = Dict(:treatment => :t, :fungus => :f)
	rename!(df_plants, rename_dict)
end

# ╔═╡ 00514582-a8d7-5a38-8f36-e0622e4cf61f
let
	g_dot_str = "DiGraph plant {h0 -> h1; f -> h1; t -> f;}"
	global dag_plants_1 = create_fci_dag("dag_plants", df_plants, g_dot_str)
	gvplot(dag_plants_1)
end

# ╔═╡ 0a5a0cf0-ace2-5303-a95b-7a8a05dbc89f
md" ## Julia code snippet 6.19"

# ╔═╡ 95614fb2-9de4-5042-a687-d50b775f33d5
implied_independencies(DAG("dag{ H_0 -> H_1; F -> H_1; T -> F }"))

# ╔═╡ a1bf6ff8-7f5d-5cc4-bfa6-c277b4ab34aa
md" The same, one by one with `dsep()`:"

# ╔═╡ 4ceb0c70-9264-55d1-8f97-2a58aa72c653
dsep(dag_plants_1, :f, :h0)

# ╔═╡ 7cedf2f0-4cf6-5571-b9bb-20db46644cae
dsep(dag_plants_1, :t, :h0)

# ╔═╡ 0a53a170-fef2-5867-89d8-c755ab35d690
dsep(dag_plants_1, :t, :h1)

# ╔═╡ 9584e309-ce5a-5892-a5c5-7c980c563906
dsep(dag_plants_1, :t, :h1, [:f])

# ╔═╡ b4675df8-3953-50d7-8ee9-51cbb4379ab1
md" ## Julia code snippet 6.20"

# ╔═╡ 61d0477a-6dc9-5d4a-ac5b-927df7d553c7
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

# ╔═╡ f3f99435-2996-5236-b5e2-be07a8a37108
let
	g_dot_str = "DiGraph plant_2 {h0 -> h1; t -> f;}"
	dag_plants_2 = create_fci_dag("dag_plants_2", df2, g_dot_str);
	gvplot(dag_plants_2; title_g="Observed model")
end

# ╔═╡ e2f748f5-eecc-5bf8-bcde-b345d0fc3101
let
	g_dot_str = "DiGraph plant_2 {h0 -> h1; t -> f;}"
	dag_plants_2 = create_pcalg_gauss_dag("dag_plants_2", df2, g_dot_str);
	gvplot(dag_plants_2; title_g="Observed model")
end

# ╔═╡ 9be5f1f9-490b-592c-98cb-40b6191839fd
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 416b4262-0dc6-4995-a277-dbc2e6458a10
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 040c666c-5cf9-4ee0-8609-ac0bfdf6d441
if compare_stan
	using CmdStan
end

# ╔═╡ 60353cf9-19be-512a-8a72-0ce873b8cfc8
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

# ╔═╡ e094fb0b-44e9-548f-bce4-57bfd629c0eb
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

# ╔═╡ b91acea6-2b2c-58ae-b81f-7d24b4e8a9cf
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

# ╔═╡ b318475a-ed42-5fe9-bd51-b327950cd9c3
if compare_stan
	stan_models = let
		data = (N = nrow(df), h0 = df.h0, h1 = df.h1, treatment = df.treatment, fungus = df.fungus)
		[("m6.6", stan6_6, data, posterior_df(r6_6)),
		 ("m6.7", stan6_7, data, post6_7_df),
		 ("m6.8", stan6_8, data, post6_8_df)]
	end
end;

# ╔═╡ 4a071d82-43b0-5cc4-9e6d-5008ab167c52
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ 7aee205a-addb-5d83-8227-2df1a40a519f
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ f68fab65-0fdf-52e8-bd24-5f0683a31ec9
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ fefd4fce-a486-5f6e-960b-221a8a74a63e
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ e3ec5608-3951-52b0-833b-7d6d2d90082f
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 8df3ef0d-5fce-50d9-9940-6ad12fa52e09
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═298cd18e-d888-5d0c-b075-7aa12b32bf16
# ╠═89133a31-8734-5dc0-a2fb-7f5a0d9ad461
# ╠═91158284-b2e3-55ef-a39e-c4387e73b0de
# ╟─748b9025-5f45-5b99-8a18-63bc5bd452be
# ╟─8ba9ba6d-bdd7-5d8a-9e57-3f4a5d69de07
# ╠═d3bbb39b-98c6-5897-8324-1f39b6b34edd
# ╟─d37f9f28-0a27-56f2-8a04-83cffe30e17e
# ╠═9d7ee7f8-a7c4-50b0-8211-bac798b9a4fb
# ╟─0d48154d-45cd-5fda-ae5a-aedba066aa1d
# ╠═d35e161d-36ee-56f2-b747-874b76423bab
# ╟─c41f7bfd-90c4-5291-b246-10582a8d7312
# ╟─2752de8a-c24b-56f1-aa04-869a1104f343
# ╠═f909d079-4f02-5eb2-b325-ffcc5b48207e
# ╟─cbcb8351-ebd5-5580-bfd1-fe8ebbf95f5a
# ╟─dce1538d-6076-5146-974b-a20f23d81e18
# ╠═24c626b0-9f2f-5bad-9fab-732003bbcb60
# ╠═80fbebcc-8145-5a66-bcb7-72f4ff2e892f
# ╟─60e80a0d-ea08-5696-859e-7e28035d4482
# ╠═e222f019-ca3e-5302-89fd-bed14185de7e
# ╟─df932ec3-3b0b-5210-afff-d1a645b82ec1
# ╟─18f453bd-238b-5a24-9ee8-3a700ce093aa
# ╠═7fbbcbe7-c91a-5fd4-9083-f84bca257605
# ╠═1c4e63ba-32d6-5bdc-acec-b70cfc8a4d9a
# ╟─6d9690e8-340a-5d52-ae73-5cc4bead940d
# ╠═d1bd0fbb-247f-5fd4-9b5a-53627c29ba54
# ╟─f01fba8f-4cb7-5546-8965-ae0dc4e157c0
# ╠═87257ce0-e48b-5229-b2af-b837fa4e300d
# ╠═00514582-a8d7-5a38-8f36-e0622e4cf61f
# ╟─0a5a0cf0-ace2-5303-a95b-7a8a05dbc89f
# ╠═95614fb2-9de4-5042-a687-d50b775f33d5
# ╟─a1bf6ff8-7f5d-5cc4-bfa6-c277b4ab34aa
# ╠═4ceb0c70-9264-55d1-8f97-2a58aa72c653
# ╠═7cedf2f0-4cf6-5571-b9bb-20db46644cae
# ╠═0a53a170-fef2-5867-89d8-c755ab35d690
# ╠═9584e309-ce5a-5892-a5c5-7c980c563906
# ╟─b4675df8-3953-50d7-8ee9-51cbb4379ab1
# ╠═61d0477a-6dc9-5d4a-ac5b-927df7d553c7
# ╠═f3f99435-2996-5236-b5e2-be07a8a37108
# ╠═e2f748f5-eecc-5bf8-bcde-b345d0fc3101
# ╟─9be5f1f9-490b-592c-98cb-40b6191839fd
# ╠═416b4262-0dc6-4995-a277-dbc2e6458a10
# ╠═040c666c-5cf9-4ee0-8609-ac0bfdf6d441
# ╠═60353cf9-19be-512a-8a72-0ce873b8cfc8
# ╠═e094fb0b-44e9-548f-bce4-57bfd629c0eb
# ╠═b91acea6-2b2c-58ae-b81f-7d24b4e8a9cf
# ╠═b318475a-ed42-5fe9-bd51-b327950cd9c3
# ╠═4a071d82-43b0-5cc4-9e6d-5008ab167c52
# ╠═7aee205a-addb-5d83-8227-2df1a40a519f
# ╟─f68fab65-0fdf-52e8-bd24-5f0683a31ec9
# ╠═fefd4fce-a486-5f6e-960b-221a8a74a63e
# ╟─e3ec5608-3951-52b0-833b-7d6d2d90082f
# ╠═8df3ef0d-5fce-50d9-9940-6ad12fa52e09
