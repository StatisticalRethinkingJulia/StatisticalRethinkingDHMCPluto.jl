### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 180d8bdd-b786-5757-812b-f38693b280ca
using Pkg

# ╔═╡ c92296eb-1873-503b-aaac-9470dbc70aa8
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ d976632c-0067-59b0-9976-545e64cdede8
begin
	using CairoMakie
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 39af97c3-ec1c-513e-8385-ed26728a6c9b
md" ## Chapter 9.4: Easy HMC: DynamicHMC"

# ╔═╡ 8231d031-944d-5e57-9bf6-0bc97bccb1b3
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 37%)")

# ╔═╡ 36cbb6f9-8212-5e95-b6c4-42f01e04528c
md" #### Julia code snippet 9.11"

# ╔═╡ 3aaae340-fa48-54b8-a955-7e1a5409c3f5
begin
	df = CSV.read(sr_datadir("rugged.csv"), DataFrame)
	dropmissing!(df, :rgdppc_2000)
	dropmissing!(df, :rugged)
	df.log_gdp = log.(df[:, :rgdppc_2000])
	df.log_gdp_s = df.log_gdp / mean(df.log_gdp)
	df.rugged_s = df.rugged / maximum(df.rugged)
	df.cid = [df.cont_africa[i] == 1 ? 1 : 2 for i in 1:size(df, 1)]
	r̄ = mean(df.rugged_s)
	describe(df[:, [:rgdppc_2000, :log_gdp, :log_gdp_s, :rugged, :rugged_s, :cid]])
end

# ╔═╡ 06bad10d-66b0-5efa-ba55-6d17e6519bed
md" #### Julia code snippet 9.13"

# ╔═╡ 4c2f4739-4e35-576c-a610-5a03b13c31d2
data = (N = size(df, 1), K = length(unique(df.cid)), 
		G = df.log_gdp_s, R = df.rugged_s, cid=df.cid);

# ╔═╡ d35c3209-16a1-5c7f-9b84-e8388ec67870
md" #### Julia code snippets 9.14 and 9.16 (m9.1, 4 chains)"

# ╔═╡ 68acf02b-673b-54c2-a6bf-99b445f42a0f
md"""
The Stan model `stan9_1` of the CmdStan notebook (`$(r̄)` is interpolated: the mean of `rugged_s`):

```stan
data {
	int N;
	int K;
	vector[N] G;
	vector[N] R;
	array[N] int cid;
}

parameters {
	vector[K] a;
	vector[K] b;
	real<lower=0> sigma;
}

transformed parameters {
	vector[N] mu;
	for (i in 1:N)
		mu[i] = a[cid[i]] + b[cid[i]] * (R[i] - $(r̄));
}

model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 3e036fbc-b009-5cd3-9570-e3bc3273c3ff
begin
	struct M9_1
		G::Vector{Float64}
		R::Vector{Float64}
		cid::Vector{Int}
		r_bar::Float64
	end

	function (m::M9_1)(θ)
		(; a, b, sigma) = θ
		lp = sum(logpdf.(Normal(1, 0.1), a)) + sum(logpdf.(Normal(0, 0.3), b)) +
			logpdf(Exponential(1), sigma)
		mu = a[m.cid] .+ b[m.cid] .* (m.R .- m.r_bar)
		lp + sum(logpdf.(Normal.(mu, sigma), m.G))
	end

	t9_1 = as((a = as(Vector, data.K), b = as(Vector, data.K), sigma = asℝ₊))
	m9_1 = M9_1(df.log_gdp_s, df.rugged_s, df.cid, r̄)
end;

# ╔═╡ 1be4680d-8d79-5438-9035-f64611bc17fa
begin
	r9_1 = dhmc_sample(m9_1, t9_1; rng = Xoshiro(91))
	post9_1_df = posterior_df(r9_1)
end;

# ╔═╡ b9820b66-6371-57a1-b6df-2f05b3af7a5e
md" #### Julia code snippet 9.12"

# ╔═╡ 2e1c252d-bd96-5a4a-a1bd-838a867ac3c5
md" The same model as m8.3, fitted with `dhmc_quap()`, for comparison with the samples of m9.1."

# ╔═╡ 1be72d5f-79bd-5eae-91dd-11e5ad024ca0
begin
	q8_3 = dhmc_quap(m9_1, t9_1; init = (a = [1.0, 1.0], b = [0.0, 0.0], sigma = 0.1))
	model_summary(posterior_df(q8_3; rng = Xoshiro(1)), [Symbol("a.1"), Symbol("a.2"), Symbol("b.1"), Symbol("b.2"), :sigma])
end

# ╔═╡ d2e7aa59-2769-572c-b1da-f3a2e5d3b241
md" #### Julia code snippets 9.15 and 9.18"

# ╔═╡ b1272fcb-4dc9-514c-aee3-0d1ab919646d
sdf = dhmc_summary(r9_1)

# ╔═╡ e9683e69-b869-5d5d-bc7c-5a59bc3702a1
tree_summary(r9_1)

# ╔═╡ e275338f-1330-5513-9b62-6a38837c79d1
md" #### Julia code snippet 9.17"

# ╔═╡ 34b0e875-3a51-53ec-9db1-16ac09b8c7eb
md" As `show(m9.1)` in R: for each chain the number of draws, the adapted step size and the run time in seconds (warmup included). DynamicHMC's warmup has several stages, see `default_warmup_stages()`."

# ╔═╡ 5b7af875-94d5-5970-921f-52449e2222f5
DataFrame(chain = eachindex(r9_1.chains),
	draws = [size(ch.posterior_matrix, 2) for ch in r9_1.chains],
	step_size = [ch.ϵ for ch in r9_1.chains],
	time = r9_1.elapsed)

# ╔═╡ e58a5822-5c63-5318-bdca-65d053e80f20
md" #### Julia code snippet 9.19"

# ╔═╡ 0ec83b58-e4fc-5852-b054-d39694fb1752
pairplot(post9_1_df[:, ["a.1", "a.2", "b.1", "b.2", "sigma"]])

# ╔═╡ 539afa03-2822-5da0-82fa-7fc6bdf8b2c4
md" #### Julia code snippet 9.20 (trace plots)"

# ╔═╡ 3bdd5ac5-83f7-5fcc-afe4-8373cf5aee08
plot_chains(post9_1_df, [Symbol("a.1"), Symbol("a.2")])

# ╔═╡ cabd350a-da5a-5b6d-af9a-3e661993aafd
md" #### Julia code snippet 9.21 (trace rank plot)"

# ╔═╡ 6cb046ad-5da7-5b31-9a77-d29c6ab09022
trankplot(post9_1_df, "a.1"; n_eff = round(Int, sdf[sdf.parameters .== "a.1", :ess][1]))

# ╔═╡ 8d29b599-805a-5036-9a9f-2ac9fc578ddd
plot_chains(post9_1_df, [Symbol("b.1"), Symbol("b.2")])

# ╔═╡ 3434c4ff-5936-5d4c-b4de-4a4a276c6107
plot_chains(post9_1_df, [:sigma])

# ╔═╡ 79c10316-f104-523e-ba0b-26ef7e700bea
md"""
#### The Stan model with CmdStan.jl, for comparison

m9.1 sampled with Stan against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ b20360e0-13e3-4e73-972d-a6e20f48284e
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ ee1527fe-e979-4443-86cf-132e0abbf56e
if compare_stan
	using CmdStan
end

# ╔═╡ 850ba711-5552-5866-8056-b3b0dfb667d0
stan9_1 = "
data {
	int N;
	int K;
	vector[N] G;
	vector[N] R;
	array[N] int cid;
}

parameters {
	vector[K] a;
	vector[K] b;
	real<lower=0> sigma;
}

transformed parameters {
	vector[N] mu;
	for (i in 1:N)
		mu[i] = a[cid[i]] + b[cid[i]] * (R[i] - $(r̄));
}

model {
	a ~ normal(1, 0.1);
	b ~ normal(0, 0.3);
	sigma ~ exponential(1);
	G ~ normal(mu, sigma);
}
";

# ╔═╡ 6f97bb1d-b632-5f06-8f0e-507bdb8903df
if compare_stan
	res9_1 = compare_with_stan("m9.1", stan9_1, data, post9_1_df)
end;

# ╔═╡ 0010b365-bfb9-5103-88b8-f182dfd9f399
if compare_stan
	stan_comparison = res9_1.comparison
end

# ╔═╡ 8f418b4c-5d32-522b-816c-b2ce09be45e5
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ d48eb4a5-0a34-5e29-84e7-24491692bc05
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ b53b60f4-fd3b-525a-b451-772f6f4721f9
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 41679a6c-8f04-56ab-b18e-5bf7378a517a
if compare_stan
	stan_timing = DataFrame([res9_1.timing])
end

# ╔═╡ Cell order:
# ╠═180d8bdd-b786-5757-812b-f38693b280ca
# ╠═c92296eb-1873-503b-aaac-9470dbc70aa8
# ╠═d976632c-0067-59b0-9976-545e64cdede8
# ╟─39af97c3-ec1c-513e-8385-ed26728a6c9b
# ╠═8231d031-944d-5e57-9bf6-0bc97bccb1b3
# ╟─36cbb6f9-8212-5e95-b6c4-42f01e04528c
# ╠═3aaae340-fa48-54b8-a955-7e1a5409c3f5
# ╟─06bad10d-66b0-5efa-ba55-6d17e6519bed
# ╠═4c2f4739-4e35-576c-a610-5a03b13c31d2
# ╟─d35c3209-16a1-5c7f-9b84-e8388ec67870
# ╟─68acf02b-673b-54c2-a6bf-99b445f42a0f
# ╠═3e036fbc-b009-5cd3-9570-e3bc3273c3ff
# ╠═1be4680d-8d79-5438-9035-f64611bc17fa
# ╟─b9820b66-6371-57a1-b6df-2f05b3af7a5e
# ╟─2e1c252d-bd96-5a4a-a1bd-838a867ac3c5
# ╠═1be72d5f-79bd-5eae-91dd-11e5ad024ca0
# ╟─d2e7aa59-2769-572c-b1da-f3a2e5d3b241
# ╠═b1272fcb-4dc9-514c-aee3-0d1ab919646d
# ╠═e9683e69-b869-5d5d-bc7c-5a59bc3702a1
# ╟─e275338f-1330-5513-9b62-6a38837c79d1
# ╟─34b0e875-3a51-53ec-9db1-16ac09b8c7eb
# ╠═5b7af875-94d5-5970-921f-52449e2222f5
# ╟─e58a5822-5c63-5318-bdca-65d053e80f20
# ╠═0ec83b58-e4fc-5852-b054-d39694fb1752
# ╟─539afa03-2822-5da0-82fa-7fc6bdf8b2c4
# ╠═3bdd5ac5-83f7-5fcc-afe4-8373cf5aee08
# ╟─cabd350a-da5a-5b6d-af9a-3e661993aafd
# ╠═6cb046ad-5da7-5b31-9a77-d29c6ab09022
# ╠═8d29b599-805a-5036-9a9f-2ac9fc578ddd
# ╠═3434c4ff-5936-5d4c-b4de-4a4a276c6107
# ╟─79c10316-f104-523e-ba0b-26ef7e700bea
# ╠═b20360e0-13e3-4e73-972d-a6e20f48284e
# ╠═ee1527fe-e979-4443-86cf-132e0abbf56e
# ╠═850ba711-5552-5866-8056-b3b0dfb667d0
# ╠═6f97bb1d-b632-5f06-8f0e-507bdb8903df
# ╠═0010b365-bfb9-5103-88b8-f182dfd9f399
# ╟─8f418b4c-5d32-522b-816c-b2ce09be45e5
# ╠═d48eb4a5-0a34-5e29-84e7-24491692bc05
# ╟─b53b60f4-fd3b-525a-b451-772f6f4721f9
# ╠═41679a6c-8f04-56ab-b18e-5bf7378a517a
