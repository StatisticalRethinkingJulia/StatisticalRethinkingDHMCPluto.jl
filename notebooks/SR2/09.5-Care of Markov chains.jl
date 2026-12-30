### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 21e292e6-3acf-58d9-a3cd-64200ad3c3cf
using Pkg

# ╔═╡ ee283548-833d-5f17-9bb1-e6b99e3726a6
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ a3d89ee7-d27d-58d7-9fb4-38fd9ca19be4
begin
	using CairoMakie
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 6726267e-3dcb-5d78-9a26-54750a89c357
md" ### 09.5-Care and feeding of Markov chains (DynamicHMC)."

# ╔═╡ d228396d-5f44-5d0e-9d6d-46c02824b52a
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 37%)")

# ╔═╡ 09e3eb3f-32b0-5a22-8578-cdcc528757b4
md" #### Julia code snippets 9.22 - 9.23"

# ╔═╡ 88a1cd89-8405-5c92-b57d-9cf808312e8e
md"""
m9.2 and m9.3 differ only in their priors, which are fields of the DynamicHMC model. Stan's `exponential(0.0001)` (a rate) is `Exponential(10_000)` (a scale) in Distributions.jl.

The Stan model `stan9_2` of the CmdStan notebook:

```stan
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(0, 1000);
	sigma ~ exponential(0.0001);
	mu = alpha;
	y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 836efd3c-9257-51a1-af58-ed2d7f61df59
begin
	struct M9_2{A, S}
		y::Vector{Float64}
		alpha_prior::A
		sigma_prior::S
	end

	(m::M9_2)(θ) = logpdf(m.alpha_prior, θ.alpha) + logpdf(m.sigma_prior, θ.sigma) +
		sum(logpdf.(Normal(θ.alpha, θ.sigma), m.y))

	t9_2 = as((alpha = asℝ, sigma = asℝ₊))
	m9_2 = M9_2([-1.0, 1.0], Normal(0, 1000), Exponential(10_000))
end;

# ╔═╡ 1d3dda5d-ebe6-5439-8b28-4788de3f1b8b
begin
	data = (n=2, y=[-1, 1])
	r9_2 = dhmc_sample(m9_2, t9_2; rng = Xoshiro(123))
	sdf = dhmc_summary(r9_2)
	post9_2_df = posterior_df(r9_2)
	tree_summary(r9_2)
end

# ╔═╡ 9d63aa76-df43-5ff5-94f5-56fd22887d70
describe(post9_2_df[:, [:alpha, :sigma]])

# ╔═╡ 1b64a784-e956-584f-9a6b-fc18b773d8d8
sdf

# ╔═╡ 188d8b5a-b893-5a5c-b2ed-8e9be8a9339a
plot_chains(post9_2_df, [:alpha])

# ╔═╡ 599a4450-7830-5a6d-860a-eb59ed670606
trankplot(post9_2_df, "alpha"; n_eff = round(Int, sdf[sdf.parameters .== "alpha", :ess][1]))

# ╔═╡ 3faf24a5-5a8d-5279-a870-d5d9a02bc8b9
md" #### Julia code snippet 9.24"

# ╔═╡ 97131568-378e-57c4-b6a2-af2b4559dc51
md"""
The Stan model `stan9_3` of the CmdStan notebook:

```stan
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(1, 10);
	sigma ~ exponential(1);
	mu = alpha;
	y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ b961f5bd-49c4-556b-93b2-067356b25536
m9_3 = M9_2([-1.0, 1.0], Normal(1, 10), Exponential(1));

# ╔═╡ bdb594a1-9866-51ba-a29a-1e2268588978
begin
	r9_3 = dhmc_sample(m9_3, t9_2; rng = Xoshiro(123))
	sdf9_3 = dhmc_summary(r9_3)
	post9_3_df = posterior_df(r9_3)
	tree_summary(r9_3)
end

# ╔═╡ 384033a7-bfd9-5789-a031-76f9efe09928
sdf9_3

# ╔═╡ 942ab3db-25ec-530e-a2e2-1c3dcf239569
describe(post9_3_df[:, [:alpha, :sigma]])

# ╔═╡ 6da42e80-f775-527c-affd-385f8cb50be7
plot_chains(post9_3_df, [:alpha, :sigma])

# ╔═╡ 3024c618-f847-5ebe-9a3a-38e9beaadea6
trankplot(post9_3_df, "alpha"; n_eff = round(Int, sdf9_3[sdf9_3.parameters .== "alpha", :ess][1]))

# ╔═╡ abcd23f9-b749-5432-b889-a2111e5d2f4e
md" #### Julia code snippets 9.25 - 9.26"

# ╔═╡ 3b32ee1a-718e-571d-9787-6fc88ff520f4
md"""
m9.4 and m9.5 differ only in the width of the priors of `alpha` and `beta`.

The Stan model `stan9_4` of the CmdStan notebook:

```stan
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real beta;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(0, 1000);
	beta ~ normal(0, 1000);
	sigma ~ exponential(1);
	mu = alpha + beta;
	y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 493bd986-fb28-5efe-aeef-6988336ddbbf
begin
	struct M9_4
		y::Vector{Float64}
		sd::Float64       # prior width of alpha and beta
	end

	(m::M9_4)(θ) = logpdf(Normal(0, m.sd), θ.alpha) + logpdf(Normal(0, m.sd), θ.beta) +
		logpdf(Exponential(1), θ.sigma) + sum(logpdf.(Normal(θ.alpha + θ.beta, θ.sigma), m.y))

	t9_4 = as((alpha = asℝ, beta = asℝ, sigma = asℝ₊))
end;

# ╔═╡ b15acf2e-5cdf-55ce-9a04-173d5f047d24
begin
	# The data of R's 9.25 (set.seed(41)). In Julia: y = rand(Normal(0, 1), 100)
	data9_4s = (n = 100, y = [
		-0.7944, 0.1973, 1.0017, 1.2888, 0.9058, 0.4937, 0.5993, -1.5796, 1.0006, 2.1880,
		-1.2093, -0.5873, 1.0561, -0.3166, -0.0545, 0.3298, 0.6631, 0.8783, 0.2029, 2.2744,
		-0.8993, 2.1395, -1.1660, -0.0471, 0.4159, 1.7201, -0.7844, -1.3039, -0.4520, -1.7740,
		-0.0502, -1.0375, 0.6222, 0.1272, -1.7409, -0.5732, 0.9119, 1.2344, 0.6612, -0.8611,
		-0.5330, 0.3208, -0.0045, 1.5982, 1.3274, -0.1192, 0.0816, -0.0198, -0.8252, 0.7017,
		-0.1961, -0.1578, 0.2235, 0.3050, 1.3689, -1.3885, -1.6444, 1.4261, 0.0966, 0.3123,
		0.8818, 0.8989, 1.5031, 0.5051, -0.3410, 1.3732, 0.8188, 1.4257, 2.1958, -0.8957,
		-1.6902, -0.4674, -0.3599, 0.7462, 0.1687, 1.6502, 0.0335, -1.0325, -0.6324, 0.5781,
		1.8417, -0.0580, -0.2571, -2.1667, 0.1099, 1.3147, -0.8927, -1.0437, -0.5419, -0.3307,
		1.6720, -1.0527, 0.0808, 0.7032, 1.5114, 0.0008, 1.4315, -1.1117, 0.5684, 1.3377
	])
	m9_4 = M9_4(data9_4s.y, 1000)
	r9_4 = dhmc_sample(m9_4, t9_4; rng = Xoshiro(94))
	sdf9_4 = dhmc_summary(r9_4)
	post9_4_df = posterior_df(r9_4)
	tree_summary(r9_4)
end

# ╔═╡ 9709b35d-fa75-5b88-b560-1a9d57fdbf80
sdf9_4

# ╔═╡ 4354721b-87c6-5dae-a687-a6a07ec2b469
describe(post9_4_df[:, [:alpha, :beta, :sigma]])

# ╔═╡ a3e50f89-bd2f-5656-a6a5-9c0b80c1087a
plot_chains(post9_4_df, [:alpha, :beta, :sigma])

# ╔═╡ b0dd6af1-93b3-5af0-9d8c-aed13b02f114
trankplot(post9_4_df, "alpha"; n_eff = round(Int, sdf9_4[sdf9_4.parameters .== "alpha", :ess][1]))

# ╔═╡ ab0b0cfd-7684-5930-8a28-d258b62e336e
trankplot(post9_4_df, "beta"; n_eff = round(Int, sdf9_4[sdf9_4.parameters .== "beta", :ess][1]))

# ╔═╡ 3b1bf7b9-52ed-5ef8-b2a7-06b10f0ec507
md" #### Julia code snippet 9.27"

# ╔═╡ 2edbd4ed-6d46-5d0e-82cf-90265a26191d
md"""
The Stan model `stan9_5` of the CmdStan notebook:

```stan
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real beta;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(0, 10);
	beta ~ normal(0, 10);
	sigma ~ exponential(1);
	mu = alpha + beta;
	y ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 56adb908-a597-5a9d-a323-2e0060322a13
m9_5 = M9_4(data9_4s.y, 10);

# ╔═╡ 205ba824-ec46-5c05-816c-6a71cd3697b1
begin
	r9_5 = dhmc_sample(m9_5, t9_4; rng = Xoshiro(95))
	sdf9_5 = dhmc_summary(r9_5)
	post9_5_df = posterior_df(r9_5)
	tree_summary(r9_5)
end

# ╔═╡ 23b404b3-60d9-57f2-91eb-cfa85f267f58
sdf9_5

# ╔═╡ 0c3df676-a0ee-580a-b5c1-817c8e089e63
describe(post9_5_df[:, [:alpha, :beta, :sigma]])

# ╔═╡ 854d3922-1ce6-51d1-8ef3-03b3d4ead6fb
plot_chains(post9_5_df, [:alpha, :beta, :sigma])

# ╔═╡ b06fa10c-c10a-5efc-96c8-8750807c967d
trankplot(post9_5_df, "alpha"; n_eff = round(Int, sdf9_5[sdf9_5.parameters .== "alpha", :ess][1]))

# ╔═╡ fa3c6bd0-2f51-5b1e-ba87-d2a2293644e7
md" #### Julia code snippet 9.28"

# ╔═╡ f3220dc0-7d12-5084-9e70-ec099ed1a332
md" A Cauchy distribution has no mean: its tails are so thick that the chain for `b` makes an occasional huge jump."

# ╔═╡ 82634635-9b5c-51ef-9443-533402aa8910
md"""
The Stan model `stan9_cauchy` of the CmdStan notebook:

```stan
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1);
	b ~ cauchy(0, 1);
}
```
"""

# ╔═╡ 43d46d2b-b4ba-5a2f-8716-70ea28ac065b
begin
	# No data: the log density of the parameters only
	m9_cauchy(θ) = logpdf(Normal(0, 1), θ.a) + logpdf(Cauchy(0, 1), θ.b)
	t9_cauchy = as((a = asℝ, b = asℝ))
end;

# ╔═╡ 7dba37fc-5651-5ca1-a7f6-91d5ea933360
begin
	r9_cauchy = dhmc_sample(m9_cauchy, t9_cauchy; nchains = 1, rng = Xoshiro(1))
	post9_cauchy_df = posterior_df(r9_cauchy)
	describe(post9_cauchy_df[:, [:a, :b]])
end

# ╔═╡ 79606ff9-02ce-5dc0-81cd-a21235c31140
plot_chains(post9_cauchy_df, [:a, :b]; no_of_chains = 1)

# ╔═╡ 2830c978-6b3c-59d0-b7ef-46771d9d0273
md" #### Julia code snippets 9.29 - 9.30"

# ╔═╡ 7dc70ae7-c1f2-5f36-9b04-a04221d852a8
md" The leg length data of chapter 6 (R's data of snippet 6.2). With both legs in the model, `bl` and `br` are only identified through their sum. In m5.8s2 `br` must be positive: cutting off the negative values of `br` also cuts off the large positive values of `bl`, because only their sum is identified."

# ╔═╡ 445d3736-d2b7-599f-a81a-57635b918731
begin
	# The legs of R's 6.2 (set.seed(909)), as in 06.1. In Julia:
	#   height = rand(Normal(10, 2), N)
	#   leg_prop = rand(Uniform(0.4, 0.5), N)
	#   leg_left = leg_prop .* height .+ rand(Normal(0, 0.02), N)
	#   leg_right = leg_prop .* height .+ rand(Normal(0, 0.02), N)
	legs = DataFrame(
		height = [
			5.9314, 6.5130, 9.3466, 9.2330, 10.3571, 10.0889, 13.0530, 7.4984, 13.8109, 7.3291,
			12.6193, 12.6839, 12.0661, 10.0580, 12.4272, 16.4488, 9.9373, 10.5750, 12.3254, 9.5554,
			11.3322, 10.6200, 12.0111, 14.9009, 11.4281, 7.0311, 6.6717, 9.6285, 9.2659, 12.3972,
			12.3226, 11.8763, 11.0426, 9.2102, 9.7626, 9.6968, 9.5879, 8.5715, 7.6498, 7.9887,
			8.8640, 9.1135, 10.3586, 9.6793, 11.2501, 8.3595, 5.2620, 12.2680, 11.0090, 10.8073,
			8.6965, 9.7610, 11.8164, 9.3016, 11.4444, 10.2288, 8.2720, 6.9790, 9.6217, 9.3308,
			8.2188, 10.2545, 9.0386, 9.7096, 9.2949, 15.9634, 11.3507, 4.5749, 10.8662, 12.9151,
			11.7985, 11.4393, 7.1631, 7.8343, 9.8996, 8.5938, 11.4705, 7.9287, 8.8618, 13.0615,
			10.1090, 8.8756, 9.1265, 8.9475, 8.9409, 9.4044, 11.1337, 8.9073, 9.3540, 12.3099,
			8.8653, 12.1254, 7.9350, 12.2248, 8.6494, 8.4049, 11.6589, 11.8639, 7.5047, 7.6179
		],
		leg_left = [
			2.6794, 2.6764, 3.9272, 3.9642, 4.4276, 4.9566, 5.4042, 3.5394, 6.3003, 3.2309,
			5.1276, 5.3596, 5.7411, 4.3292, 5.9110, 7.1533, 4.6818, 4.2340, 5.5631, 4.4070,
			4.6114, 4.4630, 5.7848, 6.7927, 5.4999, 3.3519, 2.7262, 4.6134, 4.2389, 6.0552,
			6.1240, 4.7388, 5.2097, 3.7800, 4.5099, 4.7704, 4.3984, 3.4732, 3.4057, 3.4715,
			4.3287, 4.1707, 4.5685, 4.6876, 5.4292, 3.8902, 2.3868, 5.8935, 4.7489, 5.2571,
			3.6500, 3.9021, 5.6453, 4.0293, 4.8125, 5.0590, 3.3313, 3.3701, 4.5076, 3.7569,
			3.6769, 4.2330, 4.0213, 4.5663, 4.3649, 7.6149, 5.1165, 2.1389, 4.7159, 5.5384,
			5.7450, 5.5426, 3.2862, 3.3687, 4.8548, 4.0920, 5.0077, 3.6537, 4.3313, 6.1786,
			4.3993, 4.1362, 3.7110, 4.0133, 4.0039, 4.5967, 5.4507, 4.3793, 4.6821, 5.0502,
			4.2811, 5.1548, 3.5500, 5.2404, 3.7301, 3.7680, 5.4390, 5.6353, 3.0368, 3.2716
		],
		leg_right = [
			2.7093, 2.6800, 3.9849, 3.9934, 4.4188, 4.9719, 5.3992, 3.5792, 6.2982, 3.2741,
			5.1321, 5.3663, 5.7482, 4.3231, 5.9218, 7.1455, 4.6988, 4.2632, 5.5308, 4.3871,
			4.6381, 4.4589, 5.7974, 6.7692, 5.5097, 3.2985, 2.7310, 4.6125, 4.2552, 6.0290,
			6.1642, 4.7102, 5.1530, 3.7444, 4.5072, 4.7542, 4.3883, 3.4611, 3.3835, 3.4762,
			4.3321, 4.1958, 4.5343, 4.6871, 5.4237, 3.8946, 2.3890, 5.8820, 4.7636, 5.2533,
			3.6539, 3.9074, 5.6544, 4.0114, 4.8174, 5.0581, 3.3681, 3.4040, 4.4965, 3.7606,
			3.6799, 4.2183, 4.0198, 4.5418, 4.4069, 7.6350, 5.1461, 2.1113, 4.7160, 5.5331,
			5.7385, 5.5528, 3.2819, 3.4354, 4.8419, 4.0502, 4.9733, 3.6411, 4.3281, 6.1854,
			4.3967, 4.1436, 3.6814, 4.0162, 4.0085, 4.5784, 5.4405, 4.3401, 4.6650, 5.0639,
			4.2944, 5.1709, 3.5680, 5.2624, 3.7679, 3.7926, 5.4002, 5.6413, 3.0196, 3.2464
		])
	data_legs = (N = nrow(legs), height = legs.height, leg_left = legs.leg_left, leg_right = legs.leg_right)
end;

# ╔═╡ 2b74a8a7-a514-56da-b497-09503ae5b159
md"""
In DynamicHMC m5.8s and m5.8s2 are the same model, with different transformations: `br = asℝ₊` constrains `br` to be positive. (Stan drops the normalising constant of the truncated prior of `br`; so does the DynamicHMC model.)

The Stan model `stan5_8s` of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] height;
	vector[N] leg_left;
	vector[N] leg_right;
}
parameters {
	real a;
	real bl;
	real br;
	real<lower=0> sigma;
}
model {
	a ~ normal(10, 100);
	bl ~ normal(2, 10);
	br ~ normal(2, 10);
	sigma ~ exponential(1);
	height ~ normal(a + bl * leg_left + br * leg_right, sigma);
}
```
"""

# ╔═╡ cbe6113f-3743-5605-8c31-56fd001704fa
md"""
m5.8s2 is the same Stan model with `real<lower=0> br;`.
"""

# ╔═╡ 8d505a4b-e4cf-5ffe-95d5-c827020096e0
begin
	struct M5_8
		height::Vector{Float64}
		leg_left::Vector{Float64}
		leg_right::Vector{Float64}
	end

	(m::M5_8)(θ) = logpdf(Normal(10, 100), θ.a) + logpdf(Normal(2, 10), θ.bl) +
		logpdf(Normal(2, 10), θ.br) + logpdf(Exponential(1), θ.sigma) +
		sum(logpdf.(Normal.(θ.a .+ θ.bl .* m.leg_left .+ θ.br .* m.leg_right, θ.sigma), m.height))

	m5_8 = M5_8(legs.height, legs.leg_left, legs.leg_right)
	t5_8 = as((a = asℝ, bl = asℝ, br = asℝ, sigma = asℝ₊))
	t5_8s2 = as((a = asℝ, bl = asℝ, br = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ f0444607-9bc6-5916-ac6c-1caf1fb9c677
begin
	init_legs = (a = 10.0, bl = 0.0, br = 0.1, sigma = 1.0)
	r5_8 = dhmc_sample(m5_8, t5_8; init = init_legs, rng = Xoshiro(58))
	r5_8s2 = dhmc_sample(m5_8, t5_8s2; init = init_legs, rng = Xoshiro(582))
	post5_8_df = posterior_df(r5_8)
	post5_8s2_df = posterior_df(r5_8s2)
	[model_summary(post5_8_df, [:a, :bl, :br, :sigma]), model_summary(post5_8s2_df, [:a, :bl, :br, :sigma])]
end

# ╔═╡ b9592329-4803-5ee6-8221-df915ce3374e
let
	f = Figure(; size = default_figure_resolution)
	for (i, par) in enumerate([:bl, :br])
		ax = Axis(f[1, i]; title = String(par), xlabel = "value", ylabel = "density")
		density!(ax, post5_8_df[:, par]; color = (:darkblue, 0.4), label = "m5.8")
		density!(ax, post5_8s2_df[:, par]; color = (:darkred, 0.4), label = "m5.8s2 (br > 0)")
		i == 1 && axislegend(ax)
	end
	f
end

# ╔═╡ 694aa816-a66f-5afa-b63a-ac1d7cdc6dd1
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 4b671d96-f4d2-40dd-92ed-5564dcbd5d9e
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 2a89e187-0f09-448b-80e6-e1a9eefc542d
if compare_stan
	using CmdStan
end

# ╔═╡ 75760a2f-4ec1-5210-8f0f-7d3f3fdae789
stan9_2 = "
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(0, 1000);
	sigma ~ exponential(0.0001);
	mu = alpha;
	y ~ normal(mu, sigma);
}";

# ╔═╡ 4dea728a-8cbe-5dd2-8215-271ec1efaaa4
stan9_3 = "
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(1, 10);
	sigma ~ exponential(1);
	mu = alpha;
	y ~ normal(mu, sigma);
}";

# ╔═╡ 1a201b4b-d024-5e00-b324-ada3e2bdfec7
stan9_4 = "
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real beta;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(0, 1000);
	beta ~ normal(0, 1000);
	sigma ~ exponential(1);
	mu = alpha + beta;
	y ~ normal(mu, sigma);
}";

# ╔═╡ 5acdf916-d222-5746-8ed9-8c9dff6db22c
stan9_5 = "
data {
	int n;
	vector[n] y;
}
parameters {
	real alpha;
	real beta;
	real<lower=0> sigma;
}
model {
	real mu;
	alpha ~ normal(0, 10);
	beta ~ normal(0, 10);
	sigma ~ exponential(1);
	mu = alpha + beta;
	y ~ normal(mu, sigma);
}";

# ╔═╡ 3baa7a79-7d97-519b-a792-2ffbcb4beb95
stan9_cauchy = "
parameters {
	real a;
	real b;
}
model {
	a ~ normal(0, 1);
	b ~ cauchy(0, 1);
}";

# ╔═╡ d0cc6d18-727c-57f9-83aa-b2589143d1be
stan5_8s = "
data {
	int N;
	vector[N] height;
	vector[N] leg_left;
	vector[N] leg_right;
}
parameters {
	real a;
	real bl;
	real br;
	real<lower=0> sigma;
}
model {
	a ~ normal(10, 100);
	bl ~ normal(2, 10);
	br ~ normal(2, 10);
	sigma ~ exponential(1);
	height ~ normal(a + bl * leg_left + br * leg_right, sigma);
}";

# ╔═╡ 9fc744c6-aac7-5414-84f4-95b73dfcd948
stan5_8s2 = replace(stan5_8s, "real br;" => "real<lower=0> br;");

# ╔═╡ 716af763-7a43-51f0-ab3a-c4b312476190
if compare_stan
	stan_models = [
		("m9.2", stan9_2, data, post9_2_df, (;)),
		("m9.3", stan9_3, data, post9_3_df, (;)),
		("m9.4", stan9_4, data9_4s, post9_4_df, (;)),
		("m9.5", stan9_5, data9_4s, post9_5_df, (;)),
		("m9.cauchy", stan9_cauchy, nothing, post9_cauchy_df, (num_chains = 1, seed = 1)),
		("m5.8", stan5_8s, data_legs, post5_8_df, (init = init_legs, seed = 1)),
		("m5.8s2", stan5_8s2, data_legs, post5_8s2_df, (init = init_legs, seed = 1)),
	]
end;

# ╔═╡ 61ed1988-8476-5056-9e8f-b2bf6932d843
if compare_stan
	stan_results = [compare_with_stan(name, prog, data, post; kwargs...)
		for (name, prog, data, post, kwargs) in stan_models]
end;

# ╔═╡ bd9617fb-8224-5d1f-a854-56c8b50b0d0d
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 6b42711b-67ef-5274-bf74-549dd16e58e8
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation, without the models this section is about: the wild chain m9.2, the non-identified `alpha` and `beta` of m9.4 and `b` of the Cauchy model, which has no mean:"

# ╔═╡ 616d55b4-b0b6-5ccc-abc2-98660c97c89e
if compare_stan
	maximum(abs, filter(r -> r.model ∉ ("m9.2", "m9.4") && !(r.model == "m9.cauchy" && r.parameters == "b"),
		stan_comparison).z)
end

# ╔═╡ 03d04dc3-c713-5f5a-bfa3-45d0beadfa86
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 52f4159c-a862-5e61-a96d-3ec27439c2f7
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═21e292e6-3acf-58d9-a3cd-64200ad3c3cf
# ╠═ee283548-833d-5f17-9bb1-e6b99e3726a6
# ╠═a3d89ee7-d27d-58d7-9fb4-38fd9ca19be4
# ╟─6726267e-3dcb-5d78-9a26-54750a89c357
# ╠═d228396d-5f44-5d0e-9d6d-46c02824b52a
# ╟─09e3eb3f-32b0-5a22-8578-cdcc528757b4
# ╟─88a1cd89-8405-5c92-b57d-9cf808312e8e
# ╠═836efd3c-9257-51a1-af58-ed2d7f61df59
# ╠═1d3dda5d-ebe6-5439-8b28-4788de3f1b8b
# ╠═9d63aa76-df43-5ff5-94f5-56fd22887d70
# ╠═1b64a784-e956-584f-9a6b-fc18b773d8d8
# ╠═188d8b5a-b893-5a5c-b2ed-8e9be8a9339a
# ╠═599a4450-7830-5a6d-860a-eb59ed670606
# ╟─3faf24a5-5a8d-5279-a870-d5d9a02bc8b9
# ╟─97131568-378e-57c4-b6a2-af2b4559dc51
# ╠═b961f5bd-49c4-556b-93b2-067356b25536
# ╠═bdb594a1-9866-51ba-a29a-1e2268588978
# ╠═384033a7-bfd9-5789-a031-76f9efe09928
# ╠═942ab3db-25ec-530e-a2e2-1c3dcf239569
# ╠═6da42e80-f775-527c-affd-385f8cb50be7
# ╠═3024c618-f847-5ebe-9a3a-38e9beaadea6
# ╟─abcd23f9-b749-5432-b889-a2111e5d2f4e
# ╟─3b32ee1a-718e-571d-9787-6fc88ff520f4
# ╠═493bd986-fb28-5efe-aeef-6988336ddbbf
# ╠═b15acf2e-5cdf-55ce-9a04-173d5f047d24
# ╠═9709b35d-fa75-5b88-b560-1a9d57fdbf80
# ╠═4354721b-87c6-5dae-a687-a6a07ec2b469
# ╠═a3e50f89-bd2f-5656-a6a5-9c0b80c1087a
# ╠═b0dd6af1-93b3-5af0-9d8c-aed13b02f114
# ╠═ab0b0cfd-7684-5930-8a28-d258b62e336e
# ╟─3b1bf7b9-52ed-5ef8-b2a7-06b10f0ec507
# ╟─2edbd4ed-6d46-5d0e-82cf-90265a26191d
# ╠═56adb908-a597-5a9d-a323-2e0060322a13
# ╠═205ba824-ec46-5c05-816c-6a71cd3697b1
# ╠═23b404b3-60d9-57f2-91eb-cfa85f267f58
# ╠═0c3df676-a0ee-580a-b5c1-817c8e089e63
# ╠═854d3922-1ce6-51d1-8ef3-03b3d4ead6fb
# ╠═b06fa10c-c10a-5efc-96c8-8750807c967d
# ╟─fa3c6bd0-2f51-5b1e-ba87-d2a2293644e7
# ╟─f3220dc0-7d12-5084-9e70-ec099ed1a332
# ╟─82634635-9b5c-51ef-9443-533402aa8910
# ╠═43d46d2b-b4ba-5a2f-8716-70ea28ac065b
# ╠═7dba37fc-5651-5ca1-a7f6-91d5ea933360
# ╠═79606ff9-02ce-5dc0-81cd-a21235c31140
# ╟─2830c978-6b3c-59d0-b7ef-46771d9d0273
# ╟─7dc70ae7-c1f2-5f36-9b04-a04221d852a8
# ╠═445d3736-d2b7-599f-a81a-57635b918731
# ╟─2b74a8a7-a514-56da-b497-09503ae5b159
# ╟─cbe6113f-3743-5605-8c31-56fd001704fa
# ╠═8d505a4b-e4cf-5ffe-95d5-c827020096e0
# ╠═f0444607-9bc6-5916-ac6c-1caf1fb9c677
# ╠═b9592329-4803-5ee6-8221-df915ce3374e
# ╟─694aa816-a66f-5afa-b63a-ac1d7cdc6dd1
# ╠═4b671d96-f4d2-40dd-92ed-5564dcbd5d9e
# ╠═2a89e187-0f09-448b-80e6-e1a9eefc542d
# ╠═75760a2f-4ec1-5210-8f0f-7d3f3fdae789
# ╠═4dea728a-8cbe-5dd2-8215-271ec1efaaa4
# ╠═1a201b4b-d024-5e00-b324-ada3e2bdfec7
# ╠═5acdf916-d222-5746-8ed9-8c9dff6db22c
# ╠═3baa7a79-7d97-519b-a792-2ffbcb4beb95
# ╠═d0cc6d18-727c-57f9-83aa-b2589143d1be
# ╠═9fc744c6-aac7-5414-84f4-95b73dfcd948
# ╠═716af763-7a43-51f0-ab3a-c4b312476190
# ╠═61ed1988-8476-5056-9e8f-b2bf6932d843
# ╠═bd9617fb-8224-5d1f-a854-56c8b50b0d0d
# ╟─6b42711b-67ef-5274-bf74-549dd16e58e8
# ╠═616d55b4-b0b6-5ccc-abc2-98660c97c89e
# ╟─03d04dc3-c713-5f5a-bfa3-45d0beadfa86
# ╠═52f4159c-a862-5e61-a96d-3ec27439c2f7
