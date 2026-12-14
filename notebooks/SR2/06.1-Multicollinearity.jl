### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ ea86f7d1-e2db-4e26-bcf8-41beeb7eccbd
using Pkg

# ╔═╡ e3a3bcec-b607-4407-8271-fa2287e39397
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 47ca6bc1-743c-470d-8efa-de5c866aa2a0
begin
	# Notebook specific
	using GLM

	# Graphics related
	using CairoMakie

	# Causal inference support
	using GraphViz
	using CausalInference

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 92db9f50-830c-4cf5-b815-4ab8b95a44ae
md" ## 6.1 - Multicollinearity (DynamicHMC)."

# ╔═╡ b1866540-2921-4cac-b7a6-699c778a71fd
md" ##### Set page layout for notebook."

# ╔═╡ afa14d95-c38a-4949-a007-874fdcc7af65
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

# ╔═╡ cd945f4c-3bcd-4df0-9404-913114b3ff1b
md" #### Julia code snippet 6.01"

# ╔═╡ bdce86e6-4abc-4469-b603-54f6638e764e
let
	N = 200

	# The proposals of R's 6.1 (set.seed(1914)). In Julia:
	#   nw = rand(Normal(), N); tw = rand(Normal(), N)
	nw = [
		-0.3787, 0.1297, 0.3338, -1.8871, 2.0509, 2.5438, -0.1931, 1.0532, -1.9561, 0.1043,
		1.0575, 0.3391, -0.3778, -0.2011, -0.0210, 1.1887, 0.7887, 0.1535, -1.2706, 1.5681,
		-1.1156, 0.0185, -0.0047, -0.2854, -0.3451, -0.7782, -0.7261, -0.7400, 1.1593, -0.8810,
		-0.8585, 1.5567, 0.4462, -1.7191, -0.6678, -0.2580, 0.7276, 0.0318, 0.5346, 0.1051,
		0.1253, -1.8880, -0.3856, 0.9729, -0.1175, -0.4040, -1.2023, -0.7926, 0.6571, 0.2195,
		-1.2885, -0.3520, -0.5596, -0.8690, -1.2183, 0.3457, -0.3894, 1.1207, 0.3090, 0.7824,
		0.5241, -0.0340, -1.6720, 0.0375, 0.5070, 0.2767, 1.9292, -0.1344, -0.0980, -0.9593,
		1.2832, -2.0473, -0.8442, 0.0377, -0.7353, -1.1726, -0.0235, -0.4064, 0.4414, -0.7925,
		-1.7999, 0.1890, 0.9450, -0.3679, 0.5348, 0.0038, 2.0118, 0.4340, 0.3192, -2.1662,
		1.1614, -0.0503, -0.0375, -1.6824, 0.3543, 0.0960, -0.3445, 1.5440, -1.0087, -1.7562,
		0.1713, 0.2163, -0.8139, -0.5211, 1.1238, 1.1605, -1.1986, -1.9212, 0.4376, 1.8219,
		-0.1544, 0.2072, -0.7435, -2.1536, 1.5427, 0.7774, -2.1522, 0.5046, 3.6635, -0.1860,
		-0.5852, 0.3905, -0.1742, -0.3270, -1.3395, -0.1395, -0.7537, 0.6713, 0.4503, 0.4185,
		0.8089, -1.5061, -1.4235, 0.1987, 0.8323, -0.0520, -1.8943, -0.1551, -1.5516, -0.0318,
		0.0526, 0.4987, -0.6776, 0.6917, 0.7993, -0.1195, -0.8040, -1.3213, 1.1092, 0.9008,
		-0.7872, -1.0261, -2.6382, 0.1438, 0.9100, -1.0560, -1.4734, -0.8501, -1.9798, 1.1309,
		0.7206, 0.3115, -0.7503, 1.0489, -1.0023, -0.9005, -1.5474, 0.6985, 0.2277, -0.2311,
		0.5624, 0.8333, 2.4341, 0.4562, -1.8295, 0.6424, -1.1118, -0.2742, 0.6598, -2.1043,
		0.5843, -0.7367, -1.2186, 0.2235, -1.1908, 1.4509, 0.8492, -0.8127, -0.1625, -1.0460,
		0.7312, -0.5499, 2.3569, -0.6733, 0.7045, -0.8919, 0.6024, 2.2007, -1.3157, 0.8806
	]
	tw = [
		-1.2029, 0.5038, 0.5324, -0.5937, 0.0672, 1.0151, 0.5042, -0.5478, 0.0990, -1.0010,
		-0.6471, -1.6028, 0.5952, -0.0794, -0.2280, 0.5550, 1.8130, 1.5111, -1.0548, -1.1379,
		-0.4087, -1.5011, 0.9331, -0.1191, 0.2481, 0.1640, 1.2301, -0.1417, 0.9117, 0.3893,
		0.4775, 0.6823, 2.1794, -0.0724, 0.2961, 0.1408, -1.3016, -0.3349, 1.1507, 0.0644,
		0.0976, 0.3940, 0.4357, -0.0774, -3.2320, 1.7330, 0.2186, 0.3441, 0.8894, -0.3711,
		0.4620, -0.1747, -0.2889, 1.2337, 0.6903, -0.2792, 0.4685, -0.2805, 0.0453, -1.2116,
		0.0914, -1.9828, 0.8415, -1.8555, 1.8997, -0.8159, 1.7179, 1.9146, 1.0659, -1.4239,
		0.7580, -1.0719, -0.3522, 1.4091, 0.6815, -0.5058, -0.0297, 2.8307, 1.5437, -0.6688,
		-0.2221, -1.4946, -0.7764, 2.0799, 0.5558, 0.8589, -1.8528, 0.8232, -0.5693, -0.3748,
		-0.7674, -0.7564, -0.5759, -0.4065, -0.9056, -1.0870, 0.3745, -0.7329, -1.8794, 2.1605,
		0.2481, -1.0371, 0.1940, 0.5979, -1.0631, 1.8479, 1.9162, 0.0028, 0.6864, 0.9468,
		-0.5276, -1.6843, 1.4414, 0.8556, -0.8729, -1.0074, 0.4991, 0.0126, -0.2916, 0.2746,
		0.2477, -0.5513, -0.3342, -0.2778, -1.7597, -0.8830, 0.2058, -1.3261, -0.8021, 0.0046,
		-0.0746, -0.6616, 0.6655, -0.6547, -0.2738, -1.2337, -0.0347, 0.4159, -0.1091, -0.3661,
		-0.3033, 1.6140, 0.5925, -0.8220, -0.7703, -1.8672, 0.5835, -1.0591, -0.4771, -0.7633,
		0.5442, 0.2250, 0.8074, -1.1159, -0.6496, 1.4166, 1.2076, 0.3068, -0.1940, -1.5792,
		0.1475, 0.5087, -0.6537, -2.1492, -0.8348, 0.9299, -0.4685, 1.7091, -0.0874, 0.4211,
		-0.6639, -0.2767, -0.3488, -0.2736, 0.9718, -0.6620, -0.3799, 0.4418, -0.6429, -0.1412,
		0.2000, 1.8347, -2.1569, 0.4811, -1.2102, -0.2007, 1.3664, -2.3064, -1.4737, 1.3814,
		1.6413, -0.6247, 1.7961, 1.3914, 0.6035, 1.5213, 0.0286, -0.8393, 0.7383, -0.7378
	]
	global df1 = DataFrame(; nw, tw)
	df1.s = df1.tw + df1.nw
	scale_df_cols!(df1, [:s, :nw, :tw])
end

# ╔═╡ cfe6835d-96b0-4bad-8fd3-48bb4ee6f919
begin
	prob = 0.1
	q = quantile(df1.s, 1-prob)
	selected_df = filter(row -> row.s > q, df1)
	unselected_df = filter(row -> row.s <= q, df1)

	cor(selected_df.nw, selected_df.tw)
end

# ╔═╡ 03e58138-8c71-4493-98b9-80c083a7c8f7
md"""
##### The DynamicHMC models

All Stan models of this notebook are Gaussian regressions, so they use `Regression` from the support package (see the 05.1 notebook). `Regression(y, (aS = nw,), 5.0, 1.0)` is m6.0: outcome `y`, intercept `a ~ Normal(0, 5)`, slope `aS ~ Normal(0, 1)` on predictor `nw`, and `sigma ~ Exponential(1)`. The leg models m6.1 and m6.2 have priors that are not centred on zero, `a ~ normal(10, 100)` and `bL ~ normal(2, 10)`; for these the priors are given as distributions: `Regression(y, x, Normal(10, 100), Normal(2, 10))`.
"""

# ╔═╡ 49173a7c-a7da-41d6-8269-deaf5cac525a
md"""
The Stan model `stan6_0` of the CmdStan notebook:

```stan
data {
  int <lower=1> N;
  vector[N] nw;
  vector[N] tw;
}
parameters {
  real a;
  real aS;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + aS * nw;
  a ~ normal(0, 5.0);
  aS ~ normal(0, 1.0);
  sigma ~ exponential(1);
  tw ~ normal(mu, sigma);
}
```
"""

# ╔═╡ d72af976-e632-4b6b-bc66-9248d76c93d3
begin
	m6_0 = Regression(selected_df.tw_s, (aS = selected_df.nw_s,), 5.0, 1.0)
	r6_0 = dhmc_sample(m6_0, transformation(m6_0); rng = Xoshiro(60))
	dhmc_summary(r6_0)
end

# ╔═╡ d625fe57-122f-494e-85e1-6e2c1477302e
begin
	post6_0_df = posterior_df(r6_0)
	ms6_0 = model_summary(post6_0_df,  [:a, :aS, :sigma])
end

# ╔═╡ 57e4b314-a2ad-4e09-a305-504c47c49561
let
	begin
		x = -2.0:0.01:3.0
		f = Figure(;size=default_figure_resolution)
		ax = Axis(f[1, 1]; xlabel="newsworthiness", ylabel="trustworthiness",
			title="Science distortion (selection distortion)")
		sel = scatter!(selected_df[:, :nw], selected_df[:, :tw], color=:blue)
		uns = scatter!(unselected_df[:, :nw], unselected_df[:, :tw], color=:lightgrey)
		lines!(x, summary_value(ms6_0, :a, :mean) .+ summary_value(ms6_0, :aS, :mean) .* x)
	
		Legend(f[1, 2], [sel, uns], ["Selected", "Unselected"])
		
		f
	end
end

# ╔═╡ 15a1dadc-33b3-4a3c-8f7d-87a64a54a213
begin
	x_range = -2.0:0.01:3.0
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="newsworthiness", ylabel="trustworthiness",
		title="Science distortion")

	res = link(post6_0_df, (r, x) -> r.a + r.aS * x, x_range)
	res = hcat(res...)
	m, l, u = estimparam(res)
	band!(x_range, l, u; color=(:grey, 0.3))

	sel = scatter!(selected_df[:, :nw], selected_df[:, :tw], color=:blue)
	uns = scatter!(unselected_df[:, :nw], unselected_df[:, :tw], color=:lightgrey)
	lines!(x_range, summary_value(ms6_0, :a, :mean) .+ summary_value(ms6_0, :aS, :mean) .* x_range)
	f
end

# ╔═╡ 09da4e04-cbea-450a-9604-df9a75377d96
md" #### Julia code snippets 6.02"

# ╔═╡ c120f292-9716-4a5f-a7cd-be1d6bf0aa81
let
	N = 100
	# The legs of R's 6.2 (set.seed(909)), so m6.1 and m6.2 can be compared with the book.
	# In Julia:
	#   height = rand(Normal(10, 2), N)
	#   leg_prop = rand(Uniform(0.4, 0.5), N)
	#   leg_left = leg_prop .* height + rand(Normal(0, 0.02), N)
	#   leg_right = leg_prop .* height + rand(Normal(0, 0.02), N)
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
	]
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
	]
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
	]
	global df2 = DataFrame(; height, leg_left, leg_right)
end;

# ╔═╡ 6d42abdd-63b1-4fc1-8f93-713adb6b4df5
md" #### Julia code snippet 6.03"

# ╔═╡ 060ad1c8-d063-4a92-bb25-f0a5123ac4dd
md"""
The Stan model `stan6_1` of the CmdStan notebook:

```stan
data {
  int <lower=1> N;
  vector[N] H;
  vector[N] LL;
  vector[N] LR;
}
parameters {
  real a;
  real bL;
  real bR;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + bL * LL + bR * LR;
  a ~ normal(10, 100);
  bL ~ normal(2, 10);
  bR ~ normal(2, 10);
  sigma ~ exponential(1);
  H ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 4c65b37c-a051-41c6-ad9a-5fcf2b0842a3
begin
	m6_1 = Regression(df2.height, (bL = df2.leg_left, bR = df2.leg_right), Normal(10, 100), Normal(2, 10))
	r6_1 = dhmc_sample(m6_1, transformation(m6_1); rng = Xoshiro(61))
	dhmc_summary(r6_1)
end

# ╔═╡ 4430f789-430a-4d52-a89c-f8c4a5b3027d
md"""
`bL` and `bR` are each very uncertain, but their sum is not: the posterior is a long, narrow ridge. NUTS follows it with long trajectories: most trees reach depth 9 or 10, and some stop at the maximum depth of 10. Stan's NUTS, with the same maximum, has the same difficulty. The tree statistics show the multicollinearity:
"""

# ╔═╡ 328deceb-87a1-455c-93bf-8208dbf531e0
tree_summary(r6_1)

# ╔═╡ 38fcd0d3-107a-40b7-93f4-1125dde90858
md" #### Julia code snippet 6.04"

# ╔═╡ 97aa70c7-d61d-4095-8384-0a45cc4d7d1f
begin
	(s0, p0) = plot_model_coef(["m6.1" => posterior_df(r6_1)], [:a, :bL, :bR, :sigma];
		title="Multicollinearity between bL and bR")
	p0
end

# ╔═╡ afe30943-edb9-4e61-8025-dfc0e2429b7f
s0

# ╔═╡ 6bab2b3f-57e0-4ba5-a462-968b5e7a9f14
begin
	post6_1_df = posterior_df(r6_1)
	ms6_1 = model_summary(post6_1_df, [:a, :bL, :bR, :sigma])
end

# ╔═╡ 03a2e8be-22cf-4fbf-a048-a3f39822ac6b
md" #### Julia code snippets 6.05 and 6.06"

# ╔═╡ 3970de21-3948-4b5f-954e-da377bfda2ad
let
	begin
	
		# Fit a linear regression
		m = lm(@formula(bL ~ bR), post6_1_df)
	
		# Get coefficients from the model
		coefs = coef(m)

		f = Figure(;size=default_figure_resolution)
		
		ax = Axis(f[1, 1]; xlabel="bR", ylabel="bL", title="bL ~ bR")
		lines!(post6_1_df[:, :bR], post6_1_df[:, :bL])

		ax = Axis(f[1, 2]; xlabel="sum of bL and bR", ylabel="Density", title="Density bL + bR")
		density!(post6_1_df.bR + post6_1_df.bL)
			
		f
	end
end

# ╔═╡ bceeebc5-7b09-4b8b-93ef-11c3d4435ae0
md" #### Julia code snippet 6.07"

# ╔═╡ fd1e0d6d-1c32-41c2-ba42-d95439c1f38f
md"""
The Stan model `stan6_2` of the CmdStan notebook:

```stan
data {
  int <lower=1> N;
  vector[N] H;
  vector[N] LL;
}
parameters {
  real a;
  real bL;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + bL * LL;
  a ~ normal(10, 100);
  bL ~ normal(2, 10);
  sigma ~ exponential(1);
  H ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 9c2411ae-6878-4139-a131-b7b6919ffcf4
begin
	m6_2 = Regression(df2.height, (bL = df2.leg_left,), Normal(10, 100), Normal(2, 10))
	r6_2 = dhmc_sample(m6_2, transformation(m6_2); rng = Xoshiro(62))
	dhmc_summary(r6_2)
end

# ╔═╡ 0967b598-e1b0-4819-a124-da3b6667e5d8
md" ## Multicollinear milk."

# ╔═╡ 1e4a6117-e178-4feb-9720-a492729614df
md" #### Julia code snippet 6.08"

# ╔═╡ 9997a3b8-3e41-46ee-a038-0877a868fa7e
begin
	# As 6.8: all 29 rows (the neocortex column, with its missing values, isn't used)
	df4 = CSV.read(sr_datadir("milk.csv"), DataFrame; delim=';')
	scale_df_cols!(df4, [:kcal_per_g, :perc_fat, :perc_lactose])
	df5 = DataFrame()
	df5.K = df4.kcal_per_g_s
	df5.F = df4.perc_fat_s
	df5.L = df4.perc_lactose_s
	describe(df5)
end

# ╔═╡ b9f2f550-f9ac-41c9-9c78-9ff53df23bd0
md" #### Julia code snippet 6.09"

# ╔═╡ bb40a675-e764-4df3-b2e5-265031e0cab5
md"""
The Stan model `stan6_3` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] F; // Predictor
}
parameters {
 real a; // Intercept
 real bF; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bF ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bF * F;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 9aed1b60-b0e3-42dd-b0f9-4d0beb939b6e
begin
	m6_3 = Regression(df5.K, (bF = df5.F,), 0.2, 0.5)
	r6_3 = dhmc_sample(m6_3, transformation(m6_3); rng = Xoshiro(63))
	dhmc_summary(r6_3)
end

# ╔═╡ 8a2e2c52-57c5-47f2-9e00-46692f21fbe6
md"""
The Stan model `stan6_4` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] L; // Predictor
}
parameters {
 real a; // Intercept
 real bL; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bL ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bL * L;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 54ad76a1-71ab-40c3-b5b0-2427a61a14d5
begin
	m6_4 = Regression(df5.K, (bL = df5.L,), 0.2, 0.5)
	r6_4 = dhmc_sample(m6_4, transformation(m6_4); rng = Xoshiro(64))
	dhmc_summary(r6_4)
end

# ╔═╡ 332f50c0-1e54-4b8e-a12e-8ec9d0b57a40
md" #### Julia code snippet 6.10"

# ╔═╡ 593f07e4-10a5-4cd1-98d4-987134237c3a
md"""
The Stan model `stan6_5` of the CmdStan notebook:

```stan
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] L; // Predictor
 vector[N] F; // Predictor
}
parameters {
 real a; // Intercept
 real bL; // Slope (regression coefficients)
 real bF; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);         //Priors
  bL ~ normal(0, 0.5);
  bF ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bL * L + bF * F;
  K ~ normal(mu , sigma);     // Likelihood
}
```
"""

# ╔═╡ 7a2bba9a-fc10-4d99-8a87-6de54b188a0a
begin
	m6_5 = Regression(df5.K, (bL = df5.L, bF = df5.F), 0.2, 0.5)
	r6_5 = dhmc_sample(m6_5, transformation(m6_5); rng = Xoshiro(65))
	dhmc_summary(r6_5)
end

# ╔═╡ d4810107-97d4-40f0-b918-6551fc661db5
let
	begin
		(s0, p0) = plot_model_coef(["m6.5" => posterior_df(r6_5)], [:a, :bL, :bF, :sigma];
			title="Multicollinearity between bL and bF")
		p0
	end
end

# ╔═╡ 65cdbccf-5f89-42fd-96d6-d6800ea43aa8
md" #### Julia code snippet 6.11"

# ╔═╡ 9f279127-cce0-49da-be14-74f5a7cd9dbd
# As base R's `pairs()` of the raw variables: the names on the diagonal, scatter plots
# on both sides
pairplot(df4[:, [:kcal_per_g, :perc_fat, :perc_lactose]]; diag = :name, lower = :scatter)

# ╔═╡ 1db8104f-b0cb-4356-aefb-8cd284dc7b41
md" #### Julia code snippet 6.12"

# ╔═╡ b2f3753f-5059-401f-ae30-aa01445c6e3e
let
	global df6 = DataFrame()
	df6.K = df4.kcal_per_g
	df6.F = df4.perc_fat
end

# ╔═╡ 24a77263-f563-4646-80c4-9df4be825679
function sim_coll(df::DataFrame, r::Float64=0.9)
	df_tmp = copy(df)
	v = sqrt( (1-r^2) * var(df_tmp.F))
	df_tmp.X = [rand(Normal(r * df_tmp.F[i], v), 1)[1] for i in 1:nrow(df_tmp)]
	m = lm(@formula(K ~ F + X), df_tmp)
	sqrt(diag(vcov(m))[2])
end

# ╔═╡ 94d5db66-39bc-4507-ae9b-d50050e688c5
function rep_sim_coll(df::DataFrame, r::Float64=0.9, n::Int=100)
	sv = [sim_coll(df, r) for i in 1:n]
	mean(sv)
end

# ╔═╡ 96798a65-1092-42c1-9c2f-755dba264f0e
sim_coll(df6)

# ╔═╡ b876a33c-a417-46c7-903e-dd78fd09f63d
rep_sim_coll(df6, 0.9, 5)

# ╔═╡ bb89e805-d0a0-460c-817a-0863b322389f
r_range = 0:0.01:0.99

# ╔═╡ 777bd18a-2c60-4805-bfdc-4e67ab2023f1
stddev = [rep_sim_coll(df6, r) for r in r_range]

# ╔═╡ 468ff44b-aa4a-4cb3-8df5-a1d61b4200ba
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "stddev")
	lines!(r_range, stddev; linewidth = 2)
	f
end

# ╔═╡ 14d3b1f0-fdd9-4b32-8520-ec9ab3bb159d
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 2a1ec869-29aa-4553-8c39-a757fa1a6f6d
stan6_0 = "
data {
  int <lower=1> N;
  vector[N] nw;
  vector[N] tw;
}
parameters {
  real a;
  real aS;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + aS * nw;
  a ~ normal(0, 5.0);
  aS ~ normal(0, 1.0);
  sigma ~ exponential(1);
  tw ~ normal(mu, sigma);
}
";

# ╔═╡ 27c773e9-a8fe-4ec4-9ce0-c6d966509ec3
stan6_1 = "
data {
  int <lower=1> N;
  vector[N] H;
  vector[N] LL;
  vector[N] LR;
}
parameters {
  real a;
  real bL;
  real bR;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + bL * LL + bR * LR;
  a ~ normal(10, 100);
  bL ~ normal(2, 10);
  bR ~ normal(2, 10);
  sigma ~ exponential(1);
  H ~ normal(mu, sigma);
}
";

# ╔═╡ 8c7ddadd-662d-4352-b9bb-89a86029dbfb
stan6_2 = "
data {
  int <lower=1> N;
  vector[N] H;
  vector[N] LL;
}
parameters {
  real a;
  real bL;
  real <lower=0> sigma;
}
model {
  vector[N] mu;
  mu = a + bL * LL;
  a ~ normal(10, 100);
  bL ~ normal(2, 10);
  sigma ~ exponential(1);
  H ~ normal(mu, sigma);
}
";

# ╔═╡ cf08bcb8-ebd2-459e-9ef5-43e79fcebe01
stan6_3 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] F; // Predictor
}
parameters {
 real a; // Intercept
 real bF; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bF ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bF * F;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ 9752c0f0-bb31-48ed-9a5a-37567a0354f3
stan6_4 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] L; // Predictor
}
parameters {
 real a; // Intercept
 real bL; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);           //Priors
  bL ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bL * L;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ ccc7cbaa-acb6-444f-b133-05f23c3b4e04
stan6_5 = "
data {
 int < lower = 1 > N; // Sample size
 vector[N] K; // Outcome
 vector[N] L; // Predictor
 vector[N] F; // Predictor
}
parameters {
 real a; // Intercept
 real bL; // Slope (regression coefficients)
 real bF; // Slope (regression coefficients)
 real < lower = 0 > sigma;    // Error SD
}
model {
  vector[N] mu;               // mu is a vector
  a ~ normal(0, 0.2);         //Priors
  bL ~ normal(0, 0.5);
  bF ~ normal(0, 0.5);
  sigma ~ exponential(1);
  mu = a + bL * L + bF * F;
  K ~ normal(mu , sigma);     // Likelihood
}
";

# ╔═╡ 0373576d-cc71-4348-a1ea-c9393afedb0d
stan_models = [
	("m6.0", stan6_0, (N = nrow(selected_df), nw = selected_df.nw_s, tw = selected_df.tw_s), post6_0_df),
	("m6.1", stan6_1, (N = nrow(df2), H = df2.height, LL = df2.leg_left, LR = df2.leg_right), post6_1_df),
	("m6.2", stan6_2, (N = nrow(df2), H = df2.height, LL = df2.leg_left), posterior_df(r6_2)),
	("m6.3", stan6_3, (N = nrow(df5), K = df5.K, F = df5.F), posterior_df(r6_3)),
	("m6.4", stan6_4, (N = nrow(df5), K = df5.K, L = df5.L), posterior_df(r6_4)),
	("m6.5", stan6_5, (N = nrow(df5), K = df5.K, L = df5.L, F = df5.F), posterior_df(r6_5)),
]

# ╔═╡ 0846c086-4f13-4685-af74-06e169374dbf
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 94c1e4fa-6422-4e39-b5a6-d46d95990b45
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 26680222-1afd-4b84-b5a6-a4dcbeba052b
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═ea86f7d1-e2db-4e26-bcf8-41beeb7eccbd
# ╠═e3a3bcec-b607-4407-8271-fa2287e39397
# ╠═47ca6bc1-743c-470d-8efa-de5c866aa2a0
# ╟─92db9f50-830c-4cf5-b815-4ab8b95a44ae
# ╟─b1866540-2921-4cac-b7a6-699c778a71fd
# ╠═afa14d95-c38a-4949-a007-874fdcc7af65
# ╟─cd945f4c-3bcd-4df0-9404-913114b3ff1b
# ╠═bdce86e6-4abc-4469-b603-54f6638e764e
# ╠═cfe6835d-96b0-4bad-8fd3-48bb4ee6f919
# ╟─03e58138-8c71-4493-98b9-80c083a7c8f7
# ╟─49173a7c-a7da-41d6-8269-deaf5cac525a
# ╠═d72af976-e632-4b6b-bc66-9248d76c93d3
# ╠═d625fe57-122f-494e-85e1-6e2c1477302e
# ╠═57e4b314-a2ad-4e09-a305-504c47c49561
# ╠═15a1dadc-33b3-4a3c-8f7d-87a64a54a213
# ╟─09da4e04-cbea-450a-9604-df9a75377d96
# ╠═c120f292-9716-4a5f-a7cd-be1d6bf0aa81
# ╟─6d42abdd-63b1-4fc1-8f93-713adb6b4df5
# ╟─060ad1c8-d063-4a92-bb25-f0a5123ac4dd
# ╠═4c65b37c-a051-41c6-ad9a-5fcf2b0842a3
# ╟─4430f789-430a-4d52-a89c-f8c4a5b3027d
# ╠═328deceb-87a1-455c-93bf-8208dbf531e0
# ╟─38fcd0d3-107a-40b7-93f4-1125dde90858
# ╠═97aa70c7-d61d-4095-8384-0a45cc4d7d1f
# ╠═afe30943-edb9-4e61-8025-dfc0e2429b7f
# ╠═6bab2b3f-57e0-4ba5-a462-968b5e7a9f14
# ╟─03a2e8be-22cf-4fbf-a048-a3f39822ac6b
# ╠═3970de21-3948-4b5f-954e-da377bfda2ad
# ╟─bceeebc5-7b09-4b8b-93ef-11c3d4435ae0
# ╟─fd1e0d6d-1c32-41c2-ba42-d95439c1f38f
# ╠═9c2411ae-6878-4139-a131-b7b6919ffcf4
# ╟─0967b598-e1b0-4819-a124-da3b6667e5d8
# ╟─1e4a6117-e178-4feb-9720-a492729614df
# ╠═9997a3b8-3e41-46ee-a038-0877a868fa7e
# ╟─b9f2f550-f9ac-41c9-9c78-9ff53df23bd0
# ╟─bb40a675-e764-4df3-b2e5-265031e0cab5
# ╠═9aed1b60-b0e3-42dd-b0f9-4d0beb939b6e
# ╟─8a2e2c52-57c5-47f2-9e00-46692f21fbe6
# ╠═54ad76a1-71ab-40c3-b5b0-2427a61a14d5
# ╟─332f50c0-1e54-4b8e-a12e-8ec9d0b57a40
# ╟─593f07e4-10a5-4cd1-98d4-987134237c3a
# ╠═7a2bba9a-fc10-4d99-8a87-6de54b188a0a
# ╠═d4810107-97d4-40f0-b918-6551fc661db5
# ╟─65cdbccf-5f89-42fd-96d6-d6800ea43aa8
# ╠═9f279127-cce0-49da-be14-74f5a7cd9dbd
# ╟─1db8104f-b0cb-4356-aefb-8cd284dc7b41
# ╠═b2f3753f-5059-401f-ae30-aa01445c6e3e
# ╠═24a77263-f563-4646-80c4-9df4be825679
# ╠═94d5db66-39bc-4507-ae9b-d50050e688c5
# ╠═96798a65-1092-42c1-9c2f-755dba264f0e
# ╠═b876a33c-a417-46c7-903e-dd78fd09f63d
# ╠═bb89e805-d0a0-460c-817a-0863b322389f
# ╠═777bd18a-2c60-4805-bfdc-4e67ab2023f1
# ╠═468ff44b-aa4a-4cb3-8df5-a1d61b4200ba
# ╟─14d3b1f0-fdd9-4b32-8520-ec9ab3bb159d
# ╠═2a1ec869-29aa-4553-8c39-a757fa1a6f6d
# ╠═27c773e9-a8fe-4ec4-9ce0-c6d966509ec3
# ╠═8c7ddadd-662d-4352-b9bb-89a86029dbfb
# ╠═cf08bcb8-ebd2-459e-9ef5-43e79fcebe01
# ╠═9752c0f0-bb31-48ed-9a5a-37567a0354f3
# ╠═ccc7cbaa-acb6-444f-b133-05f23c3b4e04
# ╠═0373576d-cc71-4348-a1ea-c9393afedb0d
# ╠═0846c086-4f13-4685-af74-06e169374dbf
# ╟─94c1e4fa-6422-4e39-b5a6-d46d95990b45
# ╠═26680222-1afd-4b84-b5a6-a4dcbeba052b
