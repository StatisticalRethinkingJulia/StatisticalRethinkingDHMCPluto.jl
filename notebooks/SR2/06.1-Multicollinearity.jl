### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 541961c9-c33f-4a79-ac58-573817c03e5f
using Pkg

# ╔═╡ 4e2f1819-e37c-452a-8358-72a749deef92
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 45332633-59e9-4032-bfcb-d9af21397f45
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

# ╔═╡ 5cc3f834-6e3a-48ab-8bf6-501126549705
md" ## 6.1 - Multicollinearity (DynamicHMC)."

# ╔═╡ fa74ab9f-3aa6-4b1d-b7ae-9c798df9cbd4
md" ##### Set page layout for notebook."

# ╔═╡ 7cdbc4d2-7529-4ac1-a14a-3aa88b9a2210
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

# ╔═╡ cfb10ec3-fcf3-474d-9090-a7850c6625c9
md" #### Julia code snippet 6.01"

# ╔═╡ 8b5d2f69-6fa4-4050-8d83-a15c2af12178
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

# ╔═╡ ee88c4bc-eb5a-416f-8ef5-0e5be03a592f
begin
	prob = 0.1
	q = quantile(df1.s, 1-prob)
	selected_df = filter(row -> row.s > q, df1)
	unselected_df = filter(row -> row.s <= q, df1)

	cor(selected_df.nw, selected_df.tw)
end

# ╔═╡ e26d0027-3037-49a2-9b8a-5696c7903f51
md"""
##### The DynamicHMC models

All Stan models of this notebook are Gaussian regressions, so they use `Regression` from the support package (see the 05.1 notebook). `Regression(y, (aS = nw,), 5.0, 1.0)` is m6.0: outcome `y`, intercept `a ~ Normal(0, 5)`, slope `aS ~ Normal(0, 1)` on predictor `nw`, and `sigma ~ Exponential(1)`. The leg models m6.1 and m6.2 have priors that are not centred on zero, `a ~ normal(10, 100)` and `bL ~ normal(2, 10)`; for these the priors are given as distributions: `Regression(y, x, Normal(10, 100), Normal(2, 10))`.
"""

# ╔═╡ 1f0ea50c-74d5-4b36-b5bb-a7f6d7374181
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

# ╔═╡ 9161dbfd-a19f-49da-b691-e234a6c77a32
begin
	m6_0 = Regression(selected_df.tw_s, (aS = selected_df.nw_s,), 5.0, 1.0)
	r6_0 = dhmc_sample(m6_0, transformation(m6_0); rng = Xoshiro(60))
	dhmc_summary(r6_0)
end

# ╔═╡ 63ae09ac-a260-47a0-9dbb-32aa70f1f3d0
begin
	post6_0_df = posterior_df(r6_0)
	ms6_0 = model_summary(post6_0_df,  [:a, :aS, :sigma])
end

# ╔═╡ ddab5b9b-564a-470c-a2ba-1aa70c129338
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

# ╔═╡ 146ec90a-8fb2-48e0-b0b2-97a4d969e172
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

# ╔═╡ 8d9f4013-974a-4bb2-82eb-44e8dc3094b1
md" #### Julia code snippets 6.02"

# ╔═╡ 44a53338-2a95-4281-a3a4-bc6abfa60157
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

# ╔═╡ f9a621c5-c4e2-4326-9a13-20b09b64a7ad
md" #### Julia code snippet 6.03"

# ╔═╡ 8dfd3b15-3267-4541-9147-b43d3bbf6cad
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

# ╔═╡ 4d669c00-eb09-4e70-a39d-12a743297be0
begin
	m6_1 = Regression(df2.height, (bL = df2.leg_left, bR = df2.leg_right), Normal(10, 100), Normal(2, 10))
	r6_1 = dhmc_sample(m6_1, transformation(m6_1); rng = Xoshiro(61))
	dhmc_summary(r6_1)
end

# ╔═╡ 4608ef3b-1738-40e4-a194-be1c2b6f9870
md"""
`bL` and `bR` are each very uncertain, but their sum is not: the posterior is a long, narrow ridge. NUTS follows it with long trajectories: most trees reach depth 9 or 10, and some stop at the maximum depth of 10. Stan's NUTS, with the same maximum, has the same difficulty. The tree statistics show the multicollinearity:
"""

# ╔═╡ e4f6a66e-8c0d-4dc8-a9c1-391f259630e8
tree_summary(r6_1)

# ╔═╡ ad1d82f4-8d07-4b7c-8784-1ba9ab53a809
md" #### Julia code snippet 6.04"

# ╔═╡ c0083e16-704b-4597-9cba-804b238f72c5
begin
	(s0, p0) = plot_model_coef(["m6.1" => posterior_df(r6_1)], [:a, :bL, :bR, :sigma];
		title="Multicollinearity between bL and bR")
	p0
end

# ╔═╡ 08b410a0-3aa3-44af-a922-2826a7cb1352
s0

# ╔═╡ 82296346-1087-44f1-9af3-8cc994b62b19
begin
	post6_1_df = posterior_df(r6_1)
	ms6_1 = model_summary(post6_1_df, [:a, :bL, :bR, :sigma])
end

# ╔═╡ 1612bfa3-07f1-42d9-b56b-47138127d53a
md" #### Julia code snippets 6.05 and 6.06"

# ╔═╡ cb0cf33d-3ef3-40e7-9163-a76313cc94f0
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

# ╔═╡ 03cae078-cffd-4b93-9e38-b179b1ad8600
md" #### Julia code snippet 6.07"

# ╔═╡ ce1960d7-59cc-415d-91e5-7a22fe66e036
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

# ╔═╡ 5a01d28c-30f0-4f0b-b281-8de35310e991
begin
	m6_2 = Regression(df2.height, (bL = df2.leg_left,), Normal(10, 100), Normal(2, 10))
	r6_2 = dhmc_sample(m6_2, transformation(m6_2); rng = Xoshiro(62))
	dhmc_summary(r6_2)
end

# ╔═╡ fa321a10-9061-44e9-a76c-4a3230be83a8
md" ## Multicollinear milk."

# ╔═╡ ec4cccac-f315-4456-b016-f70f66d71a47
md" #### Julia code snippet 6.08"

# ╔═╡ 02140e91-7107-4bae-ba5f-88822b8a94a5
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

# ╔═╡ 37ab8db1-efe5-4126-a588-bdd160fc5ecb
md" #### Julia code snippet 6.09"

# ╔═╡ e8965539-5554-4bce-8093-5101926517f0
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

# ╔═╡ 21f77202-86b6-4c21-aa61-a495f68f3dc0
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

# ╔═╡ e223819d-3bf9-4700-9d75-20a010be6f57
begin
	m6_3 = Regression(df5.K, (bF = df5.F,), 0.2, 0.5)
	r6_3 = dhmc_sample(m6_3, transformation(m6_3); rng = Xoshiro(63))
	dhmc_summary(r6_3)
end

# ╔═╡ 33ddce7f-c06b-4b10-be62-fd73cc1f146d
begin
	m6_4 = Regression(df5.K, (bL = df5.L,), 0.2, 0.5)
	r6_4 = dhmc_sample(m6_4, transformation(m6_4); rng = Xoshiro(64))
	dhmc_summary(r6_4)
end

# ╔═╡ 4f31a858-e085-48a5-9a72-9b343e64a44d
md" #### Julia code snippet 6.10"

# ╔═╡ b158adc2-3d2f-432c-9eda-e6d834a49010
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

# ╔═╡ 9e744275-e7ed-45a4-a250-dbc574ae85ee
begin
	m6_5 = Regression(df5.K, (bL = df5.L, bF = df5.F), 0.2, 0.5)
	r6_5 = dhmc_sample(m6_5, transformation(m6_5); rng = Xoshiro(65))
	dhmc_summary(r6_5)
end

# ╔═╡ 5b5cd0c9-f7be-41fd-b5dc-215ccddc736b
let
	begin
		(s0, p0) = plot_model_coef(["m6.5" => posterior_df(r6_5)], [:a, :bL, :bF, :sigma];
			title="Multicollinearity between bL and bF")
		p0
	end
end

# ╔═╡ b725b8ed-feae-4bb0-a9d8-2092d8a3dbc5
md" #### Julia code snippet 6.11"

# ╔═╡ 22269370-c758-45c0-97ce-26746a2df57f
# As base R's `pairs()` of the raw variables: the names on the diagonal, scatter plots
# on both sides
pairplot(df4[:, [:kcal_per_g, :perc_fat, :perc_lactose]]; diag = :name, lower = :scatter)

# ╔═╡ 5975b2c9-c2cb-4202-90cf-02ade3a7d67a
md" #### Julia code snippet 6.12"

# ╔═╡ eccf95a5-33f0-4d8c-a560-3de33daa05ea
let
	global df6 = DataFrame()
	df6.K = df4.kcal_per_g
	df6.F = df4.perc_fat
end

# ╔═╡ 15f5d37d-4a69-4894-98b4-620472091a50
function sim_coll(df::DataFrame, r::Float64=0.9)
	df_tmp = copy(df)
	v = sqrt( (1-r^2) * var(df_tmp.F))
	df_tmp.X = [rand(Normal(r * df_tmp.F[i], v), 1)[1] for i in 1:nrow(df_tmp)]
	m = lm(@formula(K ~ F + X), df_tmp)
	sqrt(diag(vcov(m))[2])
end

# ╔═╡ 858b3359-f844-4249-a50f-507ec1be7d3e
function rep_sim_coll(df::DataFrame, r::Float64=0.9, n::Int=100)
	sv = [sim_coll(df, r) for i in 1:n]
	mean(sv)
end

# ╔═╡ 7c080f13-3306-4d1a-bc65-6f850c632c40
sim_coll(df6)

# ╔═╡ d3e2741c-9a57-4aee-adb8-017a8269131f
rep_sim_coll(df6, 0.9, 5)

# ╔═╡ ac493b15-68c5-46af-97e1-d99974a5ab26
r_range = 0:0.01:0.99

# ╔═╡ fb711eb7-752c-4bd2-aa44-008e24510ede
stddev = [rep_sim_coll(df6, r) for r in r_range]

# ╔═╡ ab11368c-3b0e-460e-9df5-1f5e7c265842
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "stddev")
	lines!(r_range, stddev; linewidth = 2)
	f
end

# ╔═╡ 2a7e9130-eeb0-4344-a358-c4ec2f8d4ff5
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ f3a19f79-92a9-4e38-a74e-6c472b4a4070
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

# ╔═╡ 812e6605-0fc3-4f1c-aad6-eaff105db407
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

# ╔═╡ a81f9a7e-959c-4652-80ba-53666f98f276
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

# ╔═╡ 2b591880-cf87-4669-bbf3-87f64d56c380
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

# ╔═╡ 69291e7c-0759-4e04-80f8-2cd0a860d2e8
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

# ╔═╡ 73f952d4-627d-4fdc-b4d7-41855904f2f5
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

# ╔═╡ 69c4f64f-2b76-4ed9-adef-8aa3b165ad19
stan_models = [
	("m6.0", stan6_0, (N = nrow(selected_df), nw = selected_df.nw_s, tw = selected_df.tw_s), post6_0_df),
	("m6.1", stan6_1, (N = nrow(df2), H = df2.height, LL = df2.leg_left, LR = df2.leg_right), post6_1_df),
	("m6.2", stan6_2, (N = nrow(df2), H = df2.height, LL = df2.leg_left), posterior_df(r6_2)),
	("m6.3", stan6_3, (N = nrow(df5), K = df5.K, F = df5.F), posterior_df(r6_3)),
	("m6.4", stan6_4, (N = nrow(df5), K = df5.K, L = df5.L), posterior_df(r6_4)),
	("m6.5", stan6_5, (N = nrow(df5), K = df5.K, L = df5.L, F = df5.F), posterior_df(r6_5)),
]

# ╔═╡ 848ca221-cfa7-47ca-839a-a7f5b6d4d4e8
stan_comparison = mapreduce(vcat, stan_models) do (name, prog, data, post)
	fit = stan(StanModel(replace(name, "." => "_") * "s", prog), Sample(); data)
	c = compare_posteriors(post, posterior_df(fit), Symbol.(names(post)))
	insertcols!(c, 1, :model => name)
end

# ╔═╡ 4a9c9829-4cd2-4407-a4a9-70e25b9fde18
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 2cf6a451-0a04-49a2-a35c-a6499b8dc814
maximum(abs, stan_comparison.z)

# ╔═╡ Cell order:
# ╠═541961c9-c33f-4a79-ac58-573817c03e5f
# ╠═4e2f1819-e37c-452a-8358-72a749deef92
# ╠═45332633-59e9-4032-bfcb-d9af21397f45
# ╟─5cc3f834-6e3a-48ab-8bf6-501126549705
# ╟─fa74ab9f-3aa6-4b1d-b7ae-9c798df9cbd4
# ╠═7cdbc4d2-7529-4ac1-a14a-3aa88b9a2210
# ╟─cfb10ec3-fcf3-474d-9090-a7850c6625c9
# ╠═8b5d2f69-6fa4-4050-8d83-a15c2af12178
# ╠═ee88c4bc-eb5a-416f-8ef5-0e5be03a592f
# ╟─e26d0027-3037-49a2-9b8a-5696c7903f51
# ╟─1f0ea50c-74d5-4b36-b5bb-a7f6d7374181
# ╠═9161dbfd-a19f-49da-b691-e234a6c77a32
# ╠═63ae09ac-a260-47a0-9dbb-32aa70f1f3d0
# ╠═ddab5b9b-564a-470c-a2ba-1aa70c129338
# ╠═146ec90a-8fb2-48e0-b0b2-97a4d969e172
# ╟─8d9f4013-974a-4bb2-82eb-44e8dc3094b1
# ╠═44a53338-2a95-4281-a3a4-bc6abfa60157
# ╟─f9a621c5-c4e2-4326-9a13-20b09b64a7ad
# ╟─8dfd3b15-3267-4541-9147-b43d3bbf6cad
# ╠═4d669c00-eb09-4e70-a39d-12a743297be0
# ╟─4608ef3b-1738-40e4-a194-be1c2b6f9870
# ╠═e4f6a66e-8c0d-4dc8-a9c1-391f259630e8
# ╟─ad1d82f4-8d07-4b7c-8784-1ba9ab53a809
# ╠═c0083e16-704b-4597-9cba-804b238f72c5
# ╠═08b410a0-3aa3-44af-a922-2826a7cb1352
# ╠═82296346-1087-44f1-9af3-8cc994b62b19
# ╟─1612bfa3-07f1-42d9-b56b-47138127d53a
# ╠═cb0cf33d-3ef3-40e7-9163-a76313cc94f0
# ╟─03cae078-cffd-4b93-9e38-b179b1ad8600
# ╟─ce1960d7-59cc-415d-91e5-7a22fe66e036
# ╠═5a01d28c-30f0-4f0b-b281-8de35310e991
# ╟─fa321a10-9061-44e9-a76c-4a3230be83a8
# ╟─ec4cccac-f315-4456-b016-f70f66d71a47
# ╠═02140e91-7107-4bae-ba5f-88822b8a94a5
# ╟─37ab8db1-efe5-4126-a588-bdd160fc5ecb
# ╟─e8965539-5554-4bce-8093-5101926517f0
# ╟─21f77202-86b6-4c21-aa61-a495f68f3dc0
# ╠═e223819d-3bf9-4700-9d75-20a010be6f57
# ╠═33ddce7f-c06b-4b10-be62-fd73cc1f146d
# ╟─4f31a858-e085-48a5-9a72-9b343e64a44d
# ╟─b158adc2-3d2f-432c-9eda-e6d834a49010
# ╠═9e744275-e7ed-45a4-a250-dbc574ae85ee
# ╠═5b5cd0c9-f7be-41fd-b5dc-215ccddc736b
# ╟─b725b8ed-feae-4bb0-a9d8-2092d8a3dbc5
# ╠═22269370-c758-45c0-97ce-26746a2df57f
# ╟─5975b2c9-c2cb-4202-90cf-02ade3a7d67a
# ╠═eccf95a5-33f0-4d8c-a560-3de33daa05ea
# ╠═15f5d37d-4a69-4894-98b4-620472091a50
# ╠═858b3359-f844-4249-a50f-507ec1be7d3e
# ╠═7c080f13-3306-4d1a-bc65-6f850c632c40
# ╠═d3e2741c-9a57-4aee-adb8-017a8269131f
# ╠═ac493b15-68c5-46af-97e1-d99974a5ab26
# ╠═fb711eb7-752c-4bd2-aa44-008e24510ede
# ╠═ab11368c-3b0e-460e-9df5-1f5e7c265842
# ╟─2a7e9130-eeb0-4344-a358-c4ec2f8d4ff5
# ╠═f3a19f79-92a9-4e38-a74e-6c472b4a4070
# ╠═812e6605-0fc3-4f1c-aad6-eaff105db407
# ╠═a81f9a7e-959c-4652-80ba-53666f98f276
# ╠═2b591880-cf87-4669-bbf3-87f64d56c380
# ╠═69291e7c-0759-4e04-80f8-2cd0a860d2e8
# ╠═73f952d4-627d-4fdc-b4d7-41855904f2f5
# ╠═69c4f64f-2b76-4ed9-adef-8aa3b165ad19
# ╠═848ca221-cfa7-47ca-839a-a7f5b6d4d4e8
# ╟─4a9c9829-4cd2-4407-a4a9-70e25b9fde18
# ╠═2cf6a451-0a04-49a2-a35c-a6499b8dc814
