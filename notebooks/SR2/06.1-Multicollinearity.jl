### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 1ba75dc3-dea0-5ccc-bbc3-2f7ce63bfd68
using Pkg

# ╔═╡ d66baf36-1c88-5f6d-b32d-f04eed3299a6
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ c27abccc-e03b-5908-8124-385cb3f558d9
begin
	# Notebook specific
	using GLM

	# Graphics related
	using CairoMakie

	# Causal inference support
	using GraphViz
	using CausalInference

	# Project support libraries: DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 4eba287a-37f3-5c08-a549-ad1fa5a55f9d
md" ## 6.1 - Multicollinearity (DynamicHMC)."

# ╔═╡ f815fe00-0ab6-544f-8cf9-ec1d8c0c2fd2
md" ##### Set page layout for notebook."

# ╔═╡ c4b83c5d-23a8-5de8-b882-e6a0babebb88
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

# ╔═╡ b1b23761-6172-5443-b0df-ebcddd400270
md" #### Julia code snippet 6.01"

# ╔═╡ ea9c15f7-4e42-594c-a26f-6f5d30c717d1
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

# ╔═╡ 5445acaf-ebb3-54bc-94b3-138b1678cde7
begin
	prob = 0.1
	q = quantile(df1.s, 1-prob)
	selected_df = filter(row -> row.s > q, df1)
	unselected_df = filter(row -> row.s <= q, df1)

	cor(selected_df.nw, selected_df.tw)
end

# ╔═╡ b3d84846-82ac-576c-a898-03e74c9b2d43
md"""
##### The DynamicHMC models

Each Stan model of the CmdStan notebook is directly followed by its DynamicHMC version, as in the 05.1 notebook. The priors of the leg models m6.1 and m6.2 are not centred on zero: `a ~ normal(10, 100)` and `bL ~ normal(2, 10)`.
"""

# ╔═╡ 67a30598-8002-5b83-a868-ada2397e4058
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

# ╔═╡ f5085936-b81f-4acd-bcfa-990b4acff0f5
begin
	struct M6_0
		tw::Vector{Float64}
		nw::Vector{Float64}
	end

	function (m::M6_0)(θ)
		(; a, aS, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 5), a) + logpdf(Normal(0, 1), aS) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.tw)
			lp += logpdf(Normal(a + aS * m.nw[i], sigma), m.tw[i])
		end
		lp
	end

	t6_0 = as((a = asℝ, aS = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 233971da-2a90-50de-b8b2-9ee47903bf0c
begin
	m6_0 = M6_0(selected_df.tw_s, selected_df.nw_s)
	r6_0 = dhmc_sample(m6_0, t6_0; rng = Xoshiro(60))
	dhmc_summary(r6_0)
end

# ╔═╡ baed176a-2a0e-542b-b628-afc729017290
begin
	post6_0_df = posterior_df(r6_0)
	ms6_0 = model_summary(post6_0_df,  [:a, :aS, :sigma])
end

# ╔═╡ 5094a5a9-7792-591a-abf7-940e99ff30e8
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

# ╔═╡ 8de46a70-39aa-51ec-838d-ff4b0c77d40a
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

# ╔═╡ 6f245390-b20b-57c9-8061-3f7ad28c03ec
md" #### Julia code snippets 6.02"

# ╔═╡ 4fa82cc5-49ae-5854-98eb-b4b066959f79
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

# ╔═╡ 275d9226-9c42-514c-a19d-3427b599142d
md" #### Julia code snippet 6.03"

# ╔═╡ bf7eaf18-c9c0-584b-b8cc-a1a370cc28af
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

# ╔═╡ 1c4fe7ad-93b8-4847-8831-e47df2bafb09
begin
	struct M6_1
		H::Vector{Float64}
		LL::Vector{Float64}
		LR::Vector{Float64}
	end

	function (m::M6_1)(θ)
		(; a, bL, bR, sigma) = θ
		# Priors
		lp = logpdf(Normal(10, 100), a) + logpdf(Normal(2, 10), bL) +
			logpdf(Normal(2, 10), bR) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.H)
			lp += logpdf(Normal(a + bL * m.LL[i] + bR * m.LR[i], sigma), m.H[i])
		end
		lp
	end

	t6_1 = as((a = asℝ, bL = asℝ, bR = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 563742ea-b424-52aa-ac06-1fa246340ae0
begin
	m6_1 = M6_1(df2.height, df2.leg_left, df2.leg_right)
	r6_1 = dhmc_sample(m6_1, t6_1; rng = Xoshiro(61))
	dhmc_summary(r6_1)
end

# ╔═╡ a581d29c-abb1-5ac9-9d13-d799c722adb8
md"""
`bL` and `bR` are each very uncertain, but their sum is not: the posterior is a long, narrow ridge. NUTS follows it with long trajectories: most trees reach depth 9 or 10, and some stop at the maximum depth of 10. Stan's NUTS, with the same maximum, has the same difficulty. The tree statistics show the multicollinearity:
"""

# ╔═╡ e002c211-b9b9-5933-ac14-11729a7d0d35
tree_summary(r6_1)

# ╔═╡ 109b041b-1bfa-506a-bebe-df88a6aaaad4
md" #### Julia code snippet 6.04"

# ╔═╡ 947accde-a4b4-5107-9e02-559b68c8336e
begin
	(s0, p0) = plot_model_coef(["m6.1" => posterior_df(r6_1)], [:a, :bL, :bR, :sigma];
		title="Multicollinearity between bL and bR")
	p0
end

# ╔═╡ 48bb46a2-5d8c-574d-8e81-b7f5f9a50aae
s0

# ╔═╡ 520b1b18-fb94-5212-9566-c796c647c988
begin
	post6_1_df = posterior_df(r6_1)
	ms6_1 = model_summary(post6_1_df, [:a, :bL, :bR, :sigma])
end

# ╔═╡ eedea200-5ffc-5188-94fe-5e6ae3562749
md" #### Julia code snippets 6.05 and 6.06"

# ╔═╡ f82dabca-1ea4-5d4a-9a05-805da0871632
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

# ╔═╡ 1888756a-d1f8-5c52-9227-5908ece011f4
md" #### Julia code snippet 6.07"

# ╔═╡ d04e17fb-0624-5f20-a7a4-918b725a6c96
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

# ╔═╡ 8faf5eba-0fab-4365-a674-ca74864f8e7c
begin
	struct M6_2
		H::Vector{Float64}
		LL::Vector{Float64}
	end

	function (m::M6_2)(θ)
		(; a, bL, sigma) = θ
		# Priors
		lp = logpdf(Normal(10, 100), a) + logpdf(Normal(2, 10), bL) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.H)
			lp += logpdf(Normal(a + bL * m.LL[i], sigma), m.H[i])
		end
		lp
	end

	t6_2 = as((a = asℝ, bL = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 64267e5d-80f0-5545-82a0-4fcaf293064b
begin
	m6_2 = M6_2(df2.height, df2.leg_left)
	r6_2 = dhmc_sample(m6_2, t6_2; rng = Xoshiro(62))
	dhmc_summary(r6_2)
end

# ╔═╡ 2990d06e-fd67-54ee-8fd5-2a3c3615ecfd
md" ## Multicollinear milk."

# ╔═╡ e23e77ce-062f-5882-8278-bcdb4a16b769
md" #### Julia code snippet 6.08"

# ╔═╡ 063e3362-95fa-594c-9de2-2b7aeb21e076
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

# ╔═╡ ce813464-49e7-5fd6-95cb-80022ff8ed15
md" #### Julia code snippet 6.09"

# ╔═╡ 98333bed-5311-54da-a259-48a25f985e97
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

# ╔═╡ 9e09033f-1724-4ad9-af71-b257ec74b9d4
begin
	struct M6_3
		K::Vector{Float64}
		F::Vector{Float64}
	end

	function (m::M6_3)(θ)
		(; a, bF, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bF) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bF * m.F[i], sigma), m.K[i])
		end
		lp
	end

	t6_3 = as((a = asℝ, bF = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 6c76ca5b-9969-5e3f-90e4-e9a82fecff26
begin
	m6_3 = M6_3(df5.K, df5.F)
	r6_3 = dhmc_sample(m6_3, t6_3; rng = Xoshiro(63))
	dhmc_summary(r6_3)
end

# ╔═╡ f3ac7781-7117-50c8-be89-152686938a13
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

# ╔═╡ c6700dbc-4cfe-4a6b-b885-61f35fcc4477
begin
	struct M6_4
		K::Vector{Float64}
		L::Vector{Float64}
	end

	function (m::M6_4)(θ)
		(; a, bL, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bL) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bL * m.L[i], sigma), m.K[i])
		end
		lp
	end

	t6_4 = as((a = asℝ, bL = asℝ, sigma = asℝ₊))
end;

# ╔═╡ ec9065d4-7b55-5bf8-ad8e-6d2e1683b022
begin
	m6_4 = M6_4(df5.K, df5.L)
	r6_4 = dhmc_sample(m6_4, t6_4; rng = Xoshiro(64))
	dhmc_summary(r6_4)
end

# ╔═╡ e06ad2e3-d5ed-5e05-ad62-7a81498df158
md" #### Julia code snippet 6.10"

# ╔═╡ aaac9ae8-7d5c-5c30-bf73-cf838ccd016a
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

# ╔═╡ 7e78a2ba-fea7-4e5b-957c-3037bda1b068
begin
	struct M6_5
		K::Vector{Float64}
		L::Vector{Float64}
		F::Vector{Float64}
	end

	function (m::M6_5)(θ)
		(; a, bL, bF, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 0.2), a) + logpdf(Normal(0, 0.5), bL) +
			logpdf(Normal(0, 0.5), bF) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.K)
			lp += logpdf(Normal(a + bL * m.L[i] + bF * m.F[i], sigma), m.K[i])
		end
		lp
	end

	t6_5 = as((a = asℝ, bL = asℝ, bF = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 876c687c-9d94-550e-9892-e76ab733156b
begin
	m6_5 = M6_5(df5.K, df5.L, df5.F)
	r6_5 = dhmc_sample(m6_5, t6_5; rng = Xoshiro(65))
	dhmc_summary(r6_5)
end

# ╔═╡ 7514ae75-d7c5-5789-90f2-784bcda93194
let
	begin
		(s0, p0) = plot_model_coef(["m6.5" => posterior_df(r6_5)], [:a, :bL, :bF, :sigma];
			title="Multicollinearity between bL and bF")
		p0
	end
end

# ╔═╡ 4abb4161-4b45-5c46-864d-b530de89ab7d
md" #### Julia code snippet 6.11"

# ╔═╡ c5e31455-bedf-5a80-9f0a-e969b22146e1
# As base R's `pairs()` of the raw variables: the names on the diagonal, scatter plots
# on both sides
pairplot(df4[:, [:kcal_per_g, :perc_fat, :perc_lactose]]; diag = :name, lower = :scatter)

# ╔═╡ ba9f9387-7dc7-5135-9936-626b4cea6b40
md" #### Julia code snippet 6.12"

# ╔═╡ 099325b8-34c4-54b5-8ce5-54543e67455d
let
	global df6 = DataFrame()
	df6.K = df4.kcal_per_g
	df6.F = df4.perc_fat
end

# ╔═╡ 48fd41fe-862b-5e18-8caa-89fa81bbbfa1
function sim_coll(df::DataFrame, r::Float64=0.9)
	df_tmp = copy(df)
	v = sqrt( (1-r^2) * var(df_tmp.F))
	df_tmp.X = [rand(Normal(r * df_tmp.F[i], v), 1)[1] for i in 1:nrow(df_tmp)]
	m = lm(@formula(K ~ F + X), df_tmp)
	sqrt(diag(vcov(m))[2])
end

# ╔═╡ 014ca068-53b3-5277-ae53-71c3343bf049
function rep_sim_coll(df::DataFrame, r::Float64=0.9, n::Int=100)
	sv = [sim_coll(df, r) for i in 1:n]
	mean(sv)
end

# ╔═╡ 35ac76e7-5b15-5440-89ef-b0936edce505
sim_coll(df6)

# ╔═╡ a48b4f3b-ef33-5cb6-b365-8ee3ae2ea4e4
rep_sim_coll(df6, 0.9, 5)

# ╔═╡ 3bb117b7-db7b-5974-a73c-64e46613c71f
r_range = 0:0.01:0.99

# ╔═╡ 2cf94179-9ff3-5404-a86f-25304685a314
stddev = [rep_sim_coll(df6, r) for r in r_range]

# ╔═╡ 0ee3e1ae-6ebd-56b2-a36b-271bab689afd
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "stddev")
	lines!(r_range, stddev; linewidth = 2)
	f
end

# ╔═╡ fd207fb6-3960-567d-b9cb-00c01a832fc4
md"""
#### The Stan models with CmdStan.jl, for comparison

All Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 9827deab-f3d7-4ebe-b02d-0051a30ef750
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ c1077bfb-835a-480c-a1ae-9c4fe14c9b37
if compare_stan
	using CmdStan
end

# ╔═╡ 2123f126-9dd9-5049-a031-4172df8f4b9f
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

# ╔═╡ b90e8125-560d-5121-8e61-ac88f556c949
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

# ╔═╡ 0a9ab7ab-ef41-57d1-b544-ef2ead1383e8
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

# ╔═╡ e4de7680-563d-51ad-868d-01d30bc67157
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

# ╔═╡ ebef875b-d50d-584b-8230-90eacfd7e8ff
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

# ╔═╡ 8a755137-383a-5bd2-a83c-a67be389fff1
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

# ╔═╡ aaee870f-0ef8-5fc4-b76d-96dbe0de4fde
if compare_stan
	stan_models = [
		("m6.0", stan6_0, (N = nrow(selected_df), nw = selected_df.nw_s, tw = selected_df.tw_s), post6_0_df),
		("m6.1", stan6_1, (N = nrow(df2), H = df2.height, LL = df2.leg_left, LR = df2.leg_right), post6_1_df),
		("m6.2", stan6_2, (N = nrow(df2), H = df2.height, LL = df2.leg_left), posterior_df(r6_2)),
		("m6.3", stan6_3, (N = nrow(df5), K = df5.K, F = df5.F), posterior_df(r6_3)),
		("m6.4", stan6_4, (N = nrow(df5), K = df5.K, L = df5.L), posterior_df(r6_4)),
		("m6.5", stan6_5, (N = nrow(df5), K = df5.K, L = df5.L, F = df5.F), posterior_df(r6_5)),
	]
end

# ╔═╡ e6b4f0b3-c600-5d8e-a147-cc7bdee64697
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ 641602ab-3fb0-5fa0-a683-bdd4c9f62a91
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 5d00e090-4068-5cb3-a620-cc19b5476879
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 3efc9fa1-026f-5df7-b221-4a48d22fe355
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ b7084c26-a3f4-527e-b7e2-54c24b1397ec
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ a60b19b0-6026-589f-9857-b41fbba96528
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═1ba75dc3-dea0-5ccc-bbc3-2f7ce63bfd68
# ╠═d66baf36-1c88-5f6d-b32d-f04eed3299a6
# ╠═c27abccc-e03b-5908-8124-385cb3f558d9
# ╟─4eba287a-37f3-5c08-a549-ad1fa5a55f9d
# ╟─f815fe00-0ab6-544f-8cf9-ec1d8c0c2fd2
# ╠═c4b83c5d-23a8-5de8-b882-e6a0babebb88
# ╟─b1b23761-6172-5443-b0df-ebcddd400270
# ╠═ea9c15f7-4e42-594c-a26f-6f5d30c717d1
# ╠═5445acaf-ebb3-54bc-94b3-138b1678cde7
# ╟─b3d84846-82ac-576c-a898-03e74c9b2d43
# ╟─67a30598-8002-5b83-a868-ada2397e4058
# ╠═f5085936-b81f-4acd-bcfa-990b4acff0f5
# ╠═233971da-2a90-50de-b8b2-9ee47903bf0c
# ╠═baed176a-2a0e-542b-b628-afc729017290
# ╠═5094a5a9-7792-591a-abf7-940e99ff30e8
# ╠═8de46a70-39aa-51ec-838d-ff4b0c77d40a
# ╟─6f245390-b20b-57c9-8061-3f7ad28c03ec
# ╠═4fa82cc5-49ae-5854-98eb-b4b066959f79
# ╟─275d9226-9c42-514c-a19d-3427b599142d
# ╟─bf7eaf18-c9c0-584b-b8cc-a1a370cc28af
# ╠═1c4fe7ad-93b8-4847-8831-e47df2bafb09
# ╠═563742ea-b424-52aa-ac06-1fa246340ae0
# ╟─a581d29c-abb1-5ac9-9d13-d799c722adb8
# ╠═e002c211-b9b9-5933-ac14-11729a7d0d35
# ╟─109b041b-1bfa-506a-bebe-df88a6aaaad4
# ╠═947accde-a4b4-5107-9e02-559b68c8336e
# ╠═48bb46a2-5d8c-574d-8e81-b7f5f9a50aae
# ╠═520b1b18-fb94-5212-9566-c796c647c988
# ╟─eedea200-5ffc-5188-94fe-5e6ae3562749
# ╠═f82dabca-1ea4-5d4a-9a05-805da0871632
# ╟─1888756a-d1f8-5c52-9227-5908ece011f4
# ╟─d04e17fb-0624-5f20-a7a4-918b725a6c96
# ╠═8faf5eba-0fab-4365-a674-ca74864f8e7c
# ╠═64267e5d-80f0-5545-82a0-4fcaf293064b
# ╟─2990d06e-fd67-54ee-8fd5-2a3c3615ecfd
# ╟─e23e77ce-062f-5882-8278-bcdb4a16b769
# ╠═063e3362-95fa-594c-9de2-2b7aeb21e076
# ╟─ce813464-49e7-5fd6-95cb-80022ff8ed15
# ╟─98333bed-5311-54da-a259-48a25f985e97
# ╠═9e09033f-1724-4ad9-af71-b257ec74b9d4
# ╠═6c76ca5b-9969-5e3f-90e4-e9a82fecff26
# ╟─f3ac7781-7117-50c8-be89-152686938a13
# ╠═c6700dbc-4cfe-4a6b-b885-61f35fcc4477
# ╠═ec9065d4-7b55-5bf8-ad8e-6d2e1683b022
# ╟─e06ad2e3-d5ed-5e05-ad62-7a81498df158
# ╟─aaac9ae8-7d5c-5c30-bf73-cf838ccd016a
# ╠═7e78a2ba-fea7-4e5b-957c-3037bda1b068
# ╠═876c687c-9d94-550e-9892-e76ab733156b
# ╠═7514ae75-d7c5-5789-90f2-784bcda93194
# ╟─4abb4161-4b45-5c46-864d-b530de89ab7d
# ╠═c5e31455-bedf-5a80-9f0a-e969b22146e1
# ╟─ba9f9387-7dc7-5135-9936-626b4cea6b40
# ╠═099325b8-34c4-54b5-8ce5-54543e67455d
# ╠═48fd41fe-862b-5e18-8caa-89fa81bbbfa1
# ╠═014ca068-53b3-5277-ae53-71c3343bf049
# ╠═35ac76e7-5b15-5440-89ef-b0936edce505
# ╠═a48b4f3b-ef33-5cb6-b365-8ee3ae2ea4e4
# ╠═3bb117b7-db7b-5974-a73c-64e46613c71f
# ╠═2cf94179-9ff3-5404-a86f-25304685a314
# ╠═0ee3e1ae-6ebd-56b2-a36b-271bab689afd
# ╟─fd207fb6-3960-567d-b9cb-00c01a832fc4
# ╠═9827deab-f3d7-4ebe-b02d-0051a30ef750
# ╠═c1077bfb-835a-480c-a1ae-9c4fe14c9b37
# ╠═2123f126-9dd9-5049-a031-4172df8f4b9f
# ╠═b90e8125-560d-5121-8e61-ac88f556c949
# ╠═0a9ab7ab-ef41-57d1-b544-ef2ead1383e8
# ╠═e4de7680-563d-51ad-868d-01d30bc67157
# ╠═ebef875b-d50d-584b-8230-90eacfd7e8ff
# ╠═8a755137-383a-5bd2-a83c-a67be389fff1
# ╠═aaee870f-0ef8-5fc4-b76d-96dbe0de4fde
# ╠═e6b4f0b3-c600-5d8e-a147-cc7bdee64697
# ╠═641602ab-3fb0-5fa0-a683-bdd4c9f62a91
# ╟─5d00e090-4068-5cb3-a620-cc19b5476879
# ╠═3efc9fa1-026f-5df7-b221-4a48d22fe355
# ╟─b7084c26-a3f4-527e-b7e2-54c24b1397ec
# ╠═a60b19b0-6026-589f-9857-b41fbba96528
