### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 4f63cd6b-5dda-5157-af4c-178db680ca41
using Pkg

# ╔═╡ 36c6a338-8fc1-56c0-b84d-bbdf4f27f36e
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 04d0d2c7-b15c-5322-9564-b02515381234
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

# ╔═╡ 6897ee2b-d7cf-54f0-b02b-98dc27d5979b
md" ## 6.3 Collider bias (DynamicHMC)."

# ╔═╡ 52806ac8-1661-5277-bf2e-1417551c252d
md" ##### Set page layout for notebook."

# ╔═╡ 4644a784-690b-58fd-b9e9-b33549264573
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

# ╔═╡ 8f6ed8b5-6274-537e-bfc2-08cc707e8c5f
md" ## Julia code snippet 6.21"

# ╔═╡ a79041d6-a728-56d3-a0b2-6b80e7941c57
function sim_happiness2(; seed=1977, n_years=1000, max_age=65, n_births=20, aom=18)
  isnothing(seed) || Random.seed!(seed)
  h = Float64[]; a = Int[]; m = Int[];
  for t in 1:min(n_years, max_age)
    a .+= 1
    append!(a, ones(Int, n_births))
    append!(h, range(-2, stop=2, length=n_births))
    append!(m, zeros(Int, n_births))
    can_marry = @. (m == 0) & (a >= aom)
    m[can_marry] = @. rand(Bernoulli(logistic(h[can_marry] - 4)))
  end
  DataFrame(:age=>a, :happiness=>h, :married=>m)
end

# ╔═╡ 3639ec61-696f-56f5-8802-3424b554bf9e
begin
	df = sim_happiness()
	# Only `married` is random. These are R's (`sim_happiness(seed = 1977)`); the rows are
	# in the same order as Julia's.
	df.married = parse.(Int, collect(
		"0010001100111101111100000001001111011111001000010001111111110000100110101111111100001000101011111111" *
		"0011000011101011111100001001010111111111011001010111010111110000000101111011111100000111000111111111" *
		"0000000001101111011100101010111111111111000000010001011111110010000011111110111100001000111011111111" *
		"0000110000000110111100101000100110011101000110000001101111110000000001011111110100001011101101111111" *
		"1000000000110111111100000100011001111111000000100000100010110000000000111100111100000010000010111111" *
		"0000100101110101111100000000100010111111000011000111011110110000000000000101110100000000100011111011" *
		"0000000001010111111100010100011010000111000001001100010111100000000010100000111100000000011100100101" *
		"0000000000000111001100000000001010000111000000000000100110110000000000100001011100000000000000100110" *
		"0000000000011100100100000000000001000100000010000000101101110000000000010000011100000000000001100000" *
		"0000000000000001001000000000000000001100000000000010000000000000000000000000000000000000000000000000" *
		"0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" *
		"0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" *
		"0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"))
	describe(df)
end

# ╔═╡ bc030bee-4533-5b62-a38f-d310a6b8d85c
model_summary(df, [:age, :happiness, :married])

# ╔═╡ 19f94535-da55-5934-8032-96032927dc98
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Age", ylabel="Happiness")
	xlims!(ax, 0, 66)
	for i in 1:nrow(df)
		if df[i, :married] == 1
			scatter!([df[i, :age]], [df[i, :happiness]], color=:darkblue)
		else
			scatter!([df[i, :age]], [df[i, :happiness]], color=:lightgrey)
		end
	end
	f
end

# ╔═╡ 9e2ac1fa-25f4-5993-b178-8e5852f7cbba
md" #### Julia code snippet 6.22"

# ╔═╡ 6cb6f0a8-9928-53f3-8033-6cbcd4b0cd19
let
	global df2 = copy(df)
	# or `df2 = filter(row -> row[:age] > 17, df2)`
	df2 = df2[df2.age .> 17, :]
	df2.A = (df2.age .- 18) / (65 - 18)
	describe(df2)
end

# ╔═╡ 9a0aa582-9dfe-5f11-922b-cdc1c3ed5f60
md" #### Julia code snippet 6.23"

# ╔═╡ 242065fc-98d4-52bf-a0ae-c6ba8ff1c0cf
df2.mid = df2.married .+ 1;

# ╔═╡ 654245df-776a-55d0-897d-770d9d90e4b5
md" ## Julia code snippet 6.22"

# ╔═╡ f368b8c6-5439-54fe-9055-dcaba521933d
md"""
The Stan model m6.9 of the CmdStan notebook: an intercept per marriage status (index variable `mid`) and a slope for age.

```stan
data {
	int <lower=1> N;
	vector[N] happiness;
	vector[N] A;
	int <lower=1>  k;
	array[N] int mid;
}
parameters {
	real <lower=0> sigma;
	vector[k] a;
	real bA;
}
model {
	vector[N] mu;
	sigma ~ exponential(1);
	a ~ normal(0, 1);
	bA ~ normal(0, 2);  
	for (i in 1:N) 
		mu[i] = a[mid[i]] + bA * A[i];
	happiness ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 51006e3d-f304-5dd7-ba0d-7ee86869a6e8
begin
	struct M6_9
		happiness::Vector{Float64}
		A::Vector{Float64}
		mid::Vector{Int}
	end

	function (m::M6_9)(θ)
		(; sigma, a, bA) = θ
		lp = logpdf(Exponential(1), sigma) + sum(ai -> logpdf(Normal(0, 1), ai), a) +
			logpdf(Normal(0, 2), bA)
		for i in eachindex(m.happiness)
			lp += logpdf(Normal(a[m.mid[i]] + bA * m.A[i], sigma), m.happiness[i])
		end
		lp
	end

	r6_9 = dhmc_sample(M6_9(df2.happiness, df2.A, df2.mid),
		as((sigma = asℝ₊, a = as(Vector, 2), bA = asℝ)); rng = Xoshiro(69))
	dhmc_summary(r6_9)
end

# ╔═╡ 0ee5f982-b640-5624-be6c-1b6cbfcfffbe
begin
	post6_9_df = posterior_df(r6_9)
	rename!(post6_9_df, Symbol("a.1") => :a_1, Symbol("a.2") => :a_2)
	ms6_9 = model_summary(post6_9_df, [:a_1, :a_2, :bA, :sigma])
end

# ╔═╡ 15f7b56d-c2b3-5de0-9c0a-094f8911c8f0
md" The draws of the vector `a`, as a matrix (Stan's `stan_variable(fit, :a)`):"

# ╔═╡ 9d819e96-4ea7-5078-9483-78a9395583e1
let
	m = Matrix(post6_9_df[:, [:a_1, :a_2]])     # draws × 2
	size(m)
end

# ╔═╡ c99bc2b8-1e7a-53c9-9954-4d4aac21d1f1
md" #### Julia code snippet 6.24"

# ╔═╡ 7b5223e4-ae85-5396-bda1-1aae3fe7debc
md"""
The Stan model m6.10 of the CmdStan notebook, without marriage status:

```stan
data {
	int <lower=1> N;
	vector[N] happiness;
	vector[N] A;
}
parameters {
	real <lower=0> sigma;
	real a;
	real bA;
}
model {
	vector[N] mu;
	sigma ~ exponential(1);
	a ~ normal(0, 1);
	bA ~ normal(0, 2);
	mu = a + bA * A;
	happiness ~ normal(mu, sigma);
}
```
"""

# ╔═╡ b0a72677-dd30-42f4-903a-3805373a40f8
begin
	struct M6_10
		happiness::Vector{Float64}
		A::Vector{Float64}
	end

	function (m::M6_10)(θ)
		(; a, bA, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 1), a) + logpdf(Normal(0, 2), bA) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.happiness)
			lp += logpdf(Normal(a + bA * m.A[i], sigma), m.happiness[i])
		end
		lp
	end

	t6_10 = as((a = asℝ, bA = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 7dc06b21-0c2b-5899-956b-afb35690ad10
begin
	m6_10 = M6_10(df2.happiness, df2.A)
	r6_10 = dhmc_sample(m6_10, t6_10; rng = Xoshiro(610))
	dhmc_summary(r6_10)
end

# ╔═╡ 2ac78383-7874-5628-b9d8-14250add67cb
md" Conditioning on marriage, a collider of happiness and age, creates a negative association between age and happiness (m6.9); without it there is none (m6.10)."

# ╔═╡ c032a405-57b6-5c6b-964c-7f33bec5ee7c
md" #### Julia code snippet 6.25 and 6.26"

# ╔═╡ d4130c37-2c50-5950-84d8-c60fbcb8203f
let
	N = 200
	b_GP = 1
	b_GC = 0
	b_PC = 1
	b_U = 2
	# The data of R's 6.26 (set.seed(1)), so m6.11 and m6.12 can be compared with the book.
	# In Julia:
	#   U = 2 * rand(Bernoulli(0.5), N) .- 1
	#   G = rand(Normal(), N)
	#   P = [rand(Normal(b_GP * G[i] + b_U * U[i]), 1)[1] for i in 1:N]
	#   C = [rand(Normal(b_PC * P[i] + b_GC * G[i] + b_U * U[i]), 1)[1] for i in 1:N]
	U = 2 .* parse.(Int, collect(
		"0011011110001010110110100000100100111010111111001101000001101000100101010001101101001010000011110011" *
		"1001100011110000100110001010011001111111110010010111001010000101100010111001111100111011111001010101")) .- 1
	G = [
		-0.6204, 0.0421, -0.9109, 0.1580, -0.6546, 1.7673, 0.7167, 0.9102, 0.3842, 1.6822,
		-0.6357, -0.4616, 1.4323, -0.6507, -0.2074, -0.3928, -0.3200, -0.2791, 0.4942, -0.1773,
		-0.5060, 1.3430, -0.2146, -0.1796, -0.1002, 0.7127, -0.0736, -0.0376, -0.6817, -0.3243,
		0.0602, -0.5889, 0.5315, -1.5184, 0.3066, -1.5364, -0.3010, -0.5283, -0.6521, -0.0569,
		-1.9144, 1.1766, -1.6650, -0.4635, -1.1159, -0.7508, 2.0872, 0.0174, -1.2863, -1.6406,
		0.4502, -0.0186, -0.3181, -0.9294, -1.4875, -1.0752, 1.0000, -0.6213, -1.3844, 1.8693,
		0.4251, -0.2386, 1.0585, 0.8864, -0.6192, 2.2061, -0.2550, -1.4245, -0.1444, 0.2075,
		2.3080, 0.1058, 0.4570, -0.0772, -0.3340, -0.0347, 0.7876, 2.0752, 1.0274, 1.2079,
		-1.2313, 0.9839, 0.2199, -1.4673, 0.5210, -0.1588, 1.4646, -0.7661, -0.4302, -0.9261,
		-0.1771, 0.4020, -0.7317, 0.8304, -1.2081, -1.0480, 1.4412, -1.0158, 0.4120, -0.3811,
		0.4094, 1.6889, 1.5866, -0.3309, -2.2852, 2.4977, 0.6671, 0.5413, -0.0134, 0.5101,
		-0.1644, 0.4207, -0.4002, -1.3702, 0.9878, 1.5197, -0.3087, -1.2533, 0.6422, -0.0447,
		-1.7332, 0.0021, -0.6303, -0.3410, -1.1566, 1.8031, -0.3311, -1.6055, 0.1972, 0.2632,
		-0.9858, -2.8889, -0.6405, 0.5705, -0.0597, -0.0982, 0.5608, -1.1865, 1.0968, -0.0053,
		0.7073, 1.0341, 0.2235, -0.8787, 1.1630, -2.0002, -0.5448, -0.2557, -0.1661, 1.0205,
		0.1362, 0.4072, -0.0697, -0.2477, 0.6956, 1.1462, -2.4031, 0.5727, 0.3747, -0.4253,
		0.9510, -0.3892, -0.2843, 0.8574, 1.7196, 0.2701, -0.4222, -1.1891, -0.3310, -0.9398,
		-0.2589, 0.3944, -0.8519, 2.6492, 0.1560, 1.1302, -2.2891, 0.7410, -1.3162, 0.9198,
		0.3981, -0.4075, 1.3243, -0.7012, -0.5806, -1.0011, -0.6682, 0.9452, 0.4337, 1.0052,
		-0.3901, 0.3764, 0.2442, -1.4263, 1.7784, 0.1344, 0.7656, 0.9551, -0.0506, -0.3058
	]
	P = [
		-1.7267, -3.0052, 3.0604, 1.7744, -1.0004, 5.2795, 2.7997, 3.4774, 1.3596, 0.0052,
		-1.5921, -2.3626, 2.9781, -3.3065, 1.7567, -1.3236, 1.1960, 1.5999, -2.8000, 2.3170,
		2.8019, 0.8401, 2.6001, -4.0493, -1.6182, -0.8312, -2.4270, -1.8671, 0.4543, -1.6450,
		-2.2669, -0.1580, -1.8360, -2.1540, 1.9723, 1.1963, 2.6456, -2.5239, 0.9956, -2.5866,
		0.8252, 2.1131, 0.5812, 1.2470, -1.3808, -0.1597, 1.0032, -2.1739, 1.5170, 2.2469,
		-0.0759, 2.6587, -1.9381, -3.1222, -1.9096, -2.4790, -2.1735, 1.2231, -1.3033, -0.3260,
		-0.1672, -0.9246, -1.5771, -1.5436, 1.2114, 0.8183, -1.5767, 1.1435, -2.7169, 0.8442,
		-0.0807, 2.3837, -2.3661, -2.1460, -3.5017, 1.9570, 2.9165, -0.0706, 2.8635, 4.9715,
		-2.4687, 4.0953, -2.7033, -3.3029, 3.6758, -2.2153, 1.3352, -2.4212, -4.3352, -3.7373,
		-0.8531, -0.9824, 2.3599, 3.1370, 0.6818, 0.0277, 1.0341, -2.9708, 1.6968, 2.4841,
		3.4838, 1.5845, -1.0164, 1.2782, -0.7015, 0.1220, -1.6996, -1.7544, 3.4284, 1.8126,
		1.4475, 3.0732, -1.2755, -4.1423, -1.5202, 0.0434, 2.7090, -3.5045, -2.7878, 3.6644,
		1.7019, -2.7082, -2.6954, -4.1004, 1.4132, 1.4155, 0.0316, -4.3851, -2.4440, 1.5820,
		-1.0191, -4.3880, -4.1723, 2.5455, 2.5333, 1.7036, 3.4528, 0.7878, 2.4491, 2.6410,
		2.2735, 4.8067, -1.7948, -2.0259, 3.3681, -7.0082, -3.9109, 1.3202, -1.9293, 0.6777,
		3.0979, 1.8027, -2.8225, -3.8033, 1.2417, -0.7974, 0.1063, -3.5251, -2.6296, -1.8895,
		-1.5020, 3.7761, -1.0386, 3.4529, 3.7245, -1.4506, -3.1281, -2.5611, 3.1492, -1.8564,
		0.9278, 0.7755, 1.0385, 1.0901, -0.4930, 1.8116, 0.0753, 2.9745, 1.8777, 2.8919,
		-1.9592, -3.5543, 2.8068, 0.9366, 3.7699, -0.5545, 1.1651, 1.9015, 0.4608, 3.5198,
		0.5193, 0.6610, -2.6415, 0.6848, 3.5887, 1.0255, -0.9268, 1.8482, -1.7029, 0.8209
	]
	C = [
		-3.6494, -5.3021, 3.8772, 3.7857, -2.0088, 8.8735, 3.4270, 5.2278, 4.5191, -3.1090,
		-6.1206, -5.2985, 4.0109, -5.2590, 3.3530, -3.0922, 2.7737, 3.9740, -5.1660, 5.5071,
		4.0646, -0.8693, 3.7153, -5.8413, -3.6659, -4.5157, -4.5712, -2.6869, 3.1357, -3.5018,
		-5.4593, 3.0113, -3.7568, -4.6057, 5.6143, 2.4267, 4.9490, -3.2421, 3.5978, -4.8936,
		2.4068, 4.4683, 3.0947, 3.2656, 1.9376, 1.7745, -1.6971, -3.6366, 1.3152, 4.6388,
		-1.5790, 4.4338, -5.0552, -5.5172, -2.3597, -5.2225, -6.5053, 4.0353, 0.1954, -2.8369,
		0.6174, -2.9472, -2.8758, -4.1310, 2.6047, -0.0850, -3.8242, 2.9836, -5.3427, 3.7447,
		-3.0749, 5.2330, -3.5604, -4.6136, -4.6532, 4.9437, 5.4921, -0.0458, 2.9011, 5.8065,
		-5.8453, 6.2630, -3.1187, -3.6250, 6.1641, -3.3366, 3.1904, -3.9523, -5.9589, -6.4983,
		-3.1464, -3.1172, 5.7538, 4.1000, 0.5674, 2.7960, -1.7821, -5.4069, 4.6016, 3.7211,
		5.1428, 1.0870, -2.4881, 3.8204, 1.1619, -3.0147, -5.1962, -3.9777, 7.4301, 4.0343,
		3.6118, 5.4059, -3.6607, -7.5411, -0.8445, -2.3803, 4.4104, -7.2968, -5.0358, 5.4171,
		3.4463, -6.4952, -2.9107, -4.3369, 4.1028, -1.6853, 2.7461, -6.6316, -4.7638, 4.9447,
		-0.2470, -6.8992, -6.9035, 4.5653, 2.9604, 3.0003, 6.1688, 3.2530, 3.4752, 5.2002,
		1.8408, 6.4662, -3.0817, -4.6849, 5.3317, -10.6015, -5.0631, 1.4698, -4.2530, 2.4225,
		5.1588, 2.9793, -2.9928, -7.2332, 3.4958, -5.7372, 2.1087, -5.0155, -5.7144, -3.1847,
		-3.1710, 6.7525, -3.8819, 4.4823, 3.9530, -3.7731, -6.4669, -3.8729, 5.2205, -1.6666,
		1.7701, 3.9572, 2.5111, -2.3666, -1.9200, 2.3782, 1.0201, 4.2414, 4.0886, 3.8930,
		-2.8813, -6.7533, 5.0235, 3.0797, 4.7042, -2.9832, 2.5089, 4.8609, 4.0168, 4.4790,
		3.4499, -1.4144, -6.6086, 1.9289, 2.0499, 3.1706, -5.3691, 4.4286, -3.0479, 2.5164
	]
	global df3 = DataFrame(C = C, P = P, G = G, U = U)
end

# ╔═╡ 260bae65-4855-58e9-8ed4-562096e84a68
md" #### Julia code snippet 6.27"

# ╔═╡ 41cabc54-c63b-55d0-bffa-f93ee8202112
md"""
The Stan model m6.11 of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] P;
	vector[N] G;
	vector[N] C;
}
parameters {
	real a;
	real b_PC;
	real b_GC;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_PC ~ normal(0, 1);
	b_GC ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_PC * P + b_GC * G;
	C ~ normal(mu, sigma);
}
```
"""

# ╔═╡ 6ab91cff-a38e-4901-b16c-489ebb0ebe2c
begin
	struct M6_11
		C::Vector{Float64}
		P::Vector{Float64}
		G::Vector{Float64}
	end

	function (m::M6_11)(θ)
		(; a, b_PC, b_GC, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b_PC) +
			logpdf(Normal(0, 1), b_GC) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.C)
			lp += logpdf(Normal(a + b_PC * m.P[i] + b_GC * m.G[i], sigma), m.C[i])
		end
		lp
	end

	t6_11 = as((a = asℝ, b_PC = asℝ, b_GC = asℝ, sigma = asℝ₊))
end;

# ╔═╡ f2dcdde1-3b23-5a6f-8a8f-7655a8a49dea
begin
	m6_11 = M6_11(df3.C, df3.P, df3.G)
	r6_11 = dhmc_sample(m6_11, t6_11; rng = Xoshiro(611))
	dhmc_summary(r6_11)
end

# ╔═╡ eb8dce21-a510-5dc0-a765-76c588566f2e
begin
	post6_11_df = posterior_df(r6_11)
	ms6_11_df = model_summary(post6_11_df, [:a, :b_PC, :b_GC, :sigma])
end

# ╔═╡ c1b6cd97-b573-5efd-b0bf-1a34f8d0f221
let
	x = -3:0.01:3
	scale_df_cols!(df3, [:C, :P, :G, :U])
	q = quantile(df3[:, :P_s], [0.45, 0.60])
	pset = Int[]
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1 ,1];)
	for (i, r) in enumerate(eachrow(df3))
		if r.U > 0.0
			if q[1] < r.P_s < q[2]
				append!(pset, i)
				scatter!(r.G_s, r.C_s; color=:darkblue)
			else
				scatter!(r.G_s, r.C_s; color=:lightblue)
			end
		else
			if q[1] < r.P_s < q[2]
				append!(pset, i)
				scatter!(r.G_s, r.C_s; color=:darkred)
			else
				scatter!(r.G_s, r.C_s; color=:lightgrey)
			end	
		end
	end
	l = lm(@formula(G ~ C), df3[pset,:])
	c = coef(l)
	lines!(x, c[1] .+ c[2] .* x)
	f
end

# ╔═╡ 45012662-cb8f-51c5-a18d-aa967f39c70e
md" #### Julia code snippet 6.28"

# ╔═╡ fa3a2ef1-041e-5265-a64a-adf5c266ff36
md"""
The Stan model m6.12 of the CmdStan notebook, with the unobserved (here: simulated, so known) neighbourhood effect `U`:

```stan
data {
	int N;
	vector[N] P;
	vector[N] G;
	vector[N] C;
	vector[N] U;
}
parameters {
	real a;
	real b_PC;
	real b_GC;
	real b_U;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_PC ~ normal(0, 1);
	b_GC ~ normal(0, 1);
	b_U ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_PC * P + b_GC * G + b_U * U;
	C ~ normal(mu, sigma);
}
```
"""

# ╔═╡ cf07d09d-c22b-4847-a6b4-aafc3a95ca18
begin
	struct M6_12
		C::Vector{Float64}
		P::Vector{Float64}
		G::Vector{Float64}
		U::Vector{Float64}
	end

	function (m::M6_12)(θ)
		(; a, b_PC, b_GC, b_U, sigma) = θ
		# Priors
		lp = logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b_PC) +
			logpdf(Normal(0, 1), b_GC) + logpdf(Normal(0, 1), b_U) + logpdf(Exponential(1), sigma)
		# Likelihood
		for i in eachindex(m.C)
			lp += logpdf(Normal(a + b_PC * m.P[i] + b_GC * m.G[i] + b_U * m.U[i], sigma), m.C[i])
		end
		lp
	end

	t6_12 = as((a = asℝ, b_PC = asℝ, b_GC = asℝ, b_U = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 9265c627-5767-5f8b-b8f9-e1b43bbf01f2
begin
	m6_12 = M6_12(df3.C, df3.P, df3.G, df3.U)
	r6_12 = dhmc_sample(m6_12, t6_12; rng = Xoshiro(612))
	dhmc_summary(r6_12)
end

# ╔═╡ 0b9ecb2f-3b9b-5073-8633-775c4b1d8a17
md" Without `U`, conditioning on the parents' education `P`, a collider of `G` and `U`, makes the direct effect of grandparents `b_GC` negative (m6.11). With `U` in the model, `b_GC` is close to its true value 0 and `b_PC` to 1 (m6.12)."

# ╔═╡ 7bfc8a8e-00b7-539d-954d-88e415738620
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook, sampled with Stan, against the DynamicHMC draws. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 1557e132-761d-4454-bf78-200b3098df51
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ b1348edf-21b6-44e0-b8cc-df706d2dc426
if compare_stan
	using CmdStan
end

# ╔═╡ 9961588c-6d67-5f7e-9a42-28c69c44fa66
stan6_9 = "
data {
	int <lower=1> N;
	vector[N] happiness;
	vector[N] A;
	int <lower=1>  k;
	array[N] int mid;
}
parameters {
	real <lower=0> sigma;
	vector[k] a;
	real bA;
}
model {
	vector[N] mu;
	sigma ~ exponential(1);
	a ~ normal(0, 1);
	bA ~ normal(0, 2);  
	for (i in 1:N) 
		mu[i] = a[mid[i]] + bA * A[i];
	happiness ~ normal(mu, sigma);
}
";

# ╔═╡ e3666552-5a7f-585d-88a3-95a38d9a6828
stan6_10 = "
data {
	int <lower=1> N;
	vector[N] happiness;
	vector[N] A;
}
parameters {
	real <lower=0> sigma;
	real a;
	real bA;
}
model {
	vector[N] mu;
	sigma ~ exponential(1);
	a ~ normal(0, 1);
	bA ~ normal(0, 2);
	mu = a + bA * A;
	happiness ~ normal(mu, sigma);
}
";

# ╔═╡ 8565b3f2-ccfe-5bed-ae3e-a98f088553b3
stan6_11 = "
data {
	int N;
	vector[N] P;
	vector[N] G;
	vector[N] C;
}
parameters {
	real a;
	real b_PC;
	real b_GC;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_PC ~ normal(0, 1);
	b_GC ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_PC * P + b_GC * G;
	C ~ normal(mu, sigma);
}
";

# ╔═╡ e3b43b66-5f02-5bac-8a66-b21c05da0447
stan6_12 = "
data {
	int N;
	vector[N] P;
	vector[N] G;
	vector[N] C;
	vector[N] U;
}
parameters {
	real a;
	real b_PC;
	real b_GC;
	real b_U;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	a ~ normal(0, 1);
	b_PC ~ normal(0, 1);
	b_GC ~ normal(0, 1);
	b_U ~ normal(0, 1);
	sigma ~ exponential(1);
	mu = a + b_PC * P + b_GC * G + b_U * U;
	C ~ normal(mu, sigma);
}
";

# ╔═╡ 527680be-0633-5466-a853-1a181981a3f3
if compare_stan
	stan_models = [
		("m6.9", stan6_9, (N = nrow(df2), k = 2, happiness = df2.happiness, A = df2.A, mid = df2.mid),
			posterior_df(r6_9)),
		("m6.10", stan6_10, (N = nrow(df2), happiness = df2.happiness, A = df2.A), posterior_df(r6_10)),
		("m6.11", stan6_11, (N = nrow(df3), P = df3.P, G = df3.G, C = df3.C), post6_11_df),
		("m6.12", stan6_12, (N = nrow(df3), P = df3.P, G = df3.G, C = df3.C, U = df3.U), posterior_df(r6_12)),
	]
end

# ╔═╡ 5debba01-0280-5bbf-8e40-267ee490452b
if compare_stan
	stan_results = [compare_with_stan(m...) for m in stan_models]
end;

# ╔═╡ fc264251-27c3-56c1-b469-9b7a62ca813c
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ baa7251b-1a5b-59b7-8872-5cb24ed9caf5
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 7904599b-27e4-5d17-8669-5018d81028ef
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ 58422054-1ba9-5c29-b426-22986a55efe5
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ aaf08842-ffe9-5329-884b-471a14575a34
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ Cell order:
# ╠═4f63cd6b-5dda-5157-af4c-178db680ca41
# ╠═36c6a338-8fc1-56c0-b84d-bbdf4f27f36e
# ╠═04d0d2c7-b15c-5322-9564-b02515381234
# ╟─6897ee2b-d7cf-54f0-b02b-98dc27d5979b
# ╟─52806ac8-1661-5277-bf2e-1417551c252d
# ╠═4644a784-690b-58fd-b9e9-b33549264573
# ╟─8f6ed8b5-6274-537e-bfc2-08cc707e8c5f
# ╠═a79041d6-a728-56d3-a0b2-6b80e7941c57
# ╠═3639ec61-696f-56f5-8802-3424b554bf9e
# ╠═bc030bee-4533-5b62-a38f-d310a6b8d85c
# ╠═19f94535-da55-5934-8032-96032927dc98
# ╟─9e2ac1fa-25f4-5993-b178-8e5852f7cbba
# ╠═6cb6f0a8-9928-53f3-8033-6cbcd4b0cd19
# ╟─9a0aa582-9dfe-5f11-922b-cdc1c3ed5f60
# ╠═242065fc-98d4-52bf-a0ae-c6ba8ff1c0cf
# ╟─654245df-776a-55d0-897d-770d9d90e4b5
# ╟─f368b8c6-5439-54fe-9055-dcaba521933d
# ╠═51006e3d-f304-5dd7-ba0d-7ee86869a6e8
# ╠═0ee5f982-b640-5624-be6c-1b6cbfcfffbe
# ╟─15f7b56d-c2b3-5de0-9c0a-094f8911c8f0
# ╠═9d819e96-4ea7-5078-9483-78a9395583e1
# ╟─c99bc2b8-1e7a-53c9-9954-4d4aac21d1f1
# ╟─7b5223e4-ae85-5396-bda1-1aae3fe7debc
# ╠═b0a72677-dd30-42f4-903a-3805373a40f8
# ╠═7dc06b21-0c2b-5899-956b-afb35690ad10
# ╟─2ac78383-7874-5628-b9d8-14250add67cb
# ╟─c032a405-57b6-5c6b-964c-7f33bec5ee7c
# ╠═d4130c37-2c50-5950-84d8-c60fbcb8203f
# ╟─260bae65-4855-58e9-8ed4-562096e84a68
# ╟─41cabc54-c63b-55d0-bffa-f93ee8202112
# ╠═6ab91cff-a38e-4901-b16c-489ebb0ebe2c
# ╠═f2dcdde1-3b23-5a6f-8a8f-7655a8a49dea
# ╠═eb8dce21-a510-5dc0-a765-76c588566f2e
# ╠═c1b6cd97-b573-5efd-b0bf-1a34f8d0f221
# ╟─45012662-cb8f-51c5-a18d-aa967f39c70e
# ╟─fa3a2ef1-041e-5265-a64a-adf5c266ff36
# ╠═cf07d09d-c22b-4847-a6b4-aafc3a95ca18
# ╠═9265c627-5767-5f8b-b8f9-e1b43bbf01f2
# ╟─0b9ecb2f-3b9b-5073-8633-775c4b1d8a17
# ╟─7bfc8a8e-00b7-539d-954d-88e415738620
# ╠═1557e132-761d-4454-bf78-200b3098df51
# ╠═b1348edf-21b6-44e0-b8cc-df706d2dc426
# ╠═9961588c-6d67-5f7e-9a42-28c69c44fa66
# ╠═e3666552-5a7f-585d-88a3-95a38d9a6828
# ╠═8565b3f2-ccfe-5bed-ae3e-a98f088553b3
# ╠═e3b43b66-5f02-5bac-8a66-b21c05da0447
# ╠═527680be-0633-5466-a853-1a181981a3f3
# ╠═5debba01-0280-5bbf-8e40-267ee490452b
# ╠═fc264251-27c3-56c1-b469-9b7a62ca813c
# ╟─baa7251b-1a5b-59b7-8872-5cb24ed9caf5
# ╠═7904599b-27e4-5d17-8669-5018d81028ef
# ╟─58422054-1ba9-5c29-b426-22986a55efe5
# ╠═aaf08842-ffe9-5329-884b-471a14575a34
