### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 90b5b852-c7d5-565f-b661-7d75776ce3e4
using Pkg

# ╔═╡ 125f75e3-77e5-5c27-8631-9a923ddf6b33
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 86babf42-bbf0-5b64-b6eb-aa7c8cf5887c
begin
	# Graphics related
	using CairoMakie

	# Causal inference support
	import CausalInference

	# DynamicHMC.jl, TransformVariables.jl, support functions and data
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ 4d831c8f-3312-56d9-8381-e829a220cfe9
md" ## 14 - Adventures in covariance (DynamicHMC)."

# ╔═╡ 2f466153-17c7-53b5-8d15-cf77f70910ea
md" ##### Set page layout for notebook."

# ╔═╡ 705de7a9-6594-5b87-b89f-289ea9c7789a
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 901c1831-9df2-56a8-9003-bd0df78854a6
md"""
!!! note
	Where the R snippets use `ulam()`, the models here are sampled with DynamicHMC's NUTS (`dhmc_sample`). Each Stan model of the CmdStan notebook is shown, followed by its DynamicHMC model. At the end all models are fitted with Stan as well and compared. Lines starting with `R:` show the values R's `rethinking` package gives.

Three things recur in the translations:

* A correlation matrix is sampled as its Cholesky factor, TransformVariables' `corr_cholesky_factor(n)`: an upper triangular `U` with `U' * U` the correlation matrix. Stan's `lkj_corr(eta)` prior on the matrix becomes `LKJCholesky(n, eta, 'U')` on the factor, which gives the same posterior.
* `mvnormal_chol_logpdf(x, mu, L)` below is the log density of a multivariate normal distribution with covariance matrix `L * L'`, as Stan's `multi_normal_cholesky`. With `L = Diagonal(sigma) * U'` the covariance matrix is Stan's `quad_form_diag(Rho, sigma)`.
* After sampling, the correlation matrices (and other transformed parameters) are added to the draws, with Stan's names.
"""

# ╔═╡ 89441d75-0bcf-56d7-b3a2-9e13833afbe7
md" ##### Functions used in several sections."

# ╔═╡ bc66c4cf-9bfc-5037-b1d6-b31d615a5743
# The number of divergent transitions
divergences(r::DHMCResult) = count(ts -> DynamicHMC.is_divergent(ts.termination),
	reduce(vcat, [c.tree_statistics for c in r.chains]))

# ╔═╡ 1d3300ae-d05e-5c96-8506-3307aceaaefe
# Contours of a bivariate normal distribution, with the probabilities in `levels` inside
function ellipses!(ax, mu, Sigma; levels = [0.1, 0.3, 0.5, 0.8, 0.99], color = (:black, 0.3))
	for l in levels
		lines!(ax, getellipsepoints(mu, Sigma, l)...; color)
	end
end

# ╔═╡ 0e4c1c18-7fb8-57a4-89fd-a672744ef805
# Log density of a multivariate normal distribution with covariance matrix L * L', as Stan's
# multi_normal_cholesky (L lower triangular)
function mvnormal_chol_logpdf(x, mu, L)
	# a (numerically) singular covariance matrix: the sampler rejects the point
	any(iszero, diag(L)) && return oftype(float(first(L)), -Inf)
	z = LowerTriangular(L) \ (x .- mu)
	-sum(abs2, z) / 2 - sum(log, diag(L)) - length(x) * log(2π) / 2
end

# ╔═╡ 99078fbc-6b35-5679-a5a1-6f5b2e6cedf4
# Add the correlation matrix U' * U of the upper triangular Cholesky factor U (columns "U.i.j")
# to the draws, as columns "Rho.i.j". The factor is renamed to Stan's lower triangular factor
# L = U': column "U.i.j" becomes "U.j.i"
function add_corr!(post, U, Rho)
	cols = filter(c -> startswith(c, U * "."), names(post))
	n = round(Int, sqrt(length(cols)))
	for i in 1:n, j in 1:n
		post[!, "$Rho.$i.$j"] = sum(post[:, "$U.$k.$i"] .* post[:, "$U.$k.$j"] for k in 1:min(i, j))
	end
	rename!(post, [c => join(split(c, ".")[[1, 3, 2]], ".") for c in cols])
end

# ╔═╡ 1da563d8-f85c-5967-8f7f-ea859f30108c
md" ## 14.1 - Varying slopes by construction."

# ╔═╡ f55a7976-4564-5ef3-856b-0e74d600b445
md" ### 14.1.1 - Simulate the population."

# ╔═╡ 94901d9e-be1e-5b58-8f0c-bfb0bd6079a5
md" #### Julia code snippet 14.1"

# ╔═╡ e3f9b3fc-7a7c-51b7-ac06-03a239184074
begin
	a = 3.5							# average morning wait time
	b = -1.0						# average difference afternoon wait time
	sigma_a = 1.0					# std dev in intercepts
	sigma_b = 0.5					# std dev in slopes
	rho = -0.7						# correlation between intercepts and slopes
end;

# ╔═╡ 83a1f2ad-4647-5546-91b3-b3bd4beb63b9
md" #### Julia code snippet 14.2"

# ╔═╡ e2f43ddc-9701-573a-902e-8e80e6a27c5a
Mu = [a, b]

# ╔═╡ af97c45f-ad1d-5c2e-ab9f-f3476ae61755
md" #### Julia code snippet 14.3"

# ╔═╡ 91e705e3-def3-55fa-a042-24e1105d6fc3
let
	cov_ab = sigma_a * sigma_b * rho
	[sigma_a^2 cov_ab; cov_ab sigma_b^2]
end

# ╔═╡ 37c60eb0-bc6c-5165-967e-91a91b6bf0cb
md" #### Julia code snippet 14.4"

# ╔═╡ f2dfff93-9785-59dd-9705-a1ab56a38e75
reshape([1, 2, 3, 4], 2, 2)

# ╔═╡ 8c4b8152-45d0-50ff-846c-ab629e97dad0
md" #### Julia code snippet 14.5"

# ╔═╡ bd20dd24-0b93-523d-bb93-335a5960e80f
md" The same covariance matrix, from the standard deviations and the correlation matrix."

# ╔═╡ b3207f31-4987-5903-9e32-33b1285eda81
begin
	sigmas = [sigma_a, sigma_b]		# standard deviations
	Rho = [1 rho; rho 1]			# correlation matrix

	# Matrix multiply to get the covariance matrix
	Sigma = Diagonal(sigmas) * Rho * Diagonal(sigmas)
end

# ╔═╡ 7a11aae5-98a8-556d-9937-b0a5827106c8
md" #### Julia code snippet 14.6"

# ╔═╡ ddacfe4d-b7b7-5de6-80a1-219131d9f04b
N_cafes = 20

# ╔═╡ 5d4fa99a-53ac-596d-9960-599b8f87e33d
md" #### Julia code snippets 14.7 and 14.8"

# ╔═╡ b1c17182-e4cd-5bbf-b3ae-26e1f6722054
begin
	# The cafés of R's 14.7 (set.seed(5)), so the estimates can be compared with the book. In Julia:
	#   vary_effects = rand(MvNormal(Mu, Sigma), N_cafes)
	#   a_cafe = vary_effects[1, :]; b_cafe = vary_effects[2, :]
	a_cafe = [
		4.223962, 2.010498, 4.565811, 3.343635, 1.700971, 4.134373, 3.794469, 3.946598, 3.864267, 3.467614,
		2.242875, 4.159506, 4.300283, 3.506948, 4.382086, 3.521133, 4.216713, 5.913003, 3.477306, 3.774899
	]
	b_cafe = [
		-1.609356, -0.751770, -1.948265, -1.192654, -0.585562, -1.144454, -1.626466, -1.715279, -0.907168, -0.680405,
		-0.618152, -1.659212, -2.112547, -1.440643, -1.879898, -1.350699, -0.919280, -1.231362, -0.357034, -1.057046
	]
end;

# ╔═╡ ef6e7d04-c5da-5e2a-8b5e-db0c218d839b
md" #### Julia code snippet 14.9"

# ╔═╡ 87ff1a37-9f02-544e-b7f4-988ca803044f
let
	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "intercepts (a_cafe)", ylabel = "slopes (b_cafe)")
	ellipses!(ax, Mu, Sigma)
	scatter!(ax, a_cafe, b_cafe; color = :darkblue)
	f
end

# ╔═╡ 19e1f98b-a989-51a7-b897-5660c055fb57
md" ### 14.1.2 - Simulate observations."

# ╔═╡ eb4d7550-fdbd-5d00-a321-f8ed46d2f9e6
md" #### Julia code snippet 14.10"

# ╔═╡ 07015ccd-f9b3-5b2f-a060-263a5cfacff5
cafes = let
	N_visits = 10
	afternoon = repeat(0:1, N_visits * N_cafes ÷ 2)
	cafe = repeat(1:N_cafes; inner = N_visits)
	mu = a_cafe[cafe] .+ b_cafe[cafe] .* afternoon
	sigma = 0.5						# std dev within cafes
	# The waiting times of R's 14.10 (set.seed(22)). In Julia: wait = rand.(Normal.(mu, sigma))
	wait = [
		3.967893, 3.857198, 4.727875, 2.761013, 4.119483, 3.543652, 4.190949, 2.533223, 4.124032, 2.764887,
		1.628544, 1.299709, 2.382012, 1.216717, 1.614051, 0.797651, 2.441279, 2.260199, 2.478774, 0.450860,
		4.278283, 2.615560, 4.227755, 2.092732, 4.294171, 2.895619, 4.692230, 2.166639, 4.978007, 1.837406,
		3.612632, 1.516804, 3.663895, 1.883101, 2.833814, 1.747041, 3.372048, 2.626087, 2.780254, 2.050397,
		1.586723, 1.394767, 2.075343, 2.074511, 2.204574, 2.742083, 1.620097, 1.282287, 1.111634, 1.654211,
		3.636282, 3.253434, 3.388960, 3.210600, 4.848052, 2.956778, 4.936884, 2.566008, 4.655461, 2.836843,
		3.398423, 2.878832, 3.717342, 2.102161, 3.352063, 3.024729, 3.874151, 3.220510, 3.647469, 1.838593,
		3.697171, 2.130517, 3.730318, 2.034753, 4.119884, 1.987898, 3.535277, 2.341084, 5.007409, 2.680606,
		4.410540, 3.136046, 3.548581, 3.283935, 4.703441, 2.192799, 4.160435, 2.337057, 3.229094, 2.347052,
		3.779078, 2.781578, 3.690812, 2.684204, 3.673940, 2.752625, 3.300989, 2.588241, 3.217039, 2.400839,
		1.386677, 1.225115, 1.537448, 1.891103, 2.044025, 1.482547, 2.305368, 2.014787, 1.805077, 1.045041,
		4.086571, 1.661079, 3.498213, 2.220855, 2.914615, 3.089888, 4.556358, 3.304011, 4.192480, 3.014796,
		3.966991, 2.014362, 4.082367, 1.214234, 3.881329, 1.816971, 3.592725, 2.755312, 4.381843, 1.949038,
		3.242615, 1.608575, 2.423373, 1.856135, 4.124376, 2.310176, 3.119389, 2.456341, 2.803323, 2.976070,
		5.181024, 2.577934, 4.474871, 1.850532, 4.923108, 2.296734, 4.361194, 1.671765, 4.092220, 2.091813,
		3.139443, 1.981833, 3.794791, 2.994580, 3.474165, 2.261146, 3.561438, 2.403091, 2.897644, 2.098639,
		3.873316, 3.027834, 4.407614, 3.116288, 4.079221, 2.880093, 4.618964, 3.064875, 4.201844, 2.980022,
		4.868627, 4.826903, 5.357940, 4.705698, 6.519887, 4.892795, 6.130390, 5.183338, 5.903089, 4.788180,
		3.729629, 2.977246, 2.622857, 3.285465, 3.894101, 3.065922, 2.776756, 3.458672, 2.581958, 2.890085,
		3.616819, 1.950586, 3.882371, 2.919752, 3.569120, 2.109806, 3.790041, 2.837626, 3.784056, 3.634059
	]
	DataFrame(; cafe, afternoon, wait)
end

# ╔═╡ e4d41cfa-240f-5695-ba69-6e46e4b5947e
md" ### 14.1.3 - The varying slopes model."

# ╔═╡ bc66ff0e-da3d-5a2e-af87-9bc1c7a537a6
md" #### Julia code snippet 14.11"

# ╔═╡ 517a4f85-dfbb-5ac1-9099-4e9655c7cb9f
begin
	Random.seed!(11)
	R_prior = [r[1, 2] for r in rand(LKJ(2, 2), 10_000)]
end;

# ╔═╡ 8cc3466f-5a9b-5acc-821b-84e7a6619ac4
let
	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "Density")
	density!(ax, R_prior; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ affbfa20-f26c-531e-b5f6-63536fad35f4
md" #### Julia code snippet 14.12"

# ╔═╡ 98594437-8d78-57e6-8db5-3df316e91d85
md"""
The Stan model `stan14_1` of the CmdStan notebook. Stan's `corr_matrix[2] Rho` with `Rho ~ lkj_corr(2)` becomes the Cholesky factor `L_Rho = corr_cholesky_factor(2)` with an `LKJCholesky(2, 2)` prior, which gives the same posterior of `Rho = L_Rho' * L_Rho`. `ab_cafe` is a 20 × 2 matrix: row `j` is the intercept and slope of café `j`:

```stan
data {
	int<lower=1> N;
	int<lower=1> N_cafes;
	array[N] int<lower=1, upper=N_cafes> cafe;
	vector[N] afternoon;
	vector[N] wait;
}
parameters {
	array[N_cafes] vector[2] ab_cafe;		// intercept and slope of each cafe
	real a;
	real b;
	vector<lower=0>[2] sigma_cafe;
	real<lower=0> sigma;
	corr_matrix[2] Rho;
}
transformed parameters {
	vector[N_cafes] a_cafe = to_vector(ab_cafe[, 1]);
	vector[N_cafes] b_cafe = to_vector(ab_cafe[, 2]);
}
model {
	a ~ normal(5, 2);
	b ~ normal(-1, 0.5);
	sigma_cafe ~ exponential(1);
	sigma ~ exponential(1);
	Rho ~ lkj_corr(2);
	ab_cafe ~ multi_normal([a, b]', quad_form_diag(Rho, sigma_cafe));
	wait ~ normal(a_cafe[cafe] + b_cafe[cafe] .* afternoon, sigma);
}
```
"""

# ╔═╡ 43b29f2b-d6b3-5a02-9871-2aad117cd68d
begin
	data14_1 = (N = nrow(cafes), N_cafes, cafe = cafes.cafe, afternoon = cafes.afternoon, wait = cafes.wait)

	# The correlation matrix and the transformed parameters a_cafe and b_cafe
	function add_transformed14_1!(post)
		add_corr!(post, "L_Rho", "Rho")
		for j in 1:N_cafes
			post[!, "a_cafe.$j"] = post[:, "ab_cafe.$j.1"]
			post[!, "b_cafe.$j"] = post[:, "ab_cafe.$j.2"]
		end
		post
	end
end;

# ╔═╡ dbdb0e50-1bb2-52e9-84b7-756ff6b8bf70
begin
	struct M14_1
		cafe::Vector{Int}
		afternoon::Vector{Float64}
		wait::Vector{Float64}
	end

	function (m::M14_1)(θ)
		(; ab_cafe, a, b, sigma_cafe, sigma, L_Rho) = θ
		L = Diagonal(sigma_cafe) * L_Rho'				# Cholesky factor of the covariance matrix
		lp = logpdf(Normal(5, 2), a) + logpdf(Normal(-1, 0.5), b) +
			sum(s -> logpdf(Exponential(1), s), sigma_cafe) + logpdf(Exponential(1), sigma) +
			logpdf(LKJCholesky(2, 2, 'U'), Cholesky(L_Rho))
		for j in axes(ab_cafe, 1)
			lp += mvnormal_chol_logpdf(ab_cafe[j, :], [a, b], L)
		end
		for i in eachindex(m.wait)
			c = m.cafe[i]
			lp += logpdf(Normal(ab_cafe[c, 1] + ab_cafe[c, 2] * m.afternoon[i], sigma), m.wait[i])
		end
		lp
	end

	m14_1 = M14_1(data14_1.cafe, data14_1.afternoon, data14_1.wait)
	t14_1 = as((ab_cafe = as(Array, N_cafes, 2), a = asℝ, b = asℝ, sigma_cafe = as(Vector, asℝ₊, 2),
		sigma = asℝ₊, L_Rho = corr_cholesky_factor(2)))
end;

# ╔═╡ 1e7df416-a25b-5415-be3c-a8ae0b7b8c1f
begin
	r14_1 = dhmc_sample(m14_1, t14_1; rng = Xoshiro(141))
	post14_1 = posterior_df(r14_1)
	add_transformed14_1!(post14_1)
end;

# ╔═╡ fb3a3bb1-ab48-588a-926f-184e8533ad99
dhmc_summary(select(post14_1, [:a, :b], r"^sigma", "Rho.1.2"))

# ╔═╡ d825d79a-44da-5271-a206-7a110338e81d
md" The values used in the simulation are `a` 3.5, `b` -1, `sigma_cafe` 1 and 0.5, `sigma` 0.5 and a correlation of -0.7. Julia's random numbers give different cafés than those in the book."

# ╔═╡ 6dd3bf91-3454-56e8-bdb4-719efbbabac2
md" #### Julia code snippet 14.13"

# ╔═╡ bb75efe8-9f50-5d97-98bb-8386e7965570
let
	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "correlation", ylabel = "Density", limits = (-1, 1, 0, nothing))
	density!(ax, R_prior; color = :transparent, strokecolor = :grey, strokewidth = 2, label = "prior",
		linestyle = :dash)
	density!(ax, post14_1[:, "Rho.1.2"]; color = (:darkblue, 0.2), strokecolor = :darkblue,
		strokewidth = 2, label = "posterior")
	axislegend(ax)
	f
end

# ╔═╡ 211f6546-0b6b-5be7-a562-bed623037f93
md" #### Julia code snippets 14.14 and 14.15"

# ╔═╡ 05c12ba2-2ca7-564b-a34e-1d33cabf08f0
begin
	# Unpooled estimates, directly from the data
	cafe_wait(i, pm) = mean(cafes.wait[(cafes.cafe .== i) .& (cafes.afternoon .== pm)])
	a1 = [cafe_wait(i, 0) for i in 1:N_cafes]
	b1 = [cafe_wait(i, 1) for i in 1:N_cafes] .- a1

	# Posterior means of the partially pooled estimates
	a2 = mean.(eachcol(select(post14_1, r"^a_cafe")))
	b2 = mean.(eachcol(select(post14_1, r"^b_cafe")))

	# Posterior mean bivariate Gaussian
	Mu_est = [mean(post14_1.a), mean(post14_1.b)]
	Sigma_est = let
		s = Diagonal([mean(post14_1[:, "sigma_cafe.1"]), mean(post14_1[:, "sigma_cafe.2"])])
		r = mean(post14_1[:, "Rho.1.2"])
		s * [1 r; r 1] * s
	end
end

# ╔═╡ 85cbd96c-c1d2-552c-bdaf-1f931bbea392
# Connect the unpooled (filled) and the partially pooled (open) estimates
function shrinkage_plot!(ax, x1, y1, x2, y2)
	for i in eachindex(x1)
		lines!(ax, [x1[i], x2[i]], [y1[i], y2[i]]; color = :black)
	end
	scatter!(ax, x1, y1; color = :darkblue)
	scatter!(ax, x2, y2; color = :white, strokecolor = :black, strokewidth = 1.5)
	limits!(ax, minimum(x1) - 0.2, maximum(x1) + 0.2, minimum(y1) - 0.2, maximum(y1) + 0.2)
end

# ╔═╡ cf38195b-7f24-5e79-b577-f623c23b5e65
md" #### Julia code snippets 14.16 and 14.17"

# ╔═╡ 4e51e7a0-57be-5faa-99ed-45ab42d33773
md" Left: intercepts and slopes (14.14 and 14.15). Right: the same cafés, as waiting times in the morning and in the afternoon. The points move towards the middle of the contours. Below the dashed line the wait is shorter in the afternoon."

# ╔═╡ 3c4ed8e1-e321-5e7f-9569-1648db1f024b
let
	f = Figure(size = (1100, 500))
	ax1 = Axis(f[1, 1]; xlabel = "intercept", ylabel = "slope")
	ellipses!(ax1, Mu_est, Sigma_est)
	shrinkage_plot!(ax1, a1, b1, a2, b2)

	# The shrinkage distribution of the waiting times: (a, a + b)
	A = [1 0; 1 1]
	ax2 = Axis(f[1, 2]; xlabel = "morning wait", ylabel = "afternoon wait")
	ellipses!(ax2, A * Mu_est, A * Sigma_est * A')
	ablines!(ax2, 0, 1; color = :grey, linestyle = :dash)
	shrinkage_plot!(ax2, a1, a1 .+ b1, a2, a2 .+ b2)
	f
end

# ╔═╡ f3e9ec1c-7e0b-5a96-b8bc-94b4834d9369
md" ## 14.2 - Advanced varying slopes."

# ╔═╡ 5912c5ef-5f0f-511c-bff5-44b007fbbd1a
md" #### Julia code snippet 14.18"

# ╔═╡ aa9e1164-2658-5c9c-9c1e-07f0c1e39159
begin
	chimpanzees = CSV.read(sr_datadir("chimpanzees.csv"), DataFrame)
	chimpanzees.treatment = 1 .+ chimpanzees.prosoc_left .+ 2 .* chimpanzees.condition
	data14_2 = (N = nrow(chimpanzees), L = chimpanzees.pulled_left, tid = chimpanzees.treatment,
		actor = chimpanzees.actor, block_id = chimpanzees.block)
end;

# ╔═╡ ec85ac08-0281-527d-b05a-d4a4eabbb0e8
md"""
The Stan model `stan14_2` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> L;
	array[N] int<lower=1, upper=4> tid;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
}
parameters {
	vector[4] g;
	array[7] vector[4] alpha;
	array[6] vector[4] beta;
	corr_matrix[4] Rho_actor;
	vector<lower=0>[4] sigma_actor;
	corr_matrix[4] Rho_block;
	vector<lower=0>[4] sigma_block;
}
model {
	// adaptive priors
	alpha ~ multi_normal(rep_vector(0, 4), quad_form_diag(Rho_actor, sigma_actor));
	beta ~ multi_normal(rep_vector(0, 4), quad_form_diag(Rho_block, sigma_block));
	// fixed priors
	g ~ normal(0, 1);
	sigma_actor ~ exponential(1);
	Rho_actor ~ lkj_corr(4);
	sigma_block ~ exponential(1);
	Rho_block ~ lkj_corr(4);
	for (i in 1:N)
		L[i] ~ bernoulli_logit(g[tid[i]] + alpha[actor[i], tid[i]] + beta[block_id[i], tid[i]]);
}
```
"""

# ╔═╡ 9cba5b6a-ef4f-537f-be92-ba4f65821683
begin
	struct M14_2
		L::Vector{Int}
		tid::Vector{Int}
		actor::Vector{Int}
		block_id::Vector{Int}
	end

	function (m::M14_2)(θ)
		(; g, alpha, beta, L_Rho_actor, sigma_actor, L_Rho_block, sigma_block) = θ
		La = Diagonal(sigma_actor) * L_Rho_actor'
		Lb = Diagonal(sigma_block) * L_Rho_block'
		lp = sum(x -> logpdf(Normal(0, 1), x), g) +
			sum(s -> logpdf(Exponential(1), s), sigma_actor) + logpdf(LKJCholesky(4, 4, 'U'), Cholesky(L_Rho_actor)) +
			sum(s -> logpdf(Exponential(1), s), sigma_block) + logpdf(LKJCholesky(4, 4, 'U'), Cholesky(L_Rho_block))
		for j in axes(alpha, 1)
			lp += mvnormal_chol_logpdf(alpha[j, :], zeros(4), La)
		end
		for j in axes(beta, 1)
			lp += mvnormal_chol_logpdf(beta[j, :], zeros(4), Lb)
		end
		for i in eachindex(m.L)
			k = m.tid[i]
			lp += logpdf(BernoulliLogit(g[k] + alpha[m.actor[i], k] + beta[m.block_id[i], k]), m.L[i])
		end
		lp
	end

	m14_2 = M14_2(data14_2.L, data14_2.tid, data14_2.actor, data14_2.block_id)
	t14_2 = as((g = as(Vector, 4), alpha = as(Array, 7, 4), beta = as(Array, 6, 4),
		L_Rho_actor = corr_cholesky_factor(4), sigma_actor = as(Vector, asℝ₊, 4),
		L_Rho_block = corr_cholesky_factor(4), sigma_block = as(Vector, asℝ₊, 4)))
end;

# ╔═╡ d484a9c6-cefc-5a1c-9317-becdf793a7d3
begin
	r14_2 = dhmc_sample(m14_2, t14_2; rng = Xoshiro(142))
	post14_2 = posterior_df(r14_2)
	add_corr!(post14_2, "L_Rho_actor", "Rho_actor")
	add_corr!(post14_2, "L_Rho_block", "Rho_block")
end;

# ╔═╡ 88ac55e4-a7a6-514a-bad7-216cbfbf4cbf
divergences(r14_2)

# ╔═╡ d892bbd1-25d1-5244-9c2b-c3883dec1399
md" There are divergent transitions, as in R (40 there) and Stan. The non-centered version below has (almost) none."

# ╔═╡ 7ff2f902-d632-51c5-94e2-76e8a66aad22
md" #### Julia code snippet 14.19"

# ╔═╡ de19803d-8648-54cb-ac68-5ec7a2a0f55c
md"""
The Stan model `stan14_3` of the CmdStan notebook. Stan's lower triangular `L_Rho_actor` is the transpose of the upper triangular factor TransformVariables gives:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> L;
	array[N] int<lower=1, upper=4> tid;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
}
parameters {
	vector[4] g;
	matrix[4, 7] z_actor;
	cholesky_factor_corr[4] L_Rho_actor;
	vector<lower=0>[4] sigma_actor;
	matrix[4, 6] z_block;
	cholesky_factor_corr[4] L_Rho_block;
	vector<lower=0>[4] sigma_block;
}
transformed parameters {
	// adaptive priors - non-centered
	matrix[7, 4] alpha = (diag_pre_multiply(sigma_actor, L_Rho_actor) * z_actor)';
	matrix[6, 4] beta = (diag_pre_multiply(sigma_block, L_Rho_block) * z_block)';
}
model {
	to_vector(z_actor) ~ normal(0, 1);
	to_vector(z_block) ~ normal(0, 1);
	// fixed priors
	g ~ normal(0, 1);
	sigma_actor ~ exponential(1);
	L_Rho_actor ~ lkj_corr_cholesky(2);
	sigma_block ~ exponential(1);
	L_Rho_block ~ lkj_corr_cholesky(2);
	for (i in 1:N)
		L[i] ~ bernoulli_logit(g[tid[i]] + alpha[actor[i], tid[i]] + beta[block_id[i], tid[i]]);
}
generated quantities {
	// ordinary correlation matrices from the Cholesky factors
	matrix[4, 4] Rho_actor = multiply_lower_tri_self_transpose(L_Rho_actor);
	matrix[4, 4] Rho_block = multiply_lower_tri_self_transpose(L_Rho_block);
}
```
"""

# ╔═╡ 22f66142-a597-5fca-a7cd-bf89d5065d8b
begin
	function (m::M14_2)(θ, ::Val{:noncentered})
		(; g, z_actor, L_Rho_actor, sigma_actor, z_block, L_Rho_block, sigma_block) = θ
		alpha = (Diagonal(sigma_actor) * L_Rho_actor' * z_actor)'
		beta = (Diagonal(sigma_block) * L_Rho_block' * z_block)'
		lp = sum(x -> logpdf(Normal(0, 1), x), z_actor) + sum(x -> logpdf(Normal(0, 1), x), z_block) +
			sum(x -> logpdf(Normal(0, 1), x), g) +
			sum(s -> logpdf(Exponential(1), s), sigma_actor) + logpdf(LKJCholesky(4, 2, 'U'), Cholesky(L_Rho_actor)) +
			sum(s -> logpdf(Exponential(1), s), sigma_block) + logpdf(LKJCholesky(4, 2, 'U'), Cholesky(L_Rho_block))
		for i in eachindex(m.L)
			k = m.tid[i]
			lp += logpdf(BernoulliLogit(g[k] + alpha[m.actor[i], k] + beta[m.block_id[i], k]), m.L[i])
		end
		lp
	end

	# The same data as m14_2; `Val(:noncentered)` selects the non-centered log density
	m14_3 = θ -> m14_2(θ, Val(:noncentered))
	t14_3 = as((g = as(Vector, 4), z_actor = as(Array, 4, 7), L_Rho_actor = corr_cholesky_factor(4),
		sigma_actor = as(Vector, asℝ₊, 4), z_block = as(Array, 4, 6), L_Rho_block = corr_cholesky_factor(4),
		sigma_block = as(Vector, asℝ₊, 4)))
end;

# ╔═╡ 93d4fdf7-7fca-56c3-8b3f-54ea5f416d50
begin
	r14_3 = dhmc_sample(m14_3, t14_3; rng = Xoshiro(143))
	post14_3 = posterior_df(r14_3)
	# transformed parameters and generated quantities
	for (z, U, s, name, n) in [("z_actor", "L_Rho_actor", "sigma_actor", "alpha", 7),
			("z_block", "L_Rho_block", "sigma_block", "beta", 6)]
		for j in 1:n, k in 1:4
			post14_3[!, "$name.$j.$k"] = post14_3[:, "$s.$k"] .*
				sum(post14_3[:, "$U.$l.$k"] .* post14_3[:, "$z.$l.$j"] for l in 1:k)
		end
	end
	add_corr!(post14_3, "L_Rho_actor", "Rho_actor")
	add_corr!(post14_3, "L_Rho_block", "Rho_block")
end;

# ╔═╡ 5c89bf05-d0f9-59f9-9c19-bc9f7b091964
divergences(r14_3)

# ╔═╡ d3bc761d-eae6-5801-829e-bdaedf3d800f
md" #### Julia code snippet 14.20"

# ╔═╡ db6f4abd-612a-50c2-ae91-dc8c3c2718b6
let
	c, nc = (dhmc_summary(select(post, r"^(alpha|beta)\.")).ess for post in (post14_2, post14_3))
	top = 1.05 * maximum([c; nc])
	f = Figure(size = (600, 550))
	ax = Axis(f[1, 1]; xlabel = "centered (default)", ylabel = "non-centered (cholesky)",
		title = "effective sample size of alpha and beta", limits = (0, top, 0, top))
	lines!(ax, [0, top], [0, top]; color = :grey, linestyle = :dash)
	scatter!(ax, c, nc; color = :darkblue)
	f
end

# ╔═╡ 90fd52c8-d6e6-55c8-b883-cfe82723af8c
md" #### Julia code snippet 14.21"

# ╔═╡ d4951166-cb8c-59fc-9d5a-6d470fdb27f0
dhmc_summary(select(post14_3, r"^(g|sigma_actor|sigma_block)\."))

# ╔═╡ 3179b5dd-f824-5cf8-9106-9f6449aa34e5
md" R (mean, sd): `g` 0.25, 0.51; 0.66, 0.41; 0.01, 0.59; 0.66, 0.56; `sigma_actor` 1.41, 0.48; 0.90, 0.40; 1.86, 0.55; 1.59, 0.62; `sigma_block` 0.40, 0.32; 0.42, 0.33; 0.29, 0.26; 0.47, 0.38."

# ╔═╡ 9cadc450-46a1-5011-9515-fb7410a49305
md" #### Julia code snippet 14.22"

# ╔═╡ 9867cd2b-4a15-5795-8d4f-4bbafb2133a9
begin
	# Mean of each actor in each treatment (actors × treatments)
	pl = [mean(chimpanzees.pulled_left[(chimpanzees.actor .== j) .& (chimpanzees.treatment .== k)])
		for j in 1:7, k in 1:4]

	# Posterior predictions, for block 5
	p14_3 = let post = post14_3
		[logistic.(post[:, "g.$k"] .+ post[:, "alpha.$j.$k"] .+ post[:, "beta.5.$k"])
			for j in 1:7, k in 1:4]
	end
end;

# ╔═╡ 707d6930-d83a-5bf3-81fa-abd56f194251
md" Blue: observed proportions. Black: posterior predictions with 89% intervals. Open points: no partner. Filled points: partner."

# ╔═╡ 3f5a7ffd-a3b2-579b-9e26-1730845f53ff
let
	f = Figure(size = (1100, 450))
	ax = Axis(f[1, 1]; ylabel = "proportion left lever", limits = (-0.2, 28.5, -0.02, 1.15),
		yticks = [0, 0.5, 1], xticksvisible = false, xticklabelsvisible = false, xgridvisible = false)
	hlines!(ax, [0.5]; color = :grey, linestyle = :dash)
	vlines!(ax, 4 .* (1:6) .+ 0.5; color = :grey, linewidth = 0.5)
	x(j, k) = 4 * (j - 1) + k
	for (p, offset, color) in [(pl, -0.1, :darkblue), (mean.(p14_3), 0.1, :black)]
		for j in 1:7
			for ks in ([1, 3], [2, 4])
				lines!(ax, x.(j, ks) .+ offset, p[j, ks]; color, linewidth = 2)
			end
			for k in 1:4
				color == :black && rangebars!(ax, [x(j, k) + offset], PI(p14_3[j, k])...; color)
				scatter!(ax, [x(j, k) + offset], [p[j, k]]; color = k <= 2 ? :white : color,
					strokecolor = color, strokewidth = 2, markersize = 11)
			end
		end
	end
	text!(ax, 4 .* (0:6) .+ 2.5, fill(1.12, 7); text = ["actor $j" for j in 1:7],
		align = (:center, :top))
	for (k, label) in enumerate(["R/N", "L/N", "R/P", "L/P"])
		text!(ax, k - 0.22, pl[1, k]; text = label, fontsize = 12, align = (:right, isodd(k) ? :top : :bottom))
	end
	f
end

# ╔═╡ 0add518a-b640-5b1b-a3e6-a5472975b8b5
md" ## 14.3 - Instruments and causal designs."

# ╔═╡ 38cc9386-25e5-53dc-8a40-48df3ebe9123
md" ### 14.3.1 - Instrumental variables."

# ╔═╡ e74e7bbd-488b-522f-80c2-5ecce45171cd
md" #### Julia code snippet 14.23"

# ╔═╡ c4d5669a-5941-5eb2-84ab-6a5ea2c740ce
md" `E` is education, `W` wages, `Q` the quarter of birth and `U` an unobserved confound. In this simulation `E` has no influence on `W`."

# ╔═╡ 5e6235fd-eb80-57b1-a1e9-9e120e5bae5b
function sim_wages(; b_U, b_E, N = 500)
	U = rand(Normal(), N)
	Q = rand(1:4, N)
	E = rand.(Normal.(U .+ Q))
	W = rand.(Normal.(b_U .* U .+ b_E .* E))
	(; N, W = zscore(W), E = zscore(E), Q = zscore(Q))
end

# ╔═╡ a68042d9-88ac-5c5e-b807-9644bb74d672
data14_4 = let
	# The data of R's 14.23 (set.seed(73)), standardized, so the estimates can be compared with
	# the book. In Julia: data14_4 = sim_wages(b_U = 1, b_E = 0)
	W = [
		0.1725, 0.5836, -0.4024, -0.4424, -0.7803, -0.0146, 1.2585, 1.6745, 0.4386, 0.2858, 0.7984, 1.6872, 0.3649, 1.3746, -1.3314,
		-1.6951, 1.1234, -1.2011, -0.1895, 0.1863, 0.9814, 0.0042, -0.4294, -1.5542, 0.5141, 1.5781, 0.4650, -1.0124, 1.6391, -1.4675,
		0.6301, 0.3009, 0.2986, 0.5692, -0.6639, 0.5202, 0.7608, 0.0959, 2.0263, 1.0908, 0.0031, 0.5884, 0.2520, 0.7313, -0.0215,
		-0.1856, 0.6820, 2.5297, 0.8645, 0.2772, 2.6172, 0.2420, 0.5402, 0.8836, -0.5160, -1.4931, 0.0964, 1.2190, -1.3725, 0.4863,
		0.0481, 0.0874, 1.7108, -0.7818, -1.1252, -1.8335, -1.6588, 1.2660, -2.3012, -1.1451, 2.1870, 0.0595, 0.3649, -0.1165, 1.6598,
		-1.4815, 0.6674, 0.2030, -1.2294, -0.2638, -1.2989, -0.1847, -1.7003, -0.3097, -1.2558, 1.0317, -0.1687, 1.3513, -1.5057, -1.5456,
		1.0678, -0.5841, -1.2022, 0.7814, 0.4625, 0.4781, -0.9856, 1.2095, -1.2260, -1.3259, 1.4798, 0.1015, 0.0132, 0.2147, 0.7332,
		1.1016, 0.0380, 0.0514, 0.4532, -0.7248, 0.5595, -0.2954, -2.4400, 0.3548, 0.8533, 0.2196, -0.6170, 1.0587, 0.1813, 0.9799,
		-0.4737, -0.6987, -0.9228, 0.9838, 0.9483, 1.1149, 0.1148, 2.2907, 0.8170, -1.7122, 0.2221, 0.8942, 0.8586, -0.2043, 0.4144,
		-0.8853, -0.1583, 2.1549, -0.3916, -0.9876, -0.4801, -0.1911, -1.1038, 0.3826, -0.6195, 0.1185, -1.3911, 0.5670, 0.1227, -0.8638,
		0.3844, 1.3365, -1.6592, 0.5492, -0.6718, 1.1049, 1.1472, 0.3841, 2.1817, -0.2551, -0.2169, 1.6310, -0.2026, -0.9981, 1.8501,
		0.5312, -0.5616, 0.6051, 1.4566, -1.8512, 0.2158, -1.2122, -0.7603, -0.8543, -0.6096, -1.7631, -0.1513, -1.1982, 1.0191, -0.6583,
		-0.8178, 0.5435, 1.5435, -0.4075, 0.4105, -1.2239, -0.5818, 0.6480, -0.7269, 1.4666, 0.4271, 0.1464, -0.4216, 0.7915, -0.5312,
		0.0381, -1.1566, -0.1609, -0.3745, 0.1524, -0.0796, 0.5404, -1.2416, -1.0129, 1.5152, -0.1750, 0.6332, -0.8671, 0.4784, -2.0775,
		0.9649, -0.2897, 0.4318, 0.2379, 1.2312, -0.9610, 1.5926, 1.7608, 0.3438, -1.1913, 0.4096, -0.0843, -0.8155, -0.3863, 0.1830,
		0.8113, 0.1727, -0.1987, -0.0165, -1.2731, -0.5855, 0.8279, 0.4293, 0.0704, -0.7534, 0.0003, 0.6425, 0.9675, 0.5050, 1.2052,
		-0.7165, -1.0179, -0.9575, -1.4996, -1.9558, -1.7489, 1.3524, 1.7696, 2.3240, 1.0062, -0.8477, -0.5895, -0.7720, -1.0283, 1.0842,
		-0.2618, 0.7109, 1.2559, -1.0714, -0.6160, -0.6992, 1.5494, 0.4205, -0.6491, -0.2308, 0.2846, -0.1683, -1.0063, 0.4035, 0.8242,
		-0.7109, 1.5932, -1.5887, 0.1200, 0.9171, -0.6146, -0.1768, -0.8623, -0.2387, -0.8595, 0.1086, -0.6243, 1.5054, -0.1126, -0.8528,
		-0.9265, 1.7181, 0.4436, 0.1528, 2.1128, -0.8728, -0.8401, -1.1482, -0.2879, -0.5952, -0.1372, -2.9278, 0.6793, -2.1602, -1.3365,
		-0.1343, -0.1081, 0.0212, -2.5805, -0.1277, 1.7842, 2.2464, -0.1794, -0.1700, 0.6224, 1.4088, 0.4524, -0.5265, 0.0335, -0.7208,
		-0.0158, -1.2927, 0.2259, 2.0508, 0.9449, -1.2716, -1.0146, 0.1092, -0.5797, -1.3442, 1.5087, 0.1819, 2.1575, -1.0902, -0.0014,
		0.8071, 0.6571, -0.9082, -0.6826, -1.1536, 0.6689, -0.8395, -0.3957, -0.3460, -0.1235, -0.4862, -0.2206, -0.8745, 0.6549, -0.8636,
		0.9967, -0.4560, -0.6031, 0.3211, 1.0867, -1.8001, 1.0290, -0.9637, 1.1090, -1.4014, -0.6504, -1.6523, -0.4543, -0.1800, 0.5088,
		0.4751, 0.1227, 0.8828, 0.6896, 0.2051, -0.9818, 1.4624, -0.5751, -1.0079, -0.0759, 0.1376, 0.2848, -1.0237, 0.6716, -2.4775,
		-0.0320, -0.6924, -0.3820, -0.9710, -0.5391, 1.6487, -1.1374, 1.6763, 0.6516, 2.7052, 0.0487, 0.7952, -0.2246, 1.1751, -0.7696,
		-0.3766, 0.0530, -0.4133, -0.0319, 1.5242, 0.1630, -1.0971, 0.7912, 0.2931, 2.2668, -0.6026, 0.6363, -0.2999, -0.1267, -0.3035,
		-0.6055, -0.5329, 0.4466, 0.2447, 0.7790, 0.7126, -0.4774, -1.5924, -1.5654, 0.8103, -0.2426, -1.4283, 0.0118, 1.0358, 1.1652,
		0.9535, -0.7603, 0.1158, 0.1391, -0.5303, 0.0116, 0.4026, 0.0837, 1.3642, -1.9454, -1.4873, -1.6787, 0.5797, 0.3174, 0.4797,
		-0.2436, 0.6824, 0.2105, 0.5382, -1.1065, -1.6542, 1.1706, 1.1841, -0.8679, 1.4857, -0.9131, -1.4620, 0.6749, -0.3635, -0.3545,
		0.5229, -1.2691, 1.6834, 0.8019, 0.5287, 0.6298, -0.1427, -1.2736, 0.7613, -1.5956, -0.0421, -1.4535, 1.0408, 0.1365, -0.3930,
		0.2941, 0.0203, -1.4489, 1.2348, 0.6353, 1.1829, -0.2101, 0.9151, -1.2264, 1.2319, -1.7598, -2.7825, -0.3669, -0.3713, -0.3387,
		-0.5373, 0.4743, -0.4995, -0.6636, -1.2686, 0.7156, -0.6444, 1.1239, -0.1596, -0.8918, 0.7473, 0.6677, -0.1019, 0.2949, 0.8792,
		1.0810, 0.4214, -0.5958, 0.1472, -0.9323
	]
	E = [
		-0.5747, -1.0882, -0.0185, 0.9783, 0.0939, 0.6509, 0.7139, 1.4757, 1.0356, -1.2720, 1.5342, 1.2580, -0.8213, 0.9514, -2.1583,
		0.3474, 2.3188, -0.0591, -1.9145, -1.2169, -0.5604, -0.6597, -0.8304, -0.4220, 0.2643, 0.0643, -0.5640, 0.2234, -1.0336, -0.0901,
		-0.6522, 1.3263, -0.4904, 0.4155, -0.3839, 0.4891, -0.0061, -0.4583, 0.4694, -1.0160, -0.1571, 0.6000, 1.4327, 0.1776, -0.8776,
		1.4924, 1.1263, 1.3915, -0.1883, -0.7951, 0.9563, -0.5112, 2.2216, 0.8653, -0.0939, -1.7545, -1.2090, 1.5148, -1.1627, 0.9394,
		-0.3221, -1.2101, 0.7763, -1.2421, -1.6435, -1.3550, 0.7917, 1.5276, -0.5762, -2.0519, 2.0684, -0.3620, -0.0521, -0.5729, 0.7334,
		0.7391, 1.0646, 0.1994, -0.8805, -0.9708, -0.4909, 0.8806, 0.8517, 0.5184, -0.3066, 0.1749, -1.3753, 0.7502, -1.4795, -1.1824,
		0.2676, -1.9133, -0.8106, 1.1993, 1.1637, 1.6981, -1.7451, -0.4250, -1.1561, -0.6698, -0.0552, 0.8576, 0.9055, 0.4390, -0.8416,
		-1.0616, -0.0920, 0.8354, 0.5899, 0.1785, -0.1533, 1.1410, -0.5934, -0.0224, 0.3759, -0.1690, 1.2681, 0.1647, 1.1985, 1.2617,
		0.1846, 0.2667, -0.4766, 1.0176, 2.4136, -0.3903, -0.2987, 1.7875, 1.2094, -1.8286, 0.3004, 0.9625, 1.1091, -1.7318, -0.5922,
		0.3839, 0.2466, 0.8260, 0.0183, -0.3433, 1.0638, 0.4730, 0.5801, -1.8145, 0.2215, 0.0102, 0.2071, -1.5476, -0.7159, -1.5606,
		0.3578, -0.7295, -1.9108, 0.9186, -1.7612, -0.4214, 2.6345, -0.7434, -0.3083, 0.3847, 1.1918, -0.1267, -1.0949, 0.8169, 1.0940,
		1.1480, -1.0129, -1.2912, -1.9210, -0.2420, -2.0305, -1.3602, -0.4908, 0.5343, -0.7342, -0.7761, 0.0772, -0.8666, -1.1904, 0.8001,
		-1.3092, 0.8256, 0.2653, 0.2978, 0.5091, 0.5261, -0.8621, -1.0561, -0.0148, 0.7860, 0.4539, -0.0894, -0.8437, 0.6915, -0.0498,
		-0.8028, -0.3564, -0.4168, -1.6530, -0.7941, -0.6779, 0.4627, -0.0682, -1.7174, 1.0247, -0.0040, 1.6367, -1.1339, 0.7116, -2.2373,
		1.5709, -1.0271, 0.6951, 0.3145, 1.9146, 0.7134, -0.4818, 1.8151, -0.6149, -0.7069, 0.4275, -0.0016, -1.0722, 0.6327, 1.5058,
		0.0137, -0.4946, -1.0657, 0.4782, 1.5658, 0.8285, 1.4100, 0.3584, -0.5448, -0.5075, -1.0275, 0.4209, 1.5312, 0.3876, -0.6300,
		-0.1432, -1.7869, -0.3630, -0.8138, -2.8611, 1.4316, -0.1002, 0.5733, -0.8193, -0.6404, -0.9055, 0.0549, -0.3609, -0.5170, 0.3372,
		0.1340, -0.7953, -0.0969, 0.8546, 0.2385, -0.1304, 0.3284, 1.5802, 1.7740, 1.4727, 0.0891, 1.1257, 0.8885, -0.1383, -1.2821,
		-1.3202, 0.1967, -0.6043, 0.3738, 1.1501, 0.5824, 0.8237, -1.2019, -0.5156, -0.3737, -0.1962, -0.2936, -0.1782, -0.5958, 0.1489,
		0.3484, 1.1893, -0.1928, 0.1678, 0.7741, 0.0796, 0.0776, 0.0340, -1.4732, 0.0820, 1.4874, -1.4146, 0.2942, -0.7192, 0.7824,
		0.8348, -0.6977, -0.1319, 0.1943, -1.1496, -0.3451, 2.6617, 0.2062, -0.3484, 2.0002, -0.5750, 0.4950, -1.3389, -1.2883, 0.4751,
		0.0118, -1.8112, -0.0756, 0.2918, 1.6712, -0.6179, -2.8514, -0.1844, -0.5059, -1.0403, 0.4122, 0.4470, 0.7591, -1.0824, -0.4619,
		-0.7661, -1.1783, 0.1613, -0.8748, -1.3189, 0.6487, -0.4792, -0.1863, -1.3689, 1.5724, -0.2563, 0.0301, -1.1124, 0.5207, 1.4449,
		-0.1137, -0.3446, 0.4118, -0.4110, 1.4263, -1.5309, 0.9719, 0.6393, 0.9543, -1.3073, 0.4570, -0.4555, 0.7201, -1.6722, 0.4456,
		-0.1996, -2.2531, 0.6231, -0.8623, 1.1172, 1.0928, -0.5086, 0.2461, -2.1255, -0.3394, -1.1615, -0.1258, -1.1041, 2.3688, -0.4435,
		0.1722, -0.1071, 0.5083, 0.1615, -0.0925, 0.9698, 1.1238, 0.6227, 0.3227, 0.3958, 0.0103, 1.2033, -1.0182, 2.8880, -0.1582,
		-1.8972, -0.8241, 0.7367, -0.5321, 0.2648, 0.3142, 0.9431, -0.8418, 0.9455, 1.1125, 0.2340, -0.6198, 0.0307, -0.0808, -0.3451,
		0.1685, -1.0251, -0.0884, 0.0431, 0.2719, -0.2119, 0.6924, 0.8672, -1.9639, 1.5028, 1.2407, -0.1867, -0.1530, -0.7256, 0.3771,
		-0.4964, -0.7142, 0.8470, 0.7118, -0.2368, 0.7799, 0.3316, 0.0708, 1.0684, -1.6060, -1.5188, -1.0348, -0.4862, 0.2130, 0.5500,
		1.3756, 0.4856, 0.2749, -0.1925, -0.9051, -1.8211, 2.8475, 1.1730, 0.0523, -0.0501, 1.2112, 0.1395, 0.8615, 0.1279, 0.0838,
		-0.1899, -0.0849, 0.5095, -0.0525, 0.2101, -0.6200, 0.1557, -0.2283, 0.5330, -0.4894, -1.4776, -2.7132, 0.3088, -0.6499, 0.3063,
		0.5707, 1.6694, 0.0739, -0.6259, -0.6903, 1.6447, 0.4236, 2.3908, -1.5395, 1.0378, 0.1697, -1.7941, 0.1303, 0.6410, 0.8323,
		-0.0501, 0.1904, 0.7326, 0.9630, -2.3747, 1.3916, -0.1981, 0.5889, 2.0316, -2.7218, 0.7112, -0.8485, 1.2457, -0.6606, 1.3435,
		0.3435, -0.4203, -0.3991, -0.4757, 0.2427
	]
	Q = parse.(Int, collect(
		"1133442331441414421113323312131422224221133214332211433214231211324222421134421244342313321133432113" *
		"1444134324233341422423134123414343322342344142312131222141133124342211113414421422344431333122211222" *
		"1141442132323344341333234322344431224321412214221211122412312244424422123343214343224442123222222424" *
		"4113124214233144121421422412112141134334131242221334443444232141333311222433342434131341431141134333" *
		"3344313331343244331114344313431114342332143424344312121143441122434212434213224412241331322132241441"))
	(N = 500, W, E, Q = zscore(Q))
end;

# ╔═╡ c895c260-b6d6-5e4e-806c-9d8829456f67
md" #### Julia code snippet 14.24"

# ╔═╡ d3068d1e-5208-5689-81f8-92a2d535d16d
md"""
The Stan model `stan14_4` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
}
parameters {
	real aW;
	real bEW;
	real<lower=0> sigma;
}
model {
	aW ~ normal(0, 0.2);
	bEW ~ normal(0, 0.5);
	sigma ~ exponential(1);
	W ~ normal(aW + bEW * E, sigma);
}
```
"""

# ╔═╡ a721db3e-c1e9-5718-87f0-c042fe023b24
begin
	struct M14_4
		W::Vector{Float64}
		E::Vector{Float64}
		Q::Vector{Float64}
	end

	(m::M14_4)(θ) = logpdf(Normal(0, 0.2), θ.aW) + logpdf(Normal(0, 0.5), θ.bEW) +
		logpdf(Exponential(1), θ.sigma) + sum(logpdf.(Normal.(θ.aW .+ θ.bEW .* m.E, θ.sigma), m.W))

	m14_4 = M14_4(data14_4.W, data14_4.E, data14_4.Q)
	t14_4 = as((aW = asℝ, bEW = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 54c87634-f3d3-5131-945c-d9043cf6eeab
r14_4 = dhmc_sample(m14_4, t14_4; rng = Xoshiro(144));

# ╔═╡ 49986b24-0373-5985-9559-be24427fbb82
dhmc_summary(r14_4)

# ╔═╡ cc0baf84-288b-5c10-ac91-863cce02896a
md" The confound makes it look like education increases wages: `bEW` is clearly positive."

# ╔═╡ 27cb6c0a-dfe6-5072-af93-bac6f6e8e024
md" #### Julia code snippet 14.25"

# ╔═╡ d84c4e55-0548-52bb-a33f-bad274f7c6ef
md"""
The Stan model `stan14_5` of the CmdStan notebook. The same data as m14.4:

```stan
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
	vector[N] Q;
}
parameters {
	real aW;
	real bEW;
	real bQW;
	real<lower=0> sigma;
}
model {
	aW ~ normal(0, 0.2);
	bEW ~ normal(0, 0.5);
	bQW ~ normal(0, 0.5);
	sigma ~ exponential(1);
	W ~ normal(aW + bEW * E + bQW * Q, sigma);
}
```
"""

# ╔═╡ 03ba1fca-533b-5be4-a6f5-c85f1fcd0ad0
begin
	m14_5(θ) = logpdf(Normal(0, 0.2), θ.aW) + logpdf(Normal(0, 0.5), θ.bEW) + logpdf(Normal(0, 0.5), θ.bQW) +
		logpdf(Exponential(1), θ.sigma) +
		sum(logpdf.(Normal.(θ.aW .+ θ.bEW .* m14_4.E .+ θ.bQW .* m14_4.Q, θ.sigma), m14_4.W))
	t14_5 = as((aW = asℝ, bEW = asℝ, bQW = asℝ, sigma = asℝ₊))
end;

# ╔═╡ 77601a1a-21c0-5f00-abfe-6e5485d41777
r14_5 = dhmc_sample(m14_5, t14_5; rng = Xoshiro(145));

# ╔═╡ 3790a068-9c83-5579-a2c0-53b7519472bf
dhmc_summary(r14_5)

# ╔═╡ 2132ced4-7d7e-56d5-99ef-bbc4d38ad674
md" Adding the instrument `Q` as a predictor makes it worse: the bias of `bEW` is larger."

# ╔═╡ 8e951b8f-4108-5e22-a631-652a3be768ba
md" #### Julia code snippet 14.26"

# ╔═╡ d0b726db-bd4f-57d5-862d-9ec23028f8b6
md"""
The Stan model `stan14_6` of the CmdStan notebook. The two outcomes of each person are bivariate normal:

```stan
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
	vector[N] Q;
}
parameters {
	real aW;
	real aE;
	real bEW;
	real bQE;
	corr_matrix[2] Rho;
	vector<lower=0>[2] Sigma;
}
model {
	[aW, aE] ~ normal(0, 0.2);
	[bEW, bQE] ~ normal(0, 0.5);
	Rho ~ lkj_corr(2);
	Sigma ~ exponential(1);
	{
		array[N] vector[2] WE;
		array[N] vector[2] mu;
		for (i in 1:N) {
			WE[i] = [W[i], E[i]]';
			mu[i] = [aW + bEW * E[i], aE + bQE * Q[i]]';
		}
		WE ~ multi_normal(mu, quad_form_diag(Rho, Sigma));
	}
}
```
"""

# ╔═╡ 86ce98f6-eb88-5cbc-9080-3a7cd1f45ce7
begin
	function (m::M14_4)(θ, ::Val{:instrument})
		(; aW, aE, bEW, bQE, L_Rho, Sigma) = θ
		L = Diagonal(Sigma) * L_Rho'
		lp = logpdf(Normal(0, 0.2), aW) + logpdf(Normal(0, 0.2), aE) + logpdf(Normal(0, 0.5), bEW) +
			logpdf(Normal(0, 0.5), bQE) + logpdf(LKJCholesky(2, 2, 'U'), Cholesky(L_Rho)) +
			sum(s -> logpdf(Exponential(1), s), Sigma)
		for i in eachindex(m.W)
			lp += mvnormal_chol_logpdf([m.W[i], m.E[i]], [aW + bEW * m.E[i], aE + bQE * m.Q[i]], L)
		end
		lp
	end

	m14_6 = θ -> m14_4(θ, Val(:instrument))
	t14_6 = as((aW = asℝ, aE = asℝ, bEW = asℝ, bQE = asℝ, L_Rho = corr_cholesky_factor(2),
		Sigma = as(Vector, asℝ₊, 2)))
end;

# ╔═╡ e4bb5f7e-763f-5843-b820-1525bbf66df8
begin
	init14_6 = (aW = 0.0, aE = 0.0, bEW = 0.0, bQE = 0.0, L_Rho = UpperTriangular([1.0 0.0; 0.0 1.0]),
		Sigma = [1.0, 1.0])
	r14_6 = dhmc_sample(m14_6, t14_6; rng = Xoshiro(146), init = init14_6)
	post14_6 = posterior_df(r14_6)
	add_corr!(post14_6, "L_Rho", "Rho")
end;

# ╔═╡ 3af5004b-56bd-50bc-8aed-2d22d6d2761e
dhmc_summary(select(post14_6, [:aE, :aW, :bQE, :bEW, Symbol("Rho.1.2"), Symbol("Sigma.1"), Symbol("Sigma.2")]))

# ╔═╡ 03db165e-60b9-5f98-b650-308f48e981e8
md" Now `bEW` is about 0, as in the simulation. The positive correlation in `Rho` shows the confound."

# ╔═╡ a20679d0-9678-5af6-a210-8b9d92b741fa
md" #### Julia code snippets 14.27 and 14.28"

# ╔═╡ 50717fa3-faad-5e70-a402-ec8974e8682b
md" Another simulation: education has a positive influence, but the confound hides it. The same models, with new data."

# ╔═╡ b83559b5-2218-5ff7-97eb-f9a66ac118bc
begin
	data14_4x = let
		# The data of R's 14.28 (set.seed(73)), standardized. In Julia:
		#   data14_4x = sim_wages(b_U = -1, b_E = 0.2)
		W = [
			0.2478, -0.0563, -0.6150, -0.0922, 0.3700, -0.0852, -0.6898, -1.8025, -1.5546, -0.6864, 2.4433, 0.8545, -1.7495, 1.0191, -1.2766,
			0.0791, 0.2047, -1.1505, -1.9716, 1.1743, -0.3094, -0.2269, 0.6900, -1.3244, -0.4980, -0.2622, 1.4794, 0.1945, -1.1107, 0.2854,
			-1.5552, -0.7803, 1.5668, 0.0732, -1.7181, 0.2255, 1.8450, -0.0403, -0.7741, 1.0807, -1.9053, -0.2574, -1.3292, -0.2955, 0.3859,
			-0.2908, 0.3165, -0.7448, -1.4563, 0.3160, -1.0277, -0.6775, 0.9385, -0.6775, 0.1565, -0.1628, 0.3487, -0.4669, 0.5938, 1.0329,
			-1.7939, 0.3785, -0.5618, -0.4242, 0.9421, 0.4927, -0.4062, -1.0316, -0.6879, 0.1041, 0.7441, 0.0745, -0.8480, 1.1212, 1.1756,
			0.3579, 0.3789, -0.4063, 0.0879, 1.7958, 1.2540, 1.5215, -0.9417, -0.1800, -1.4836, 1.8104, 1.2669, 0.5564, -0.3389, 0.8769,
			0.9404, -0.4820, -0.7329, -0.5251, 0.4617, -0.9629, 1.1150, -0.1030, 1.4216, 0.9119, 0.9911, 0.3068, -0.2602, 0.8041, 1.9030,
			-0.0657, 1.1719, -1.2342, -0.9952, 0.6578, 1.4730, -0.1473, -0.6787, 0.2684, -0.0695, -1.4481, -0.3286, 0.8298, -0.8415, 1.4905,
			-0.9518, 0.2389, -1.2726, 0.4699, -0.4798, -0.5294, 0.1092, 0.4919, 1.4958, 0.4424, 0.8595, -1.0835, 1.5718, 1.7975, 1.1301,
			-1.5204, -1.2864, 0.7024, -0.5652, -1.9566, 0.1363, 1.0545, -0.9013, 1.4072, 0.4725, 1.0056, -1.5688, -1.2548, 0.9701, -0.2992,
			0.9572, 0.1522, 1.5628, -1.0732, 1.0023, 1.1802, -0.3375, -0.1805, 0.9262, -1.0809, -0.4794, 0.0351, 0.0780, 0.9148, -1.3788,
			0.4546, -1.1237, 0.8362, 1.1845, -1.8949, 0.5625, 0.3107, -1.6475, 0.7412, -0.3148, -0.0429, -0.9121, 1.2374, 0.6391, 0.4602,
			0.6068, -0.9194, 1.1926, 0.1722, 0.8616, -0.7859, 1.3859, -0.1255, 0.8339, -0.3194, 0.6915, -0.4323, -0.4508, -2.4858, -0.5721,
			-0.2641, -1.2548, -0.9454, 0.9423, -0.1351, -1.5895, -0.1251, 2.3191, 0.6159, 1.5664, 1.8658, -2.5244, -0.4737, -0.7206, 1.5775,
			-0.5056, -0.2637, -0.6904, -0.8862, 0.9824, -0.2636, -0.2609, 0.3084, -0.3512, 1.8898, 1.8152, -0.3949, 0.9390, -0.0569, 0.0683,
			1.3744, -1.1722, 1.2914, -0.1421, -1.0258, 0.0958, 0.7501, -0.2435, -0.0626, -0.6324, 0.2615, -0.6455, -0.5359, 0.7975, 1.1168,
			1.7502, 0.3954, 1.2225, -0.7963, 1.2150, -1.8709, 0.9886, 2.6563, 0.7686, 0.8582, -0.8743, -1.2742, -1.3350, -0.8908, -0.5039,
			-0.1126, 1.1136, 1.5932, -0.5011, -1.7405, -0.0502, 0.1068, -0.8404, -1.4087, -0.8750, 0.9738, 0.2017, -0.0398, -2.8092, -0.1660,
			-0.9123, 1.7297, 1.5219, 0.2508, 0.7576, 0.5202, -2.9601, 0.1122, 0.9534, -0.5358, 0.0526, -0.9219, 1.1200, 0.2239, -0.2279,
			1.1642, 0.4857, 1.3455, -0.0563, -0.3464, -1.1964, -1.1352, -0.7427, 1.3099, -0.8093, -1.7663, -1.5765, -0.6059, -1.0121, 0.0496,
			-1.3728, -0.5291, 0.6825, -1.7800, 0.1609, 0.1502, 0.9979, -1.9264, -1.6892, -1.0128, -0.1448, 2.1292, 0.4420, 0.8837, -1.1715,
			0.5505, 0.9759, -2.2141, -1.2746, 1.0117, -1.3941, -0.9133, 1.7268, -0.6633, 0.4490, 1.4473, 0.0052, 1.0121, -1.1525, -0.8702,
			0.3406, -0.6900, -0.2855, 1.6868, -1.1292, 0.4180, 1.2539, 1.0485, 1.1915, -1.1370, -0.6396, -1.0117, 0.6747, -0.8747, 0.7974,
			0.2630, 0.5377, 0.1510, 0.6778, 0.0352, 0.7638, 1.5601, 0.1403, -0.6365, -0.0382, 0.0998, 1.6254, -2.0216, 1.1230, -0.7848,
			-0.9765, 2.1780, -0.2500, -0.9531, 0.1030, -3.4472, 1.9788, -0.9651, -1.1776, 0.6747, 0.6299, -0.3378, -0.2776, -0.9860, -0.0275,
			0.5199, -0.2009, -0.8725, -2.0181, 0.4070, -0.3673, -0.8647, 1.0766, 0.1155, 1.0020, -0.1719, 0.5085, 0.3121, 0.3008, -0.1486,
			0.0813, 0.7551, 0.7019, -0.2643, -0.6489, -0.4070, 0.8387, 0.7982, 0.4465, 0.1869, -0.3011, 0.7577, 0.6998, 0.4478, 0.6736,
			-0.6271, 0.8340, -0.3748, 1.2291, -0.5261, 0.8523, 0.7434, -0.6119, 0.1901, 0.3454, -0.8277, 0.0007, -0.6504, 0.1406, 2.2783,
			-0.2197, 0.8434, 0.6927, 1.4340, -0.5537, -0.4469, -1.0495, 0.5787, 0.7692, 1.5996, -1.0625, 0.1117, -2.0334, 0.4115, -0.6180,
			0.5235, -0.1862, 0.9496, 1.5058, -1.5534, -0.5442, -1.2859, 0.0426, 0.1122, 0.0115, 0.2259, 0.7741, -0.1112, 0.1683, -0.4709,
			0.9848, 0.1678, -0.8166, 0.1864, 0.8284, -0.3564, 0.7457, -0.0760, 0.6666, 0.3237, -0.2795, -0.1769, 0.6734, -0.2276, 0.1489,
			-0.1456, -0.3944, -1.3989, -0.8660, 0.7306, 1.7519, 0.2866, -0.0816, 0.5081, 0.1602, -0.8790, -0.8497, -0.8568, -1.7042, 1.1082,
			-0.3426, -0.6562, -1.3786, 1.6962, -0.8108, 1.7779, -0.1396, -0.9869, -1.4198, -0.0480, 0.3822, -0.9719, -1.2088, 0.2064, -0.3819,
			-0.8189, -0.6476, 1.1982, 0.9949, -2.4820
		]
		E = [
			-0.5747, -1.0882, -0.0185, 0.9783, 0.0939, 0.6509, 0.7139, 1.4757, 1.0356, -1.2720, 1.5342, 1.2580, -0.8213, 0.9514, -2.1583,
			0.3474, 2.3188, -0.0591, -1.9145, -1.2169, -0.5604, -0.6597, -0.8304, -0.4220, 0.2643, 0.0643, -0.5640, 0.2234, -1.0336, -0.0901,
			-0.6522, 1.3263, -0.4904, 0.4155, -0.3839, 0.4891, -0.0061, -0.4583, 0.4694, -1.0160, -0.1571, 0.6000, 1.4327, 0.1776, -0.8776,
			1.4924, 1.1263, 1.3915, -0.1883, -0.7951, 0.9563, -0.5112, 2.2216, 0.8653, -0.0939, -1.7545, -1.2090, 1.5148, -1.1627, 0.9394,
			-0.3221, -1.2101, 0.7763, -1.2421, -1.6435, -1.3550, 0.7917, 1.5276, -0.5762, -2.0519, 2.0684, -0.3620, -0.0521, -0.5729, 0.7334,
			0.7391, 1.0646, 0.1994, -0.8805, -0.9708, -0.4909, 0.8806, 0.8517, 0.5184, -0.3066, 0.1749, -1.3753, 0.7502, -1.4795, -1.1824,
			0.2676, -1.9133, -0.8106, 1.1993, 1.1637, 1.6981, -1.7451, -0.4250, -1.1561, -0.6698, -0.0552, 0.8576, 0.9055, 0.4390, -0.8416,
			-1.0616, -0.0920, 0.8354, 0.5899, 0.1785, -0.1533, 1.1410, -0.5934, -0.0224, 0.3759, -0.1690, 1.2681, 0.1647, 1.1985, 1.2617,
			0.1846, 0.2667, -0.4766, 1.0176, 2.4136, -0.3903, -0.2987, 1.7875, 1.2094, -1.8286, 0.3004, 0.9625, 1.1091, -1.7318, -0.5922,
			0.3839, 0.2466, 0.8260, 0.0183, -0.3433, 1.0638, 0.4730, 0.5801, -1.8145, 0.2215, 0.0102, 0.2071, -1.5476, -0.7159, -1.5606,
			0.3578, -0.7295, -1.9108, 0.9186, -1.7612, -0.4214, 2.6345, -0.7434, -0.3083, 0.3847, 1.1918, -0.1267, -1.0949, 0.8169, 1.0940,
			1.1480, -1.0129, -1.2912, -1.9210, -0.2420, -2.0305, -1.3602, -0.4908, 0.5343, -0.7342, -0.7761, 0.0772, -0.8666, -1.1904, 0.8001,
			-1.3092, 0.8256, 0.2653, 0.2978, 0.5091, 0.5261, -0.8621, -1.0561, -0.0148, 0.7860, 0.4539, -0.0894, -0.8437, 0.6915, -0.0498,
			-0.8028, -0.3564, -0.4168, -1.6530, -0.7941, -0.6779, 0.4627, -0.0682, -1.7174, 1.0247, -0.0040, 1.6367, -1.1339, 0.7116, -2.2373,
			1.5709, -1.0271, 0.6951, 0.3145, 1.9146, 0.7134, -0.4818, 1.8151, -0.6149, -0.7069, 0.4275, -0.0016, -1.0722, 0.6327, 1.5058,
			0.0137, -0.4946, -1.0657, 0.4782, 1.5658, 0.8285, 1.4100, 0.3584, -0.5448, -0.5075, -1.0275, 0.4209, 1.5312, 0.3876, -0.6300,
			-0.1432, -1.7869, -0.3630, -0.8138, -2.8611, 1.4316, -0.1002, 0.5733, -0.8193, -0.6404, -0.9055, 0.0549, -0.3609, -0.5170, 0.3372,
			0.1340, -0.7953, -0.0969, 0.8546, 0.2385, -0.1304, 0.3284, 1.5802, 1.7740, 1.4727, 0.0891, 1.1257, 0.8885, -0.1383, -1.2821,
			-1.3202, 0.1967, -0.6043, 0.3738, 1.1501, 0.5824, 0.8237, -1.2019, -0.5156, -0.3737, -0.1962, -0.2936, -0.1782, -0.5958, 0.1489,
			0.3484, 1.1893, -0.1928, 0.1678, 0.7741, 0.0796, 0.0776, 0.0340, -1.4732, 0.0820, 1.4874, -1.4146, 0.2942, -0.7192, 0.7824,
			0.8348, -0.6977, -0.1319, 0.1943, -1.1496, -0.3451, 2.6617, 0.2062, -0.3484, 2.0002, -0.5750, 0.4950, -1.3389, -1.2883, 0.4751,
			0.0118, -1.8112, -0.0756, 0.2918, 1.6712, -0.6179, -2.8514, -0.1844, -0.5059, -1.0403, 0.4122, 0.4470, 0.7591, -1.0824, -0.4619,
			-0.7661, -1.1783, 0.1613, -0.8748, -1.3189, 0.6487, -0.4792, -0.1863, -1.3689, 1.5724, -0.2563, 0.0301, -1.1124, 0.5207, 1.4449,
			-0.1137, -0.3446, 0.4118, -0.4110, 1.4263, -1.5309, 0.9719, 0.6393, 0.9543, -1.3073, 0.4570, -0.4555, 0.7201, -1.6722, 0.4456,
			-0.1996, -2.2531, 0.6231, -0.8623, 1.1172, 1.0928, -0.5086, 0.2461, -2.1255, -0.3394, -1.1615, -0.1258, -1.1041, 2.3688, -0.4435,
			0.1722, -0.1071, 0.5083, 0.1615, -0.0925, 0.9698, 1.1238, 0.6227, 0.3227, 0.3958, 0.0103, 1.2033, -1.0182, 2.8880, -0.1582,
			-1.8972, -0.8241, 0.7367, -0.5321, 0.2648, 0.3142, 0.9431, -0.8418, 0.9455, 1.1125, 0.2340, -0.6198, 0.0307, -0.0808, -0.3451,
			0.1685, -1.0251, -0.0884, 0.0431, 0.2719, -0.2119, 0.6924, 0.8672, -1.9639, 1.5028, 1.2407, -0.1867, -0.1530, -0.7256, 0.3771,
			-0.4964, -0.7142, 0.8470, 0.7118, -0.2368, 0.7799, 0.3316, 0.0708, 1.0684, -1.6060, -1.5188, -1.0348, -0.4862, 0.2130, 0.5500,
			1.3756, 0.4856, 0.2749, -0.1925, -0.9051, -1.8211, 2.8475, 1.1730, 0.0523, -0.0501, 1.2112, 0.1395, 0.8615, 0.1279, 0.0838,
			-0.1899, -0.0849, 0.5095, -0.0525, 0.2101, -0.6200, 0.1557, -0.2283, 0.5330, -0.4894, -1.4776, -2.7132, 0.3088, -0.6499, 0.3063,
			0.5707, 1.6694, 0.0739, -0.6259, -0.6903, 1.6447, 0.4236, 2.3908, -1.5395, 1.0378, 0.1697, -1.7941, 0.1303, 0.6410, 0.8323,
			-0.0501, 0.1904, 0.7326, 0.9630, -2.3747, 1.3916, -0.1981, 0.5889, 2.0316, -2.7218, 0.7112, -0.8485, 1.2457, -0.6606, 1.3435,
			0.3435, -0.4203, -0.3991, -0.4757, 0.2427
		]
		Q = parse.(Int, collect(
			"1133442331441414421113323312131422224221133214332211433214231211324222421134421244342313321133432113" *
			"1444134324233341422423134123414343322342344142312131222141133124342211113414421422344431333122211222" *
			"1141442132323344341333234322344431224321412214221211122412312244424422123343214343224442123222222424" *
			"4113124214233144121421422412112141134334131242221334443444232141333311222433342434131341431141134333" *
			"3344313331343244331114344313431114342332143424344312121143441122434212434213224412241331322132241441"))
		(N = 500, W, E, Q = zscore(Q))
	end
	m14_4x = M14_4(data14_4x.W, data14_4x.E, data14_4x.Q)
	r14_4x = dhmc_sample(m14_4x, t14_4; rng = Xoshiro(1441))
	r14_6x = dhmc_sample(θ -> m14_4x(θ, Val(:instrument)), t14_6; rng = Xoshiro(1461), init = init14_6)
	post14_6x = posterior_df(r14_6x)
	add_corr!(post14_6x, "L_Rho", "Rho")
end;

# ╔═╡ 7d0b692e-4987-53c0-8dcf-ed67dd0ad350
dhmc_summary(r14_4x)

# ╔═╡ c2ef8509-d558-590f-adf7-fbe083ceaa7c
dhmc_summary(select(post14_6x, [:aE, :aW, :bQE, :bEW, Symbol("Rho.1.2"), Symbol("Sigma.1"), Symbol("Sigma.2")]))

# ╔═╡ 126dac87-8ba3-5096-8ea5-249b8d911078
md" #### Julia code snippet 14.29"

# ╔═╡ 43b5c628-531d-57da-b868-b569bb9e131d
md" `Q` is an instrument for the influence of `E` on `W`, if it is associated with `E`, and if it is independent of `W` once the arrow from `E` to `W` is removed."

# ╔═╡ 67842a20-14ec-5108-96ba-78e279696ee9
begin
	dagIV = DAG("dag{ Q -> E <- U -> W <- E }")
	instrumental_variables(dagIV, :E, :W)
end

# ╔═╡ d779cc29-95d5-54da-bcf3-de804d43222c
md" `Q` is an instrument, `U` isn't."

# ╔═╡ 299ef1bf-addf-5b3d-90fa-dd8dabc84246
md" ## 14.4 - Social relations as correlated varying effects."

# ╔═╡ 6e0277d5-ecd6-5aa5-98ad-b7eaa7eac9b1
md" #### Julia code snippet 14.30"

# ╔═╡ 6eae7d3b-0a8d-5f62-bb85-7c1a55a32af3
kl_dyads = CSV.read(sr_datadir("kl_dyads.csv"), DataFrame)

# ╔═╡ 03f0bbbd-5fd8-5ca1-b7d5-fcf0b3daf64f
kl_households = CSV.read(sr_datadir("kl_households.csv"), DataFrame)

# ╔═╡ 8f92efb8-0237-5246-871a-ebda73039364
md" #### Julia code snippet 14.31"

# ╔═╡ 2c9ec2ef-6bf1-569c-8701-1a213ce12971
data14_7 = (N = nrow(kl_dyads), N_households = maximum(kl_dyads.hidB), did = kl_dyads.did,
	hidA = kl_dyads.hidA, hidB = kl_dyads.hidB, giftsAB = kl_dyads.giftsAB, giftsBA = kl_dyads.giftsBA);

# ╔═╡ 852b7cab-cc05-5695-9929-e8c7d25f228d
md"""
The Stan model `stan14_7` of the CmdStan notebook. The model has 656 parameters, so it is sampled with `ad = :ReverseDiff` (see the note below):

```stan
data {
	int<lower=1> N;
	int<lower=1> N_households;
	array[N] int<lower=1, upper=N> did;
	array[N] int<lower=1, upper=N_households> hidA;
	array[N] int<lower=1, upper=N_households> hidB;
	array[N] int<lower=0> giftsAB;
	array[N] int<lower=0> giftsBA;
}
parameters {
	real a;
	matrix[N_households, 2] gr;				// giving and receiving of each household
	corr_matrix[2] Rho_gr;
	vector<lower=0>[2] sigma_gr;
	matrix[2, N] z;
	cholesky_factor_corr[2] L_Rho_d;
	real<lower=0> sigma_d;
}
transformed parameters {
	// dyad effects
	matrix[N, 2] d = (sigma_d * L_Rho_d * z)';
}
model {
	a ~ normal(0, 1);
	// household effects
	Rho_gr ~ lkj_corr(4);
	sigma_gr ~ exponential(1);
	for (h in 1:N_households)
		gr[h]' ~ multi_normal(rep_vector(0, 2), quad_form_diag(Rho_gr, sigma_gr));
	to_vector(z) ~ normal(0, 1);
	L_Rho_d ~ lkj_corr_cholesky(8);
	sigma_d ~ exponential(1);
	giftsAB ~ poisson_log(a + gr[hidA, 1] + gr[hidB, 2] + d[did, 1]);
	giftsBA ~ poisson_log(a + gr[hidB, 1] + gr[hidA, 2] + d[did, 2]);
}
generated quantities {
	matrix[2, 2] Rho_d = multiply_lower_tri_self_transpose(L_Rho_d);
}
```
"""

# ╔═╡ dd653d24-d026-5711-94f7-32f51b1e6b01
begin
	struct M14_7
		hidA::Vector{Int}
		hidB::Vector{Int}
		giftsAB::Vector{Int}
		giftsBA::Vector{Int}
	end

	function (m::M14_7)(θ)
		(; a, gr, L_Rho_gr, sigma_gr, z, L_Rho_d, sigma_d) = θ
		Lgr = Diagonal(sigma_gr) * L_Rho_gr'
		d = (sigma_d * L_Rho_d' * z)'						# dyad effects
		lp = logpdf(Normal(0, 1), a) + logpdf(LKJCholesky(2, 4, 'U'), Cholesky(L_Rho_gr)) +
			sum(s -> logpdf(Exponential(1), s), sigma_gr) + sum(x -> logpdf(Normal(0, 1), x), z) +
			logpdf(LKJCholesky(2, 8, 'U'), Cholesky(L_Rho_d)) + logpdf(Exponential(1), sigma_d)
		for h in axes(gr, 1)
			lp += mvnormal_chol_logpdf(gr[h, :], zeros(2), Lgr)
		end
		for i in eachindex(m.giftsAB)
			A, B = m.hidA[i], m.hidB[i]
			lp += poisson_log_lpmf(m.giftsAB[i], a + gr[A, 1] + gr[B, 2] + d[i, 1])
			lp += poisson_log_lpmf(m.giftsBA[i], a + gr[B, 1] + gr[A, 2] + d[i, 2])
		end
		lp
	end

	m14_7 = M14_7(data14_7.hidA, data14_7.hidB, data14_7.giftsAB, data14_7.giftsBA)
	t14_7 = as((a = asℝ, gr = as(Array, data14_7.N_households, 2), L_Rho_gr = corr_cholesky_factor(2),
		sigma_gr = as(Vector, asℝ₊, 2), z = as(Array, 2, data14_7.N), L_Rho_d = corr_cholesky_factor(2),
		sigma_d = asℝ₊))
end;

# ╔═╡ 72fef9b3-e26b-5751-9f53-e9d5425b1858
md"""
!!! note
	DynamicHMC needs the gradient of the log density. With 656 parameters ForwardDiff (the default) takes about 9 ms per gradient; `dhmc_sample(...; ad = :ReverseDiff)` uses ReverseDiff with a compiled tape, about 0.5 ms. A compiled tape is only valid if the log density has no `if`s or loops whose path depends on the parameter values, which holds here.
"""

# ╔═╡ a821f6d4-d5d4-5b6b-9135-7a5fa93bc670
begin
	r14_7 = dhmc_sample(m14_7, t14_7; rng = Xoshiro(147), ad = :ReverseDiff)
	post14_7 = posterior_df(r14_7)
	add_corr!(post14_7, "L_Rho_gr", "Rho_gr")
	add_corr!(post14_7, "L_Rho_d", "Rho_d")
	# the dyad effects d = (sigma_d * L_Rho_d * z)'
	for i in 1:data14_7.N
		post14_7[!, "d.$i.1"] = post14_7.sigma_d .* post14_7[:, "z.1.$i"]
		post14_7[!, "d.$i.2"] = post14_7.sigma_d .* (post14_7[:, "Rho_d.1.2"] .* post14_7[:, "z.1.$i"] .+
			sqrt.(1 .- post14_7[:, "Rho_d.1.2"] .^ 2) .* post14_7[:, "z.2.$i"])
	end
end;

# ╔═╡ 3aa6bd7a-16e5-5120-aad1-adf2938fd033
md" #### Julia code snippet 14.32"

# ╔═╡ a8a64417-5203-545f-8dba-53c97d4cdc5c
dhmc_summary(select(post14_7, "Rho_gr.1.2", r"^sigma_gr"))

# ╔═╡ 74713fd0-3390-5ff5-a579-4cd7b471c36c
md" R (mean, sd): `Rho_gr[1,2]` -0.41, 0.20; `sigma_gr` 0.83, 0.14; 0.42, 0.09."

# ╔═╡ 617e26bb-5938-50e1-8b87-a1c2f068df5b
md" The correlation is negative: households that give more, receive less. Also, giving varies more than receiving."

# ╔═╡ 4e4d9ce8-c642-5b87-aa07-e371e821be5a
md" #### Julia code snippet 14.33"

# ╔═╡ 755b18a0-3e57-57b4-8580-1eb06bb513dc
begin
	giving = [post14_7.a .+ post14_7[:, "gr.$i.1"] for i in 1:25]
	receiving = [post14_7.a .+ post14_7[:, "gr.$i.2"] for i in 1:25]
	Eg_mu = [mean(exp.(g)) for g in giving]
	Er_mu = [mean(exp.(r)) for r in receiving]
end;

# ╔═╡ c28b824d-3c05-500b-b74b-edd8288832ed
md" #### Julia code snippet 14.34"

# ╔═╡ 12302828-0ab7-5cb9-9050-a4b301bb2c3a
let
	f = Figure(size = (650, 600))
	ax = Axis(f[1, 1]; xlabel = "generalized giving", ylabel = "generalized receiving",
		limits = (0, 8.6, 0, 8.6))
	ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	for (g, r) in zip(giving, receiving)
		x, y = getellipsepoints([mean(g), mean(r)], cov([g r]), 0.5)
		lines!(ax, exp.(x), exp.(y); color = (:black, 0.5))
	end
	scatter!(ax, Eg_mu, Er_mu; color = :white, strokecolor = :black, strokewidth = 1.5)
	f
end

# ╔═╡ 5fd04308-716c-5271-8422-433871484f5b
md" #### Julia code snippet 14.35"

# ╔═╡ 5757b4d9-3261-5d13-8266-45bfce6f979c
dhmc_summary(select(post14_7, "Rho_d.1.2", :sigma_d))

# ╔═╡ 55a6af8f-0622-50b8-8ea2-04e9ec10f571
md" R (mean, sd): `Rho_d[1,2]` 0.88, 0.03; `sigma_d` 1.10, 0.06."

# ╔═╡ 23d963e6-b0ce-50ef-b4bb-b32833f798ef
md" #### Julia code snippet 14.36"

# ╔═╡ 252f55bc-8387-5db6-9812-55d0464a0598
let
	dy1 = [mean(post14_7[:, "d.$i.1"]) for i in 1:data14_7.N]
	dy2 = [mean(post14_7[:, "d.$i.2"]) for i in 1:data14_7.N]
	f = Figure(size = (650, 600))
	ax = Axis(f[1, 1]; xlabel = "household A in dyad", ylabel = "household B in dyad")
	ablines!(ax, 0, 1; color = :grey, linestyle = :dash)
	scatter!(ax, dy1, dy2; color = (:darkblue, 0.6))
	f
end

# ╔═╡ 089f4a1b-d093-5224-9e40-d75c34c4b97b
md" Within a pair of households, the residuals are strongly correlated: what one gives, it also gets back."

# ╔═╡ bcfcadc3-8a5c-5521-8f72-2e655d831314
md" ## 14.5 - Continuous categories and the Gaussian process."

# ╔═╡ 3f4bee89-43de-5518-88ca-d8ddc4045a35
md" ### 14.5.1 - Example: Spatial autocorrelation in Oceanic tools."

# ╔═╡ 22373cb8-6507-54cf-8276-6637726e53ac
md" #### Julia code snippet 14.37"

# ╔═╡ 176b3d51-68bb-59bf-975c-8a3d1c7578d4
begin
	# Distances between the islands, in thousands of km
	islandsDistMatrix = Matrix{Float64}(CSV.read(sr_datadir("islandsDistMatrix.csv"), DataFrame)[:, 2:end])
	islands = ["Ml", "Ti", "SC", "Ya", "Fi", "Tr", "Ch", "Mn", "To", "Ha"]
	NamedArray(round.(islandsDistMatrix; digits = 1), (islands, islands))
end

# ╔═╡ 4a604efb-09c9-5b7c-aef3-294764b75da5
md" #### Julia code snippet 14.38"

# ╔═╡ 4d098b7a-a124-588d-b76b-b58b4aca8b8e
let
	xs = 0:0.02:4
	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "distance", ylabel = "correlation")
	lines!(ax, xs, exp.(-xs); color = :black, linestyle = :dash, label = "linear")
	lines!(ax, xs, exp.(-xs .^ 2); color = :black, label = "squared")
	axislegend(ax)
	f
end

# ╔═╡ 03b863c3-ac8e-5e41-bef9-052907ccbcde
md" #### Julia code snippet 14.39"

# ╔═╡ adb78224-aff0-5e9d-8ad2-ce0c57fe8ed3
begin
	kline = CSV.read(sr_datadir("Kline2.csv"), DataFrame)	# Now with coordinates
	data14_8 = (tools = kline.total_tools, P = Float64.(kline.population), Dmat = islandsDistMatrix)
	kline
end

# ╔═╡ 2ff43f31-998c-5be5-aa89-4b402fa0f647
md"""
The Stan model `stan14_8` of the CmdStan notebook. Stan's `exponential(2)` (a rate) is `Exponential(0.5)` (a scale) in Distributions.jl:

```stan
functions {
	// Squared distance kernel, as R's cov_GPL2()
	matrix cov_GPL2(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * square(D)), delta);
	}
}
data {
	array[10] int<lower=0> tools;
	vector<lower=0>[10] P;
	matrix[10, 10] Dmat;
}
parameters {
	vector[10] k;
	real<lower=0> a;
	real<lower=0> b;
	real<lower=0> g;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
model {
	[a, b, g] ~ exponential(1);
	etasq ~ exponential(2);
	rhosq ~ exponential(0.5);
	k ~ multi_normal(rep_vector(0, 10), cov_GPL2(Dmat, etasq, rhosq, 0.01));
	// the log of (a * P^b / g) * exp(k)
	tools ~ poisson_log(log(a) + b * log(P) - log(g) + k);
}
```
"""

# ╔═╡ d52a563e-9c8f-53d5-bafb-c9b0c53f3d32
begin
	struct M14_8
		tools::Vector{Int}
		log_P::Vector{Float64}
		Dsq::Matrix{Float64}						# squared distances
	end

	# Squared distance kernel, as R's cov_GPL2()
	cov_GPL2(Dsq, etasq, rhosq, delta) = etasq .* exp.(-rhosq .* Dsq) + delta * I

	function (m::M14_8)(θ)
		(; k, a, b, g, etasq, rhosq) = θ
		C = cholesky(Symmetric(cov_GPL2(m.Dsq, etasq, rhosq, 0.01)); check = false)
		issuccess(C) || return oftype(etasq, -Inf)		# numerically not positive definite: reject
		L = C.L
		lp = sum(x -> logpdf(Exponential(1), x), (a, b, g)) + logpdf(Exponential(0.5), etasq) +
			logpdf(Exponential(2), rhosq) + mvnormal_chol_logpdf(k, zeros(10), L)
		for i in eachindex(m.tools)
			lp += poisson_log_lpmf(m.tools[i], log(a) + b * m.log_P[i] - log(g) + k[i])
		end
		lp
	end

	m14_8 = M14_8(data14_8.tools, log.(data14_8.P), data14_8.Dmat .^ 2)
	t14_8 = as((k = as(Vector, 10), a = asℝ₊, b = asℝ₊, g = asℝ₊, etasq = asℝ₊, rhosq = asℝ₊))
end;

# ╔═╡ ce2afbbc-0772-5d94-8a66-dcf2accaae75
r14_8 = dhmc_sample(m14_8, t14_8; rng = Xoshiro(148));

# ╔═╡ 6741c997-0f5e-59e8-866b-1cbc3885f6f3
md" #### Julia code snippet 14.40"

# ╔═╡ 82555df5-e3c1-57e8-a1eb-fbab929540e7
dhmc_summary(r14_8)

# ╔═╡ b7a82b81-ac3d-51c4-9ee1-ab9ba31535e4
md" R (mean): `k` -0.18, -0.03, -0.08, 0.34, 0.06, -0.40, 0.13, -0.22, 0.25, -0.17; `g` 0.60; `b` 0.27; `a` 1.42; `etasq` 0.20; `rhosq` 1.28."

# ╔═╡ ec87b27a-2813-52dd-9c23-206079f7a43a
md" #### Julia code snippet 14.41"

# ╔═╡ 90698dcf-a517-5a95-bb92-bc9bde0b4d36
post14_8 = posterior_df(r14_8);

# ╔═╡ c0bb56f8-5a80-54df-acc9-8278ee04a945
md" The posterior mean covariance (thick line) and 50 draws."

# ╔═╡ 711ca1e9-eb23-5716-904e-656ae6e057ef
let
	xs = range(0, 10; length = 100)
	K(i) = post14_8.etasq[i] .* exp.(-post14_8.rhosq[i] .* xs .^ 2)
	f = Figure(size = (700, 450))
	ax = Axis(f[1, 1]; title = "Gaussian process posterior", xlabel = "distance (thousand km)",
		ylabel = "covariance", limits = (0, 10, 0, 2))
	for i in round.(Int, range(1, nrow(post14_8); length = 50))
		lines!(ax, xs, K(i); color = (:black, 0.3))
	end
	lines!(ax, xs, mean(K(i) for i in 1:nrow(post14_8)); color = :darkblue, linewidth = 3)
	f
end

# ╔═╡ 4a9a7cb1-c737-5cbb-a7a4-6a3ca08c57b2
md" #### Julia code snippets 14.42 and 14.43"

# ╔═╡ 59ce9b3d-821f-5c05-9eb1-020871770255
begin
	# Posterior median covariance among societies
	K14_8 = let etasq = median(post14_8.etasq), rhosq = median(post14_8.rhosq)
		etasq .* exp.(-rhosq .* islandsDistMatrix .^ 2) + 0.01 * I
	end

	# As a correlation matrix
	Rho14_8 = round.(K14_8 ./ K14_8[1, 1]; digits = 2)
	NamedArray(Rho14_8, (islands, islands))
end

# ╔═╡ 64a6055b-9975-508f-8630-bdb06ed8bbb1
md" R, for example: Malekula - Tikopia 0.80, Tikopia - Santa Cruz 0.87, Lau Fiji - Tonga 0.63, Trobriand - Manus 0.57. Hawaii is too far away: all 0."

# ╔═╡ 1e577eef-1492-56b4-bb80-70b410f3cb14
md" #### Julia code snippets 14.44 and 14.45"

# ╔═╡ 7b5674d7-32aa-5eed-9084-150c28c8c78e
md" Left: the map. Right: the relation with the population, ignoring distance (median and 80% interval). The darker a line between two societies, the larger their correlation. The size of a point shows the population."

# ╔═╡ e03e4841-ce45-510d-8b38-1d1de4422e85
let
	f = Figure(size = (1100, 480))
	logpop = log.(kline.population)
	markersize = 12 .* (exp.(1.5 .* logpop ./ maximum(logpop)) .- 1.4)

	function societies!(ax, x, y, sides)
		for i in 1:10, j in (i + 1):10
			lines!(ax, x[[i, j]], y[[i, j]]; color = (:black, Rho14_8[i, j]^2), linewidth = 2)
		end
		scatter!(ax, x, y; markersize, color = :darkblue)
		for i in 1:10
			offset, align = Dict(:l => ((-20, 0), (:right, :center)), :r => ((14, 0), (:left, :center)),
				:t => ((0, 14), (:center, :bottom)), :b => ((0, -14), (:center, :top)))[sides[i]]
			text!(ax, x[i], y[i]; text = kline.culture[i], fontsize = 12, offset, align)
		end
	end

	ax1 = Axis(f[1, 1]; xlabel = "longitude", ylabel = "latitude", limits = (-52, 34, -25, 25))
	societies!(ax1, kline.lon2, kline.lat, [:l, :r, :t, :t, :r, :b, :t, :l, :r, :l])

	ax2 = Axis(f[1, 2]; xlabel = "log population", ylabel = "total tools", limits = (6.5, 13, 5, 80))
	xs = range(6.5, 13; length = 60)
	lambda = post14_8.a .* exp.(post14_8.b .* xs') ./ post14_8.g
	ci = [quantile(l, [0.1, 0.9]) for l in eachcol(lambda)]
	band!(ax2, xs, first.(ci), last.(ci); color = (:grey, 0.2))
	lines!(ax2, xs, median.(eachcol(lambda)); color = :black, linestyle = :dash)
	societies!(ax2, logpop, kline.total_tools, [:r, :t, :r, :l, :l, :b, :r, :r, :r, :l])
	f
end

# ╔═╡ e8a3cb78-8f44-52d9-a8b9-db758e3b6260
md"
!!! note
	In the R code, snippet 14.45 uses a parameter `bp` from an earlier version of the model. Here the curve is `a * P^b / g`, the one in `m14.8`.
"

# ╔═╡ 9fed5bb3-1ac8-535d-8005-e3c9a54087db
md" #### Julia code snippet 14.46"

# ╔═╡ 422c3cfb-cfcb-5c27-bf02-c03186f13457
md"""
The Stan model `stan14_8nc` of the CmdStan notebook:

```stan
functions {
	// Squared distance kernel, as R's cov_GPL2()
	matrix cov_GPL2(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * square(D)), delta);
	}
}
data {
	array[10] int<lower=0> tools;
	vector<lower=0>[10] P;
	matrix[10, 10] Dmat;
}
parameters {
	vector[10] z;
	real<lower=0> a;
	real<lower=0> b;
	real<lower=0> g;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
transformed parameters {
	// non-centered Gaussian process prior
	vector[10] k = cholesky_decompose(cov_GPL2(Dmat, etasq, rhosq, 0.01)) * z;
}
model {
	z ~ normal(0, 1);
	[a, b, g] ~ exponential(1);
	etasq ~ exponential(2);
	rhosq ~ exponential(0.5);
	tools ~ poisson_log(log(a) + b * log(P) - log(g) + k);
}
```
"""

# ╔═╡ 377ce6c0-ac64-57b1-88af-bb9b7f12d025
begin
	function (m::M14_8)(θ, ::Val{:noncentered})
		(; z, a, b, g, etasq, rhosq) = θ
		C = cholesky(Symmetric(cov_GPL2(m.Dsq, etasq, rhosq, 0.01)); check = false)
		issuccess(C) || return oftype(etasq, -Inf)		# numerically not positive definite: reject
		k = C.L * z
		lp = sum(x -> logpdf(Normal(0, 1), x), z) + sum(x -> logpdf(Exponential(1), x), (a, b, g)) +
			logpdf(Exponential(0.5), etasq) + logpdf(Exponential(2), rhosq)
		for i in eachindex(m.tools)
			lp += poisson_log_lpmf(m.tools[i], log(a) + b * m.log_P[i] - log(g) + k[i])
		end
		lp
	end

	m14_8nc = θ -> m14_8(θ, Val(:noncentered))
	t14_8nc = as((z = as(Vector, 10), a = asℝ₊, b = asℝ₊, g = asℝ₊, etasq = asℝ₊, rhosq = asℝ₊))
end;

# ╔═╡ dfc37bdb-b68c-5476-aa2c-e0c3234ce6a0
begin
	r14_8nc = dhmc_sample(m14_8nc, t14_8nc; rng = Xoshiro(1481))
	post14_8nc = posterior_df(r14_8nc)
	# the transformed parameter k, draw by draw
	k14_8nc = map(eachrow(post14_8nc)) do r
		cholesky(Symmetric(cov_GPL2(m14_8.Dsq, r.etasq, r.rhosq, 0.01))).L * [r["z.$i"] for i in 1:10]
	end
	for i in 1:10
		post14_8nc[!, "k.$i"] = getindex.(k14_8nc, i)
	end
end;

# ╔═╡ b7e9e703-6be7-5766-abdf-94a0b9f0e0e6
let
	pars = r"^(k\.|g$|b$|a$|etasq|rhosq)"
	c, nc = dhmc_summary(select(post14_8, pars)), dhmc_summary(select(post14_8nc, pars))
	ess = innerjoin(c[:, [:parameters, :ess]], nc[:, [:parameters, :ess]]; on = :parameters, makeunique = true)
	rename!(ess, ["parameter", "ESS centered", "ESS non-centered"])
end

# ╔═╡ ade23893-ab9e-5708-95a9-b73a09787673
(centered = divergences(r14_8), non_centered = divergences(r14_8nc))

# ╔═╡ 8b528239-8043-593d-a6bf-f92db0b49d33
md" ### 14.5.2 - Example: Phylogenetic distance."

# ╔═╡ 9aae72ba-28d8-5ecf-a271-9cec3199124e
md" #### Julia code snippet 14.47"

# ╔═╡ 06c5249b-d11e-5249-aa26-fab9a7915d96
begin
	primates = CSV.read(sr_datadir("Primates301.csv"), DataFrame)

	# The branches of the phylogenetic tree. Tips have a name.
	tree = CSV.read(sr_datadir("Primates301_tree.csv"), DataFrame)
end

# ╔═╡ 9f5bb077-7c28-5cad-aeee-fe5c646c3ea2
begin
	n_nodes = maximum(tree.child)
	tree_parent = zeros(Int, n_nodes)				# 0 for the root
	tree_length = zeros(n_nodes)
	tree_name = Dict{String, Int}()
	for r in eachrow(tree)
		tree_parent[r.child] = r.parent
		tree_length[r.child] = r.length
		ismissing(r.name) || (tree_name[r.name] = r.child)
	end

	# A node and all nodes between it and the root
	ancestors(i) = tree_parent[i] == 0 ? [i] : [i; ancestors(tree_parent[i])]

	# Distance to the root
	tree_depth = [sum(tree_length[ancestors(i)]) for i in 1:n_nodes]
end;

# ╔═╡ 0a55f842-5988-5251-a60a-654d4a8d015a
# Draws the tree as a circle, as R's `plot(ladderize(tree), type = "fan")` does
let
	children = [findall(==(i), tree_parent) for i in 1:n_nodes]
	tips(i) = isempty(children[i]) ? [i] : reduce(vcat, tips.(sort(children[i]; by = j -> length(tips(j)))))
	order = tips(findfirst(==(0), tree_parent))
	angle = zeros(n_nodes)
	angle[order] = range(0, 2pi; length = length(order) + 1)[1:end-1]
	function set_angle!(i)
		isempty(children[i]) && return angle[i]
		a = set_angle!.(children[i])
		angle[i] = (minimum(a) + maximum(a)) / 2
	end
	set_angle!(findfirst(==(0), tree_parent))
	point(r, a) = Point2f(r * cos(a), r * sin(a))

	f = Figure(size = (1300, 1300))
	top = maximum(tree_depth)
	ax = Axis(f[1, 1]; aspect = DataAspect(), limits = 1.38 .* (-top, top, -top, top))
	hidedecorations!(ax)
	hidespines!(ax)
	for i in 1:n_nodes
		if tree_parent[i] != 0
			lines!(ax, [point(tree_depth[tree_parent[i]], angle[i]), point(tree_depth[i], angle[i])];
				color = :black, linewidth = 0.8)
		end
		if !isempty(children[i])
			as = range(extrema(angle[children[i]])...; length = 40)
			lines!(ax, point.(tree_depth[i], as); color = :black, linewidth = 0.8)
		end
	end
	for (name, i) in tree_name
		flip = cos(angle[i]) < 0
		text!(ax, point(1.01 * top, angle[i]); text = replace(name, "_" => " "), fontsize = 8,
			rotation = angle[i] + (flip ? pi : 0), align = (flip ? :right : :left, :center))
	end
	f
end

# ╔═╡ 83045ffc-770d-516e-987d-0c6341ee86da
md" #### Julia code snippet 14.48"

# ╔═╡ 62184a6c-5adc-5c9f-9724-485b35ab3b45
begin
	dstan = dropmissing(primates, [:group_size, :body, :brain])
	spp_obs = dstan.name
	nrow(dstan)
end

# ╔═╡ 6f80cd09-4515-5e57-ade1-6b2caae5ee50
md" #### Julia code snippet 14.49"

# ╔═╡ 965e79e0-b233-56c8-8ec1-c8c58a8ddbec
data14_9 = (N_spp = nrow(dstan), M = zscore(log.(dstan.body)), B = zscore(log.(dstan.brain)),
	G = zscore(log.(dstan.group_size)));

# ╔═╡ df95bc3d-6cc9-5b20-b13a-f4dea8b774b9
md" In R, this is a multivariate normal distribution with the covariance matrix `Imat * sigma_sq`. That is the same as independent normal distributions with variance `sigma_sq`."

# ╔═╡ 0acd2e96-c02d-5847-a3ef-037653130c2a
md"""
The Stan model `stan14_9` of the CmdStan notebook:

```stan
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> sigma_sq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	sigma_sq ~ exponential(1);
	B ~ normal(a + bM * M + bG * G, sqrt(sigma_sq));
}
```
"""

# ╔═╡ 1202b61f-8594-52b6-8369-185ea22b4692
begin
	struct M14_9
		B::Vector{Float64}
		M::Vector{Float64}
		G::Vector{Float64}
	end

	(m::M14_9)(θ) = logpdf(Normal(0, 1), θ.a) + logpdf(Normal(0, 0.5), θ.bM) + logpdf(Normal(0, 0.5), θ.bG) +
		logpdf(Exponential(1), θ.sigma_sq) +
		sum(logpdf.(Normal.(θ.a .+ θ.bM .* m.M .+ θ.bG .* m.G, sqrt(θ.sigma_sq)), m.B))

	m14_9 = M14_9(data14_9.B, data14_9.M, data14_9.G)
	t14_9 = as((a = asℝ, bM = asℝ, bG = asℝ, sigma_sq = asℝ₊))
end;

# ╔═╡ d8e23b26-7495-58e4-91f0-c2c243e21657
r14_9 = dhmc_sample(m14_9, t14_9; rng = Xoshiro(149));

# ╔═╡ 69049d81-2c6c-5bcc-99e7-0c8af773a04f
dhmc_summary(r14_9)

# ╔═╡ 4f0828ba-e6e0-5b9b-a4db-825254e5ac0e
md" R (mean, sd): `a` 0.00, 0.02; `bG` 0.12, 0.02; `bM` 0.89, 0.02; `sigma_sq` 0.05, 0.01."

# ╔═╡ 98183bc9-5ff0-5044-971a-3a8657ee773a
md" #### Julia code snippet 14.50"

# ╔═╡ c532ff5f-7cb7-5603-a409-bbd707469d62
md" The covariance of two species in the Brownian motion model is the length of the branches they share. Their distance is the length of the branches between them."

# ╔═╡ c136caff-057f-5edd-b8e8-96b85a1c3554
begin
	tip_ids = [tree_name[s] for s in spp_obs]
	tip_ancestors = ancestors.(tip_ids)
	# The depth of the last common ancestor of each pair of species
	shared = [tree_depth[a[findfirst(in(Set(b)), a)]] for a in tip_ancestors, b in tip_ancestors]

	# As in R, the tree starts at the last common ancestor of these species
	V = shared .- minimum(shared)
	Dmat = [tree_depth[i] + tree_depth[j] for i in tip_ids, j in tip_ids] .- 2 .* shared
end;

# ╔═╡ 3fd5bf37-cb3b-5a15-84b6-da4f8c685dc2
let
	f = Figure(size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "phylogenetic distance", ylabel = "covariance")
	scatter!(ax, vec(Dmat), vec(V); color = (:darkblue, 0.3), markersize = 5)
	f
end

# ╔═╡ 71a468ab-9c2e-53aa-ad6a-baf76b0bf1b1
md" #### Julia code snippet 14.51"

# ╔═╡ d688bc1b-d89c-55fc-bbb0-46b24b3cae6a
md"""
The Stan model `stan14_10` of the CmdStan notebook. The Cholesky factor of `R` is computed once, as in Stan's `transformed data`:

```stan
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
	matrix[N_spp, N_spp] R;
}
transformed data {
	matrix[N_spp, N_spp] L_R = cholesky_decompose(R);
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> sigma_sq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	sigma_sq ~ exponential(1);
	// Brownian motion: the covariance matrix is R * sigma_sq
	B ~ multi_normal_cholesky(a + bM * M + bG * G, sqrt(sigma_sq) * L_R);
}
```
"""

# ╔═╡ e216e284-dae8-5745-a35a-9e78ed1d1542
begin
	struct M14_10
		B::Vector{Float64}
		M::Vector{Float64}
		G::Vector{Float64}
		L_R::Matrix{Float64}
	end

	(m::M14_10)(θ) = logpdf(Normal(0, 1), θ.a) + logpdf(Normal(0, 0.5), θ.bM) + logpdf(Normal(0, 0.5), θ.bG) +
		logpdf(Exponential(1), θ.sigma_sq) +
		mvnormal_chol_logpdf(m.B, θ.a .+ θ.bM .* m.M .+ θ.bG .* m.G, sqrt(θ.sigma_sq) .* m.L_R)

	t14_10 = t14_9
end;

# ╔═╡ 6efc5f63-cde5-5ebc-88d3-b833e2cb12ee
begin
	m14_10 = M14_10(data14_9.B, data14_9.M, data14_9.G, Matrix(cholesky(Symmetric(V ./ maximum(V))).L))
	r14_10 = dhmc_sample(m14_10, t14_10; rng = Xoshiro(1410))
end;

# ╔═╡ f2e81085-dd1c-577c-83fe-8b43149adda0
dhmc_summary(r14_10)

# ╔═╡ 4cac698d-bb13-50bc-8e61-f7a764742825
md" R (mean, sd): `a` -0.20, 0.17; `bG` -0.01, 0.02; `bM` 0.70, 0.04; `sigma_sq` 0.16, 0.02. Once related species are taken into account, group size is no longer associated with brain size."

# ╔═╡ 62ae8d05-17d6-5cd0-8ba4-a558be47d641
md" #### Julia code snippet 14.52"

# ╔═╡ 8382712d-be6e-5b70-babf-db2ec404e83e
md"""
The Stan model `stan14_11` of the CmdStan notebook. `etasq` and `rhosq` are positive with a normal prior; the truncation only adds a constant to the log density:

```stan
functions {
	// Linear distance kernel (Ornstein-Uhlenbeck), as R's cov_GPL1()
	matrix cov_GPL1(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * D), delta);
	}
}
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
	matrix[N_spp, N_spp] Dmat;
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	etasq ~ normal(1, 0.25);
	rhosq ~ normal(3, 0.25);
	B ~ multi_normal(a + bM * M + bG * G, cov_GPL1(Dmat, etasq, rhosq, 0.01));
}
```
"""

# ╔═╡ 10eaacd1-c888-5a76-a37a-6e2ad26ae4a2
begin
	struct M14_11
		B::Vector{Float64}
		M::Vector{Float64}
		G::Vector{Float64}
		Dmat::Matrix{Float64}
	end

	# Linear distance kernel (Ornstein-Uhlenbeck), as R's cov_GPL1()
	cov_GPL1(D, etasq, rhosq, delta) = etasq .* exp.(-rhosq .* D) + delta * I

	function (m::M14_11)(θ)
		(; a, bM, bG, etasq, rhosq) = θ
		C = cholesky(Symmetric(cov_GPL1(m.Dmat, etasq, rhosq, 0.01)); check = false)
		issuccess(C) || return oftype(etasq, -Inf)		# numerically not positive definite: reject
		L = C.L
		logpdf(Normal(0, 1), a) + logpdf(Normal(0, 0.5), bM) + logpdf(Normal(0, 0.5), bG) +
			logpdf(Normal(1, 0.25), etasq) + logpdf(Normal(3, 0.25), rhosq) +
			mvnormal_chol_logpdf(m.B, a .+ bM .* m.M .+ bG .* m.G, L)
	end

	t14_11 = as((a = asℝ, bM = asℝ, bG = asℝ, etasq = asℝ₊, rhosq = asℝ₊))
end;

# ╔═╡ 8ab3aaec-5ad1-5d8c-904f-e49ce7d1f862
begin
	# Scaled distances
	Dmat_scaled = Dmat ./ maximum(Dmat)
	m14_11 = M14_11(data14_9.B, data14_9.M, data14_9.G, Dmat_scaled)
	r14_11 = dhmc_sample(m14_11, t14_11; rng = Xoshiro(1411))
end;

# ╔═╡ f12f15da-e74a-5a8d-b098-359aee1e69e5
dhmc_summary(r14_11)

# ╔═╡ 8da47fb3-5f16-592f-9f79-542399f48083
md" R (mean, sd): `a` -0.06, 0.08; `bG` 0.05, 0.02; `bM` 0.83, 0.03; `etasq` 0.03, 0.01; `rhosq` 2.80, 0.26. With this kernel there is again a small association with group size."

# ╔═╡ 57a17f51-3f66-5152-af9f-0a2ac2ce76d6
md" #### Julia code snippet 14.53"

# ╔═╡ 6e113367-3932-571e-8b79-f1d256f7cc3c
let
	Random.seed!(14)
	post = posterior_df(r14_11)
	xs = range(0, 1; length = 100)
	f = Figure(size = (700, 450))
	ax = Axis(f[1, 1]; xlabel = "phylogenetic distance", ylabel = "covariance", limits = (0, 1, 0, 1.5))

	# Prior mean and 89% interval
	eta = abs.(rand(Normal(1, 0.25), 1000))
	rho = abs.(rand(Normal(3, 0.25), 1000))
	K = eta .* exp.(-rho .* xs')
	ci = PI.(eachcol(K))
	band!(ax, xs, first.(ci), last.(ci); color = (:grey, 0.3))
	lines!(ax, xs, vec(mean(K; dims = 1)); color = :black, linewidth = 2)

	for i in round.(Int, range(1, nrow(post); length = 30))
		lines!(ax, xs, post.etasq[i] .* exp.(-post.rhosq[i] .* xs); color = (:darkblue, 0.4))
	end
	text!(ax, [0.5, 0.2], [0.5, 0.1]; text = ["prior", "posterior"], color = [:black, :darkblue])
	f
end

# ╔═╡ b8151e67-1e09-501b-bd54-076166876783
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook against the DynamicHMC draws. Needs a CmdStan installation (see the README). m14.4x and m14.6x are m14.4 and m14.6 with the data of snippet 14.28. The diagonals of the correlation matrices are always 1, so their `z` is `NaN`.
"""

# ╔═╡ 1cae5836-d9ab-51bb-ad77-3970f35607ea
stan14_1 = "
data {
	int<lower=1> N;
	int<lower=1> N_cafes;
	array[N] int<lower=1, upper=N_cafes> cafe;
	vector[N] afternoon;
	vector[N] wait;
}
parameters {
	array[N_cafes] vector[2] ab_cafe;		// intercept and slope of each cafe
	real a;
	real b;
	vector<lower=0>[2] sigma_cafe;
	real<lower=0> sigma;
	corr_matrix[2] Rho;
}
transformed parameters {
	vector[N_cafes] a_cafe = to_vector(ab_cafe[, 1]);
	vector[N_cafes] b_cafe = to_vector(ab_cafe[, 2]);
}
model {
	a ~ normal(5, 2);
	b ~ normal(-1, 0.5);
	sigma_cafe ~ exponential(1);
	sigma ~ exponential(1);
	Rho ~ lkj_corr(2);
	ab_cafe ~ multi_normal([a, b]', quad_form_diag(Rho, sigma_cafe));
	wait ~ normal(a_cafe[cafe] + b_cafe[cafe] .* afternoon, sigma);
}
";

# ╔═╡ 3bbfa10d-809a-55da-a327-f1e31ba59566
stan14_2 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> L;
	array[N] int<lower=1, upper=4> tid;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
}
parameters {
	vector[4] g;
	array[7] vector[4] alpha;
	array[6] vector[4] beta;
	corr_matrix[4] Rho_actor;
	vector<lower=0>[4] sigma_actor;
	corr_matrix[4] Rho_block;
	vector<lower=0>[4] sigma_block;
}
model {
	// adaptive priors
	alpha ~ multi_normal(rep_vector(0, 4), quad_form_diag(Rho_actor, sigma_actor));
	beta ~ multi_normal(rep_vector(0, 4), quad_form_diag(Rho_block, sigma_block));
	// fixed priors
	g ~ normal(0, 1);
	sigma_actor ~ exponential(1);
	Rho_actor ~ lkj_corr(4);
	sigma_block ~ exponential(1);
	Rho_block ~ lkj_corr(4);
	for (i in 1:N)
		L[i] ~ bernoulli_logit(g[tid[i]] + alpha[actor[i], tid[i]] + beta[block_id[i], tid[i]]);
}
";

# ╔═╡ b701bc17-b598-55d6-9bff-8588278b835b
stan14_3 = "
data {
	int<lower=1> N;
	array[N] int<lower=0, upper=1> L;
	array[N] int<lower=1, upper=4> tid;
	array[N] int<lower=1, upper=7> actor;
	array[N] int<lower=1, upper=6> block_id;
}
parameters {
	vector[4] g;
	matrix[4, 7] z_actor;
	cholesky_factor_corr[4] L_Rho_actor;
	vector<lower=0>[4] sigma_actor;
	matrix[4, 6] z_block;
	cholesky_factor_corr[4] L_Rho_block;
	vector<lower=0>[4] sigma_block;
}
transformed parameters {
	// adaptive priors - non-centered
	matrix[7, 4] alpha = (diag_pre_multiply(sigma_actor, L_Rho_actor) * z_actor)';
	matrix[6, 4] beta = (diag_pre_multiply(sigma_block, L_Rho_block) * z_block)';
}
model {
	to_vector(z_actor) ~ normal(0, 1);
	to_vector(z_block) ~ normal(0, 1);
	// fixed priors
	g ~ normal(0, 1);
	sigma_actor ~ exponential(1);
	L_Rho_actor ~ lkj_corr_cholesky(2);
	sigma_block ~ exponential(1);
	L_Rho_block ~ lkj_corr_cholesky(2);
	for (i in 1:N)
		L[i] ~ bernoulli_logit(g[tid[i]] + alpha[actor[i], tid[i]] + beta[block_id[i], tid[i]]);
}
generated quantities {
	// ordinary correlation matrices from the Cholesky factors
	matrix[4, 4] Rho_actor = multiply_lower_tri_self_transpose(L_Rho_actor);
	matrix[4, 4] Rho_block = multiply_lower_tri_self_transpose(L_Rho_block);
}
";

# ╔═╡ 76b15913-a603-5de9-9b1d-8d174015241a
stan14_4 = "
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
}
parameters {
	real aW;
	real bEW;
	real<lower=0> sigma;
}
model {
	aW ~ normal(0, 0.2);
	bEW ~ normal(0, 0.5);
	sigma ~ exponential(1);
	W ~ normal(aW + bEW * E, sigma);
}
";

# ╔═╡ 4d055985-bbba-562e-94d7-8cc6d52e88f9
stan14_5 = "
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
	vector[N] Q;
}
parameters {
	real aW;
	real bEW;
	real bQW;
	real<lower=0> sigma;
}
model {
	aW ~ normal(0, 0.2);
	bEW ~ normal(0, 0.5);
	bQW ~ normal(0, 0.5);
	sigma ~ exponential(1);
	W ~ normal(aW + bEW * E + bQW * Q, sigma);
}
";

# ╔═╡ 45214772-863d-5a21-897a-77efde24346f
stan14_6 = "
data {
	int<lower=1> N;
	vector[N] W;
	vector[N] E;
	vector[N] Q;
}
parameters {
	real aW;
	real aE;
	real bEW;
	real bQE;
	corr_matrix[2] Rho;
	vector<lower=0>[2] Sigma;
}
model {
	[aW, aE] ~ normal(0, 0.2);
	[bEW, bQE] ~ normal(0, 0.5);
	Rho ~ lkj_corr(2);
	Sigma ~ exponential(1);
	{
		array[N] vector[2] WE;
		array[N] vector[2] mu;
		for (i in 1:N) {
			WE[i] = [W[i], E[i]]';
			mu[i] = [aW + bEW * E[i], aE + bQE * Q[i]]';
		}
		WE ~ multi_normal(mu, quad_form_diag(Rho, Sigma));
	}
}
";

# ╔═╡ 23b00b3d-d362-506e-9ca7-9c194f3c8cb0
stan14_7 = "
data {
	int<lower=1> N;
	int<lower=1> N_households;
	array[N] int<lower=1, upper=N> did;
	array[N] int<lower=1, upper=N_households> hidA;
	array[N] int<lower=1, upper=N_households> hidB;
	array[N] int<lower=0> giftsAB;
	array[N] int<lower=0> giftsBA;
}
parameters {
	real a;
	matrix[N_households, 2] gr;				// giving and receiving of each household
	corr_matrix[2] Rho_gr;
	vector<lower=0>[2] sigma_gr;
	matrix[2, N] z;
	cholesky_factor_corr[2] L_Rho_d;
	real<lower=0> sigma_d;
}
transformed parameters {
	// dyad effects
	matrix[N, 2] d = (sigma_d * L_Rho_d * z)';
}
model {
	a ~ normal(0, 1);
	// household effects
	Rho_gr ~ lkj_corr(4);
	sigma_gr ~ exponential(1);
	for (h in 1:N_households)
		gr[h]' ~ multi_normal(rep_vector(0, 2), quad_form_diag(Rho_gr, sigma_gr));
	to_vector(z) ~ normal(0, 1);
	L_Rho_d ~ lkj_corr_cholesky(8);
	sigma_d ~ exponential(1);
	giftsAB ~ poisson_log(a + gr[hidA, 1] + gr[hidB, 2] + d[did, 1]);
	giftsBA ~ poisson_log(a + gr[hidB, 1] + gr[hidA, 2] + d[did, 2]);
}
generated quantities {
	matrix[2, 2] Rho_d = multiply_lower_tri_self_transpose(L_Rho_d);
}
";

# ╔═╡ ed7267d3-bb2c-5ac3-9bb4-845b751ac6d6
stan14_8 = "
functions {
	// Squared distance kernel, as R's cov_GPL2()
	matrix cov_GPL2(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * square(D)), delta);
	}
}
data {
	array[10] int<lower=0> tools;
	vector<lower=0>[10] P;
	matrix[10, 10] Dmat;
}
parameters {
	vector[10] k;
	real<lower=0> a;
	real<lower=0> b;
	real<lower=0> g;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
model {
	[a, b, g] ~ exponential(1);
	etasq ~ exponential(2);
	rhosq ~ exponential(0.5);
	k ~ multi_normal(rep_vector(0, 10), cov_GPL2(Dmat, etasq, rhosq, 0.01));
	// the log of (a * P^b / g) * exp(k)
	tools ~ poisson_log(log(a) + b * log(P) - log(g) + k);
}
";

# ╔═╡ 3c64b8de-4def-55db-bbd9-be2861a7f720
stan14_8nc = "
functions {
	// Squared distance kernel, as R's cov_GPL2()
	matrix cov_GPL2(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * square(D)), delta);
	}
}
data {
	array[10] int<lower=0> tools;
	vector<lower=0>[10] P;
	matrix[10, 10] Dmat;
}
parameters {
	vector[10] z;
	real<lower=0> a;
	real<lower=0> b;
	real<lower=0> g;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
transformed parameters {
	// non-centered Gaussian process prior
	vector[10] k = cholesky_decompose(cov_GPL2(Dmat, etasq, rhosq, 0.01)) * z;
}
model {
	z ~ normal(0, 1);
	[a, b, g] ~ exponential(1);
	etasq ~ exponential(2);
	rhosq ~ exponential(0.5);
	tools ~ poisson_log(log(a) + b * log(P) - log(g) + k);
}
";

# ╔═╡ 491448a4-bdf4-5ee4-b707-bcda3389471a
stan14_9 = "
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> sigma_sq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	sigma_sq ~ exponential(1);
	B ~ normal(a + bM * M + bG * G, sqrt(sigma_sq));
}
";

# ╔═╡ 7cd14087-8d6d-5f38-8ff8-4086fdcd10cb
stan14_10 = "
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
	matrix[N_spp, N_spp] R;
}
transformed data {
	matrix[N_spp, N_spp] L_R = cholesky_decompose(R);
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> sigma_sq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	sigma_sq ~ exponential(1);
	// Brownian motion: the covariance matrix is R * sigma_sq
	B ~ multi_normal_cholesky(a + bM * M + bG * G, sqrt(sigma_sq) * L_R);
}
";

# ╔═╡ aca22748-524b-5e3a-add4-95707b8ce49d
stan14_11 = "
functions {
	// Linear distance kernel (Ornstein-Uhlenbeck), as R's cov_GPL1()
	matrix cov_GPL1(matrix D, real etasq, real rhosq, real delta) {
		return add_diag(etasq * exp(-rhosq * D), delta);
	}
}
data {
	int<lower=1> N_spp;
	vector[N_spp] B;
	vector[N_spp] M;
	vector[N_spp] G;
	matrix[N_spp, N_spp] Dmat;
}
parameters {
	real a;
	real bM;
	real bG;
	real<lower=0> etasq;
	real<lower=0> rhosq;
}
model {
	a ~ normal(0, 1);
	[bM, bG] ~ normal(0, 0.5);
	etasq ~ normal(1, 0.25);
	rhosq ~ normal(3, 0.25);
	B ~ multi_normal(a + bM * M + bG * G, cov_GPL1(Dmat, etasq, rhosq, 0.01));
}
";

# ╔═╡ 23b6fcdf-9dc4-4c10-8c5e-fb37c08ef02b
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 069dfe6f-a236-49ae-9911-22b16f37a1a1
if compare_stan
	using CmdStan
end

# ╔═╡ b3497fa6-ee2c-578a-9736-aff068d60c1f
if compare_stan
	stan_models = [
		("m14.1", stan14_1, data14_1, post14_1, (seed = 1,)),
		("m14.2", stan14_2, data14_2, post14_2, (seed = 4387510,)),
		("m14.3", stan14_3, data14_2, post14_3, (seed = 4387510,)),
		("m14.4", stan14_4, data14_4, posterior_df(r14_4), (seed = 1,)),
		("m14.5", stan14_5, data14_4, posterior_df(r14_5), (seed = 1,)),
		("m14.6", stan14_6, data14_4, post14_6, (seed = 1,)),
		("m14.4x", stan14_4, data14_4x, posterior_df(r14_4x), (seed = 1,)),
		("m14.6x", stan14_6, data14_4x, post14_6x, (seed = 1,)),
		("m14.7", stan14_7, data14_7, post14_7,
			(params = [:a, Symbol.(names(post14_7, r"^(gr|sigma_gr|Rho_gr|sigma_d|Rho_d)"))...], seed = 1)),
		("m14.8", stan14_8, data14_8, post14_8, (seed = 1,)),
		("m14.8nc", stan14_8nc, data14_8, post14_8nc, (seed = 1,)),
		("m14.9", stan14_9, data14_9, posterior_df(r14_9), (seed = 1,)),
		("m14.10", stan14_10, merge(data14_9, (R = V ./ maximum(V),)), posterior_df(r14_10), (seed = 1,)),
		("m14.11", stan14_11, merge(data14_9, (Dmat = Dmat_scaled,)), posterior_df(r14_11), (seed = 1,)),
	]
end;

# ╔═╡ bc14cdff-f9ec-522b-b42f-75fde8530ec3
if compare_stan
	stan_results = [compare_with_stan(name, prog, data, post; kwargs...)
		for (name, prog, data, post, kwargs) in stan_models]
end;

# ╔═╡ aaa78a09-89bf-585c-b438-0ea5cbfc8d57
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 23ee5be0-413c-5dd4-affd-3b24e88c2338
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation, without the centered m14.2, which has divergent transitions with both samplers:"

# ╔═╡ b6e38a1c-33ac-5e9a-943c-698bb5a26e0c
if compare_stan
	maximum(abs, filter(r -> r.model != "m14.2" && !isnan(r.z), stan_comparison).z)
end

# ╔═╡ ee4c12aa-3d91-5f93-9805-55e0afa6c61e
md" The number of divergent transitions of both samplers:"

# ╔═╡ d7f56713-c7b6-521e-989d-3ff42368381c
if compare_stan
	DataFrame(model = [r.timing.model for r in stan_results],
		dhmc = [divergences(r) for r in (r14_1, r14_2, r14_3, r14_4, r14_5, r14_6, r14_4x, r14_6x, r14_7,
			r14_8, r14_8nc, r14_9, r14_10, r14_11)],
		stan = [sum(sampler_diagnostics(r.fit).divergent) for r in stan_results])
end

# ╔═╡ f62dfc13-0245-529a-ac6b-90e32116c9d0
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ d4b2159c-a87d-5fe7-b7c1-872ec7f54961
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ e0bf2965-7545-5d67-9ab6-2fdc3f651ffc
md" With its 656 parameters, m14.7 is the slowest model with DynamicHMC: a ReverseDiff gradient is still much slower than the gradients Stan computes in C++. The models with a few parameters take about as long as Stan."

# ╔═╡ 8ffd74ad-f291-5184-8437-2f417ab1f8e5
md" ## 14.7 - Practice."

# ╔═╡ a7552c7a-816e-5820-a803-869a0b4d9091
md" #### Julia code snippet 14.54"

# ╔═╡ 2874f6f6-77cf-570f-bd95-4ecef091d9c6
md" The covariance matrix used in one of the practice problems:"

# ╔═╡ a06b1114-dad5-5d57-916f-32df8ce7c341
cov_S(sa, sb, rho) = [sa^2 sa*sb*rho; sa*sb*rho sb^2]

# ╔═╡ Cell order:
# ╠═90b5b852-c7d5-565f-b661-7d75776ce3e4
# ╠═125f75e3-77e5-5c27-8631-9a923ddf6b33
# ╠═86babf42-bbf0-5b64-b6eb-aa7c8cf5887c
# ╟─4d831c8f-3312-56d9-8381-e829a220cfe9
# ╟─2f466153-17c7-53b5-8d15-cf77f70910ea
# ╠═705de7a9-6594-5b87-b89f-289ea9c7789a
# ╟─901c1831-9df2-56a8-9003-bd0df78854a6
# ╟─89441d75-0bcf-56d7-b3a2-9e13833afbe7
# ╠═bc66c4cf-9bfc-5037-b1d6-b31d615a5743
# ╠═1d3300ae-d05e-5c96-8506-3307aceaaefe
# ╠═0e4c1c18-7fb8-57a4-89fd-a672744ef805
# ╠═99078fbc-6b35-5679-a5a1-6f5b2e6cedf4
# ╟─1da563d8-f85c-5967-8f7f-ea859f30108c
# ╟─f55a7976-4564-5ef3-856b-0e74d600b445
# ╟─94901d9e-be1e-5b58-8f0c-bfb0bd6079a5
# ╠═e3f9b3fc-7a7c-51b7-ac06-03a239184074
# ╟─83a1f2ad-4647-5546-91b3-b3bd4beb63b9
# ╠═e2f43ddc-9701-573a-902e-8e80e6a27c5a
# ╟─af97c45f-ad1d-5c2e-ab9f-f3476ae61755
# ╠═91e705e3-def3-55fa-a042-24e1105d6fc3
# ╟─37c60eb0-bc6c-5165-967e-91a91b6bf0cb
# ╠═f2dfff93-9785-59dd-9705-a1ab56a38e75
# ╟─8c4b8152-45d0-50ff-846c-ab629e97dad0
# ╟─bd20dd24-0b93-523d-bb93-335a5960e80f
# ╠═b3207f31-4987-5903-9e32-33b1285eda81
# ╟─7a11aae5-98a8-556d-9937-b0a5827106c8
# ╠═ddacfe4d-b7b7-5de6-80a1-219131d9f04b
# ╟─5d4fa99a-53ac-596d-9960-599b8f87e33d
# ╠═b1c17182-e4cd-5bbf-b3ae-26e1f6722054
# ╟─ef6e7d04-c5da-5e2a-8b5e-db0c218d839b
# ╠═87ff1a37-9f02-544e-b7f4-988ca803044f
# ╟─19e1f98b-a989-51a7-b897-5660c055fb57
# ╟─eb4d7550-fdbd-5d00-a321-f8ed46d2f9e6
# ╠═07015ccd-f9b3-5b2f-a060-263a5cfacff5
# ╟─e4d41cfa-240f-5695-ba69-6e46e4b5947e
# ╟─bc66ff0e-da3d-5a2e-af87-9bc1c7a537a6
# ╠═517a4f85-dfbb-5ac1-9099-4e9655c7cb9f
# ╠═8cc3466f-5a9b-5acc-821b-84e7a6619ac4
# ╟─affbfa20-f26c-531e-b5f6-63536fad35f4
# ╟─98594437-8d78-57e6-8db5-3df316e91d85
# ╠═43b29f2b-d6b3-5a02-9871-2aad117cd68d
# ╠═dbdb0e50-1bb2-52e9-84b7-756ff6b8bf70
# ╠═1e7df416-a25b-5415-be3c-a8ae0b7b8c1f
# ╠═fb3a3bb1-ab48-588a-926f-184e8533ad99
# ╟─d825d79a-44da-5271-a206-7a110338e81d
# ╟─6dd3bf91-3454-56e8-bdb4-719efbbabac2
# ╠═bb75efe8-9f50-5d97-98bb-8386e7965570
# ╟─211f6546-0b6b-5be7-a562-bed623037f93
# ╠═05c12ba2-2ca7-564b-a34e-1d33cabf08f0
# ╠═85cbd96c-c1d2-552c-bdaf-1f931bbea392
# ╟─cf38195b-7f24-5e79-b577-f623c23b5e65
# ╟─4e51e7a0-57be-5faa-99ed-45ab42d33773
# ╠═3c4ed8e1-e321-5e7f-9569-1648db1f024b
# ╟─f3e9ec1c-7e0b-5a96-b8bc-94b4834d9369
# ╟─5912c5ef-5f0f-511c-bff5-44b007fbbd1a
# ╠═aa9e1164-2658-5c9c-9c1e-07f0c1e39159
# ╟─ec85ac08-0281-527d-b05a-d4a4eabbb0e8
# ╠═9cba5b6a-ef4f-537f-be92-ba4f65821683
# ╠═d484a9c6-cefc-5a1c-9317-becdf793a7d3
# ╠═88ac55e4-a7a6-514a-bad7-216cbfbf4cbf
# ╟─d892bbd1-25d1-5244-9c2b-c3883dec1399
# ╟─7ff2f902-d632-51c5-94e2-76e8a66aad22
# ╟─de19803d-8648-54cb-ac68-5ec7a2a0f55c
# ╠═22f66142-a597-5fca-a7cd-bf89d5065d8b
# ╠═93d4fdf7-7fca-56c3-8b3f-54ea5f416d50
# ╠═5c89bf05-d0f9-59f9-9c19-bc9f7b091964
# ╟─d3bc761d-eae6-5801-829e-bdaedf3d800f
# ╠═db6f4abd-612a-50c2-ae91-dc8c3c2718b6
# ╟─90fd52c8-d6e6-55c8-b883-cfe82723af8c
# ╠═d4951166-cb8c-59fc-9d5a-6d470fdb27f0
# ╟─3179b5dd-f824-5cf8-9106-9f6449aa34e5
# ╟─9cadc450-46a1-5011-9515-fb7410a49305
# ╠═9867cd2b-4a15-5795-8d4f-4bbafb2133a9
# ╟─707d6930-d83a-5bf3-81fa-abd56f194251
# ╠═3f5a7ffd-a3b2-579b-9e26-1730845f53ff
# ╟─0add518a-b640-5b1b-a3e6-a5472975b8b5
# ╟─38cc9386-25e5-53dc-8a40-48df3ebe9123
# ╟─e74e7bbd-488b-522f-80c2-5ecce45171cd
# ╟─c4d5669a-5941-5eb2-84ab-6a5ea2c740ce
# ╠═5e6235fd-eb80-57b1-a1e9-9e120e5bae5b
# ╠═a68042d9-88ac-5c5e-b807-9644bb74d672
# ╟─c895c260-b6d6-5e4e-806c-9d8829456f67
# ╟─d3068d1e-5208-5689-81f8-92a2d535d16d
# ╠═a721db3e-c1e9-5718-87f0-c042fe023b24
# ╠═54c87634-f3d3-5131-945c-d9043cf6eeab
# ╠═49986b24-0373-5985-9559-be24427fbb82
# ╟─cc0baf84-288b-5c10-ac91-863cce02896a
# ╟─27cb6c0a-dfe6-5072-af93-bac6f6e8e024
# ╟─d84c4e55-0548-52bb-a33f-bad274f7c6ef
# ╠═03ba1fca-533b-5be4-a6f5-c85f1fcd0ad0
# ╠═77601a1a-21c0-5f00-abfe-6e5485d41777
# ╠═3790a068-9c83-5579-a2c0-53b7519472bf
# ╟─2132ced4-7d7e-56d5-99ef-bbc4d38ad674
# ╟─8e951b8f-4108-5e22-a631-652a3be768ba
# ╟─d0b726db-bd4f-57d5-862d-9ec23028f8b6
# ╠═86ce98f6-eb88-5cbc-9080-3a7cd1f45ce7
# ╠═e4bb5f7e-763f-5843-b820-1525bbf66df8
# ╠═3af5004b-56bd-50bc-8aed-2d22d6d2761e
# ╟─03db165e-60b9-5f98-b650-308f48e981e8
# ╟─a20679d0-9678-5af6-a210-8b9d92b741fa
# ╟─50717fa3-faad-5e70-a402-ec8974e8682b
# ╠═b83559b5-2218-5ff7-97eb-f9a66ac118bc
# ╠═7d0b692e-4987-53c0-8dcf-ed67dd0ad350
# ╠═c2ef8509-d558-590f-adf7-fbe083ceaa7c
# ╟─126dac87-8ba3-5096-8ea5-249b8d911078
# ╟─43b5c628-531d-57da-b868-b569bb9e131d
# ╠═67842a20-14ec-5108-96ba-78e279696ee9
# ╟─d779cc29-95d5-54da-bcf3-de804d43222c
# ╟─299ef1bf-addf-5b3d-90fa-dd8dabc84246
# ╟─6e0277d5-ecd6-5aa5-98ad-b7eaa7eac9b1
# ╠═6eae7d3b-0a8d-5f62-bb85-7c1a55a32af3
# ╠═03f0bbbd-5fd8-5ca1-b7d5-fcf0b3daf64f
# ╟─8f92efb8-0237-5246-871a-ebda73039364
# ╠═2c9ec2ef-6bf1-569c-8701-1a213ce12971
# ╟─852b7cab-cc05-5695-9929-e8c7d25f228d
# ╠═dd653d24-d026-5711-94f7-32f51b1e6b01
# ╟─72fef9b3-e26b-5751-9f53-e9d5425b1858
# ╠═a821f6d4-d5d4-5b6b-9135-7a5fa93bc670
# ╟─3aa6bd7a-16e5-5120-aad1-adf2938fd033
# ╠═a8a64417-5203-545f-8dba-53c97d4cdc5c
# ╟─74713fd0-3390-5ff5-a579-4cd7b471c36c
# ╟─617e26bb-5938-50e1-8b87-a1c2f068df5b
# ╟─4e4d9ce8-c642-5b87-aa07-e371e821be5a
# ╠═755b18a0-3e57-57b4-8580-1eb06bb513dc
# ╟─c28b824d-3c05-500b-b74b-edd8288832ed
# ╠═12302828-0ab7-5cb9-9050-a4b301bb2c3a
# ╟─5fd04308-716c-5271-8422-433871484f5b
# ╠═5757b4d9-3261-5d13-8266-45bfce6f979c
# ╟─55a6af8f-0622-50b8-8ea2-04e9ec10f571
# ╟─23d963e6-b0ce-50ef-b4bb-b32833f798ef
# ╠═252f55bc-8387-5db6-9812-55d0464a0598
# ╟─089f4a1b-d093-5224-9e40-d75c34c4b97b
# ╟─bcfcadc3-8a5c-5521-8f72-2e655d831314
# ╟─3f4bee89-43de-5518-88ca-d8ddc4045a35
# ╟─22373cb8-6507-54cf-8276-6637726e53ac
# ╠═176b3d51-68bb-59bf-975c-8a3d1c7578d4
# ╟─4a604efb-09c9-5b7c-aef3-294764b75da5
# ╠═4d098b7a-a124-588d-b76b-b58b4aca8b8e
# ╟─03b863c3-ac8e-5e41-bef9-052907ccbcde
# ╠═adb78224-aff0-5e9d-8ad2-ce0c57fe8ed3
# ╟─2ff43f31-998c-5be5-aa89-4b402fa0f647
# ╠═d52a563e-9c8f-53d5-bafb-c9b0c53f3d32
# ╠═ce2afbbc-0772-5d94-8a66-dcf2accaae75
# ╟─6741c997-0f5e-59e8-866b-1cbc3885f6f3
# ╠═82555df5-e3c1-57e8-a1eb-fbab929540e7
# ╟─b7a82b81-ac3d-51c4-9ee1-ab9ba31535e4
# ╟─ec87b27a-2813-52dd-9c23-206079f7a43a
# ╠═90698dcf-a517-5a95-bb92-bc9bde0b4d36
# ╟─c0bb56f8-5a80-54df-acc9-8278ee04a945
# ╠═711ca1e9-eb23-5716-904e-656ae6e057ef
# ╟─4a9a7cb1-c737-5cbb-a7a4-6a3ca08c57b2
# ╠═59ce9b3d-821f-5c05-9eb1-020871770255
# ╟─64a6055b-9975-508f-8630-bdb06ed8bbb1
# ╟─1e577eef-1492-56b4-bb80-70b410f3cb14
# ╟─7b5674d7-32aa-5eed-9084-150c28c8c78e
# ╠═e03e4841-ce45-510d-8b38-1d1de4422e85
# ╟─e8a3cb78-8f44-52d9-a8b9-db758e3b6260
# ╟─9fed5bb3-1ac8-535d-8005-e3c9a54087db
# ╟─422c3cfb-cfcb-5c27-bf02-c03186f13457
# ╠═377ce6c0-ac64-57b1-88af-bb9b7f12d025
# ╠═dfc37bdb-b68c-5476-aa2c-e0c3234ce6a0
# ╠═b7e9e703-6be7-5766-abdf-94a0b9f0e0e6
# ╠═ade23893-ab9e-5708-95a9-b73a09787673
# ╟─8b528239-8043-593d-a6bf-f92db0b49d33
# ╟─9aae72ba-28d8-5ecf-a271-9cec3199124e
# ╠═06c5249b-d11e-5249-aa26-fab9a7915d96
# ╠═9f5bb077-7c28-5cad-aeee-fe5c646c3ea2
# ╠═0a55f842-5988-5251-a60a-654d4a8d015a
# ╟─83045ffc-770d-516e-987d-0c6341ee86da
# ╠═62184a6c-5adc-5c9f-9724-485b35ab3b45
# ╟─6f80cd09-4515-5e57-ade1-6b2caae5ee50
# ╠═965e79e0-b233-56c8-8ec1-c8c58a8ddbec
# ╟─df95bc3d-6cc9-5b20-b13a-f4dea8b774b9
# ╟─0acd2e96-c02d-5847-a3ef-037653130c2a
# ╠═1202b61f-8594-52b6-8369-185ea22b4692
# ╠═d8e23b26-7495-58e4-91f0-c2c243e21657
# ╠═69049d81-2c6c-5bcc-99e7-0c8af773a04f
# ╟─4f0828ba-e6e0-5b9b-a4db-825254e5ac0e
# ╟─98183bc9-5ff0-5044-971a-3a8657ee773a
# ╟─c532ff5f-7cb7-5603-a409-bbd707469d62
# ╠═c136caff-057f-5edd-b8e8-96b85a1c3554
# ╠═3fd5bf37-cb3b-5a15-84b6-da4f8c685dc2
# ╟─71a468ab-9c2e-53aa-ad6a-baf76b0bf1b1
# ╟─d688bc1b-d89c-55fc-bbb0-46b24b3cae6a
# ╠═e216e284-dae8-5745-a35a-9e78ed1d1542
# ╠═6efc5f63-cde5-5ebc-88d3-b833e2cb12ee
# ╠═f2e81085-dd1c-577c-83fe-8b43149adda0
# ╟─4cac698d-bb13-50bc-8e61-f7a764742825
# ╟─62ae8d05-17d6-5cd0-8ba4-a558be47d641
# ╟─8382712d-be6e-5b70-babf-db2ec404e83e
# ╠═10eaacd1-c888-5a76-a37a-6e2ad26ae4a2
# ╠═8ab3aaec-5ad1-5d8c-904f-e49ce7d1f862
# ╠═f12f15da-e74a-5a8d-b098-359aee1e69e5
# ╟─8da47fb3-5f16-592f-9f79-542399f48083
# ╟─57a17f51-3f66-5152-af9f-0a2ac2ce76d6
# ╠═6e113367-3932-571e-8b79-f1d256f7cc3c
# ╟─b8151e67-1e09-501b-bd54-076166876783
# ╠═23b6fcdf-9dc4-4c10-8c5e-fb37c08ef02b
# ╠═069dfe6f-a236-49ae-9911-22b16f37a1a1
# ╠═1cae5836-d9ab-51bb-ad77-3970f35607ea
# ╠═3bbfa10d-809a-55da-a327-f1e31ba59566
# ╠═b701bc17-b598-55d6-9bff-8588278b835b
# ╠═76b15913-a603-5de9-9b1d-8d174015241a
# ╠═4d055985-bbba-562e-94d7-8cc6d52e88f9
# ╠═45214772-863d-5a21-897a-77efde24346f
# ╠═23b00b3d-d362-506e-9ca7-9c194f3c8cb0
# ╠═ed7267d3-bb2c-5ac3-9bb4-845b751ac6d6
# ╠═3c64b8de-4def-55db-bbd9-be2861a7f720
# ╠═491448a4-bdf4-5ee4-b707-bcda3389471a
# ╠═7cd14087-8d6d-5f38-8ff8-4086fdcd10cb
# ╠═aca22748-524b-5e3a-add4-95707b8ce49d
# ╠═b3497fa6-ee2c-578a-9736-aff068d60c1f
# ╠═bc14cdff-f9ec-522b-b42f-75fde8530ec3
# ╠═aaa78a09-89bf-585c-b438-0ea5cbfc8d57
# ╟─23ee5be0-413c-5dd4-affd-3b24e88c2338
# ╠═b6e38a1c-33ac-5e9a-943c-698bb5a26e0c
# ╟─ee4c12aa-3d91-5f93-9805-55e0afa6c61e
# ╠═d7f56713-c7b6-521e-989d-3ff42368381c
# ╟─f62dfc13-0245-529a-ac6b-90e32116c9d0
# ╠═d4b2159c-a87d-5fe7-b7c1-872ec7f54961
# ╟─e0bf2965-7545-5d67-9ab6-2fdc3f651ffc
# ╟─8ffd74ad-f291-5184-8437-2f417ab1f8e5
# ╟─a7552c7a-816e-5820-a803-869a0b4d9091
# ╟─2874f6f6-77cf-570f-bd95-4ecef091d9c6
# ╠═a06b1114-dad5-5d57-916f-32df8ce7c341
