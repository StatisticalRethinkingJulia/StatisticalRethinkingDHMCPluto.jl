### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 57d8da64-655c-585c-94b0-615654141c79
using Pkg

# ╔═╡ 31fd2964-283c-5465-8f9d-e36e10ad1cfe
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 78ac1b9f-52ef-5775-802c-d3953b051b22
begin
	# Graphics related
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, support functions and data
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 5c9f893e-7dae-5883-a568-e372c3c2690a
md" ## 16 - Generalized linear madness (DynamicHMC)."

# ╔═╡ 7dc2c447-906f-5a2f-97b8-ae339e8b80cb
md" ##### Set page layout for notebook."

# ╔═╡ 0fb99f41-4e61-525e-92c1-d9d277256232
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 30%)")

# ╔═╡ 80258c08-e61d-589a-8ec2-ee8f695552cc
md"""
!!! note
	Where the R snippets use `ulam()` or `stan()`, the models here are sampled with DynamicHMC's NUTS (`dhmc_sample`). Each Stan model of the CmdStan notebook is shown, followed by its DynamicHMC model. At the end all models are fitted with Stan as well and compared. Lines starting with `R:` show the values R's `rethinking` package gives.
"""

# ╔═╡ 7428dc92-8751-55bd-a57f-72159baed194
md" ## 16.1 - Geometric people."

# ╔═╡ d1905aa7-f95d-52fd-b9be-e4bb750d326c
md" ### 16.1.1 - The scientific model."

# ╔═╡ f0ad0c21-7616-53a5-8fa4-8f2c6341a164
md" ### 16.1.2 - The statistical model."

# ╔═╡ 8590980e-0838-51ad-9187-146102e6cf6d
md" #### Julia code snippet 16.1"

# ╔═╡ c27da753-23a4-526c-a9ab-457489be0fa4
howell = let
	d = CSV.read(sr_datadir("Howell1.csv"), DataFrame)

	# Scale observed variables
	d.w = d.weight ./ mean(d.weight)
	d.h = d.height ./ mean(d.height)
	d
end

# ╔═╡ 32226d1a-44c9-506c-b3ee-7b6192016508
md" #### Julia code snippet 16.2"

# ╔═╡ 273f9475-4b00-5e97-b084-7146a9d0d61b
md" A person is a cylinder: the weight is `k` (density) times the volume, `pi * p^2 * h^3`, where `p` is the radius as a proportion of the height."

# ╔═╡ ec77dc0b-fccf-547e-8a10-350f468c14eb
md"""
The Stan model `stan16_1` of the CmdStan notebook. `p` is a proportion: `as𝕀` maps it to (0, 1):

```stan
data {
	int<lower=1> N;
	vector<lower=0>[N] w;
	vector<lower=0>[N] h;
}
parameters {
	real<lower=0, upper=1> p;
	real<lower=0> k;
	real<lower=0> sigma;
}
model {
	p ~ beta(2, 18);
	k ~ exponential(0.5);
	sigma ~ exponential(1);
	w ~ lognormal(log(pi() * k * p^2 * h^3), sigma);
}
```
"""

# ╔═╡ 0669b0ec-e793-5394-978c-1f21d967de12
begin
	struct M16_1
		w::Vector{Float64}
		h::Vector{Float64}
	end

	(m::M16_1)(θ) = logpdf(Beta(2, 18), θ.p) + logpdf(Exponential(2), θ.k) + logpdf(Exponential(1), θ.sigma) +
		sum(logpdf.(LogNormal.(log.(π * θ.k * θ.p^2 .* m.h .^ 3), θ.sigma), m.w))

	data16_1 = (N = nrow(howell), w = howell.w, h = howell.h)
	m16_1 = M16_1(data16_1.w, data16_1.h)
	t16_1 = as((p = as𝕀, k = asℝ₊, sigma = asℝ₊))
end;

# ╔═╡ 769be438-60f1-568d-8a8a-58a07e7c4706
r16_1 = dhmc_sample(m16_1, t16_1; rng = Xoshiro(161));

# ╔═╡ 4c3b5ef9-d5d7-54b6-acc6-be327e7d07df
dhmc_summary(r16_1)

# ╔═╡ d87ef2eb-3cba-5a3e-ac8f-fec06695d2d5
md" R (mean, sd): `p` 0.25, 0.06; `k` 5.68, 2.67; `sigma` 0.21, 0.01."

# ╔═╡ 7f38d998-e104-53c1-923d-407e9195de17
md" `p` and `k` can't be told apart: only `k * p^2` is in the model. The prior is what keeps them in a plausible range."

# ╔═╡ c505a3bf-a267-565d-a7a8-0a77db2fc24b
let
	post = posterior_df(r16_1)
	f = Figure(size = (500, 420))
	ax = Axis(f[1, 1]; xlabel = "p", ylabel = "k")
	scatter!(ax, post.p, post.k; color = (:darkblue, 0.2), markersize = 5)
	f
end

# ╔═╡ 34754a14-6fb0-572a-be95-46fd60d3dd1c
md" #### Julia code snippet 16.3"

# ╔═╡ 91f57d7d-30ac-59cf-9279-729a09590679
let
	post = posterior_df(r16_1)
	Random.seed!(163)
	h_seq = range(0, maximum(howell.h); length = 30)
	# At h = 0, the weight is 0 as well
	w_sim = [h == 0 ? zeros(nrow(post)) : rand.(LogNormal.(log.(pi .* post.k .* post.p .^ 2 .* h^3), post.sigma))
		for h in h_seq]
	w_CI = PI.(w_sim)

	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "height (scaled)", ylabel = "weight (scaled)",
		limits = (0, maximum(howell.h) * 1.02, 0, maximum(howell.w) * 1.02))
	scatter!(ax, howell.h, howell.w; color = (:white, 0), strokecolor = :darkblue, strokewidth = 1)
	band!(ax, h_seq, first.(w_CI), last.(w_CI); color = (:black, 0.15))
	lines!(ax, h_seq, mean.(w_sim); color = :black, linewidth = 2)
	f
end

# ╔═╡ ca9cfba6-f792-5413-b43e-06014c51ff8c
md" The predicted weights of short people (children) are too low: for them, `p` or `k` must be different."

# ╔═╡ 8e19070a-9384-5589-82eb-73d38592c900
md" ## 16.2 - Hidden minds and observed behavior."

# ╔═╡ 497a55e4-cf72-53af-8c62-b471ce91c867
md" ### 16.2.1 - The scientific model."

# ╔═╡ 2f7485a3-4714-5a3d-b8ce-73506e19300c
md" #### Julia code snippet 16.4"

# ╔═╡ 0623f78e-fcad-5fee-b854-4b21e1823c22
boxes = CSV.read(sr_datadir("Boxes.csv"), DataFrame)

# ╔═╡ 335cf336-de3c-5710-847b-cf35aeec3009
describe(boxes, :mean, :std, :min, :max)

# ╔═╡ fb5a220f-6cd7-58eb-b08a-62887d373245
md" #### Julia code snippet 16.5"

# ╔═╡ 8ffb19c9-4935-5da3-8cd2-e14faf649391
md" `y` is the choice of the child: 1 is the unchosen color, 2 the majority color and 3 the minority color."

# ╔═╡ 775986fb-de0e-5f67-91bb-b0c5a7593cbe
DataFrames.transform(combine(groupby(boxes, :y; sort = true), nrow => :n), :n => (n -> round.(n ./ sum(n); digits = 3)) => :proportion)

# ╔═╡ 36ecaf6a-950f-5d11-8f0d-af59f1ad0436
md" #### Julia code snippet 16.6"

# ╔═╡ 4beb4078-5f67-514a-a66f-51447c304359
md" Half of the children choose at random and half follow the majority. Many more than half choose the majority color:"

# ╔═╡ 138b988a-f598-57c1-ae8c-c1dc1af5b3f7
let
	N = 30                        # number of children

	# Half are random: sample from 1, 2, 3. These are R's (set.seed(7)), so the
	# result is the book's. In Julia: y1 = rand(1:3, N ÷ 2)
	y1 = [2, 3, 3, 3, 2, 3, 2, 2, 3, 2, 3, 3, 2, 3, 2]

	# Half follow the majority
	y2 = fill(2, N ÷ 2)

	# Combine and shuffle y1 and y2
	y = shuffle([y1; y2])

	# Count the 2s
	sum(y .== 2) / N
end

# ╔═╡ e7e3c4de-f486-5a6d-ba1e-f01f45cbbe78
md" ### 16.2.2 - The statistical model."

# ╔═╡ 99f9edd7-1c64-5a10-bbae-ee76f8eaa2cb
md" #### Julia code snippet 16.7"

# ╔═╡ 2a6ece38-2abf-5009-ae71-24c70304c3bf
md" The strategy of a child isn't observed. Stan can't sample discrete parameters, so the model averages over the five strategies."

# ╔═╡ 015a754d-5b3b-5031-8b6c-bb9b2df4b02c
md"""
The Stan model `stan16_2` of the CmdStan notebook. `log_sum_exp(log(p) + log(phi))` is `log(p' * phi)`. `UnitSimplex(5)` gives the simplex:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=3> y;
	array[N] int<lower=0, upper=1> majority_first;
}
parameters {
	simplex[5] p;
}
model {
	vector[5] phi;

	// prior
	p ~ dirichlet(rep_vector(4, 5));

	// probability of data
	for (i in 1:N) {
		phi[1] = y[i] == 2;										// majority
		phi[2] = y[i] == 3;										// minority
		phi[3] = y[i] == 1;										// maverick
		phi[4] = 1.0 / 3.0;										// random
		phi[5] = y[i] == (majority_first[i] == 1 ? 2 : 3);		// follow first

		// average over log( p_s * Pr(y_i | s) )
		target += log_sum_exp(log(p) + log(phi));
	}
}
```
"""

# ╔═╡ 887e0382-17d4-5875-a46b-f4c6bfb144f4
begin
	struct M16_2
		phi::Matrix{Float64}				# Pr(y_i | strategy s) in row i, column s
	end

	function M16_2(y, majority_first)
		phi = [[y[i] == 2, y[i] == 3, y[i] == 1, 1 / 3, y[i] == (majority_first[i] == 1 ? 2 : 3)][s]
			for i in eachindex(y), s in 1:5]
		M16_2(phi)
	end

	(m::M16_2)(θ) = logpdf(Dirichlet(fill(4.0, 5)), θ.p) + sum(log, m.phi * θ.p)

	data16_2 = (N = nrow(boxes), y = boxes.y, majority_first = boxes.majority_first)
	m16_2 = M16_2(data16_2.y, data16_2.majority_first)
	t16_2 = as((p = UnitSimplex(5),))
end;

# ╔═╡ 2eb49489-b7ad-50d2-a32a-a7f90b861931
md" ### 16.2.3 - Coding the statistical model."

# ╔═╡ 6997695b-16d5-5d7e-afbf-53424f460a85
md" #### Julia code snippet 16.8"

# ╔═╡ 128b5bca-7824-5e1f-a2d9-bfdc581b6b6e
r16_2 = dhmc_sample(m16_2, t16_2; rng = Xoshiro(162));

# ╔═╡ bba1e0d7-3678-57c0-86ea-7c919985c6a5
dhmc_summary(r16_2)

# ╔═╡ 667548f7-756d-5fc0-8109-91bc1ab02826
md" R (mean, sd): `p` 0.26, 0.04; 0.14, 0.03; 0.15, 0.03; 0.20, 0.08; 0.26, 0.03."

# ╔═╡ 9fb3adcf-39b7-5d72-9e56-bcb9d4c1b4df
md" The marginal posterior distributions of `p` (mean and 89% interval):"

# ╔═╡ e76b884b-0ca1-5ca1-be50-0ca39e88efb3
let
	p = eachcol(select(posterior_df(r16_2), r"^p\."))
	ci = PI.(p)
	f = Figure(size = (700, 300))
	ax = Axis(f[1, 1]; xlabel = "Value", yreversed = true,
		yticks = (1:5, ["1 Majority", "2 Minority", "3 Maverick", "4 Random", "5 Follow First"]))
	rangebars!(ax, 1:5, first.(ci), last.(ci); direction = :x, color = :black)
	scatter!(ax, mean.(p), 1:5; color = :white, strokecolor = :black, strokewidth = 1.5)
	f
end

# ╔═╡ c1d2a6a3-41be-554c-9de7-a0b78399ec54
md" ## 16.3 - Ordinary differential nut cracking."

# ╔═╡ 8ff399c9-6639-530b-9688-d04e40cc1cb6
md" #### Julia code snippet 16.9"

# ╔═╡ ac516b50-a16b-5392-b64b-65a373c8706f
panda_nuts = CSV.read(sr_datadir("Panda_nuts.csv"), DataFrame)

# ╔═╡ 82219ced-1707-54a8-823a-c12286bab642
md" ### 16.3.1 - Scientific model."

# ╔═╡ 18d33af7-80e0-5571-90d7-256e235a5bb1
md" #### Julia code snippet 16.10"

# ╔═╡ 124c0d1f-d3da-5efc-942e-35333f6e5142
md" Prior predictive simulation. Left: body mass relative to the adult mass. Right: the rate of opening nuts."

# ╔═╡ 0075e714-e9e5-5d0b-9380-290cbd4ebf5c
begin
	# Ticks of the scaled ages, showing the real ages
	nut_ticks = let at = 0:0.25:1.5
		(at, string.(round.(Int, at .* maximum(panda_nuts.age))))
	end
	nut_rate(x, phi, k, theta) = phi * (1 - exp(-k * x))^theta
end;

# ╔═╡ 21deaff4-7338-5641-a21f-89e6067db864
let
	Random.seed!(1610)
	N = 10_000
	phi = rand(LogNormal(log(1), 0.1), N)
	k = rand(LogNormal(log(2), 0.25), N)
	theta = rand(LogNormal(log(5), 0.25), N)
	xs = range(0, 1.5; length = 200)

	f = Figure(size = (1000, 400))
	ax1 = Axis(f[1, 1]; xlabel = "age", ylabel = "body mass", xticks = nut_ticks, limits = (0, 1.5, 0, 1))
	ax2 = Axis(f[1, 2]; xlabel = "age", ylabel = "nuts per second", xticks = nut_ticks,
		limits = (0, 1.5, 0, 1.2))
	for i in 1:20
		lines!(ax1, xs, 1 .- exp.(-k[i] .* xs); color = (:black, 0.4))
		lines!(ax2, xs, nut_rate.(xs, phi[i], k[i], theta[i]); color = (:black, 0.4))
	end
	f
end

# ╔═╡ 4783083d-8a32-59f5-91f0-9d51282ed315
md" ### 16.3.2 - Statistical model."

# ╔═╡ f728dc9c-c7f5-5f1a-abab-545f5365e830
md" #### Julia code snippet 16.11"

# ╔═╡ 6cdf1299-c41d-5156-9de0-dbe48dda125b
md"""
The Stan model `stan16_4` of the CmdStan notebook:

```stan
data {
	int<lower=1> N;
	array[N] int<lower=0> n;
	vector<lower=0>[N] age;
	vector<lower=0>[N] seconds;
}
parameters {
	real<lower=0> phi;
	real<lower=0> k;
	real<lower=0> theta;
}
model {
	phi ~ lognormal(log(1), 0.1);
	k ~ lognormal(log(2), 0.25);
	theta ~ lognormal(log(5), 0.25);
	n ~ poisson(seconds .* (phi * (1 - exp(-k * age))^theta));
}
```
"""

# ╔═╡ 8e1da64c-b1d8-594f-b4e9-397779ca8039
data16_4 = (
	N = nrow(panda_nuts),
	n = panda_nuts.nuts_opened,
	age = panda_nuts.age ./ maximum(panda_nuts.age),
	seconds = panda_nuts.seconds,
);

# ╔═╡ a96d4185-7abb-5a18-8cc1-5dd248914d40
begin
	struct M16_4
		n::Vector{Int}
		age::Vector{Float64}
		seconds::Vector{Float64}
	end

	(m::M16_4)(θ) = logpdf(LogNormal(log(1), 0.1), θ.phi) + logpdf(LogNormal(log(2), 0.25), θ.k) +
		logpdf(LogNormal(log(5), 0.25), θ.theta) +
		sum(logpdf.(Poisson.(m.seconds .* nut_rate.(m.age, θ.phi, θ.k, θ.theta)), m.n))

	t16_4 = as((phi = asℝ₊, k = asℝ₊, theta = asℝ₊))
end;

# ╔═╡ 506701f0-2b22-5049-bb6b-563adea2b9e5
begin
	m16_4 = M16_4(data16_4.n, data16_4.age, data16_4.seconds)
	r16_4 = dhmc_sample(m16_4, t16_4; rng = Xoshiro(164))
end;

# ╔═╡ cb76b1a4-b555-5aa3-acc0-52ad2c58087e
dhmc_summary(r16_4)

# ╔═╡ 50612491-9638-517e-9c87-8f12974f085a
md" R (mean, sd): `phi` 0.87, 0.04; `k` 5.95, 0.54; `theta` 9.73, 1.90."

# ╔═╡ 52fe54dc-e676-5e20-b1ca-60ca054359da
md" #### Julia code snippet 16.12"

# ╔═╡ 1a7416d4-11a3-5a41-9437-6243369c6556
md" The size of a point shows the length of the observation. The lines are 30 draws from the posterior distribution."

# ╔═╡ 34656d67-860b-59ca-b333-43468f660a8f
let
	post = posterior_df(r16_4)
	Random.seed!(1612)
	(; n, age, seconds) = data16_4
	lo, hi = extrema(seconds)
	point_size = 4 .+ 24 .* (seconds .- lo) ./ (hi - lo)

	f = Figure(size = (700, 500))
	ax = Axis(f[1, 1]; xlabel = "age", ylabel = "nuts per second", xticks = nut_ticks,
		limits = (0, 1.03, -0.03, 1.5))
	xs = range(0, 1.03; length = 200)
	for i in 1:30
		lines!(ax, xs, nut_rate.(xs, post.phi[i], post.k[i], post.theta[i]); color = (:black, 0.3))
	end
	scatter!(ax, age .+ rand(Uniform(-0.01, 0.01), length(age)), n ./ seconds; color = (:white, 0),
		strokecolor = :darkblue, strokewidth = 1.5, markersize = point_size)
	f
end

# ╔═╡ 2cf32aee-8f6d-5026-91a7-c4d78fc9dfb4
md" ## 16.4 - Population dynamics."

# ╔═╡ d880386c-9ebd-5845-a359-92a2846f7ae6
md" #### Julia code snippet 16.13"

# ╔═╡ a1b14d93-62ae-5180-8be0-2921c264f564
lynx_hare = CSV.read(sr_datadir("Lynx_Hare.csv"), DataFrame)

# ╔═╡ 22d91174-e182-5c81-947f-a9e1055d7ca8
let
	f = Figure(size = (900, 400))
	ax = Axis(f[1, 1]; xlabel = "year", ylabel = "thousands of pelts", limits = (nothing, (0, 90)))
	scatterlines!(ax, lynx_hare.Year, lynx_hare.Hare; color = :black)
	scatterlines!(ax, lynx_hare.Year, lynx_hare.Lynx; color = :darkblue)
	text!(ax, 1915.5, 80; text = "Lepus", align = (:right, :center))
	text!(ax, 1917.5, 50; text = "Lynx", color = :darkblue, align = (:right, :center))
	f
end

# ╔═╡ 0ed8c195-8620-560f-a450-d13793e579c2
md" ### 16.4.1 - The scientific model."

# ╔═╡ cd3e648f-f82b-5afe-a49a-41cb52688d28
md" #### Julia code snippet 16.14"

# ╔═╡ 32b69d29-149e-5f4a-8aaf-284af93d5903
md" The Lotka-Volterra model. `theta` has the birth rate of hares, the mortality rate of hares, the birth rate of lynx and the mortality rate of lynx."

# ╔═╡ 46756282-6772-5267-92c5-2774caf0e6be
function sim_lynx_hare(n_steps, init, theta; dt = 0.002)
	L = zeros(n_steps)
	H = zeros(n_steps)
	L[1], H[1] = init
	for i in 2:n_steps
		H[i] = H[i-1] + dt * H[i-1] * (theta[1] - theta[2] * L[i-1])
		L[i] = L[i-1] + dt * L[i-1] * (theta[3] * H[i-1] - theta[4])
	end
	(; L, H)
end

# ╔═╡ 447efca0-ffe6-52bb-a39e-987c2207903e
md" #### Julia code snippet 16.15"

# ╔═╡ 6ddf123f-063b-54f9-8b29-ae46c62cfb5f
let
	theta = [0.5, 0.05, 0.025, 0.5]
	z = sim_lynx_hare(10_000, (lynx_hare.Lynx[1], lynx_hare.Hare[1]), theta)

	f = Figure(size = (900, 400))
	ax = Axis(f[1, 1]; xlabel = "time", ylabel = "number (thousands)", xticksvisible = false,
		xticklabelsvisible = false, limits = (nothing, (0, nothing)))
	lines!(ax, z.H; color = :black, linewidth = 2, label = "hare")
	lines!(ax, z.L; color = :darkblue, linewidth = 2, label = "lynx")
	axislegend(ax; position = :rt)
	f
end

# ╔═╡ 9a4a23b6-5cc7-5d15-aa36-c8d2b135e8a6
md" ### 16.4.2 - The statistical model."

# ╔═╡ 374998ff-3277-5d8f-aaf7-edd06c10b4ba
md" #### Julia code snippet 16.16"

# ╔═╡ 33e1a7c1-0302-5164-ba9e-fbc1fbef1ac5
md" The number of pelts when there are 10 thousand hares, and the probability that a hare is trapped varies from year to year."

# ╔═╡ 22794c5b-57fc-513b-820a-cd7b25cfd36f
let
	Random.seed!(1616)
	N = 10_000
	Ht = 10_000
	p = rand(Beta(2, 18), N)
	h = rand.(Binomial.(Ht, p))
	h = round.(h ./ 1000; digits = 2)

	f = Figure(size = (700, 400))
	ax = Axis(f[1, 1]; xlabel = "thousand of pelts", ylabel = "Density", limits = (0, nothing, 0, nothing))
	density!(ax, h; color = (:darkblue, 0.2), strokecolor = :darkblue, strokewidth = 2)
	f
end

# ╔═╡ 500c0f1f-6ba4-5d11-833e-ba1f568c70de
md" #### Julia code snippet 16.17"

# ╔═╡ 3aa61e64-8d5f-5a68-b495-d9899d4e3bd8
md"
R's model uses `integrate_ode_rk45()`, which is deprecated; `ode_rk45_tol()` below does the same.

!!! note
	As in R's model, the initial state is at time 0 and the next one at time 2, so the first step takes 2 years instead of 1.
"

# ╔═╡ ec4d4f28-473e-5518-9e5f-3a10ee987d12
md"""
The Stan model `stan16_5` of the CmdStan notebook. Stan's `ode_rk45_tol()` becomes the classic fourth order Runge-Kutta method with a fixed step of 0.01 year (`solve_lynx_hare()` below). It is written in plain Julia, so ForwardDiff can differentiate the solution with respect to the parameters, and its error is much smaller than the tolerances given to Stan. `pelts_pred` is a generated quantity: it is computed from the draws after sampling:

```stan
functions {
	// state: {lynx, hares}
	vector dpop_dt(real t, vector pop, array[] real theta) {
		real L = pop[1];
		real H = pop[2];
		real bh = theta[1];
		real mh = theta[2];
		real ml = theta[3];
		real bl = theta[4];
		// differential equations
		real dH_dt = (bh - mh * L) * H;
		real dL_dt = (bl * H - ml) * L;
		return [dL_dt, dH_dt]';
	}
}
data {
	int<lower=0> N;								// number of measurement times
	array[N, 2] real<lower=0> pelts;			// measured populations
}
transformed data {
	array[N - 1] real times_measured;			// N-1 because first time is initial state
	for (i in 2:N)
		times_measured[i - 1] = i;
}
parameters {
	array[4] real<lower=0> theta;				// { bh, mh, ml, bl }
	vector<lower=0>[2] pop_init;				// initial population state
	array[2] real<lower=0> sigma;				// measurement errors
	array[2] real<lower=0, upper=1> p;			// trap rate
}
transformed parameters {
	array[N] vector[2] pop;
	pop[1] = pop_init;
	pop[2:N] = ode_rk45_tol(dpop_dt, pop_init, 0, times_measured, 1e-5, 1e-3, 500, theta);
}
model {
	// priors
	theta[{1, 3}] ~ normal(1, 0.5);				// bh, ml
	theta[{2, 4}] ~ normal(0.05, 0.05);			// mh, bl
	sigma ~ exponential(1);
	pop_init ~ lognormal(log(10), 1);
	p ~ beta(40, 200);
	// observation model: connect latent population state to observed pelts
	for (t in 1:N)
		for (k in 1:2)
			pelts[t, k] ~ lognormal(log(pop[t, k] * p[k]), sigma[k]);
}
generated quantities {
	array[N, 2] real pelts_pred;
	for (t in 1:N)
		for (k in 1:2)
			pelts_pred[t, k] = lognormal_rng(log(pop[t, k] * p[k]), sigma[k]);
}
```
"""

# ╔═╡ 89ebaeaa-d4ae-59c3-a3bd-009f790621f0
begin
	# The derivatives of the populations (lynx, hares), as dpop_dt() in the Stan model
	function dpop_dt(pop, theta)
		L, H = pop
		bh, mh, ml, bl = theta
		(bl * H - ml) * L, (bh - mh * L) * H
	end

	# The populations at times 0 (pop_init), 2, 3, ..., N: a vector of (lynx, hares) tuples
	function solve_lynx_hare(pop_init, theta, N; dt = 0.01)
		# tuples of known length keep the solver type stable (and fast)
		y = (pop_init[1], pop_init[2])
		theta = (theta[1], theta[2], theta[3], theta[4])
		pop = [y]
		for t in 2:N
			nsteps = round(Int, (t - (t == 2 ? 0 : t - 1)) / dt)
			for _ in 1:nsteps
				k1 = dpop_dt(y, theta)
				k2 = dpop_dt(y .+ dt / 2 .* k1, theta)
				k3 = dpop_dt(y .+ dt / 2 .* k2, theta)
				k4 = dpop_dt(y .+ dt .* k3, theta)
				y = y .+ dt / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
			end
			push!(pop, y)
		end
		pop
	end

	struct M16_5
		pelts::Matrix{Float64}
	end

	function (m::M16_5)(θ)
		(; theta, pop_init, sigma, p) = θ
		lp = logpdf(Normal(1, 0.5), theta[1]) + logpdf(Normal(1, 0.5), theta[3]) +
			logpdf(Normal(0.05, 0.05), theta[2]) + logpdf(Normal(0.05, 0.05), theta[4]) +
			sum(s -> logpdf(Exponential(1), s), sigma) + sum(x -> logpdf(LogNormal(log(10), 1), x), pop_init) +
			sum(x -> logpdf(Beta(40, 200), x), p)
		pop = solve_lynx_hare(pop_init, theta, size(m.pelts, 1))
		# far from the posterior the populations can explode or die out: reject the point
		all(pt -> all(x -> isfinite(x) && x > 0, pt), pop) || return oftype(lp, -Inf)
		for t in axes(m.pelts, 1), k in 1:2
			lp += logpdf(LogNormal(log(pop[t][k] * p[k]), sigma[k]), m.pelts[t, k])
		end
		lp
	end

	data16_5 = (N = nrow(lynx_hare), pelts = [lynx_hare.Lynx lynx_hare.Hare])
	m16_5 = M16_5(data16_5.pelts)
	t16_5 = as((theta = as(Vector, asℝ₊, 4), pop_init = as(Vector, asℝ₊, 2), sigma = as(Vector, asℝ₊, 2),
		p = as(Vector, as𝕀, 2)))
end;

# ╔═╡ 8b4e3451-7b03-59fb-a791-8018e4a6d5ff
md" #### Julia code snippet 16.18"

# ╔═╡ af1fbcd5-c60e-5193-91f5-8db313e51fdb
begin
	# As Stan's delta = 0.95
	# A starting point with populations that neither explode nor die out
	init16_5 = (theta = [0.5, 0.005, 0.8, 0.005], pop_init = [30.0, 140.0], sigma = [0.25, 0.25], p = [0.18, 0.18])
	r16_5 = dhmc_sample(m16_5, t16_5; rng = Xoshiro(165), init = init16_5,
		warmup_stages = default_warmup_stages(; stepsize_adaptation = DualAveraging(δ = 0.95)))
end;

# ╔═╡ 43877c2e-69c1-5ded-9878-686e0b76de76
dhmc_summary(r16_5)

# ╔═╡ 1871de72-04ed-54ba-a756-3ce5550916ea
md" R (mean, sd): `theta` 0.528, 0.063; 0.0048, 0.0010; 0.814, 0.095; 0.0043, 0.0009; `pop_init` 36.3, 6.4; 142, 23; `sigma` 0.27, 0.05; 0.25, 0.05; `p` 0.18, 0.02; 0.18, 0.02."

# ╔═╡ d8b4c214-68f6-5b91-b915-8e64b2db77ff
begin
	# The transformed parameters pop and the generated quantities pelts_pred
	post16_5 = posterior_df(r16_5)
	let rng = Xoshiro(1651), N = data16_5.N
		pops = map(eachrow(post16_5)) do r
			solve_lynx_hare([r["pop_init.1"], r["pop_init.2"]], [r["theta.$i"] for i in 1:4], N)
		end
		for t in 1:N, k in 1:2
			post16_5[!, "pop.$t.$k"] = [pop[t][k] for pop in pops]
		end
		for t in 1:N, k in 1:2
			post16_5[!, "pelts_pred.$t.$k"] = rand.(rng, LogNormal.(log.(post16_5[:, "pop.$t.$k"] .*
				post16_5[:, "p.$k"]), post16_5[:, "sigma.$k"]))
		end
	end
end;

# ╔═╡ 14d2addb-58e2-5c32-896f-e37a9753030d
md" #### Julia code snippet 16.19"

# ╔═╡ 70437768-09a7-5827-bee9-88b51976f583
md" The observed pelts (points) and 21 time series of predicted pelts from the posterior distribution. They are jagged because of the measurement error."

# ╔═╡ 222d8b27-15c2-52f6-abbd-a180ddd7acd1
let
	f = Figure(size = (900, 450))
	ax = Axis(f[1, 1]; xlabel = "year", ylabel = "thousands of pelts", limits = (nothing, (0, 120)))
	for s in 1:21
		lines!(ax, lynx_hare.Year, [post16_5[s, "pelts_pred.$t.2"] for t in 1:21]; color = (:black, 0.2), linewidth = 2)
		lines!(ax, lynx_hare.Year, [post16_5[s, "pelts_pred.$t.1"] for t in 1:21]; color = (:darkblue, 0.3), linewidth = 2)
	end
	scatter!(ax, lynx_hare.Year, lynx_hare.Hare; color = :black)
	scatter!(ax, lynx_hare.Year, lynx_hare.Lynx; color = :darkblue)
	text!(ax, 1915.5, 95; text = "Lepus", align = (:right, :center))
	text!(ax, 1917.5, 50; text = "Lynx", color = :darkblue, align = (:right, :center))
	f
end

# ╔═╡ d6cbc99d-f9e8-5328-b073-98b19b2daec5
md" #### Julia code snippet 16.20"

# ╔═╡ 634bf3c8-bb59-5ac7-8198-1e565ca2e26a
md" The populations themselves, without the measurement error, are smooth."

# ╔═╡ a4be020d-cf4b-565a-acc6-a57d9beaaa94
let
	f = Figure(size = (900, 450))
	ax = Axis(f[1, 1]; xlabel = "year", ylabel = "thousands of animals", limits = (nothing, (0, 500)))
	for s in 1:21
		lines!(ax, lynx_hare.Year, [post16_5[s, "pop.$t.2"] for t in 1:21]; color = (:black, 0.2), linewidth = 2)
		lines!(ax, lynx_hare.Year, [post16_5[s, "pop.$t.1"] for t in 1:21]; color = (:darkblue, 0.4), linewidth = 2)
	end
	f
end

# ╔═╡ 839a0d79-42f6-5838-9d80-32b608731853
md"""
#### The Stan models with CmdStan.jl, for comparison

The Stan models of the CmdStan notebook against the DynamicHMC draws. Needs a CmdStan installation (see the README). The generated quantities `pelts_pred` of m16.5 are random draws in both.
"""

# ╔═╡ b736daa0-d267-481b-a8fb-7133c722874f
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 8d7723ef-1a1b-42a8-a7ec-6f9c6b5bf5e0
if compare_stan
	using CmdStan
end

# ╔═╡ f89b4206-13f8-5164-a585-649d56101071
stan16_1 = "
data {
	int<lower=1> N;
	vector<lower=0>[N] w;
	vector<lower=0>[N] h;
}
parameters {
	real<lower=0, upper=1> p;
	real<lower=0> k;
	real<lower=0> sigma;
}
model {
	p ~ beta(2, 18);
	k ~ exponential(0.5);
	sigma ~ exponential(1);
	w ~ lognormal(log(pi() * k * p^2 * h^3), sigma);
}
";

# ╔═╡ ac89599b-98fe-5994-8114-fcf9d30c5081
stan16_2 = "
data {
	int<lower=1> N;
	array[N] int<lower=1, upper=3> y;
	array[N] int<lower=0, upper=1> majority_first;
}
parameters {
	simplex[5] p;
}
model {
	vector[5] phi;

	// prior
	p ~ dirichlet(rep_vector(4, 5));

	// probability of data
	for (i in 1:N) {
		phi[1] = y[i] == 2;										// majority
		phi[2] = y[i] == 3;										// minority
		phi[3] = y[i] == 1;										// maverick
		phi[4] = 1.0 / 3.0;										// random
		phi[5] = y[i] == (majority_first[i] == 1 ? 2 : 3);		// follow first

		// average over log( p_s * Pr(y_i | s) )
		target += log_sum_exp(log(p) + log(phi));
	}
}
";

# ╔═╡ 90fb68df-60a5-5c0a-9968-04abb4a2ccc7
stan16_4 = "
data {
	int<lower=1> N;
	array[N] int<lower=0> n;
	vector<lower=0>[N] age;
	vector<lower=0>[N] seconds;
}
parameters {
	real<lower=0> phi;
	real<lower=0> k;
	real<lower=0> theta;
}
model {
	phi ~ lognormal(log(1), 0.1);
	k ~ lognormal(log(2), 0.25);
	theta ~ lognormal(log(5), 0.25);
	n ~ poisson(seconds .* (phi * (1 - exp(-k * age))^theta));
}
";

# ╔═╡ f5347327-e8ab-519a-b8b9-2f5de6aa2f3c
stan16_5 = "
functions {
	// state: {lynx, hares}
	vector dpop_dt(real t, vector pop, array[] real theta) {
		real L = pop[1];
		real H = pop[2];
		real bh = theta[1];
		real mh = theta[2];
		real ml = theta[3];
		real bl = theta[4];
		// differential equations
		real dH_dt = (bh - mh * L) * H;
		real dL_dt = (bl * H - ml) * L;
		return [dL_dt, dH_dt]';
	}
}
data {
	int<lower=0> N;								// number of measurement times
	array[N, 2] real<lower=0> pelts;			// measured populations
}
transformed data {
	array[N - 1] real times_measured;			// N-1 because first time is initial state
	for (i in 2:N)
		times_measured[i - 1] = i;
}
parameters {
	array[4] real<lower=0> theta;				// { bh, mh, ml, bl }
	vector<lower=0>[2] pop_init;				// initial population state
	array[2] real<lower=0> sigma;				// measurement errors
	array[2] real<lower=0, upper=1> p;			// trap rate
}
transformed parameters {
	array[N] vector[2] pop;
	pop[1] = pop_init;
	pop[2:N] = ode_rk45_tol(dpop_dt, pop_init, 0, times_measured, 1e-5, 1e-3, 500, theta);
}
model {
	// priors
	theta[{1, 3}] ~ normal(1, 0.5);				// bh, ml
	theta[{2, 4}] ~ normal(0.05, 0.05);			// mh, bl
	sigma ~ exponential(1);
	pop_init ~ lognormal(log(10), 1);
	p ~ beta(40, 200);
	// observation model: connect latent population state to observed pelts
	for (t in 1:N)
		for (k in 1:2)
			pelts[t, k] ~ lognormal(log(pop[t, k] * p[k]), sigma[k]);
}
generated quantities {
	array[N, 2] real pelts_pred;
	for (t in 1:N)
		for (k in 1:2)
			pelts_pred[t, k] = lognormal_rng(log(pop[t, k] * p[k]), sigma[k]);
}
";

# ╔═╡ 4cf81115-01b3-5a09-8183-e0944ae6a00c
if compare_stan
	stan_models = [
		("m16.1", stan16_1, data16_1, posterior_df(r16_1), (seed = 1,)),
		("m16.2", stan16_2, data16_2, posterior_df(r16_2), (seed = 1,)),
		("m16.4", stan16_4, data16_4, posterior_df(r16_4), (seed = 1,)),
		("m16.5", stan16_5, data16_5, post16_5, (method = Sample(delta = 0.95), seed = 1)),
	]
end;

# ╔═╡ 5e70ade1-a679-5197-bc3e-63105bd743cb
if compare_stan
	stan_results = [compare_with_stan(name, prog, data, post; kwargs...)
		for (name, prog, data, post, kwargs) in stan_models]
end;

# ╔═╡ 532879b4-df8b-545b-ba39-cb94f3a798d4
if compare_stan
	stan_comparison = mapreduce(r -> r.comparison, vcat, stan_results)
end

# ╔═╡ 6b80889b-bdd8-52ad-98d9-0aa8831dc2e9
md" The largest difference between the DynamicHMC and the Stan posterior means, in units of their standard deviation:"

# ╔═╡ 2924ae7d-3fff-5cb2-ada3-cde4c17ce643
if compare_stan
	maximum(abs, stan_comparison.z)
end

# ╔═╡ fbc09cbb-b5da-5a65-b729-29e8f8aed53a
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ bec58eb9-4d39-519f-848d-13fe1136b731
if compare_stan
	stan_timing = DataFrame(map(r -> r.timing, stan_results))
end

# ╔═╡ 74d9fb82-2d8e-5b2f-a910-bcfcde621b7e
md" ## 16.6 - Practice."

# ╔═╡ e0799434-334d-537a-8d53-41e449426056
md" #### Julia code snippet 16.21"

# ╔═╡ 8eb5d3e9-118c-56d3-97d6-e42a9568a857
md" The data for an autoregressive model of the lynx and hares."

# ╔═╡ 4d810467-ebdd-56ab-9f44-33ed9ba5cd0e
data_ar1 = (
	L = lynx_hare.Lynx[2:21],
	L_lag1 = lynx_hare.Lynx[1:20],
	H = lynx_hare.Hare[2:21],
	H_lag1 = lynx_hare.Hare[1:20],
)

# ╔═╡ Cell order:
# ╠═57d8da64-655c-585c-94b0-615654141c79
# ╠═31fd2964-283c-5465-8f9d-e36e10ad1cfe
# ╠═78ac1b9f-52ef-5775-802c-d3953b051b22
# ╟─5c9f893e-7dae-5883-a568-e372c3c2690a
# ╟─7dc2c447-906f-5a2f-97b8-ae339e8b80cb
# ╠═0fb99f41-4e61-525e-92c1-d9d277256232
# ╟─80258c08-e61d-589a-8ec2-ee8f695552cc
# ╟─7428dc92-8751-55bd-a57f-72159baed194
# ╟─d1905aa7-f95d-52fd-b9be-e4bb750d326c
# ╟─f0ad0c21-7616-53a5-8fa4-8f2c6341a164
# ╟─8590980e-0838-51ad-9187-146102e6cf6d
# ╠═c27da753-23a4-526c-a9ab-457489be0fa4
# ╟─32226d1a-44c9-506c-b3ee-7b6192016508
# ╟─273f9475-4b00-5e97-b084-7146a9d0d61b
# ╟─ec77dc0b-fccf-547e-8a10-350f468c14eb
# ╠═0669b0ec-e793-5394-978c-1f21d967de12
# ╠═769be438-60f1-568d-8a8a-58a07e7c4706
# ╠═4c3b5ef9-d5d7-54b6-acc6-be327e7d07df
# ╟─d87ef2eb-3cba-5a3e-ac8f-fec06695d2d5
# ╟─7f38d998-e104-53c1-923d-407e9195de17
# ╠═c505a3bf-a267-565d-a7a8-0a77db2fc24b
# ╟─34754a14-6fb0-572a-be95-46fd60d3dd1c
# ╠═91f57d7d-30ac-59cf-9279-729a09590679
# ╟─ca9cfba6-f792-5413-b43e-06014c51ff8c
# ╟─8e19070a-9384-5589-82eb-73d38592c900
# ╟─497a55e4-cf72-53af-8c62-b471ce91c867
# ╟─2f7485a3-4714-5a3d-b8ce-73506e19300c
# ╠═0623f78e-fcad-5fee-b854-4b21e1823c22
# ╠═335cf336-de3c-5710-847b-cf35aeec3009
# ╟─fb5a220f-6cd7-58eb-b08a-62887d373245
# ╟─8ffb19c9-4935-5da3-8cd2-e14faf649391
# ╠═775986fb-de0e-5f67-91bb-b0c5a7593cbe
# ╟─36ecaf6a-950f-5d11-8f0d-af59f1ad0436
# ╟─4beb4078-5f67-514a-a66f-51447c304359
# ╠═138b988a-f598-57c1-ae8c-c1dc1af5b3f7
# ╟─e7e3c4de-f486-5a6d-ba1e-f01f45cbbe78
# ╟─99f9edd7-1c64-5a10-bbae-ee76f8eaa2cb
# ╟─2a6ece38-2abf-5009-ae71-24c70304c3bf
# ╟─015a754d-5b3b-5031-8b6c-bb9b2df4b02c
# ╠═887e0382-17d4-5875-a46b-f4c6bfb144f4
# ╟─2eb49489-b7ad-50d2-a32a-a7f90b861931
# ╟─6997695b-16d5-5d7e-afbf-53424f460a85
# ╠═128b5bca-7824-5e1f-a2d9-bfdc581b6b6e
# ╠═bba1e0d7-3678-57c0-86ea-7c919985c6a5
# ╟─667548f7-756d-5fc0-8109-91bc1ab02826
# ╟─9fb3adcf-39b7-5d72-9e56-bcb9d4c1b4df
# ╠═e76b884b-0ca1-5ca1-be50-0ca39e88efb3
# ╟─c1d2a6a3-41be-554c-9de7-a0b78399ec54
# ╟─8ff399c9-6639-530b-9688-d04e40cc1cb6
# ╠═ac516b50-a16b-5392-b64b-65a373c8706f
# ╟─82219ced-1707-54a8-823a-c12286bab642
# ╟─18d33af7-80e0-5571-90d7-256e235a5bb1
# ╟─124c0d1f-d3da-5efc-942e-35333f6e5142
# ╠═0075e714-e9e5-5d0b-9380-290cbd4ebf5c
# ╠═21deaff4-7338-5641-a21f-89e6067db864
# ╟─4783083d-8a32-59f5-91f0-9d51282ed315
# ╟─f728dc9c-c7f5-5f1a-abab-545f5365e830
# ╟─6cdf1299-c41d-5156-9de0-dbe48dda125b
# ╠═8e1da64c-b1d8-594f-b4e9-397779ca8039
# ╠═a96d4185-7abb-5a18-8cc1-5dd248914d40
# ╠═506701f0-2b22-5049-bb6b-563adea2b9e5
# ╠═cb76b1a4-b555-5aa3-acc0-52ad2c58087e
# ╟─50612491-9638-517e-9c87-8f12974f085a
# ╟─52fe54dc-e676-5e20-b1ca-60ca054359da
# ╟─1a7416d4-11a3-5a41-9437-6243369c6556
# ╠═34656d67-860b-59ca-b333-43468f660a8f
# ╟─2cf32aee-8f6d-5026-91a7-c4d78fc9dfb4
# ╟─d880386c-9ebd-5845-a359-92a2846f7ae6
# ╠═a1b14d93-62ae-5180-8be0-2921c264f564
# ╠═22d91174-e182-5c81-947f-a9e1055d7ca8
# ╟─0ed8c195-8620-560f-a450-d13793e579c2
# ╟─cd3e648f-f82b-5afe-a49a-41cb52688d28
# ╟─32b69d29-149e-5f4a-8aaf-284af93d5903
# ╠═46756282-6772-5267-92c5-2774caf0e6be
# ╟─447efca0-ffe6-52bb-a39e-987c2207903e
# ╠═6ddf123f-063b-54f9-8b29-ae46c62cfb5f
# ╟─9a4a23b6-5cc7-5d15-aa36-c8d2b135e8a6
# ╟─374998ff-3277-5d8f-aaf7-edd06c10b4ba
# ╟─33e1a7c1-0302-5164-ba9e-fbc1fbef1ac5
# ╠═22794c5b-57fc-513b-820a-cd7b25cfd36f
# ╟─500c0f1f-6ba4-5d11-833e-ba1f568c70de
# ╟─3aa61e64-8d5f-5a68-b495-d9899d4e3bd8
# ╟─ec4d4f28-473e-5518-9e5f-3a10ee987d12
# ╠═89ebaeaa-d4ae-59c3-a3bd-009f790621f0
# ╟─8b4e3451-7b03-59fb-a791-8018e4a6d5ff
# ╠═af1fbcd5-c60e-5193-91f5-8db313e51fdb
# ╠═43877c2e-69c1-5ded-9878-686e0b76de76
# ╟─1871de72-04ed-54ba-a756-3ce5550916ea
# ╠═d8b4c214-68f6-5b91-b915-8e64b2db77ff
# ╟─14d2addb-58e2-5c32-896f-e37a9753030d
# ╟─70437768-09a7-5827-bee9-88b51976f583
# ╠═222d8b27-15c2-52f6-abbd-a180ddd7acd1
# ╟─d6cbc99d-f9e8-5328-b073-98b19b2daec5
# ╟─634bf3c8-bb59-5ac7-8198-1e565ca2e26a
# ╠═a4be020d-cf4b-565a-acc6-a57d9beaaa94
# ╟─839a0d79-42f6-5838-9d80-32b608731853
# ╠═b736daa0-d267-481b-a8fb-7133c722874f
# ╠═8d7723ef-1a1b-42a8-a7ec-6f9c6b5bf5e0
# ╠═f89b4206-13f8-5164-a585-649d56101071
# ╠═ac89599b-98fe-5994-8114-fcf9d30c5081
# ╠═90fb68df-60a5-5c0a-9968-04abb4a2ccc7
# ╠═f5347327-e8ab-519a-b8b9-2f5de6aa2f3c
# ╠═4cf81115-01b3-5a09-8183-e0944ae6a00c
# ╠═5e70ade1-a679-5197-bc3e-63105bd743cb
# ╠═532879b4-df8b-545b-ba39-cb94f3a798d4
# ╟─6b80889b-bdd8-52ad-98d9-0aa8831dc2e9
# ╠═2924ae7d-3fff-5cb2-ada3-cde4c17ce643
# ╟─fbc09cbb-b5da-5a65-b729-29e8f8aed53a
# ╠═bec58eb9-4d39-519f-848d-13fe1136b731
# ╟─74d9fb82-2d8e-5b2f-a910-bcfcde621b7e
# ╟─e0799434-334d-537a-8d53-41e449426056
# ╟─8eb5d3e9-118c-56d3-97d6-e42a9568a857
# ╠═4d810467-ebdd-56ab-9f44-33ed9ba5cd0e
