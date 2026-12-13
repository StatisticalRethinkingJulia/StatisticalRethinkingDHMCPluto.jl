### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ 68ca3c2e-ac58-4463-b20d-0aa77613f11d
using Pkg

# ╔═╡ 69c11bfd-ea51-4410-a6f6-e74896c327cd
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 6be5b45f-1577-46e7-938d-04ecfa870dfd
begin
	using GLM
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end;

# ╔═╡ 69417c31-e7af-4998-9f75-ed5687567074
md" ## Chapter 0 - Preface of Statistical Rethinking (DynamicHMC)."

# ╔═╡ 524a3e87-c8f9-4bdd-b086-cfee22c170b9
md" ##### Set page layout for notebook."

# ╔═╡ 9869b6f2-78d2-45ae-b6e5-0c17c2a40898
notebook_layout()

# ╔═╡ ac583844-891e-4e80-b993-df8c0d33aad8
md" #### Julia code snippet 0.5"

# ╔═╡ 6bfe5b82-0be1-4633-a0e6-c24073b9c887
md" Snippet 0.5 installs R's `rethinking` package. Here the packages are loaded in the first cells of the notebook."

# ╔═╡ 8a0cf0a9-f1b2-431b-a88f-152bf6f3df95
md" #### Julia code snippet 0.1"

# ╔═╡ afdad909-5746-476e-a57e-9ab76381b3af
"All models are wrong, but some are useful!"

# ╔═╡ b8a4545b-eafa-4393-89c7-90f3016768da
println("All models are wrong, but some are useful!")

# ╔═╡ 983645c3-4f3d-4b7b-ac47-39614c195d09
md" #### Julia code snippet 0.2"

# ╔═╡ c70a15ab-fe37-4e26-a551-3e6cde55c222
begin
	x = range(1, 2, length=2)
	x = x .* 10 .|> log |> sum |> exp
end

# ╔═╡ be7119be-f9cf-451e-87b0-d2bf84b78f88
md" #### Julia code snippet 0.3"

# ╔═╡ 19fdb69e-60fc-43ff-a5f1-2774ffafde69
let
	p₁ = log(0.01^200)
	p₂ = 200 * log(0.01)
	[p₁, p₂]
end

# ╔═╡ 3978fc3b-b317-4fe5-8ab3-62d19eea3e25
md" #### Julia code snippet 0.4"

# ╔═╡ 9cc6a84b-b97a-4a93-a6b4-a607b7ccc1fc
cars = CSV.read(sr_datadir("cars.csv"), DataFrame)

# ╔═╡ a2f21bca-e452-48d1-bcb0-8518e53bc9b2
md" ##### Use GLM."

# ╔═╡ 2f368437-437c-4c91-92b0-845ef28d3667
cars_lm = lm(@formula(dist ~ speed), cars)

# ╔═╡ a2ca1992-477e-445c-9a38-17d53858721d
residuals(cars_lm)

# ╔═╡ ac138a4b-8713-44af-a6bc-153265801840
mad(residuals(cars_lm))

# ╔═╡ 5455029e-dd85-4fd7-8019-724146d0d704
std(residuals(cars_lm))

# ╔═╡ d1ea22e8-806e-42cc-8e67-94b5258a0c83
coef(cars_lm)

# ╔═╡ fdc0e232-caeb-4432-a6e0-8e92c3be8e3f
figure_size = (600, 450)

# ╔═╡ e46413ea-59fd-48c1-a7a5-bae3588396f3
let
	fig = Figure(; size = figure_size)
	xlabel = "Speed"
	ylabel = "Distance"
	let
		title = "Scatterplot of dist on speed."
		ax = Axis(fig[1, 1]; title, xlabel, ylabel)
		for (ind, dist) in enumerate(cars.dist)
			text!("$(dist)"; position=(cars.speed[ind], cars.dist[ind]), fontsize=10)
		end
	end
	let
		x = LinRange(4, 25, 100)
		title = "Linear regression line"
		ax = Axis(fig[1, 2]; title, xlabel, ylabel)
		scatter!(cars.speed, cars.dist)
		lines!(x, coef(cars_lm)[1] .+ coef(cars_lm)[2] .* x; color=:darkred)
		text!("dist = -17.6 + 3.9 * speed"; position=(5, 100))
	end

	fig
end

# ╔═╡ 6b83122d-3ef1-4d84-92b6-22533a559aa4
md"""
##### The same regression as a Bayesian model.

The Stan model of the CmdStan notebook:

```stan
data {
	int N;
	vector[N] dist;
	vector[N] speed;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	// Priors
	a ~ uniform(-20, 20);
	b ~ uniform(1, 10);
	sigma ~ exponential(1);
	// Compute mu
	mu = a + b * speed;
	// LogLikelihood
	dist ~ normal(mu, sigma);
}
```

The DynamicHMC translation. The `data` block becomes the fields of a struct and the `model` block its log density.

`a` and `b` are declared without bounds, but their uniform priors give a log density of minus infinity outside (-20, 20) and (1, 10): Stan's sampler rejects such proposals. In the translation the bounds move into the transformation, `as(Real, -20, 20)` and `as(Real, 1, 10)`, so the sampler never proposes them. The posterior is the same. This matters here: the least squares intercept, -17.6, is close to the bound of -20.
"""

# ╔═╡ 5da80f66-5e41-4348-9d7d-5fc8c0964220
begin
	struct M0_0
		speed::Vector{Float64}
		dist::Vector{Float64}
	end

	function (m::M0_0)(θ)
		(; a, b, sigma) = θ
		# Priors
		lp = logpdf(Uniform(-20, 20), a) + logpdf(Uniform(1, 10), b) +
			logpdf(Exponential(1), sigma)
		# Log likelihood, with mu = a + b * speed
		lp + sum(i -> logpdf(Normal(a + b * m.speed[i], sigma), m.dist[i]), eachindex(m.dist))
	end

	t0_0 = as((a = as(Real, -20, 20), b = as(Real, 1, 10), sigma = asℝ₊))
end;

# ╔═╡ 7b5ee87c-d58e-4c0f-8d41-ca7b66184ad2
begin
	m0_0 = M0_0(cars.speed, cars.dist)
	r0_0 = dhmc_sample(m0_0, t0_0; rng = Xoshiro(1))
	dhmc_summary(r0_0)
end

# ╔═╡ 288d892d-5607-450c-b42f-54bcf0234882
tree_summary(r0_0)

# ╔═╡ f23940df-da06-4387-814c-cfb9938c83c4
begin
	post0_0 = posterior_df(r0_0)
	ms0_0 = model_summary(post0_0, [:a, :b, :sigma])
end

# ╔═╡ c81acaf1-497e-4a8f-a9f5-304b82cd9df0
post0_0

# ╔═╡ 52c014c4-571f-4a46-9cce-aeb695fb85ae
md" ##### Extract mean a and b params."

# ╔═╡ 3c2106bd-6bd1-46b0-b8f1-824bb6c7d28d
mean_a, mean_b, mean_sigma = ms0_0[:, :mean]

# ╔═╡ f55dba0f-057a-4bf1-be3c-f71b465f60cb
mean(Array(post0_0); dims=1)

# ╔═╡ 166c0bf5-647f-40df-b231-959fbdc4e020
md" ##### Plot residuals."

# ╔═╡ 3091a303-7f38-4478-bb33-9edd4bb20ebc
let
	f = Figure(; size = figure_size)
	ax = Axis(f[1, 1]; title = "Speed vs residual of predicted distance", xlabel = "Speed", ylabel = "Model residual")
	resid = cars.dist - (mean_a .+ mean_b * cars.speed)
	scatter!(cars.speed, resid; color=:darkblue)
	hlines!([0.0]; color=:darkred)
	for (ind, dist) in enumerate(cars.dist)
		text!("$(dist)"; position=(cars.speed[ind] + 0.1, resid[ind]), fontsize=12)
	end
	f
end

# ╔═╡ 7b754643-6497-4f2b-b780-2fd44b72711e
let
	fig = Figure(; size = figure_size)
	xlabel = "Speed"
	ylabel = "Distance"
	let
		title = "Scatterplot of dist and speed."
		ax = Axis(fig[1, 1]; title, xlabel, ylabel)
		for (ind, dist) in enumerate(cars.dist)
			text!("$(dist)"; position=(cars.speed[ind], cars.dist[ind]), fontsize=10)
		end
	end
	x = LinRange(4, 25, 100)
	median_a, median_b = ms0_0[1:2, :median]    # rows a, b
	title = "Regression line of distance on speed\nDynamicHMC (red), GLM (darkblue)\nand sample regression lines (grey)"
	ax = Axis(fig[1, 2]; title, xlabel, ylabel)
	for i in 1:100
		lines!(x, post0_0.a[i] .+ post0_0.b[i] .* x; color=:lightgrey)
	end
	lines!(x, median_a .+ median_b .* x; color=:darkred)
	lines!(x, coef(cars_lm)[1] .+ coef(cars_lm)[2] .* x; color=:darkblue)
	scatter!(cars.speed, cars.dist)
	text!("DynamicHMC: dist = $(round(median_a; digits=1)) + $(round(median_b; digits=1)) * speed"; position=(5, 100))
	text!("GLM: dist = $(round(coef(cars_lm)[1]; digits=1)) + $(round(coef(cars_lm)[2]; digits=1)) * speed"; position=(5, 105))
	fig
end

# ╔═╡ c2bad864-f471-43ed-b319-63ef4123ff6f
md"""
The Bayesian line is flatter than the least squares line: the prior on `a` keeps the intercept above -20, and the `exponential(1)` prior on `sigma` pulls it below the residual standard deviation of about 15.
"""

# ╔═╡ 8030849c-12c4-42ff-863b-f504e7c5e09c
md"""
#### m0.0 with CmdStan.jl, for comparison

Stan's NUTS on `stan0_0`. Needs a CmdStan installation (see the README).
"""

# ╔═╡ 100cea50-1dd9-42b6-ada5-b3eeb305017a
stan0_0 = "
data {
	int N;
	vector[N] dist;
	vector[N] speed;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma;
}
model {
	vector[N] mu;
	// Priors
	a ~ uniform(-20, 20);
	b ~ uniform(1, 10);
	sigma ~ exponential(1);
	// Compute mu
	mu = a + b * speed;
	// LogLikelihood
	dist ~ normal(mu, sigma);
}";

# ╔═╡ 2a9cffba-4b6e-46e1-8200-63bd41c49bdc
begin
	data = (N = length(cars.speed), speed = cars.speed, dist = cars.dist)
	m0_0s = StanModel("m0_0s", stan0_0)
	fit0_0s = stan(m0_0s, Sample(); data)
	post0_0s = posterior_df(fit0_0s)
	compare_posteriors(post0_0, post0_0s)
end

# ╔═╡ 6a48f38e-4654-4de7-94da-9aabea53e04d
let
	f = Figure(; size = (1100, 400))
	for (i, p) in enumerate([:a, :b, :sigma])
		ax = Axis(f[1, i]; title = "Posterior $p", xlabel = string(p))
		density!(ax, post0_0[!, p]; label = "DynamicHMC", color = (:darkblue, 0.4))
		density!(ax, post0_0s[!, p]; label = "Stan", color = (:darkred, 0.4))
		axislegend(ax)
	end
	f
end

# ╔═╡ Cell order:
# ╠═68ca3c2e-ac58-4463-b20d-0aa77613f11d
# ╠═69c11bfd-ea51-4410-a6f6-e74896c327cd
# ╠═6be5b45f-1577-46e7-938d-04ecfa870dfd
# ╟─69417c31-e7af-4998-9f75-ed5687567074
# ╟─524a3e87-c8f9-4bdd-b086-cfee22c170b9
# ╠═9869b6f2-78d2-45ae-b6e5-0c17c2a40898
# ╟─ac583844-891e-4e80-b993-df8c0d33aad8
# ╟─6bfe5b82-0be1-4633-a0e6-c24073b9c887
# ╟─8a0cf0a9-f1b2-431b-a88f-152bf6f3df95
# ╠═afdad909-5746-476e-a57e-9ab76381b3af
# ╠═b8a4545b-eafa-4393-89c7-90f3016768da
# ╟─983645c3-4f3d-4b7b-ac47-39614c195d09
# ╠═c70a15ab-fe37-4e26-a551-3e6cde55c222
# ╟─be7119be-f9cf-451e-87b0-d2bf84b78f88
# ╠═19fdb69e-60fc-43ff-a5f1-2774ffafde69
# ╟─3978fc3b-b317-4fe5-8ab3-62d19eea3e25
# ╠═9cc6a84b-b97a-4a93-a6b4-a607b7ccc1fc
# ╟─a2f21bca-e452-48d1-bcb0-8518e53bc9b2
# ╠═2f368437-437c-4c91-92b0-845ef28d3667
# ╠═a2ca1992-477e-445c-9a38-17d53858721d
# ╠═ac138a4b-8713-44af-a6bc-153265801840
# ╠═5455029e-dd85-4fd7-8019-724146d0d704
# ╠═d1ea22e8-806e-42cc-8e67-94b5258a0c83
# ╠═fdc0e232-caeb-4432-a6e0-8e92c3be8e3f
# ╠═e46413ea-59fd-48c1-a7a5-bae3588396f3
# ╟─6b83122d-3ef1-4d84-92b6-22533a559aa4
# ╠═5da80f66-5e41-4348-9d7d-5fc8c0964220
# ╠═7b5ee87c-d58e-4c0f-8d41-ca7b66184ad2
# ╠═288d892d-5607-450c-b42f-54bcf0234882
# ╠═f23940df-da06-4387-814c-cfb9938c83c4
# ╠═c81acaf1-497e-4a8f-a9f5-304b82cd9df0
# ╟─52c014c4-571f-4a46-9cce-aeb695fb85ae
# ╠═3c2106bd-6bd1-46b0-b8f1-824bb6c7d28d
# ╠═f55dba0f-057a-4bf1-be3c-f71b465f60cb
# ╟─166c0bf5-647f-40df-b231-959fbdc4e020
# ╠═3091a303-7f38-4478-bb33-9edd4bb20ebc
# ╠═7b754643-6497-4f2b-b780-2fd44b72711e
# ╟─c2bad864-f471-43ed-b319-63ef4123ff6f
# ╟─8030849c-12c4-42ff-863b-f504e7c5e09c
# ╠═100cea50-1dd9-42b6-ada5-b3eeb305017a
# ╠═2a9cffba-4b6e-46e1-8200-63bd41c49bdc
# ╠═6a48f38e-4654-4de7-94da-9aabea53e04d
