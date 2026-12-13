### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# ╔═╡ c6543d44-f47a-411b-9700-47700695c616
using Pkg

# ╔═╡ 8a054719-5ecb-4dd0-b14e-b5057fceb43a
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 18fd5f4a-14ba-4bd3-8972-34c0a1f4d58b
begin
	using Random
	using CairoMakie

	# DynamicHMC.jl, TransformVariables.jl, the support functions and data
	using StatisticalRethinkingDHMCPlutoSupport
end

# ╔═╡ c44c7f7e-d8a3-4500-bfe5-3e157d6767c5
md" ## Chapter 4.3 Gaussian model of height (DynamicHMC)."

# ╔═╡ 4b81d952-91ce-444f-b77a-ff9bff9e14f0
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 38%)")

# ╔═╡ 6e3c311f-812e-40bd-90f9-41918aef554f
begin
	howell1 = CSV.read(sr_datadir("Howell1.csv"), DataFrame)
	d2 = howell1[howell1.age .>= 18, :]
end;

# ╔═╡ 3486aad5-7dca-4b1e-ae4f-c940204ffcf4
md"""
#### Julia code snippet 4.16 (m4.1)

The Stan model, as used in StatisticalRethinkingCmdStanPluto:

```stan
data {
  int N;
  array[N] real<lower=0> height;
}
parameters {
  real<lower=0> sigma;
  real<lower=0,upper=250> mu;
}
model {
  mu ~ normal(178, 20);
  sigma ~ uniform(0 , 50);
  height ~ normal(mu, sigma);
}
```

The DynamicHMC translation. The `data` block becomes the fields of a struct, the `model` block its log density, and the constraints in the `parameters` block a transformation. Stan's `sigma ~ uniform(0, 50)` rejects `sigma > 50`, so `sigma` gets the bounds (0, 50).
"""

# ╔═╡ aafc4ed9-7022-4ce4-b08c-4b0b9ed2c2a5
begin
	struct M4_1{T}
		height::T
	end

	function (m::M4_1)(θ)
		(; mu, sigma) = θ
		logpdf(Normal(178, 20), mu) +
			logpdf(Uniform(0, 50), sigma) +
			loglikelihood(Normal(mu, sigma), m.height)
	end

	t4_1 = as((mu = as(Real, 0, 250), sigma = as(Real, 0, 50)))
end;

# ╔═╡ 2b930d12-c89c-451a-a461-357b8c8e8800
r4_1 = dhmc_sample(M4_1(d2.height), t4_1; rng = Xoshiro(41));

# ╔═╡ 68ee370d-904b-447f-8abc-eb1109bff9ba
post4_1 = posterior_df(r4_1)

# ╔═╡ 211932bd-ca0e-4e9c-8076-7def6bfdcf0b
model_summary(post4_1, [:mu, :sigma])

# ╔═╡ 0af323ad-c1e7-4224-83ed-0b0c10c600e6
dhmc_summary(r4_1)

# ╔═╡ a763873a-b8cb-413b-a99d-52ec8f8d085f
tree_summary(r4_1)

# ╔═╡ e3c84b9c-ea69-47cf-a061-a78940667022
md"""
#### The same model with CmdStan.jl, for comparison

Needs a CmdStan installation (see the README).
"""

# ╔═╡ 062d167a-2fbb-4c85-9dc9-d8ff23630483
begin
	stan4_1 = "
	data {
	  int N;
	  array[N] real<lower=0> height;
	}
	parameters {
	  real<lower=0> sigma;
	  real<lower=0,upper=250> mu;
	}
	model {
	  mu ~ normal(178, 20);
	  sigma ~ uniform(0 , 50);
	  height ~ normal(mu, sigma);
	}
	"
	m4_1s = StanModel("m4.1s", stan4_1)
	fit4_1s = stan(m4_1s, Sample();
		data = (N = length(d2.height), height = d2.height),
		init = (mu = 180.0, sigma = 10.0))
	post4_1s = posterior_df(fit4_1s)
	model_summary(post4_1s, [:mu, :sigma])
end

# ╔═╡ 3946ac97-4ebb-4ec8-8570-a4bcdcf3e49d
let
	f = Figure(; size = default_figure_resolution)
	for (i, p) in enumerate([:mu, :sigma])
		ax = Axis(f[1, i]; title = "Posterior $p", xlabel = string(p))
		density!(ax, post4_1[!, p]; label = "DynamicHMC", color = (:darkblue, 0.4))
		density!(ax, post4_1s[!, p]; label = "Stan", color = (:darkred, 0.4))
		axislegend(ax)
	end
	f
end

# ╔═╡ Cell order:
# ╠═c6543d44-f47a-411b-9700-47700695c616
# ╠═8a054719-5ecb-4dd0-b14e-b5057fceb43a
# ╠═18fd5f4a-14ba-4bd3-8972-34c0a1f4d58b
# ╟─c44c7f7e-d8a3-4500-bfe5-3e157d6767c5
# ╠═4b81d952-91ce-444f-b77a-ff9bff9e14f0
# ╠═6e3c311f-812e-40bd-90f9-41918aef554f
# ╟─3486aad5-7dca-4b1e-ae4f-c940204ffcf4
# ╠═aafc4ed9-7022-4ce4-b08c-4b0b9ed2c2a5
# ╠═2b930d12-c89c-451a-a461-357b8c8e8800
# ╠═68ee370d-904b-447f-8abc-eb1109bff9ba
# ╠═211932bd-ca0e-4e9c-8076-7def6bfdcf0b
# ╠═0af323ad-c1e7-4224-83ed-0b0c10c600e6
# ╠═a763873a-b8cb-413b-a99d-52ec8f8d085f
# ╟─e3c84b9c-ea69-47cf-a061-a78940667022
# ╠═062d167a-2fbb-4c85-9dc9-d8ff23630483
# ╠═3946ac97-4ebb-4ec8-8570-a4bcdcf3e49d
