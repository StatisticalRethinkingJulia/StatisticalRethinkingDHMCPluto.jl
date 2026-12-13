### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 544a87d2-d805-4e21-ab6e-930b781adbb3
using Pkg

# ╔═╡ 4d7ffd6e-a66f-4bcc-89b2-41475f856277
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ ea2a9fb2-9c5f-4e4d-86e6-31cdd3ae9a9b
begin
	# Graphics related
	using PlutoUI
	using CairoMakie
	using Optim

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end;

# ╔═╡ 5051a49f-6fe6-419a-a6d5-98a0711f6606
md" ## Chapter 2 - Small Worlds and Large World (DynamicHMC)."

# ╔═╡ 9dd8ce24-fec8-4561-a8d4-c666f2e29b2f
md" ##### Set page layout for notebook."

# ╔═╡ 2bdeefe0-64fb-463b-9006-d938bc32b452
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 18%)")

# ╔═╡ 0a619d0e-16f5-4193-9412-b747f5475670
md" ### 2.1 The garden of forking data."

# ╔═╡ 60c3fb88-df8f-4142-81a4-4f97b3afcf56
md" #### Julia code snippet 2.1"

# ╔═╡ 7ac3055d-175f-4857-905b-aeee4b7904da
begin
    ways = [0, 3, 8, 9, 0]
    ways = ways ./ sum(ways)
end

# ╔═╡ 7adf7245-a3df-4722-8bbe-b23ae97b5a4d
md" ##### One blue, 3 white balls"

# ╔═╡ ba20336d-1955-4df9-bf40-ba489e7de284
[1 * 3 * 1, 4 * 4 * 4]

# ╔═╡ 80dbeb75-33df-46f8-809a-6ef30d6a3fb9
md" ##### Two blue, 2 white balls"

# ╔═╡ df5ad05e-7030-4960-8223-03624221e322
[2 * 2 * 2, 4 * 4 * 4]

# ╔═╡ 66bc9f5a-aee2-491a-97f4-1a9634af24fe
md" ##### Three blue, 1 white balls"

# ╔═╡ 3414646a-4fd5-4dd3-934c-ecec9abdd492
[3 * 1 * 3, 4 * 4 * 4]

# ╔═╡ 9b38061e-b583-4eec-9cca-a8e2bbc26482
md" ### 2.2 Building a model."

# ╔═╡ 4c94c708-1a76-45c4-ad43-10d6ae2db30f
md" ### 2.3 Components of the model."

# ╔═╡ 92cf6b8e-7fd4-4bd3-be66-5322912fd4af
md" #### Julia code snippet 2.2"

# ╔═╡ 76b092fd-1502-4b60-8146-8a702beef46d
let
    b = Binomial(9, 0.5)
    pdf(b, 6)
end

# ╔═╡ 93a36e05-cef0-4414-a3c7-46851a650120
mean(rand(Binomial(3, 1/4), 100000))/3

# ╔═╡ 76c91341-e49a-4c07-87ac-5e58632244d0
mean(rand(Binomial(3, 2/4), 100000))/3

# ╔═╡ 5c0a3c26-01fc-4ca5-9495-5b070f9aea25
mean(rand(Binomial(3, 3/4), 100000))/3

# ╔═╡ a77acd59-f9f6-4542-8b82-0a0b5b5c7efd
md" #### Julia code snippet 2.3"

# ╔═╡ 91bbfcc2-ee94-4d86-8ec5-6855764395ba
md" ##### Size of the grid."

# ╔═╡ e2ce68eb-4366-41d3-8468-0916eb7265ab
n_size = 30

# ╔═╡ 1ae55217-27f8-4eab-942b-52c7e7eacd3e
md" ##### Grid and prior."

# ╔═╡ 4bb59896-caf4-4f78-85aa-e7fff3068c04
p_grid = range(0, 1; length=n_size)

# ╔═╡ a2515b56-d88a-4216-8d16-1a8913cfc49e
prior = [pdf(Uniform(0, 1), i) for i in p_grid] ./ n_size

# ╔═╡ d36472da-d497-4ea4-854f-c8b44cb3407e
md" ##### Compute likelihood at each value in grid."

# ╔═╡ dbfa2267-5334-4f71-af55-e593bf973d32
likelihood = [pdf(Binomial(9, p), 6) for p in p_grid];

# ╔═╡ da930925-6c27-4f86-8aa3-4169a1bb98c8
let
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="Distribution of likelihood on the grid")
	hideydecorations!(ax, ticks = false)
	lines!(p_grid, likelihood)
	lines!(p_grid, prior; linestyle=:dash)
	f
end

# ╔═╡ 9897eebf-6e03-47e6-8122-5e9811bc7796
md" ##### Compute the product of likelihood and prior and standardize."

# ╔═╡ a1d44978-1108-4b24-be96-7446c41d2ecb
let
	unstd_posterior = likelihood .* prior
	posterior = unstd_posterior / sum(unstd_posterior)
end

# ╔═╡ 8df23b69-5770-4bb4-bfbe-42b07cfab8e8
md" ##### Reproduce figure 2.5."

# ╔═╡ 4101cae5-0528-45b6-bb80-0f2329c1e365
let
	f = Figure(;size = default_figure_resolution)
	obs = "WLWWWLWLW"
	w = 0
	l = 0
	r = 1
	c = 1
	# Below prior is not proper!
	lprior = prior * 15
	for (i, ob) in enumerate(obs)
		ob == 'W' ? (w += 1) : (l += 1)
		likelihood = [pdf(Binomial(i, p), w) for p in p_grid]
		c = i
		if i > 3
			if i < 7
				r = 2; c = i - 3
			else
				r = 3; c = i - 6
			end
		end
		ax = Axis(f[r, c]; title="N = $i:   \"$(obs[1:i])\"", xlabel="Proportion water", ylabel="Plausability")
		i < 2 && hideydecorations!(ax, ticks = false)
		lines!(p_grid, likelihood)
		lines!(p_grid, lprior; linestyle=:dash)
		lprior = copy(likelihood)
	end
	f
end

# ╔═╡ 1430f707-11f3-4ad5-bd79-e7525af45086
md" ### 2.4 Making the model go"

# ╔═╡ 812df311-5210-4a8d-aa8f-32ca24424a09
md" #### Julia code snippet 2.4"

# ╔═╡ 870aed94-c2c7-4f6f-89ee-4f2fd8e383a1
@bind N PlutoUI.Slider(5:1:1000, default=20)

# ╔═╡ ed60c636-f468-4349-9f74-361b493a26f7
let
	p_grid = range(0, 1; length=N)
	prior = repeat([1.0], N)
	likelihood = [pdf(Binomial(9, p), 6) for p in p_grid]
	unstd_posterior = likelihood .* prior
	posterior = unstd_posterior / sum(unstd_posterior)	# sums to 1, as in the book
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="$N points",
	    xlabel="probability of water",
	    ylabel="posterior probability")
	lines!(p_grid, posterior)
	scatter!(p_grid, posterior)
	f
end

# ╔═╡ cce4225a-f5a4-4e7f-bda6-9fe313448309
md" ##### 2.4.3 Grid approximation"

# ╔═╡ 1d299372-947a-4dce-88ec-40ebf7462c3f
md" #### Julia code snippet 2.5"

# ╔═╡ 1bb1d612-7825-454f-ab2f-bffcbfd94981
let
    size = 100
    p_grid = range(0, 1; length=size)

    # prior is different - 0 if p < 0.5, 1 if >= 0.5
    prior1 = convert(Vector{AbstractFloat}, p_grid .>= 0.5)

    # another prior to try (uncomment the line below)
    prior2 = exp.(-5*abs.(p_grid .- 0.5))

    # the rest is the same
    likelyhood = [pdf(Binomial(9, p), 6) for p in p_grid]

	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="probability of water", ylabel="posterior probability", title="$size points, prior: 0 below 0.5")
    unstd_posterior = likelyhood .* prior1
    posterior = unstd_posterior / sum(unstd_posterior)
	lines!(p_grid, posterior)
	scatter!(p_grid, posterior)
	ax = Axis(f[1, 2]; xlabel="probability of water", ylabel="posterior probability", title="$size points, prior: exp(-5|p - 0.5|)")
    unstd_posterior = likelyhood .* prior2
    posterior = unstd_posterior / sum(unstd_posterior)
	lines!(p_grid, posterior)
	scatter!(p_grid, posterior)
	f

end

# ╔═╡ 7004bb85-c2e5-48c9-b7b4-afc3407ecf9c
md" ##### 2.4.4 Quadratic approximation"

# ╔═╡ 82d1cf06-6cac-4c3f-8134-53330019a622
md"""
#### Julia code snippet 2.6

The globe tossing model, as a Stan model in the CmdStan notebook:

```stan
data{
    int W;
    int L;
}
parameters {
    real<lower=0, upper=1> p;
}
model {
    p ~ uniform(0, 1);
    W ~ binomial(W + L, p);
}
```

The DynamicHMC translation. `real<lower=0, upper=1> p` becomes `as𝕀`, the transformation onto the unit interval.

During warmup the sampler can take a step so large that `p` rounds to exactly 1. `Binomial` then refuses the value of `p` (the automatic differentiation makes it fail the check `p <= 1`), so the check is switched off with `check_args = false`. The log density at `p = 1` is then `-Inf`, and DynamicHMC rejects the step, as Stan does.
"""

# ╔═╡ 7c1c3200-f038-4289-b188-faa88e2d4ac8
begin
	struct M2_1
		W::Int
		L::Int
	end

	(m::M2_1)(θ) = logpdf(Uniform(0, 1), θ.p) +
		logpdf(Binomial(m.W + m.L, θ.p; check_args = false), m.W)

	t2_1 = as((p = as𝕀,))
end;

# ╔═╡ 9af7cb19-05ad-4ef0-ba41-a46429fd40b4
begin
	r2_1 = dhmc_sample(M2_1(6, 3), t2_1; rng = Xoshiro(21))
	dhmc_summary(r2_1)
end

# ╔═╡ 05d500a1-46ba-411b-a7bf-7335fbeb1447
begin
	post2_1 = posterior_df(r2_1)
	ms2_1 = model_summary(post2_1, [:p])
end

# ╔═╡ 79df22e5-a9f0-4a8a-bfe4-0f05e9dceba6
md"""
The CmdStan notebook gets the quadratic approximation from `quap()`, which uses Stan's optimizer. DynamicHMC samples and does not optimize, so here it is computed from the same model function, as the book describes it: the mode of the posterior, found with Optim.jl, and a Normal distribution whose standard deviation follows from the curvature of the log posterior at the mode.

The log posterior is taken on the scale of `p` itself, without the Jacobian of the transformation, as `rethinking`'s `quap()` does.
"""

# ╔═╡ 72a599cf-9ca8-4dac-98f0-193af2e9919e
"""
    quap1(lp, lower, upper)

Quadratic approximation of a posterior with one parameter: `lp(x)` is the log
posterior density, `x` lies in (`lower`, `upper`). Returns a `Normal`.
"""
function quap1(lp, lower, upper)
	mode = Optim.minimizer(optimize(x -> -lp(x), lower, upper))
	h = 1e-4
	curvature = (lp(mode + h) - 2lp(mode) + lp(mode - h)) / h^2
	Normal(mode, sqrt(-1 / curvature))
end

# ╔═╡ 4d2a016f-cb26-4112-8d05-d698977e6411
q2_1 = quap1(p -> M2_1(6, 3)((p = p,)), 0, 1)

# ╔═╡ a03b3c50-0de6-443d-8326-1355849d437a
md" R: mean 0.67, sd 0.16."

# ╔═╡ 2bc378f4-a3d1-407c-a3ff-8c60410e2d13
fit(Normal, post2_1.p)

# ╔═╡ d75f5cc7-282a-4151-89e6-1e0b602f3965
fit_mle(Normal, post2_1.p)

# ╔═╡ 17e7178d-5b2b-499a-ac4b-994408d4fd85
md" A Normal fitted to the NUTS draws is close to the quadratic approximation, but not the same: the posterior is skewed to the left, so the draws have a lower mean than the mode."

# ╔═╡ c22a4745-2763-4d96-bf50-2a94ec71f735
md"""
!!! note

	The CmdStan notebook also approximates the posterior with Stan's Pathfinder variational method; that cell is in the Stan comparison at the end.
"""

# ╔═╡ 0d5c4622-9b1f-438f-a300-a443800096d6
md" #### Julia code snippet 2.7"

# ╔═╡ 0d1c7d84-f8bf-4ab7-a3b8-c9fc3c26da19
let
    x = range(0, 1; length=101)
	f = Figure(;size = default_figure_resolution)
	for (i, (W, L)) in enumerate([(6, 3), (12, 6), (24, 12)])
		ax = Axis(f[1, i]; title="W=$W. L=$L")
		q = quap1(p -> M2_1(W, L)((p = p,)), 0, 1)
		lines!(x, pdf.(Beta(W + 1, L + 1), x))
		lines!(x, pdf.(q, x))
	end
	f
end

# ╔═╡ c98e06b3-2459-4e35-9878-c7dacca869c4
md" The exact posterior (Beta, blue) and the quadratic approximation (orange). With more data the approximation improves."

# ╔═╡ b3a0e90c-ec1c-4fba-be9d-0f689ed60145
std(q2_1)

# ╔═╡ e15519d7-6016-4652-b6a3-31b6248771f2
md" ##### Quadratic approximation."

# ╔═╡ 6d8f9cc8-3bf7-49fc-a48d-3967e5b2aa9f
md" #### Julia code snippet 2.8"

# ╔═╡ 7a30bf4e-e13d-4406-a3ed-12153fdec4ff
begin
    n_samples = 4000
    p = Vector{Float64}(undef, n_samples)
    p[1] = 0.5
    W, L = 6, 3

    for i ∈ 2:n_samples
        p_old = p[i-1]
        p_new = rand(Normal(p_old, 0.1))
        if p_new < 0
            p_new = abs(p_new)
        elseif p_new > 1
            p_new = 2-p_new
        end

        q0 = pdf(Binomial(W+L, p_old), W)
        q1 = pdf(Binomial(W+L, p_new), W)
        u = rand(Uniform())
        p[i] = (u < q1 / q0) ? p_new : p_old
    end
end

# ╔═╡ f2fdb8fa-88a2-48b9-afa6-e0ba9a3f304a
md" #### Julia code snippet 2.9"

# ╔═╡ 86e404d3-b4f5-418e-9d28-e52d689925f7
let
	x = range(0, 1; length=101)
	f = Figure(;size =  default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Posterior sample density (blue) and Beta analytical density (darkred)")
    density!(p; color = (:lightblue, 0.3), strokecolor = :blue, strokewidth = 3)
    b = Beta(W+1, L+1)
    lines!(x, pdf.(b, x); color=:darkred, linewidth = 3)
	f
end

# ╔═╡ 39b73cce-079f-4356-a3c6-0b723586c1d6
md" Snippet 2.8 is the Metropolis algorithm of chapter 9; DynamicHMC's NUTS is a more efficient relative. Its draws of `p` against the same Beta density:"

# ╔═╡ eb2722a6-146f-4ba2-a01d-82818a887d53
let
	x = range(0, 1; length=101)
	f = Figure(;size =  default_figure_resolution)
	ax = Axis(f[1, 1]; title = "DynamicHMC draws (blue) and Beta analytical density (darkred)")
    density!(post2_1.p; color = (:lightblue, 0.3), strokecolor = :blue, strokewidth = 3)
    lines!(x, pdf.(Beta(7, 4), x); color=:darkred, linewidth = 3)
	f
end

# ╔═╡ 9a06d33b-9a3e-4015-9569-7786d1ca4d7d
md"""
#### m2.1 with CmdStan.jl, for comparison

Needs a CmdStan installation (see the README).
"""

# ╔═╡ fad3eee9-f3d0-435a-8cb4-d4ae70a2769c
m2_1 = "
data{
    int W;
    int L;
}
parameters {
    real<lower=0, upper=1> p;
}
model {
    p ~ uniform(0, 1);
    W ~ binomial(W + L, p);
}
";

# ╔═╡ 588638c9-75c0-4fdc-b72e-07a951a385e3
begin
    m2_1s = StanModel("m2_1s", m2_1)
    fit2_1s = stan(m2_1s, Sample(); data = (W=6, L=3))
	compare_posteriors(post2_1, posterior_df(fit2_1s))
end

# ╔═╡ 71e7a475-dd40-4b3f-afd2-1a822107305f
md" Stan's `quap()` and the quadratic approximation above:"

# ╔═╡ a58c6d49-5b14-4854-96d1-f3989ebc5aa4
let
	qm = quap(m2_1s; data = (W=6, L=3), init = (p = 0.5,))
	DataFrame(method = ["CmdStan.jl quap", "quap1"],
		mode = [mean(distr(qm)), mean(q2_1)], sd = [std(distr(qm)), std(q2_1)])
end

# ╔═╡ 7f76b18b-c4fe-4112-b14c-411a8a2deacb
md" The modes agree. The standard deviations differ: `quap1`, like `rethinking`'s `quap()`, fits the Normal on the scale of `p` and gives the book's 0.16. CmdStan.jl's `quap` takes its covariance from the draws of Stan's Laplace approximation, which is a Normal on the unconstrained (logit) scale of `p`; mapped back to the scale of `p`, those draws spread a little less around the mode."

# ╔═╡ 776cd109-26b8-4b47-bd0e-54d425e403e1
md" Stan's Pathfinder variational method, as in the CmdStan notebook:"

# ╔═╡ 8a1a854d-5eb9-49ff-bff5-f14a772f3e16
let
	pf = stan(m2_1s, Pathfinder(); data = (W=6, L=3))
	fit(Normal, posterior_df(pf).p)
end

# ╔═╡ Cell order:
# ╠═544a87d2-d805-4e21-ab6e-930b781adbb3
# ╠═4d7ffd6e-a66f-4bcc-89b2-41475f856277
# ╠═ea2a9fb2-9c5f-4e4d-86e6-31cdd3ae9a9b
# ╟─5051a49f-6fe6-419a-a6d5-98a0711f6606
# ╟─9dd8ce24-fec8-4561-a8d4-c666f2e29b2f
# ╠═2bdeefe0-64fb-463b-9006-d938bc32b452
# ╟─0a619d0e-16f5-4193-9412-b747f5475670
# ╟─60c3fb88-df8f-4142-81a4-4f97b3afcf56
# ╠═7ac3055d-175f-4857-905b-aeee4b7904da
# ╟─7adf7245-a3df-4722-8bbe-b23ae97b5a4d
# ╠═ba20336d-1955-4df9-bf40-ba489e7de284
# ╟─80dbeb75-33df-46f8-809a-6ef30d6a3fb9
# ╠═df5ad05e-7030-4960-8223-03624221e322
# ╟─66bc9f5a-aee2-491a-97f4-1a9634af24fe
# ╠═3414646a-4fd5-4dd3-934c-ecec9abdd492
# ╟─9b38061e-b583-4eec-9cca-a8e2bbc26482
# ╟─4c94c708-1a76-45c4-ad43-10d6ae2db30f
# ╟─92cf6b8e-7fd4-4bd3-be66-5322912fd4af
# ╠═76b092fd-1502-4b60-8146-8a702beef46d
# ╠═93a36e05-cef0-4414-a3c7-46851a650120
# ╠═76c91341-e49a-4c07-87ac-5e58632244d0
# ╠═5c0a3c26-01fc-4ca5-9495-5b070f9aea25
# ╟─a77acd59-f9f6-4542-8b82-0a0b5b5c7efd
# ╟─91bbfcc2-ee94-4d86-8ec5-6855764395ba
# ╠═e2ce68eb-4366-41d3-8468-0916eb7265ab
# ╟─1ae55217-27f8-4eab-942b-52c7e7eacd3e
# ╠═4bb59896-caf4-4f78-85aa-e7fff3068c04
# ╠═a2515b56-d88a-4216-8d16-1a8913cfc49e
# ╟─d36472da-d497-4ea4-854f-c8b44cb3407e
# ╠═dbfa2267-5334-4f71-af55-e593bf973d32
# ╠═da930925-6c27-4f86-8aa3-4169a1bb98c8
# ╟─9897eebf-6e03-47e6-8122-5e9811bc7796
# ╠═a1d44978-1108-4b24-be96-7446c41d2ecb
# ╟─8df23b69-5770-4bb4-bfbe-42b07cfab8e8
# ╠═4101cae5-0528-45b6-bb80-0f2329c1e365
# ╟─1430f707-11f3-4ad5-bd79-e7525af45086
# ╟─812df311-5210-4a8d-aa8f-32ca24424a09
# ╠═870aed94-c2c7-4f6f-89ee-4f2fd8e383a1
# ╠═ed60c636-f468-4349-9f74-361b493a26f7
# ╟─cce4225a-f5a4-4e7f-bda6-9fe313448309
# ╟─1d299372-947a-4dce-88ec-40ebf7462c3f
# ╠═1bb1d612-7825-454f-ab2f-bffcbfd94981
# ╟─7004bb85-c2e5-48c9-b7b4-afc3407ecf9c
# ╟─82d1cf06-6cac-4c3f-8134-53330019a622
# ╠═7c1c3200-f038-4289-b188-faa88e2d4ac8
# ╠═9af7cb19-05ad-4ef0-ba41-a46429fd40b4
# ╠═05d500a1-46ba-411b-a7bf-7335fbeb1447
# ╟─79df22e5-a9f0-4a8a-bfe4-0f05e9dceba6
# ╠═72a599cf-9ca8-4dac-98f0-193af2e9919e
# ╠═4d2a016f-cb26-4112-8d05-d698977e6411
# ╟─a03b3c50-0de6-443d-8326-1355849d437a
# ╠═2bc378f4-a3d1-407c-a3ff-8c60410e2d13
# ╠═d75f5cc7-282a-4151-89e6-1e0b602f3965
# ╟─17e7178d-5b2b-499a-ac4b-994408d4fd85
# ╟─c22a4745-2763-4d96-bf50-2a94ec71f735
# ╟─0d5c4622-9b1f-438f-a300-a443800096d6
# ╠═0d1c7d84-f8bf-4ab7-a3b8-c9fc3c26da19
# ╟─c98e06b3-2459-4e35-9878-c7dacca869c4
# ╠═b3a0e90c-ec1c-4fba-be9d-0f689ed60145
# ╟─e15519d7-6016-4652-b6a3-31b6248771f2
# ╟─6d8f9cc8-3bf7-49fc-a48d-3967e5b2aa9f
# ╠═7a30bf4e-e13d-4406-a3ed-12153fdec4ff
# ╟─f2fdb8fa-88a2-48b9-afa6-e0ba9a3f304a
# ╠═86e404d3-b4f5-418e-9d28-e52d689925f7
# ╟─39b73cce-079f-4356-a3c6-0b723586c1d6
# ╠═eb2722a6-146f-4ba2-a01d-82818a887d53
# ╟─9a06d33b-9a3e-4015-9569-7786d1ca4d7d
# ╠═fad3eee9-f3d0-435a-8cb4-d4ae70a2769c
# ╠═588638c9-75c0-4fdc-b72e-07a951a385e3
# ╟─71e7a475-dd40-4b3f-afd2-1a822107305f
# ╠═a58c6d49-5b14-4854-96d1-f3989ebc5aa4
# ╟─7f76b18b-c4fe-4112-b14c-411a8a2deacb
# ╟─776cd109-26b8-4b47-bd0e-54d425e403e1
# ╠═8a1a854d-5eb9-49ff-bff5-f14a772f3e16
