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

# ╔═╡ 2bb2a796-3952-4de9-922d-2e7872395275
using Pkg

# ╔═╡ 8b0c5ab4-a304-4e5a-b518-f9296245921a
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 9d9b16b1-ae13-495f-b8a2-41f29345e6da
begin
	# Graphics related
	using PlutoUI
	using CairoMakie
	using Optim

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinkingDHMCPlutoSupport
end;

# ╔═╡ f83a2b27-52a2-4ed0-8f77-36a0391a9845
md" ## Chapter 2 - Small Worlds and Large World (DynamicHMC)."

# ╔═╡ ee56812b-0e65-497b-bfff-0f942eba0039
md" ##### Set page layout for notebook."

# ╔═╡ 928be511-f342-49d4-b84c-96e02d65c8f5
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 18%)")

# ╔═╡ a43d9231-3c34-46bf-9c4a-a5913bb59ef2
md" ### 2.1 The garden of forking data."

# ╔═╡ 92187e7b-996d-41a1-a781-3eb323b92261
md" #### Julia code snippet 2.1"

# ╔═╡ 52f651e3-9dd6-49ba-93dd-b7e85aa420aa
begin
    ways = [0, 3, 8, 9, 0]
    ways = ways ./ sum(ways)
end

# ╔═╡ 9f346b2b-893a-45d2-a960-ef275ae49725
md" ##### One blue, 3 white balls"

# ╔═╡ 121e71af-3583-40dd-bd67-9f5e186bbdb6
[1 * 3 * 1, 4 * 4 * 4]

# ╔═╡ 26125a1b-c62e-4df2-9d49-ff1818d62583
md" ##### Two blue, 2 white balls"

# ╔═╡ 8cc60940-9467-4a05-a329-de2ec31fa3a0
[2 * 2 * 2, 4 * 4 * 4]

# ╔═╡ f08b1f94-d270-4da9-9830-1e3f69851326
md" ##### Three blue, 1 white balls"

# ╔═╡ 6a964064-ed4a-46be-9e74-e1ed8bb5702b
[3 * 1 * 3, 4 * 4 * 4]

# ╔═╡ 9f4618c8-feaa-40ca-bf7d-3628b49fdb66
md" ### 2.2 Building a model."

# ╔═╡ 3093418f-7fd8-4382-9f1f-ba6f3034aca8
md" ### 2.3 Components of the model."

# ╔═╡ a9334ca9-3149-4923-8dde-317984e04afb
md" #### Julia code snippet 2.2"

# ╔═╡ 9481557d-82e4-4512-8b4c-e44577bb285f
let
    b = Binomial(9, 0.5)
    pdf(b, 6)
end

# ╔═╡ e11416d0-2904-439d-a2e1-4714321746a5
mean(rand(Binomial(3, 1/4), 100000))/3

# ╔═╡ 059e1a74-b1e2-4444-ae5d-bd3780c272a8
mean(rand(Binomial(3, 2/4), 100000))/3

# ╔═╡ db8ce451-ac23-49c6-9f32-1e58428fbe3d
mean(rand(Binomial(3, 3/4), 100000))/3

# ╔═╡ 35aacbd6-019a-4070-855c-81441c696147
md" #### Julia code snippet 2.3"

# ╔═╡ 435a3853-0c7d-4550-99b4-bd57997bee1d
md" ##### Size of the grid."

# ╔═╡ ccc689f0-1088-42e5-a668-741f4e380c9a
n_size = 30

# ╔═╡ 293652f2-389d-4b1e-9e74-e9097be0b915
md" ##### Grid and prior."

# ╔═╡ f50ff8f9-b22a-4db1-9c38-1b7601653ad6
p_grid = range(0, 1; length=n_size)

# ╔═╡ 5b32c199-2204-41bf-bdad-bdcbc3e6147a
prior = [pdf(Uniform(0, 1), i) for i in p_grid] ./ n_size

# ╔═╡ bd2516cf-cca8-45e9-a88b-858dd3b52b6f
md" ##### Compute likelihood at each value in grid."

# ╔═╡ c4a5e037-173c-4dbe-8b96-1914be3cd066
likelihood = [pdf(Binomial(9, p), 6) for p in p_grid];

# ╔═╡ c98075a7-743f-40c8-bf56-1773a45589c2
let
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="Distribution of likelihood on the grid")
	hideydecorations!(ax, ticks = false)
	lines!(p_grid, likelihood)
	lines!(p_grid, prior; linestyle=:dash)
	f
end

# ╔═╡ c13d1a2f-0687-4059-9d25-1790e158ad9d
md" ##### Compute the product of likelihood and prior and standardize."

# ╔═╡ 99f7c354-45b9-4bcd-85d3-3c55511d48b7
let
	unstd_posterior = likelihood .* prior
	posterior = unstd_posterior / sum(unstd_posterior)
end

# ╔═╡ 9f15a4ad-bc0f-4427-a5d7-ce748e69901b
md" ##### Reproduce figure 2.5."

# ╔═╡ c85ed9e1-34b3-48f3-8122-7f15c36189bf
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

# ╔═╡ e0cb3387-15f9-4317-a01c-17759295e239
md" ### 2.4 Making the model go"

# ╔═╡ 97e84655-15b6-49b9-b6fc-019f657b3b53
md" #### Julia code snippet 2.4"

# ╔═╡ e870eecf-4c93-4bba-ab18-95a3c44b6231
@bind N PlutoUI.Slider(5:1:1000, default=20)

# ╔═╡ e6e7d296-1998-4ca9-8b80-601c63bc7cd7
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

# ╔═╡ f7df8a71-2a34-4946-9f47-11432629cc52
md" ##### 2.4.3 Grid approximation"

# ╔═╡ 6b60b200-3cad-48c3-bc5a-4eb146844c4f
md" #### Julia code snippet 2.5"

# ╔═╡ dc2a7cd0-153d-45bf-b20a-d743c2cb05c3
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

# ╔═╡ fb1e4fc9-aa2e-421b-b6e1-a59a3bcef0bc
md" ##### 2.4.4 Quadratic approximation"

# ╔═╡ 24c05ea5-11b2-46e7-9a84-3382eb80f6d6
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

# ╔═╡ 5c5b9624-3f32-46e0-bf28-96453d5425bd
begin
	struct M2_1
		W::Int
		L::Int
	end

	(m::M2_1)(θ) = logpdf(Uniform(0, 1), θ.p) +
		logpdf(Binomial(m.W + m.L, θ.p; check_args = false), m.W)

	t2_1 = as((p = as𝕀,))
end;

# ╔═╡ 5b250daa-23f7-474f-9956-9bd5833baf45
begin
	r2_1 = dhmc_sample(M2_1(6, 3), t2_1; rng = Xoshiro(21))
	dhmc_summary(r2_1)
end

# ╔═╡ b2ab6792-31db-4068-9da2-4bfed58c5ce6
begin
	post2_1 = posterior_df(r2_1)
	ms2_1 = model_summary(post2_1, [:p])
end

# ╔═╡ 0d8c9e18-5369-4531-9b52-2e4f575601d2
md"""
The CmdStan notebook gets the quadratic approximation from CmdStan.jl's `quap()`. Here `dhmc_quap()` computes it from the same model and transformation used for sampling, as the book describes it: the mode of the posterior, found with Optim.jl, and a Normal distribution whose standard deviation follows from the curvature of the log posterior at the mode.

The log posterior is taken on the scale of `p` itself, without the Jacobian of the transformation, as `rethinking`'s `quap()` does. `distr()` returns the approximation as a distribution.
"""

# ╔═╡ 0409e8c6-5474-421f-9761-d947dbf7f4ee
q2_1 = distr(dhmc_quap(M2_1(6, 3), t2_1))

# ╔═╡ 7345ebd1-2153-4866-bbc3-dd5737a8e39e
md" R: mean 0.67, sd 0.16."

# ╔═╡ ce70cd37-eff7-4e0f-8e6e-23bbbbc98de4
fit(Normal, post2_1.p)

# ╔═╡ 8de77175-2f47-4486-a0a0-762eb70c8a73
fit_mle(Normal, post2_1.p)

# ╔═╡ 81770f87-42c4-4503-8c38-9d61f6c2077c
md" A Normal fitted to the NUTS draws is close to the quadratic approximation, but not the same: the posterior is skewed to the left, so the draws have a lower mean than the mode."

# ╔═╡ 364292f9-f45d-4117-b989-cd2e12ec16ec
md"""
!!! note

	The CmdStan notebook also approximates the posterior with Stan's Pathfinder variational method; that cell is in the Stan comparison at the end.
"""

# ╔═╡ 0c008e26-4f0f-42d4-8074-fe486de7ad6f
md" #### Julia code snippet 2.7"

# ╔═╡ 6e537eb2-cef3-40e4-8202-abd4c80f337c
let
    x = range(0, 1; length=101)
	f = Figure(;size = default_figure_resolution)
	for (i, (W, L)) in enumerate([(6, 3), (12, 6), (24, 12)])
		ax = Axis(f[1, i]; title="W=$W. L=$L")
		q = distr(dhmc_quap(M2_1(W, L), t2_1))
		lines!(x, pdf.(Beta(W + 1, L + 1), x))
		lines!(x, pdf.(q, x))
	end
	f
end

# ╔═╡ 28c698af-22c3-4cad-96a9-76ce55790662
md" The exact posterior (Beta, blue) and the quadratic approximation (orange). With more data the approximation improves."

# ╔═╡ f1ee3d62-015c-40f7-ad5a-d3a9106c4aaf
std(q2_1)

# ╔═╡ 8db65872-0ac1-429b-925b-616e098677f1
md" ##### Quadratic approximation."

# ╔═╡ 0268c865-277e-49fe-b0bf-fd25722746ea
md" #### Julia code snippet 2.8"

# ╔═╡ 9954de9e-24d5-45ef-a701-aa4b52f8bd0a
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

# ╔═╡ 2dd85478-48c8-46cc-9bc6-883328d3ccd8
md" #### Julia code snippet 2.9"

# ╔═╡ 1b0770fc-9aae-427d-ba39-39cbbec640ef
let
	x = range(0, 1; length=101)
	f = Figure(;size =  default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Posterior sample density (blue) and Beta analytical density (darkred)")
    density!(p; color = (:lightblue, 0.3), strokecolor = :blue, strokewidth = 3)
    b = Beta(W+1, L+1)
    lines!(x, pdf.(b, x); color=:darkred, linewidth = 3)
	f
end

# ╔═╡ 79eb6866-5ba2-4b09-ad2b-29299f2dcb45
md" Snippet 2.8 is the Metropolis algorithm of chapter 9; DynamicHMC's NUTS is a more efficient relative. Its draws of `p` against the same Beta density:"

# ╔═╡ b0600c87-f565-40bb-a432-d0c3995c5f12
let
	x = range(0, 1; length=101)
	f = Figure(;size =  default_figure_resolution)
	ax = Axis(f[1, 1]; title = "DynamicHMC draws (blue) and Beta analytical density (darkred)")
    density!(post2_1.p; color = (:lightblue, 0.3), strokecolor = :blue, strokewidth = 3)
    lines!(x, pdf.(Beta(7, 4), x); color=:darkred, linewidth = 3)
	f
end

# ╔═╡ d0b73d39-d093-41f6-8a89-9ad78f445519
md"""
#### m2.1 with CmdStan.jl, for comparison

Needs a CmdStan installation (see the README).
"""

# ╔═╡ 83e5dfce-a16b-4eae-ba3b-3b6561345095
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

# ╔═╡ 3e5891df-4e5b-4e44-b86e-495232b1e2e5
begin
    m2_1s = StanModel("m2_1s", m2_1)
    fit2_1s = stan(m2_1s, Sample(); data = (W=6, L=3))
	compare_posteriors(post2_1, posterior_df(fit2_1s))
end

# ╔═╡ 896f4aed-7a7d-4278-8e1a-ab51a9b51a8c
md" Stan's `quap()` and the quadratic approximation above:"

# ╔═╡ ebcdc727-6330-46e1-8659-59965081f86e
let
	qm = quap(m2_1s; data = (W=6, L=3), init = (p = 0.5,))
	DataFrame(method = ["CmdStan.jl quap", "dhmc_quap"],
		mode = [mean(distr(qm)), mean(q2_1)], sd = [std(distr(qm)), std(q2_1)])
end

# ╔═╡ 5c567905-4b4c-4c76-ad11-4c9c6f72d0f9
md" The modes agree. The standard deviations differ: `dhmc_quap`, like `rethinking`'s `quap()`, fits the Normal on the scale of `p` and gives the book's 0.16. CmdStan.jl's `quap` takes its covariance from the draws of Stan's Laplace approximation, which is a Normal on the unconstrained (logit) scale of `p`; mapped back to the scale of `p`, those draws spread a little less around the mode."

# ╔═╡ 61c5c88c-e584-4071-8495-a618631fefcf
md" Stan's Pathfinder variational method, as in the CmdStan notebook:"

# ╔═╡ 5d8725ca-29c0-4d8f-b737-fbc424dda8cf
let
	pf = stan(m2_1s, Pathfinder(); data = (W=6, L=3))
	fit(Normal, posterior_df(pf).p)
end

# ╔═╡ Cell order:
# ╠═2bb2a796-3952-4de9-922d-2e7872395275
# ╠═8b0c5ab4-a304-4e5a-b518-f9296245921a
# ╠═9d9b16b1-ae13-495f-b8a2-41f29345e6da
# ╟─f83a2b27-52a2-4ed0-8f77-36a0391a9845
# ╟─ee56812b-0e65-497b-bfff-0f942eba0039
# ╠═928be511-f342-49d4-b84c-96e02d65c8f5
# ╟─a43d9231-3c34-46bf-9c4a-a5913bb59ef2
# ╟─92187e7b-996d-41a1-a781-3eb323b92261
# ╠═52f651e3-9dd6-49ba-93dd-b7e85aa420aa
# ╟─9f346b2b-893a-45d2-a960-ef275ae49725
# ╠═121e71af-3583-40dd-bd67-9f5e186bbdb6
# ╟─26125a1b-c62e-4df2-9d49-ff1818d62583
# ╠═8cc60940-9467-4a05-a329-de2ec31fa3a0
# ╟─f08b1f94-d270-4da9-9830-1e3f69851326
# ╠═6a964064-ed4a-46be-9e74-e1ed8bb5702b
# ╟─9f4618c8-feaa-40ca-bf7d-3628b49fdb66
# ╟─3093418f-7fd8-4382-9f1f-ba6f3034aca8
# ╟─a9334ca9-3149-4923-8dde-317984e04afb
# ╠═9481557d-82e4-4512-8b4c-e44577bb285f
# ╠═e11416d0-2904-439d-a2e1-4714321746a5
# ╠═059e1a74-b1e2-4444-ae5d-bd3780c272a8
# ╠═db8ce451-ac23-49c6-9f32-1e58428fbe3d
# ╟─35aacbd6-019a-4070-855c-81441c696147
# ╟─435a3853-0c7d-4550-99b4-bd57997bee1d
# ╠═ccc689f0-1088-42e5-a668-741f4e380c9a
# ╟─293652f2-389d-4b1e-9e74-e9097be0b915
# ╠═f50ff8f9-b22a-4db1-9c38-1b7601653ad6
# ╠═5b32c199-2204-41bf-bdad-bdcbc3e6147a
# ╟─bd2516cf-cca8-45e9-a88b-858dd3b52b6f
# ╠═c4a5e037-173c-4dbe-8b96-1914be3cd066
# ╠═c98075a7-743f-40c8-bf56-1773a45589c2
# ╟─c13d1a2f-0687-4059-9d25-1790e158ad9d
# ╠═99f7c354-45b9-4bcd-85d3-3c55511d48b7
# ╟─9f15a4ad-bc0f-4427-a5d7-ce748e69901b
# ╠═c85ed9e1-34b3-48f3-8122-7f15c36189bf
# ╟─e0cb3387-15f9-4317-a01c-17759295e239
# ╟─97e84655-15b6-49b9-b6fc-019f657b3b53
# ╠═e870eecf-4c93-4bba-ab18-95a3c44b6231
# ╠═e6e7d296-1998-4ca9-8b80-601c63bc7cd7
# ╟─f7df8a71-2a34-4946-9f47-11432629cc52
# ╟─6b60b200-3cad-48c3-bc5a-4eb146844c4f
# ╠═dc2a7cd0-153d-45bf-b20a-d743c2cb05c3
# ╟─fb1e4fc9-aa2e-421b-b6e1-a59a3bcef0bc
# ╟─24c05ea5-11b2-46e7-9a84-3382eb80f6d6
# ╠═5c5b9624-3f32-46e0-bf28-96453d5425bd
# ╠═5b250daa-23f7-474f-9956-9bd5833baf45
# ╠═b2ab6792-31db-4068-9da2-4bfed58c5ce6
# ╟─0d8c9e18-5369-4531-9b52-2e4f575601d2
# ╠═0409e8c6-5474-421f-9761-d947dbf7f4ee
# ╟─7345ebd1-2153-4866-bbc3-dd5737a8e39e
# ╠═ce70cd37-eff7-4e0f-8e6e-23bbbbc98de4
# ╠═8de77175-2f47-4486-a0a0-762eb70c8a73
# ╟─81770f87-42c4-4503-8c38-9d61f6c2077c
# ╟─364292f9-f45d-4117-b989-cd2e12ec16ec
# ╟─0c008e26-4f0f-42d4-8074-fe486de7ad6f
# ╠═6e537eb2-cef3-40e4-8202-abd4c80f337c
# ╟─28c698af-22c3-4cad-96a9-76ce55790662
# ╠═f1ee3d62-015c-40f7-ad5a-d3a9106c4aaf
# ╟─8db65872-0ac1-429b-925b-616e098677f1
# ╟─0268c865-277e-49fe-b0bf-fd25722746ea
# ╠═9954de9e-24d5-45ef-a701-aa4b52f8bd0a
# ╟─2dd85478-48c8-46cc-9bc6-883328d3ccd8
# ╠═1b0770fc-9aae-427d-ba39-39cbbec640ef
# ╟─79eb6866-5ba2-4b09-ad2b-29299f2dcb45
# ╠═b0600c87-f565-40bb-a432-d0c3995c5f12
# ╟─d0b73d39-d093-41f6-8a89-9ad78f445519
# ╠═83e5dfce-a16b-4eae-ba3b-3b6561345095
# ╠═3e5891df-4e5b-4e44-b86e-495232b1e2e5
# ╟─896f4aed-7a7d-4278-8e1a-ab51a9b51a8c
# ╠═ebcdc727-6330-46e1-8659-59965081f86e
# ╟─5c567905-4b4c-4c76-ad11-4c9c6f72d0f9
# ╟─61c5c88c-e584-4071-8495-a618631fefcf
# ╠═5d8725ca-29c0-4d8f-b737-fbc424dda8cf
