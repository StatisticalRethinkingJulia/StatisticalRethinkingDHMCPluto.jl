### A Pluto.jl notebook ###
# v1.1.2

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

# ╔═╡ 93fad6ed-5f96-50ac-9ffa-c1ce3743833c
using Pkg

# ╔═╡ 08084087-b5fd-5c37-8255-8b8464d1a81d
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 18d0fbfe-a5d4-59cd-8dd7-efb5a8890146
begin
	# Graphics related
	using PlutoUI
	using CairoMakie
	using Optim

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end;

# ╔═╡ d181a5c9-32f0-59ba-99b3-974d072a46b2
md" ## Chapter 2 - Small Worlds and Large World (DynamicHMC)."

# ╔═╡ 5b1e4f15-1d89-5fa1-aa45-fd43a1fa698b
md" ##### Set page layout for notebook."

# ╔═╡ 8b120e94-e7b0-546f-a8ee-40ba0fff5878
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 18%)")

# ╔═╡ ddd5f74e-540b-54e9-9261-af91e439cbdc
md" ### 2.1 The garden of forking data."

# ╔═╡ cc3d8637-b149-5f10-92af-71badc481ae3
md" #### Julia code snippet 2.1"

# ╔═╡ 71c636f5-b85a-5d8b-a395-23625e3c39b4
begin
    ways = [0, 3, 8, 9, 0]
    ways = ways ./ sum(ways)
end

# ╔═╡ 64348139-7cb9-5907-9c20-5b1eacf1b292
md" ##### One blue, 3 white balls"

# ╔═╡ 9b4e54e5-eaa0-5141-85ca-94abdcd872bf
[1 * 3 * 1, 4 * 4 * 4]

# ╔═╡ 5ee4b07b-e971-556e-8048-76138fa24b2d
md" ##### Two blue, 2 white balls"

# ╔═╡ be67beec-3538-5b96-a4e8-51513206eda0
[2 * 2 * 2, 4 * 4 * 4]

# ╔═╡ 5965ea78-1532-5937-bd54-273174e076fd
md" ##### Three blue, 1 white balls"

# ╔═╡ eb3f6d41-4ae8-5701-a728-959f9c6ce4b4
[3 * 1 * 3, 4 * 4 * 4]

# ╔═╡ ce9ccb86-8728-51b7-a2f0-4e96e92a476a
md" ### 2.2 Building a model."

# ╔═╡ e4caa681-6a0b-5179-9359-1edb41c5df5c
md" ### 2.3 Components of the model."

# ╔═╡ 5f977de4-93ae-59ee-b722-bd27274b66e3
md" #### Julia code snippet 2.2"

# ╔═╡ 87f284a7-6d3f-59b3-8cf7-65b02a7cf14f
let
    b = Binomial(9, 0.5)
    pdf(b, 6)
end

# ╔═╡ 8c000680-7b46-51c5-8c15-c1f5023c9870
mean(rand(Binomial(3, 1/4), 100000))/3

# ╔═╡ 2033f21a-572c-5d4b-a3a3-e202f383a15b
mean(rand(Binomial(3, 2/4), 100000))/3

# ╔═╡ 8aead04a-b061-5c5e-834d-3032f4708506
mean(rand(Binomial(3, 3/4), 100000))/3

# ╔═╡ 38c016bd-bbd7-5af7-b92b-f80dcd0c4a40
md" #### Julia code snippet 2.3"

# ╔═╡ 065163e0-3723-5e7c-bc68-a373a77328e8
md" ##### Size of the grid."

# ╔═╡ bf3cc2e5-9e7f-5ea5-b00d-912adba049fd
n_size = 30

# ╔═╡ c8e65cd3-293d-5c27-96ac-c8242d3aa85b
md" ##### Grid and prior."

# ╔═╡ 58daded9-1b96-5ddd-9614-9cd95f47a160
p_grid = range(0, 1; length=n_size)

# ╔═╡ e9379844-61af-53f8-8a37-7e1ee7c1e998
prior = [pdf(Uniform(0, 1), i) for i in p_grid] ./ n_size

# ╔═╡ 600ccfec-b110-59da-8fa0-4020ecd6cf8b
md" ##### Compute likelihood at each value in grid."

# ╔═╡ 1bb58406-7f4c-546a-b995-05a5baa50c42
likelihood = [pdf(Binomial(9, p), 6) for p in p_grid];

# ╔═╡ 5b3e31b5-5c7c-5629-89b5-20cf4ce54cbe
let
	f = Figure(;size = default_figure_resolution)
	ax = Axis(f[1, 1]; title="Distribution of likelihood on the grid")
	hideydecorations!(ax, ticks = false)
	lines!(p_grid, likelihood)
	lines!(p_grid, prior; linestyle=:dash)
	f
end

# ╔═╡ 83bc1fc5-7fee-57f8-926b-4c13348e21b4
md" ##### Compute the product of likelihood and prior and standardize."

# ╔═╡ 702921d5-5466-56ba-bf0f-181024dc1508
let
	unstd_posterior = likelihood .* prior
	posterior = unstd_posterior / sum(unstd_posterior)
end

# ╔═╡ 54fcfc84-4005-5d96-9c9f-fa0ff1046e37
md" ##### Reproduce figure 2.5."

# ╔═╡ 4b0e52f8-4bdb-582c-8b02-40ef77a1138f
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

# ╔═╡ 053b9b42-c932-5560-bace-8b21de9f5095
md" ### 2.4 Making the model go"

# ╔═╡ 59b23797-5943-5a0d-8141-5795e48da218
md" #### Julia code snippet 2.4"

# ╔═╡ d30bcc00-02aa-589b-8f4f-4eefe5f9142d
@bind N PlutoUI.Slider(5:1:1000, default=20)

# ╔═╡ d45bb011-dc27-5f17-b53e-d0d09da6c8fa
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

# ╔═╡ 0d004d54-a964-5871-9957-b5a56c0ff527
md" ##### 2.4.3 Grid approximation"

# ╔═╡ 9fe7f697-cd37-5474-9a7b-ff9e81d99488
md" #### Julia code snippet 2.5"

# ╔═╡ fb594e5c-82ac-5f34-a074-8a95838c743d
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

# ╔═╡ 4ec5901f-eef5-57ec-9846-f6d27e6307b6
md" ##### 2.4.4 Quadratic approximation"

# ╔═╡ c5241be1-6c99-5cef-81ef-f66bbff6862d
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

# ╔═╡ 3129bced-28ca-5d93-9d2c-5e65defa818d
begin
	struct M2_1
		W::Int
		L::Int
	end

	(m::M2_1)(θ) = logpdf(Uniform(0, 1), θ.p) +
		logpdf(Binomial(m.W + m.L, θ.p; check_args = false), m.W)

	t2_1 = as((p = as𝕀,))
end;

# ╔═╡ 70768c96-b4a4-5d30-a4f8-68413eefffd4
begin
	r2_1 = dhmc_sample(M2_1(6, 3), t2_1; rng = Xoshiro(21))
	dhmc_summary(r2_1)
end

# ╔═╡ 272c215a-b862-57e6-b2f1-a320b60b2b1d
begin
	post2_1 = posterior_df(r2_1)
	ms2_1 = model_summary(post2_1, [:p])
end

# ╔═╡ 9303ef3b-b8dc-5840-a9e4-2fb59cbd0316
md"""
The CmdStan notebook gets the quadratic approximation from CmdStan.jl's `quap()`. Here `dhmc_quap()` computes it from the same model and transformation used for sampling, as the book describes it: the mode of the posterior, found with Optim.jl, and a Normal distribution whose standard deviation follows from the curvature of the log posterior at the mode.

The log posterior is taken on the scale of `p` itself, without the Jacobian of the transformation, as `rethinking`'s `quap()` does. `distr()` returns the approximation as a distribution.
"""

# ╔═╡ 97341119-33bf-5d13-b390-991a2c093851
q2_1 = distr(dhmc_quap(M2_1(6, 3), t2_1))

# ╔═╡ 26b70cae-d055-5087-94d8-1d1b0d99c8ed
md" R: mean 0.67, sd 0.16."

# ╔═╡ 9e344f6e-2ed1-580b-a4a0-38e13ddccc69
fit(Normal, post2_1.p)

# ╔═╡ 88e886d6-8490-5f47-8c61-0645b206080b
fit_mle(Normal, post2_1.p)

# ╔═╡ a129f68f-fc5e-55ff-b05d-29452c84e004
md" A Normal fitted to the NUTS draws is close to the quadratic approximation, but not the same: the posterior is skewed to the left, so the draws have a lower mean than the mode."

# ╔═╡ 31e0825c-ea77-5f7f-955a-89eefb7321ef
md"""
!!! note

	The CmdStan notebook also approximates the posterior with Stan's Pathfinder variational method; that cell is in the Stan comparison at the end.
"""

# ╔═╡ 7c80345b-eb30-5568-b514-8cbd8ef78f66
md" #### Julia code snippet 2.7"

# ╔═╡ 6dff640f-6baf-5985-a9ee-87286e3c4689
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

# ╔═╡ 28425bc8-897b-5a27-8ef1-b3da9d0bb6e4
md" The exact posterior (Beta, blue) and the quadratic approximation (orange). With more data the approximation improves."

# ╔═╡ ef9f6196-d1ea-58aa-8cfa-8c1aaa1307db
std(q2_1)

# ╔═╡ e45598b5-f000-52ff-bf63-0773d197e613
md" ##### Quadratic approximation."

# ╔═╡ cbcb22ae-cdd7-561a-8afa-f6ab6c7fb1ce
md" #### Julia code snippet 2.8"

# ╔═╡ 527d2203-8249-548d-a215-fa9ae210075d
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

# ╔═╡ c15692a3-fd7c-55ef-8e51-b54b50e4b86e
md" #### Julia code snippet 2.9"

# ╔═╡ 5809c65e-97af-5e85-a3e7-54af88a74d49
let
	x = range(0, 1; length=101)
	f = Figure(;size =  default_figure_resolution)
	ax = Axis(f[1, 1]; title = "Posterior sample density (blue) and Beta analytical density (darkred)")
    density!(p; color = (:lightblue, 0.3), strokecolor = :blue, strokewidth = 3)
    b = Beta(W+1, L+1)
    lines!(x, pdf.(b, x); color=:darkred, linewidth = 3)
	f
end

# ╔═╡ 1f5d4ead-67ae-5946-af01-39f98bebb2c2
md" Snippet 2.8 is the Metropolis algorithm of chapter 9; DynamicHMC's NUTS is a more efficient relative. Its draws of `p` against the same Beta density:"

# ╔═╡ 01e1b655-c2bf-5c5b-b404-f68a27d24fe9
let
	x = range(0, 1; length=101)
	f = Figure(;size =  default_figure_resolution)
	ax = Axis(f[1, 1]; title = "DynamicHMC draws (blue) and Beta analytical density (darkred)")
    density!(post2_1.p; color = (:lightblue, 0.3), strokecolor = :blue, strokewidth = 3)
    lines!(x, pdf.(Beta(7, 4), x); color=:darkred, linewidth = 3)
	f
end

# ╔═╡ 44a0d8b0-a109-5669-a03d-d68ec981a75b
md"""
#### m2.1 with CmdStan.jl, for comparison

Needs a CmdStan installation (see the README).
"""

# ╔═╡ ffe3b661-0984-40e6-a1c9-5debacb583cd
# Set to true to fit the Stan models and compare them with the DynamicHMC results
# (needs CmdStan.jl and a CmdStan installation, see the README). The notebook tests
# set it with the environment variable SRP_STAN=true.
compare_stan = get(ENV, "SRP_STAN", "false") == "true"

# ╔═╡ 3b1249d7-28af-4d05-bdb1-6c66c87f8936
if compare_stan
	using CmdStan
end

# ╔═╡ f90d1f80-b6f6-5a0c-b169-9dd09b3c8445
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

# ╔═╡ 35d3386f-7648-52cf-8840-e87c6f3765eb
if compare_stan
	begin
		res2_1 = compare_with_stan("m2.1", m2_1, (W=6, L=3), post2_1)
		m2_1s = res2_1.model
		fit2_1s = res2_1.fit
		res2_1.comparison
	end
end

# ╔═╡ 94a13b23-b172-513f-a366-492135bff851
md" Stan's `quap()` and the quadratic approximation above:"

# ╔═╡ a8f9ee27-f944-5c42-baff-dd319a0cd4d3
if compare_stan
	let
		qm = quap(m2_1s; data = (W=6, L=3), init = (p = 0.5,))
		DataFrame(method = ["CmdStan.jl quap", "dhmc_quap"],
			mode = [mean(distr(qm)), mean(q2_1)], sd = [std(distr(qm)), std(q2_1)])
	end
end

# ╔═╡ d15fff6b-4024-529c-a7a3-0ddb44578863
md" The modes agree. The standard deviations differ: `dhmc_quap`, like `rethinking`'s `quap()`, fits the Normal on the scale of `p` and gives the book's 0.16. CmdStan.jl's `quap` takes its covariance from the draws of Stan's Laplace approximation, which is a Normal on the unconstrained (logit) scale of `p`; mapped back to the scale of `p`, those draws spread a little less around the mode."

# ╔═╡ 1bf95851-2c8a-58a5-9780-25c2e4ef59ae
md" Stan's Pathfinder variational method, as in the CmdStan notebook:"

# ╔═╡ 0c1dcc37-fdf5-53e7-a449-c5c98104b19c
if compare_stan
	let
		pf = stan(m2_1s, Pathfinder(); data = (W=6, L=3))
		fit(Normal, posterior_df(pf).p)
	end
end

# ╔═╡ 4801b294-27d3-58e5-b9cf-040d71490ebc
md"""
Elapsed time in seconds. `dhmc_s`: the DynamicHMC run, 4 chains one after another (the first run of a model includes Julia's compilation of its code). `stan_s`: the CmdStan run, 4 chains in parallel. `stan_chains_s`: Stan's own time of the 4 chains, summed, to compare with `dhmc_s`. `stan_compile_s`: compiling the Stan program (close to 0 when CmdStan.jl reuses an executable it built before).
"""

# ╔═╡ 81f36b47-724f-564d-b5d0-338bfd9594be
if compare_stan
	stan_timing = DataFrame([res2_1.timing])
end

# ╔═╡ Cell order:
# ╠═93fad6ed-5f96-50ac-9ffa-c1ce3743833c
# ╠═08084087-b5fd-5c37-8255-8b8464d1a81d
# ╠═18d0fbfe-a5d4-59cd-8dd7-efb5a8890146
# ╟─d181a5c9-32f0-59ba-99b3-974d072a46b2
# ╟─5b1e4f15-1d89-5fa1-aa45-fd43a1fa698b
# ╠═8b120e94-e7b0-546f-a8ee-40ba0fff5878
# ╟─ddd5f74e-540b-54e9-9261-af91e439cbdc
# ╟─cc3d8637-b149-5f10-92af-71badc481ae3
# ╠═71c636f5-b85a-5d8b-a395-23625e3c39b4
# ╟─64348139-7cb9-5907-9c20-5b1eacf1b292
# ╠═9b4e54e5-eaa0-5141-85ca-94abdcd872bf
# ╟─5ee4b07b-e971-556e-8048-76138fa24b2d
# ╠═be67beec-3538-5b96-a4e8-51513206eda0
# ╟─5965ea78-1532-5937-bd54-273174e076fd
# ╠═eb3f6d41-4ae8-5701-a728-959f9c6ce4b4
# ╟─ce9ccb86-8728-51b7-a2f0-4e96e92a476a
# ╟─e4caa681-6a0b-5179-9359-1edb41c5df5c
# ╟─5f977de4-93ae-59ee-b722-bd27274b66e3
# ╠═87f284a7-6d3f-59b3-8cf7-65b02a7cf14f
# ╠═8c000680-7b46-51c5-8c15-c1f5023c9870
# ╠═2033f21a-572c-5d4b-a3a3-e202f383a15b
# ╠═8aead04a-b061-5c5e-834d-3032f4708506
# ╟─38c016bd-bbd7-5af7-b92b-f80dcd0c4a40
# ╟─065163e0-3723-5e7c-bc68-a373a77328e8
# ╠═bf3cc2e5-9e7f-5ea5-b00d-912adba049fd
# ╟─c8e65cd3-293d-5c27-96ac-c8242d3aa85b
# ╠═58daded9-1b96-5ddd-9614-9cd95f47a160
# ╠═e9379844-61af-53f8-8a37-7e1ee7c1e998
# ╟─600ccfec-b110-59da-8fa0-4020ecd6cf8b
# ╠═1bb58406-7f4c-546a-b995-05a5baa50c42
# ╠═5b3e31b5-5c7c-5629-89b5-20cf4ce54cbe
# ╟─83bc1fc5-7fee-57f8-926b-4c13348e21b4
# ╠═702921d5-5466-56ba-bf0f-181024dc1508
# ╟─54fcfc84-4005-5d96-9c9f-fa0ff1046e37
# ╠═4b0e52f8-4bdb-582c-8b02-40ef77a1138f
# ╟─053b9b42-c932-5560-bace-8b21de9f5095
# ╟─59b23797-5943-5a0d-8141-5795e48da218
# ╠═d30bcc00-02aa-589b-8f4f-4eefe5f9142d
# ╠═d45bb011-dc27-5f17-b53e-d0d09da6c8fa
# ╟─0d004d54-a964-5871-9957-b5a56c0ff527
# ╟─9fe7f697-cd37-5474-9a7b-ff9e81d99488
# ╠═fb594e5c-82ac-5f34-a074-8a95838c743d
# ╟─4ec5901f-eef5-57ec-9846-f6d27e6307b6
# ╟─c5241be1-6c99-5cef-81ef-f66bbff6862d
# ╠═3129bced-28ca-5d93-9d2c-5e65defa818d
# ╠═70768c96-b4a4-5d30-a4f8-68413eefffd4
# ╠═272c215a-b862-57e6-b2f1-a320b60b2b1d
# ╟─9303ef3b-b8dc-5840-a9e4-2fb59cbd0316
# ╠═97341119-33bf-5d13-b390-991a2c093851
# ╟─26b70cae-d055-5087-94d8-1d1b0d99c8ed
# ╠═9e344f6e-2ed1-580b-a4a0-38e13ddccc69
# ╠═88e886d6-8490-5f47-8c61-0645b206080b
# ╟─a129f68f-fc5e-55ff-b05d-29452c84e004
# ╟─31e0825c-ea77-5f7f-955a-89eefb7321ef
# ╟─7c80345b-eb30-5568-b514-8cbd8ef78f66
# ╠═6dff640f-6baf-5985-a9ee-87286e3c4689
# ╟─28425bc8-897b-5a27-8ef1-b3da9d0bb6e4
# ╠═ef9f6196-d1ea-58aa-8cfa-8c1aaa1307db
# ╟─e45598b5-f000-52ff-bf63-0773d197e613
# ╟─cbcb22ae-cdd7-561a-8afa-f6ab6c7fb1ce
# ╠═527d2203-8249-548d-a215-fa9ae210075d
# ╟─c15692a3-fd7c-55ef-8e51-b54b50e4b86e
# ╠═5809c65e-97af-5e85-a3e7-54af88a74d49
# ╟─1f5d4ead-67ae-5946-af01-39f98bebb2c2
# ╠═01e1b655-c2bf-5c5b-b404-f68a27d24fe9
# ╟─44a0d8b0-a109-5669-a03d-d68ec981a75b
# ╠═ffe3b661-0984-40e6-a1c9-5debacb583cd
# ╠═3b1249d7-28af-4d05-bdb1-6c66c87f8936
# ╠═f90d1f80-b6f6-5a0c-b169-9dd09b3c8445
# ╠═35d3386f-7648-52cf-8840-e87c6f3765eb
# ╟─94a13b23-b172-513f-a366-492135bff851
# ╠═a8f9ee27-f944-5c42-baff-dd319a0cd4d3
# ╟─d15fff6b-4024-529c-a7a3-0ddb44578863
# ╟─1bf95851-2c8a-58a5-9780-25c2e4ef59ae
# ╠═0c1dcc37-fdf5-53e7-a449-c5c98104b19c
# ╟─4801b294-27d3-58e5-b9cf-040d71490ebc
# ╠═81f36b47-724f-564d-b5d0-338bfd9594be
