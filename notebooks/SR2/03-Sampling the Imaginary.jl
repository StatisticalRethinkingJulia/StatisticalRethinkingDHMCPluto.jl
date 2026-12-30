### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 99ac849a-fe4c-4ca8-854c-6b964cc8e0cd
using Pkg

# ╔═╡ 9530b36b-8ce3-4a49-86ca-c90d6ddeefe7
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 54c245e3-ce17-4ae0-b48c-da933da8c4eb
begin
	# General packages
    using Distributions
    using StatsBase
    using KernelDensity
	using CSV

	# Graphics related
	using CairoMakie

	# Support functions, data, DynamicHMC.jl and CmdStan.jl
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 9d8681f5-73b4-4877-b373-07cf013560be
md" ## Chapter 3 - Sampling the Imaginary (DynamicHMC)."

# ╔═╡ edbbb8c5-84d7-4b5d-a32d-909ba1ae7607
md"##### Set page layout for notebook."

# ╔═╡ 8517c5e6-f9ad-4af5-b057-52740f85b8db
notebook_layout(left = "max(80px, 0%)", right = "max(200px, 18%)")

# ╔═╡ d7426e39-1f3a-4cd9-9f64-62d31bc5476c
md"### Julia code snippet 3.1"

# ╔═╡ 83a6d38d-0426-4bb2-ad02-77a48e9f4641
begin
    Pr_Positive_Vampire = 0.95
    Pr_Positive_Mortal = 0.01
    Pr_Vampire = 0.001
    tmp = Pr_Positive_Vampire * Pr_Vampire
    Pr_Positive = tmp + Pr_Positive_Mortal * (1 - Pr_Vampire)
    Pr_Vampire_Positive = tmp / Pr_Positive
end

# ╔═╡ d6110d04-1064-4d7e-80d2-de1d595a9721
md" ### 3.1 Sampling from a grid posterior"

# ╔═╡ b46d050c-23c8-4e6c-9290-60c79cb26fd8
md"### Julia code snippet 3.2"

# ╔═╡ b56b3f75-2c61-4b22-8507-1bd03ee8d509
begin
    size = 1000
    p_grid = range(0, 1; length=size)
    prob_p = repeat([1.0], size);
    prob_data = [pdf(Binomial(9, p), 6) for p in p_grid];
    posterior = prob_data .* prob_p
    posterior /= sum(posterior);
end

# ╔═╡ ca221b89-7d67-4224-907c-3bbe088b39e9
md"### Julia code snippet 3.3"

# ╔═╡ 719d6dd6-783d-46dc-aec0-12537fdbda0b
samples1 = sample(p_grid, Weights(posterior), 10000; replace=true)

# ╔═╡ adb2a990-ca06-47d6-bdf7-2dce99b3971f
sum(Weights(posterior))

# ╔═╡ 8ac0aa2e-ae08-45c1-a161-1b390238655b
md"### Julia code snippet 3.4,  code snippet 3.5 and Figure 3.1"

# ╔═╡ 9619386d-ebfc-401e-be59-c43da56bdf8a
let
	f = Figure(;size=default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel="Sample number", ylabel="Proportion water (p)")
	scatter!(samples1; alpha=0.2, markersize=4)
	ax = Axis(f[1, 2]; xlabel="Proportion water (p)", ylabel="Density")
	density!(samples1; color=(:lightblue, 0.3), strokecolor=:blue, strokewidth = 3, strokearound = true)
	f
end

# ╔═╡ 3610437e-c548-40be-9b4e-2b873f7f4a96
md"""
#### The same posterior, sampled with DynamicHMC

The samples above come from the grid posterior. The rest of the book gets its samples from MCMC instead, and uses them in exactly the same way. Here the globe tossing model of chapter 2 (6 water in 9 tosses, flat prior) is sampled with DynamicHMC:
"""

# ╔═╡ 16b85984-d50f-4472-8764-48f1ee62751f
begin
	struct M2_1
		W::Int
		L::Int
	end

	# check_args = false: see the chapter 2 notebook
	(m::M2_1)(θ) = logpdf(Uniform(0, 1), θ.p) +
		logpdf(Binomial(m.W + m.L, θ.p; check_args = false), m.W)

	r2_1 = dhmc_sample(M2_1(6, 3), as((p = as𝕀,)); rng = Xoshiro(3))
	samples_dhmc = posterior_df(r2_1).p
end;

# ╔═╡ b963eda2-9f13-483b-b40f-59d95dbc3c0e
md" The summaries of section 3.2, from the grid samples and from the DynamicHMC draws, next to the exact values of the Beta(7, 4) posterior:"

# ╔═╡ a6372a82-98cf-45a4-8277-b5528012986c
let
	exact = Beta(7, 4)
	DataFrame(
		summary = ["P(p < 0.5)", "P(0.5 < p < 0.75)", "80% quantile", "10% quantile", "90% quantile", "mean"],
		grid_samples = [mean(samples1 .< 0.5), mean(0.5 .< samples1 .< 0.75),
			quantile(samples1, [0.8, 0.1, 0.9])..., mean(samples1)],
		dhmc_draws = [mean(samples_dhmc .< 0.5), mean(0.5 .< samples_dhmc .< 0.75),
			quantile(samples_dhmc, [0.8, 0.1, 0.9])..., mean(samples_dhmc)],
		exact = [cdf(exact, 0.5), cdf(exact, 0.75) - cdf(exact, 0.5),
			quantile.(exact, [0.8, 0.1, 0.9])..., mean(exact)])
end

# ╔═╡ 3340ee9f-cf8e-4842-a7cd-7383198bd8e3
md"""
The DynamicHMC draws are a bit further from the exact values than the grid samples. MCMC draws are correlated: the 4000 draws are worth about as much as $(round(Int, dhmc_summary(r2_1).ess[1])) independent ones (the effective sample size, `ess` in `dhmc_summary`), against 10,000 independent grid samples. With 100,000 draws the DynamicHMC summaries agree with the exact values to about 0.002.
"""

# ╔═╡ 849b724a-bb6d-47bc-bae1-7b5e0f7c2518
let
	x = range(0, 1; length = 101)
	f = Figure(; size = default_figure_resolution)
	ax = Axis(f[1, 1]; xlabel = "Proportion water (p)", ylabel = "Density",
		title = "Grid samples (blue), DynamicHMC draws (orange) and Beta(7, 4) (black)")
	density!(samples1; color = (:blue, 0.2), strokecolor = :blue, strokewidth = 2)
	density!(samples_dhmc; color = (:orange, 0.2), strokecolor = :orange, strokewidth = 2)
	lines!(x, pdf.(Beta(7, 4), x); color = :black, linewidth = 2)
	f
end

# ╔═╡ 02dc507d-6ce6-4eda-a790-ca0b6ee444cd
md" ## 3.2 Sampling to summarize"

# ╔═╡ 9006dbf9-79c6-4d70-a731-c4d4e96d5792
md"### Julia code snippet 3.6"

# ╔═╡ 7a98e952-9e4d-4748-ac81-f905a667af79
sum(posterior[p_grid .< 0.5])

# ╔═╡ 114aa818-9403-41b4-9a67-c5ae094093b7
md"### Julia code snippet 3.7"

# ╔═╡ 7ffc85bb-0612-48cd-ac5e-9559ae5c9c58
sum(samples1 .< 0.5) / length(samples1)

# ╔═╡ cc3725ba-d671-41e5-a297-42848408757d
let
	f = Figure(;size=default_figure_resolution)
	x = 0:0.01:1
	d = Normal(mean(samples1), std(samples1))
	
	ax = Axis(f[1, 1]; xlabel="Proportion water (p)", ylabel="Density")
	lines!(x, pdf.(d, x))
	x1 = range(0, 0.5; length=100)
	band!(x1, fill(0, length(x1)), pdf.(d, x1); color = (:darkblue, 0.5))

	ax = Axis(f[1, 2]; xlabel="Proportion water (p)", ylabel="Density")
	lines!(x, pdf.(d, x))
	x1 = range(0.5, 0.75; length=100)
	band!(x1, fill(0, length(x1)), pdf.(d, x1); color = (:darkblue, 0.5))
	
	ax = Axis(f[2, 1]; xlabel="Proportion water (p)", ylabel="Density")
	lines!(x, pdf.(d, x))
	x1 = range(0, 0.75; length=100)
	band!(x1, fill(0, length(x1)), pdf.(d, x1); color = (:darkblue, 0.5))
	
	ax = Axis(f[2, 2]; xlabel="Proportion water (p)", ylabel="Density")
	lines!(x, pdf.(d, x))
	x1 = range(0.45, 0.81; length=100)
	band!(x1, fill(0, length(x1)), pdf.(d, x1); color = (:darkblue, 0.5))
	f
end

# ╔═╡ e69b4db9-6470-4441-8381-559d6ae8b613
md"### Julia code snippet 3.8"

# ╔═╡ 03027256-034a-40d2-a74d-9e4c88ab8c0c
sum( 0.5 .< samples1 .< 0.75 ) / length(samples1)

# ╔═╡ 433f574c-b2d0-48a7-9ae2-b1c15ba495a1
sum(@. (samples1 > 0.5) & (samples1 < 0.75)) / length(samples1)

# ╔═╡ 1a78c281-3bfb-4c69-9674-eb3914d968f8
md"### Julia code snippet 3.9"

# ╔═╡ 68b2506a-03a3-42fb-b6bd-563412f37790
quantile(samples1, 0.8)

# ╔═╡ a3e55a49-1c64-4c05-888f-75ef9bdae6a1
md"### Julia code snippet 3.10"

# ╔═╡ 78442fe8-afae-4aa2-bad9-40e28646e020
quantile(samples1, [0.1, 0.9])

# ╔═╡ f75e47be-0615-4108-99e6-728bde57382c
md"### Julia code snippet 3.11"

# ╔═╡ 5fbbc11c-fd21-49ad-9bdc-23a82a191bc3
let
    size = 1000
    global p_grid2 = range(0, 1; length=size)
    prior = ones(size)
    likelihood = [pdf(Binomial(3, p), 3) for p in p_grid2];
    global posterior2 = likelihood .* prior
    posterior2 /= sum(posterior2)
	global samples2 = sample(p_grid2, Weights(posterior2), 10_000; replace=true)
	hpdi(samples2)
end

# ╔═╡ a410d62a-44a5-4436-b4bc-5a991521c36f
md"### Julia code snippet 3.12"

# ╔═╡ 229904d2-b7e9-40d4-9fa5-7dfd4e8731bd
percentage_interval = percentile(samples2, [25, 75])

# ╔═╡ f03e0174-90ec-4141-acf5-06cbb46e594e
PI(samples2; perc_prob=0.5)

# ╔═╡ 208a4764-dcd9-4043-9ae9-cdfe5a0bee45
md"### Julia code snippet 3.13"

# ╔═╡ 2a1c09c4-ed37-4198-aa48-9f5e08096a13
highest_posterior_interval = hpdi(samples2, alpha=0.5)

# ╔═╡ 19ff11a2-fa86-4126-b29f-da398acb3daa
let
	f = Figure(;size=default_figure_resolution)
	# As Figure 3.3: the posterior itself (as a density), with the intervals shaded
	dens = posterior2 ./ step(p_grid2)
	for (i, (title, int)) in enumerate([("50% percentile interval", percentage_interval),
			("50% HPDI", highest_posterior_interval)])
		ax = Axis(f[1, i]; xlabel="Proportion water (p)", ylabel="Density", title)
		ylims!(0, 4.2)
		xlims!(0, 1)
		inside = int[1] .<= p_grid2 .<= int[2]
		band!(p_grid2[inside], 0, dens[inside]; color=:lightblue)
		lines!(p_grid2, dens; color=:darkblue, linewidth=3)
	end
	f
end

# ╔═╡ efa8b3a8-01d6-4c29-97a1-988f66b0750f
md"### Julia code snippet 3.14"

# ╔═╡ 2edb7d64-b3dc-4938-baa4-8ad31596fe9b
p_grid2[argmax(posterior2)]

# ╔═╡ 031b021d-8e45-45d4-8445-7244d9879b41
md"### Julia code snippet 3.15"

# ╔═╡ c1f8bd23-a12a-4146-a8bf-2102bbbd938d
let
	# As R's chainmode(samples, adj = 0.01): 0.01 times the default bandwidth, 512 points.
	# With so small a bandwidth the mode is noisy, in R too (0.97 - 0.997 over seeds).
	k = kde(samples2; bandwidth = 0.01 * KernelDensity.default_bandwidth(samples2), npoints = 512)
	k.x[argmax(k.density)]
end

# ╔═╡ ebe922e2-fdc4-4735-a530-ef8edbf64b07
md"### Julia code snippet 3.16"

# ╔═╡ 93286e79-2e86-445d-a4a1-dd29dbbf33cb
mean(samples2), median(samples2)

# ╔═╡ c25074ca-c82e-473f-9b7f-61e395bd7aee
md"### Julia code snippet 3.17"

# ╔═╡ 37e522e8-387c-406d-a182-662b37b9f594
sum(@. posterior2 * abs(0.5 - p_grid2))

# ╔═╡ 2948de88-a27f-4251-890c-cbd7091ab84b
md"### Julia code snippet 3.18"

# ╔═╡ 946c3a4d-17a9-495f-9893-b1b333078ee0
loss = map(d -> sum(@. posterior2 * abs(d - p_grid2)), p_grid2);

# ╔═╡ 3ff9e205-9158-467d-86fe-6fe2189c84bd
md"### Julia code snippet 3.19"

# ╔═╡ b35cfe03-c5fa-414e-b9ae-ee96fe6ed45a
findmin(loss)

# ╔═╡ 64a7a2c1-3659-40a9-b8f9-5f8dbdbb92b5
p_grid2[argmin(loss)]

# ╔═╡ 3f54b60a-5984-42e7-b9a7-6bc297ad406d
md" #### Figure 3.2"

# ╔═╡ b82f75c5-6283-4335-ba0a-556338c7e1b1
let
	f = Figure(;size=default_figure_resolution)
	# As Figure 3.4: the posterior with its mean, median and mode, and the loss function
	dens = posterior2 ./ step(p_grid2)
	estimates = [("mean", mean(samples2)), ("median", median(samples2)),
		("mode", p_grid2[argmax(posterior2)])]

	ax = Axis(f[1, 1]; xlabel="Proportion water (p)", ylabel="Density",
		title="Posterior with mean, median and mode")
	ylims!(0.0, 4.2)
	xlims!(0, 1)
	lines!(p_grid2, dens; linewidth=4)
	for (i, (name, x)) in enumerate(estimates)
		vlines!(x; color=:grey)
		text!(x - 0.03, 0.5 + i; text=name, rotation = pi/2)
	end

	ax = Axis(f[1, 2]; xlabel="decision", ylabel="expected proportional loss", title="Loss function")
	lines!(p_grid2, loss; linewidth=4)
	scatter!([p_grid2[argmin(loss)]], [minimum(loss)]; markersize=15)
	f
end

# ╔═╡ e5149f13-1d8d-40a5-8bb2-53276de441fc
md" ## 3.3 Sampling to simulate predictions"

# ╔═╡ adc182f7-fcab-43c5-b9d7-1d9c6b9d8b2b
md"### Julia code snippet 3.20"

# ╔═╡ f5c42ee2-15dd-4410-8fe3-2e1aac7e8769
[pdf(Binomial(2, 0.7), n) for n ∈ 0:2]

# ╔═╡ f6ace7c0-399a-4808-95f3-59b38896e5ed
md"### Julia code snippet 3.21"

# ╔═╡ 94424190-bd12-47d3-94b6-6f0ff5dbf2c7
rand(Binomial(2, 0.7), 10)

# ╔═╡ ea1db3fc-1936-427f-b237-fc7352679b76
md"### Julia code snippet 3.22"

# ╔═╡ 75e3459d-2455-4905-a9ce-3d78cc27a7d3
s = rand(Binomial(2, 0.7), 10)

# ╔═╡ cfff6a2d-7a31-4c84-b91f-18ab1486535f
md"### Julia code snippet 3.23"

# ╔═╡ 73d96697-2783-4009-9c0e-9c2ea8092235
let
    dummy_w = rand(Binomial(2, 0.7), 100_000);
    proportions(dummy_w)  # or counts(dummy_w)/100000
end

# ╔═╡ cfdeab3f-f728-4db5-a5d6-a787e4357195
md"### Julia code snippet 3.24"

# ╔═╡ 4e5d7501-8710-4fc1-9395-65933480064e
let
    dummy_w = rand(Binomial(9, 0.7), 100000);
	f = Figure()
	ax = Axis(f[1, 1]; xlabel="dummy water count", ylabel="Frequency")
    hist!(dummy_w; bins=40)
	f
end

# ╔═╡ c443cfbc-de62-46ba-b9e1-e21a03e0de28
md"### Julia code snippet 3.25"

# ╔═╡ 06798131-dede-4ae2-b858-a47692fc8dfa
let
	w = rand(Binomial(9, 0.6), 10_000);
end

# ╔═╡ 300a6eaf-3a08-4278-89c8-ff8e7df66c91
md"### Julia code snippet 3.26"

# ╔═╡ a90181e9-6c0b-47ab-b6d5-ef23f3cd55c4
w = [rand(Binomial(9, p)) for p in samples2]

# ╔═╡ e6bd3a32-100d-47ae-867e-71fbae7e4ec7
md" ## Practice problems"

# ╔═╡ 06f3ee10-20e0-4fa8-b8d0-d7541da18854
md" #### Julia code snippet 3.27"

# ╔═╡ 1213e216-4bd3-4cc7-8ae0-c8c4d051e639
begin
	p_grid_hw = range(0, 1; length = 1000)
	prior_hw = ones(1000)
	likelihood_hw = [pdf(Binomial(9, p), 6) for p in p_grid_hw]
	posterior_hw = likelihood_hw .* prior_hw
	posterior_hw ./= sum(posterior_hw)
	Random.seed!(100)
	samples_hw = sample(p_grid_hw, Weights(posterior_hw), 10_000; replace = true)
end;

# ╔═╡ 923a9928-5425-40c2-874e-5a78a904e383
md" #### Julia code snippets 3.28 - 3.29"

# ╔═╡ ecdefb51-81a3-4004-ba47-065a0b2200d4
md" The birth data of the `homeworkch3` data set in R: the sex of the first and second child in 100 families (1 = boy)."

# ╔═╡ 75fae7bd-ae96-4461-80b2-6e4bf1106408
begin
	birth1 = [1,0,0,0,1,1,0,1,0,1,0,0,1,1,0,1,1,0,0,0,1,0,0,0,1,0,
		0,0,0,1,1,1,0,1,0,1,1,1,0,1,0,1,1,0,1,0,0,1,1,0,1,0,0,0,0,0,0,0,
		1,1,0,1,0,0,1,0,0,0,1,0,0,1,1,1,1,0,1,0,1,1,1,1,1,0,0,1,0,1,1,0,
		1,0,1,1,1,0,1,1,1,1]
	birth2 = [0,1,0,1,0,1,1,1,0,0,1,1,1,1,1,0,0,1,1,1,0,0,1,1,1,0,
		1,1,1,0,1,1,1,0,1,0,0,1,1,1,1,0,0,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,
		1,1,1,0,1,1,0,1,1,0,1,1,1,0,0,0,0,0,0,1,0,0,0,1,1,0,0,1,0,0,1,1,
		0,0,0,1,1,1,0,0,0,0]
	length(birth1), length(birth2)
end

# ╔═╡ 3cc3ec03-91c9-4fc7-a89c-a0566357062e
md" #### Julia code snippet 3.30"

# ╔═╡ a00f171f-1cd2-4364-9e84-9251557684c8
sum(birth1) + sum(birth2)

# ╔═╡ Cell order:
# ╠═99ac849a-fe4c-4ca8-854c-6b964cc8e0cd
# ╠═9530b36b-8ce3-4a49-86ca-c90d6ddeefe7
# ╠═54c245e3-ce17-4ae0-b48c-da933da8c4eb
# ╟─9d8681f5-73b4-4877-b373-07cf013560be
# ╟─edbbb8c5-84d7-4b5d-a32d-909ba1ae7607
# ╠═8517c5e6-f9ad-4af5-b057-52740f85b8db
# ╟─d7426e39-1f3a-4cd9-9f64-62d31bc5476c
# ╠═83a6d38d-0426-4bb2-ad02-77a48e9f4641
# ╟─d6110d04-1064-4d7e-80d2-de1d595a9721
# ╟─b46d050c-23c8-4e6c-9290-60c79cb26fd8
# ╠═b56b3f75-2c61-4b22-8507-1bd03ee8d509
# ╟─ca221b89-7d67-4224-907c-3bbe088b39e9
# ╠═719d6dd6-783d-46dc-aec0-12537fdbda0b
# ╠═adb2a990-ca06-47d6-bdf7-2dce99b3971f
# ╟─8ac0aa2e-ae08-45c1-a161-1b390238655b
# ╠═9619386d-ebfc-401e-be59-c43da56bdf8a
# ╟─3610437e-c548-40be-9b4e-2b873f7f4a96
# ╠═16b85984-d50f-4472-8764-48f1ee62751f
# ╟─b963eda2-9f13-483b-b40f-59d95dbc3c0e
# ╠═a6372a82-98cf-45a4-8277-b5528012986c
# ╟─3340ee9f-cf8e-4842-a7cd-7383198bd8e3
# ╠═849b724a-bb6d-47bc-bae1-7b5e0f7c2518
# ╠═02dc507d-6ce6-4eda-a790-ca0b6ee444cd
# ╟─9006dbf9-79c6-4d70-a731-c4d4e96d5792
# ╠═7a98e952-9e4d-4748-ac81-f905a667af79
# ╟─114aa818-9403-41b4-9a67-c5ae094093b7
# ╠═7ffc85bb-0612-48cd-ac5e-9559ae5c9c58
# ╠═cc3725ba-d671-41e5-a297-42848408757d
# ╟─e69b4db9-6470-4441-8381-559d6ae8b613
# ╠═03027256-034a-40d2-a74d-9e4c88ab8c0c
# ╠═433f574c-b2d0-48a7-9ae2-b1c15ba495a1
# ╟─1a78c281-3bfb-4c69-9674-eb3914d968f8
# ╠═68b2506a-03a3-42fb-b6bd-563412f37790
# ╟─a3e55a49-1c64-4c05-888f-75ef9bdae6a1
# ╠═78442fe8-afae-4aa2-bad9-40e28646e020
# ╟─f75e47be-0615-4108-99e6-728bde57382c
# ╠═5fbbc11c-fd21-49ad-9bdc-23a82a191bc3
# ╟─a410d62a-44a5-4436-b4bc-5a991521c36f
# ╠═229904d2-b7e9-40d4-9fa5-7dfd4e8731bd
# ╠═f03e0174-90ec-4141-acf5-06cbb46e594e
# ╟─208a4764-dcd9-4043-9ae9-cdfe5a0bee45
# ╠═2a1c09c4-ed37-4198-aa48-9f5e08096a13
# ╠═19ff11a2-fa86-4126-b29f-da398acb3daa
# ╟─efa8b3a8-01d6-4c29-97a1-988f66b0750f
# ╠═2edb7d64-b3dc-4938-baa4-8ad31596fe9b
# ╟─031b021d-8e45-45d4-8445-7244d9879b41
# ╠═c1f8bd23-a12a-4146-a8bf-2102bbbd938d
# ╟─ebe922e2-fdc4-4735-a530-ef8edbf64b07
# ╠═93286e79-2e86-445d-a4a1-dd29dbbf33cb
# ╟─c25074ca-c82e-473f-9b7f-61e395bd7aee
# ╠═37e522e8-387c-406d-a182-662b37b9f594
# ╟─2948de88-a27f-4251-890c-cbd7091ab84b
# ╠═946c3a4d-17a9-495f-9893-b1b333078ee0
# ╟─3ff9e205-9158-467d-86fe-6fe2189c84bd
# ╠═b35cfe03-c5fa-414e-b9ae-ee96fe6ed45a
# ╠═64a7a2c1-3659-40a9-b8f9-5f8dbdbb92b5
# ╟─3f54b60a-5984-42e7-b9a7-6bc297ad406d
# ╠═b82f75c5-6283-4335-ba0a-556338c7e1b1
# ╟─e5149f13-1d8d-40a5-8bb2-53276de441fc
# ╟─adc182f7-fcab-43c5-b9d7-1d9c6b9d8b2b
# ╠═f5c42ee2-15dd-4410-8fe3-2e1aac7e8769
# ╟─f6ace7c0-399a-4808-95f3-59b38896e5ed
# ╠═94424190-bd12-47d3-94b6-6f0ff5dbf2c7
# ╟─ea1db3fc-1936-427f-b237-fc7352679b76
# ╠═75e3459d-2455-4905-a9ce-3d78cc27a7d3
# ╟─cfff6a2d-7a31-4c84-b91f-18ab1486535f
# ╠═73d96697-2783-4009-9c0e-9c2ea8092235
# ╟─cfdeab3f-f728-4db5-a5d6-a787e4357195
# ╠═4e5d7501-8710-4fc1-9395-65933480064e
# ╟─c443cfbc-de62-46ba-b9e1-e21a03e0de28
# ╠═06798131-dede-4ae2-b858-a47692fc8dfa
# ╟─300a6eaf-3a08-4278-89c8-ff8e7df66c91
# ╠═a90181e9-6c0b-47ab-b6d5-ef23f3cd55c4
# ╟─e6bd3a32-100d-47ae-867e-71fbae7e4ec7
# ╟─06f3ee10-20e0-4fa8-b8d0-d7541da18854
# ╠═1213e216-4bd3-4cc7-8ae0-c8c4d051e639
# ╟─923a9928-5425-40c2-874e-5a78a904e383
# ╟─ecdefb51-81a3-4004-ba47-065a0b2200d4
# ╠═75fae7bd-ae96-4461-80b2-6e4bf1106408
# ╟─3cc3ec03-91c9-4fc7-a89c-a0566357062e
# ╠═a00f171f-1cd2-4364-9e84-9251557684c8
