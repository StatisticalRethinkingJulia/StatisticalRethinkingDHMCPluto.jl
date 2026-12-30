### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ cecf8698-b9d7-5e39-a4af-c78194c098e4
using Pkg

# ╔═╡ a2699a98-3da6-5df4-bb08-9d856a975b5f
Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))

# ╔═╡ 2227f348-be62-5c61-9e98-eec450f6aaec
begin
    using CairoMakie
	using StatisticalRethinking, DynamicHMC, TransformVariables
end

# ╔═╡ 3dcb6f9c-ad33-5ba3-9bd4-59192b2ba007
md" ### 09.1-Good King Markov (DynamicHMC)."

# ╔═╡ 2688e187-9897-5cc5-92f0-8fb2bc6deff5
notebook_layout(left = "max(10px, 5%)", right = "max(10px, 37%)")

# ╔═╡ b86d03a2-2626-5f2b-a3b6-bb3f5a5a24ae
md"
!!! note

This notebooks uses CairoMakie for graphics."

# ╔═╡ 8b406e99-3ac8-577e-9ba9-8ebede44ce37
md" #### Julia code snippet 9.1"

# ╔═╡ 1077ec79-3ac1-5727-9ffa-70206c7e2e22
function metropolis(num_weeks = Int(1e2), current = 10)
    positions = zeros(Int, num_weeks)
    for i in 1:num_weeks
        # Record current position.
        positions[i] = current
        # Flip a coin to generate proposal.
        proposal = current + sample(-1:2:1)
        proposal = proposal < 1 ? 10 : proposal > 10 ? 1 : proposal
        # Moving?
        prop_move = proposal / current
        current = rand(Uniform(0, 1), 1)[1] < prop_move ? proposal : current
    end
    positions
end

# ╔═╡ ab65c4af-215e-5b6a-813b-c8722d0bd666
md" #### Julia code snippets 9.2 - 9.3"

# ╔═╡ 41306434-80e0-5229-aadf-08938b13a6ca
let
    positions = metropolis(100000, 10)
    cm = countmap(positions)
    f = Figure(;size=default_figure_resolution)
    
    # Left graph
    ax = Axis(f[1, 1]; title="Position in the first 100 weeks", ylabel="Island", xlabel="Week")
	ax.yticks = (0:1:11, vcat(" ", ["$i" for i in 1:10], " "))
    ylims!(ax, 0, 11) # separate
    sca = scatter!(1:100, positions[1:100])
    lin = lines!(1:100, positions[1:100]; color=:lightgrey)

    # Right graph
    ax = Axis(f[1, 2], title="Weeks at each island", ylabel="Number of weeks", xlabel="Island")
    ax.yticks = (0:5000:20000, vcat("0", "5000", "10000", "15000", "20000"))
    barplot!(f[1, 2], 1:10, [cm[i] for i in 1:10], width=0.3, dodge_gap=0.3)

    f
end

# ╔═╡ Cell order:
# ╠═cecf8698-b9d7-5e39-a4af-c78194c098e4
# ╠═a2699a98-3da6-5df4-bb08-9d856a975b5f
# ╠═2227f348-be62-5c61-9e98-eec450f6aaec
# ╟─3dcb6f9c-ad33-5ba3-9bd4-59192b2ba007
# ╠═2688e187-9897-5cc5-92f0-8fb2bc6deff5
# ╟─b86d03a2-2626-5f2b-a3b6-bb3f5a5a24ae
# ╟─8b406e99-3ac8-577e-9ba9-8ebede44ce37
# ╠═1077ec79-3ac1-5727-9ffa-70206c7e2e22
# ╟─ab65c4af-215e-5b6a-813b-c8722d0bd666
# ╠═41306434-80e0-5229-aadf-08938b13a6ca
