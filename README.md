# StatisticalRethinkingDHMCPluto.jl

[![Notebooks](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPluto.jl/actions/workflows/Notebooks.yml/badge.svg)](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPluto.jl/actions/workflows/Notebooks.yml)

## Purpose

As stated many times by the author in his [online lectures](https://www.youtube.com/watch?v=ENxTrFf9a7c&list=PLDcUM9US4XdNM4Edgs7weiyIguLSToZRI), StatisticalRethinking is a hands-on course. This project is intended to assist with the hands-on aspect of learning the key ideas in StatisticalRethinking.

StatisticalRethinkingDHMCPluto is a Julia project that uses Pluto notebooks for this purpose. Each notebook demonstrates Julia versions of `code snippets` and `mcmc models` contained in the R package "rethinking" associated with the book [Statistical Rethinking](https://xcelab.net/rm/statistical-rethinking/) (2nd edition) by Richard McElreath.

The models are translations of the Stan models in [StatisticalRethinkingCmdStanPluto](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingCmdStanPluto.jl) to [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl). Each translated notebook shows the Stan model, its DynamicHMC version and, at the end, both posteriors side by side, with the Stan model run through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl) v7. How Stan constructs map to DynamicHMC is described in [docs/Translation.md](docs/Translation.md).

Support functions, the DynamicHMC helpers (`dhmc_sample`, `posterior_df`, `pointwise_loglik`, …) and the "rethinking" datasets come from [StatisticalRethinkingDHMCPlutoSupport.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPlutoSupport.jl). Plots use (Cairo)Makie.jl; model comparison (PSIS and WAIC) uses PSIS.jl.

## Usage

The notebooks need:

* Julia 1.11 or later.
* Only for the Stan comparison cells: CmdStan.jl and a CmdStan installation (≥ 2.40). CmdStan.jl is not part of this project; add it to your default environment (`julia -e 'using Pkg; Pkg.add("CmdStan")'`), from where the notebooks load it. Point CmdStan.jl to the CmdStan installation with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README for details.

Each notebook ends with the Stan comparison: the posteriors side by side (`stan_comparison`) and the elapsed times of the DynamicHMC and CmdStan runs (`stan_timing`, see [docs/Translation.md](docs/Translation.md)). These cells only run when `compare_stan` is `true`: set it in the notebook's `compare_stan` cell, or start Julia (or Pluto) with the environment variable `SRP_STAN=true`. The default is `false`, so a normal run needs neither CmdStan.jl nor a CmdStan installation.

1. Clone this project into `~/.julia/dev` and install its dependencies, including the registered [StatisticalRethinkingDHMCPlutoSupport.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPlutoSupport.jl):

```
$ cd ~/.julia/dev
$ git clone https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPluto.jl.git StatisticalRethinkingDHMCPluto
$ cd StatisticalRethinkingDHMCPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

2. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

3. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./`, then select a notebook collection and a notebook.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/StatisticalRethinkingDHMCPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be cloned in `~/.julia/dev` as shown above. Switching between notebooks is also much faster this way.

To work on the support package itself, clone it next to this project and use your clone instead of the registered version:

```
$ cd ~/.julia/dev
$ git clone https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingDHMCPlutoSupport.jl.git StatisticalRethinkingDHMCPlutoSupport
$ cd StatisticalRethinkingDHMCPluto
$ julia --project=. -e 'using Pkg; Pkg.develop(path = "../StatisticalRethinkingDHMCPlutoSupport")'
```

`Pkg.free("StatisticalRethinkingDHMCPlutoSupport")` goes back to the registered version.

## Usage details

The "rethinking" data files the notebooks use are stored in [StatisticalRethinking.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinking.jl) and can be accessed via `sr_datadir(...)`, which StatisticalRethinkingDHMCPlutoSupport re-exports.

## Notebooks

* `notebooks/SR2/00-Preface.jl`: m0.0, the regression of stopping distance on speed (with GLM.jl for comparison).
* `notebooks/SR2/02-Small Worlds and Large World.jl`: m2.1, the globe tossing model, with its quadratic approximation.
* `notebooks/SR2/03-Sampling the Imaginary.jl`: no Stan models; the grid posterior of chapter 2 is also sampled with DynamicHMC and summarized.
* `notebooks/SR2/04.1-Why normal distributions are normal.jl`: no models.
* `notebooks/SR2/04.2-A language for describing models.jl`: how a Stan program becomes a DynamicHMC.jl model (m1.1, N globe tossing experiments).
* `notebooks/SR2/04.3-Gaussian model of height.jl`: m4.1 and m4.2, sampled with NUTS and fitted with the quadratic approximation (`dhmc_quap`).
* `notebooks/SR2/04.4-Linear prediction.jl`: prior predictive simulation, m4.3 fitted with the quadratic approximation and NUTS, `link` and `simulate`.
* `notebooks/SR2/04.5-Curves from lines.jl`: polynomial regressions (linear, m4.5, m4.6) and the cherry blossom splines (m4.7, m4.7alt).
* `notebooks/SR2/05.1-Spurious associations.jl`: ten Gaussian regressions of the waffle divorce data, using `Regression` from the support package, and m5.3_A for the counterfactual plots.
* `notebooks/SR2/05.2-Masked relationships.jl`: the milk regressions m5.5 - m5.7, and m5.7_A for the counterfactual plots.
* `notebooks/SR2/05.3-Categorical variables.jl`: index variables (m5.8, m5.9, m5.10).
* `notebooks/SR2/06.1-Multicollinearity.jl`: selection distortion (m6.0), the leg models m6.1 and m6.2, and the multicollinear milk models m6.3 - m6.5.
* `notebooks/SR2/06.2-Post-treatment bias.jl`: the plant growth models m6.6 - m6.8.
* `notebooks/SR2/06.3-Collider bias.jl`: the happiness models m6.9 and m6.10, and the grandparents models m6.11 and m6.12.
* `notebooks/SR2/06.4-Confronting confounding.jl`: backdoor adjustment with m6.13 - m6.15 (simulated DAG) and m6.17, m6.18 (waffle houses).
* `notebooks/SR2/07.1-The problem with parameters.jl`: m7.1, and the polynomials m7.1 - m7.6 of Figure 7.3 with `dhmc_quap`.
* `notebooks/SR2/07.1b-The problem with parameters.jl`: the polynomials m7.1 - m7.6 sampled with NUTS.
* `notebooks/SR2/07.2-Entropy and accuracy.jl`: entropy and divergence, lppd and PSIS of m7.1 - m7.6, the train/test deviance simulation (Figure 7.6) and WAIC/PSIS of m7.9.
* `notebooks/SR2/07.4-Predictive accuracy and model comparison.jl`: WAIC by hand, comparing the fungus models with WAIC and the waffle models with PSIS, and the Student-t model for outliers.
* `notebooks/SR2/08-Conditional manatees.jl`: interactions, the ruggedness models m8.1 - m8.3 and the tulip models m8.4, m8.5.
* `notebooks/SR2/09.1-Good King Markov.jl`, `09.2-Metropolis algorithm.jl`, `09.3-Hamiltonian Monte Carlo.jl`: the Metropolis algorithm, high dimensional distributions and HMC by hand (no models).
* `notebooks/SR2/09.4-Easy HMC.jl`: m9.1 (the ruggedness model m8.3) sampled with NUTS, with the chain diagnostics and plots.
* `notebooks/SR2/09.5-Care of Markov chains.jl`: wild chains, non-identified parameters, a Cauchy target and the legs model with a constrained slope.
* `notebooks/SR2/10-Big entropy and the generalized linear model.jl`: maximum entropy, the binomial and link functions, plus two small GLMs on simulated data (not in the book).
* `notebooks/SR2/11-God spiked the integers.jl`: all models of the chapter, binomial, Poisson and categorical, with PSIS comparisons; the quap models with `dhmc_quap`.
* `notebooks/SR2/12-Monsters and mixtures.jl`: over-dispersed counts (beta-binomial, gamma-Poisson), zero-inflated Poisson, and the ordered categorical trolley models m12.4 - m12.7.
* `notebooks/SR2/13-Models with memory.jl`: multilevel tadpoles and ponds, chimpanzees with several clusters, the Devil's funnel and non-centered priors.
* `notebooks/SR2/14-Adventures in covariance.jl`: varying slopes with correlation matrices (cafés, chimpanzees), instrumental variables, the social relations model (656 parameters, sampled with ReverseDiff) and Gaussian processes (islands, primates).
* `notebooks/SR2/15-Missing data and other opportunities.jl`: measurement error in outcome and predictor, missing data mechanisms, imputation of neocortex values and unknown cats.
* `notebooks/SR2/16-Generalized linear madness.jl`: scientific models: the cylinder person, strategies of children, nut cracking and the Lotka-Volterra model of lynx and hares (an ODE solved in Julia).

Which chapters are still to be translated is listed in [docs/Todo.md](docs/Todo.md).

Any feedback is appreciated. Please open an issue if you have questions or suggestions.

## Testing

`test/runtests.jl` runs every notebook, each in its own Julia process, and records one test per notebook:

```
$ julia --project=. test/runtests.jl
```

`SRP_NOTEBOOKS` (run only notebooks whose path contains this text; several texts can be separated by commas, e.g. `SR2/14,SR2/15`; no match is an error), `SRP_NTASKS` (notebooks run at once, default 4), `SRP_TIMEOUT` (seconds per notebook, default 2400) and `SRP_STAN` (`true`: also run the Stan comparisons, which needs CmdStan.jl in your default environment and a CmdStan installation) control the run. The test checks that every cell runs; it does not check plots or interactive behaviour. The tests of the DynamicHMC helpers are in StatisticalRethinkingDHMCPlutoSupport.jl.

## Acknowledgements

Of course, without the excellent textbook by Richard McElreath, this project would not have been possible. The author has also been supportive of this work and gave permission to use the datasets.

This repository and format is influenced by previous versions of StatisticalRethinking.jl, work by Karajan, Max Lapan and many other contributors.
