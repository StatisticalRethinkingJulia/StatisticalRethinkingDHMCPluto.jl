# Todo: translation status

The models of the StatisticalRethinkingCmdStanPluto notebooks (`notebooks/SR2`) are translated to DynamicHMC.jl one chapter at a time. Every translated notebook ends with the Stan version of its models and a `compare_posteriors` table; a translation counts as done when the posterior means agree with Stan's within about 0.1 posterior sd.

| Chapter | Status |
|:--|:--|
| 00 Preface | [x] m0.0 |
| 02 Small worlds and large world | [x] m2.1; the quadratic approximation is computed in the notebook (`quap1`) |
| 03 Sampling the imaginary | [x] no Stan models; adds the chapter 2 posterior sampled with DynamicHMC |
| 04.1 Why normal distributions are normal | [x] no models; ported unchanged |
| 04.2 A language for describing models | [x] m1.1; rewritten as the introduction to writing a DynamicHMC.jl model |
| 04.3 Gaussian model of height | [x] m4.1, m4.1 without bounds on mu, m4.2 (narrow prior); quadratic approximation with `dhmc_quap` |
| 04.4 Linear prediction | [x] prior simulations m4.3a/b/c, m4.3, m4.3 with log_b, refits on N people, link/simulate; quadratic approximation with `dhmc_quap` and NUTS |
| 04.5 Curves from lines | [x] linear, m4.5, m4.6 (quadratic approximation and NUTS); splines m4.7, m4.7alt |
| 05.1 Spurious associations | [x] m5.0 - m5.5, m5.5a/b with `Regression`; m5.3_A written out |
| 05.2 Masked relationships | [x] m5.5_draft, m5.5.1, m5.5.2, m5.5 - m5.7 with `Regression`; m5.7_A written out |
| 05.3 Categorical variables | [x] m5.8, m5.9, m5.10: index variables as vector parameters |
| 06.1 Multicollinearity | [x] m6.0 - m6.5 with `Regression` |
| 06.2 Post-treatment bias | [x] m6.6, m6.7, m6.8 written out (growth proportion) |
| 06.3 Collider bias | [x] m6.9 written out (index variable); m6.10 - m6.12 with `Regression` |
| 06.4 Confronting confounding | [x] m6.13 - m6.15, m6.17, m6.18 with `Regression` |
| 07.1 The problem with parameters | [x] m7.1 written out; m7.1 - m7.6 (Figure 7.3) as `Polynomial` with `dhmc_quap` |
| 07.1b The problem with parameters | [x] m7.1 - m7.7 as `Polynomial`; m7.4, m7.5 diverge (as with Stan) |
| 07.2 Entropy and accuracy | [x] m7.1 - m7.6 `Polynomial` with `dhmc_quap` (lppd, PSIS); m7.9 written out; m7.16 (train/test simulation) with `dhmc_quap` |
| 07.4 Predictive accuracy and model comparison | [x] m7.19 (`Regression`), m6.6 - m6.8, m5.1 - m5.3, m5.3t with `dhmc_quap` (WAIC, PSIS); all also with NUTS against Stan |
| 08 Conditional manatees | [x] m8.1 - m8.5 written out, with `dhmc_quap` (WAIC, PSIS with `pointwise_loglik` of quap draws); all also with NUTS against Stan |
| 09.1 - 09.3 | [x] no models: Metropolis and HMC by hand, ported unchanged |
| 09.4 Easy HMC | [x] m9.1 written out (index variables), NUTS; chain table, pairplot, trace and trank plots |
| 09.5 Care of Markov chains | [x] m9.2 - m9.5, Cauchy, m5.8 / m5.8s2 (`br = asℝ₊`); the wild and non-identified chains also misbehave with DynamicHMC |
| 10 Big entropy and the generalized linear model | [x] no models in the book; added two simulated GLMs (binomial logit, Poisson log), compared with Stan |
| 11 God spiked the integers | [x] all models: m11.4 - m11.11, m11.13, m11.14 and the Poisson model with NUTS; m11.1 - m11.3, m11.12 and the binomial model with `dhmc_quap` |
| 12 Monsters and mixtures | [x] beta-binomial, gamma-Poisson, zero-inflated Poisson, ordered logit (`OrderedVector`) and the education simplex (`UnitSimplex`) |
| 13 Models with memory | [x] tadpoles, ponds, multilevel chimpanzees, the funnel and the non-centered models, with divergence counts |
| 14 Adventures in covariance | [x] varying slopes with `corr_cholesky_factor` and `LKJCholesky`, instruments, social relations (m14.7 with `ad = :ReverseDiff`), Gaussian processes |
| 15 Missing data and other opportunities | [x] measurement error, imputation (with and without correlated predictors), discrete cats averaged out |
| 16 Generalized linear madness | [x] cylinder people, child strategies (simplex mixture), nut cracking, lynx and hares (ODE with a Runge-Kutta solver ForwardDiff differentiates) |

`CausalInference` and `Explorations` notebooks of StatisticalRethinkingCmdStanPluto have no Stan models to translate and are not copied.

## Differences from the CmdStan notebooks

* Chapter 2 computes the quadratic approximation of its one-parameter model directly: the mode with Optim.jl and the curvature at the mode (`quap1`). It gives the book's sd (0.16); CmdStan.jl's `quap` gives 0.15, as its Laplace approximation is Normal on the logit scale of `p`.
* `quap()` has no DynamicHMC counterpart. Where a CmdStan notebook uses the quadratic approximation, the translation samples with NUTS; `vcov` becomes the covariance of the draws.
