# Todo: translation status

The models of the StatisticalRethinkingCmdStanPluto notebooks (`notebooks/SR2`) are translated to DynamicHMC.jl one chapter at a time. Every translated notebook ends with the Stan version of its models and a `compare_posteriors` table; a translation counts as done when the posterior means agree with Stan's within about 0.1 posterior sd.

| Chapter | Status |
|:--|:--|
| 00 Preface | [x] m0.0 |
| 02, 03 | [ ] (no or few models) |
| 04.3 Gaussian model of height | [x] m4.1 |
| 04.4 Linear prediction | [x] m4.3a/b/c, m4.3, m4.3 with `log_b` |
| 04.5 Curves from lines | [ ] |
| 05.1 - 05.3 | [ ] |
| 06.1 - 06.4 | [ ] |
| 07.1 - 07.4 | [ ] (needs `pointwise_loglik` for PSIS/WAIC) |
| 08 | [ ] |
| 09.1 - 09.5 | [ ] |
| 10 | no models |
| 11 God spiked the integers | [x] m11.4, m11.8, m11.9 - m11.11, m11.13, m11.14; [ ] m11.1 - m11.3, m11.5 - m11.7, m11.12, the binomial/Poisson pair |
| 12 - 16 | [ ] |

`CausalInference` and `Explorations` notebooks of StatisticalRethinkingCmdStanPluto have no Stan models to translate and are not copied.

## Differences from the CmdStan notebooks

* `quap()` has no DynamicHMC counterpart. Where a CmdStan notebook uses the quadratic approximation, the translation samples with NUTS; `vcov` becomes the covariance of the draws.
