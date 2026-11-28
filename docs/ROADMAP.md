# Roadmap

- [x] Difference-in-differences (2x2) with cluster-robust standard errors
- [x] Propensity scores, IPW ATE with bootstrap CI, SMD balance diagnostics
- [x] Event-study / staggered DiD with pre-trend checks (Callaway-Sant'Anna group-time ATTs vs never-treated, unit bootstrap)
- [x] Synthetic control (simplex weights, placebo-in-space permutation p-value)
- [ ] Market matching (time-series distance to pick control markets) — see Experimentation_guide notes
- [ ] Regression discontinuity (local linear, bandwidth selection)
- [ ] Bayesian structural time series (CausalImpact-style)
- [ ] Matching estimators (nearest neighbor on propensity / covariates)
- [ ] Doubly robust (AIPW) estimator
- [ ] Example notebooks per method
