# Roadmap

- [x] Difference-in-differences (2x2) with cluster-robust standard errors
- [x] Propensity scores, IPW ATE with bootstrap CI, SMD balance diagnostics
- [ ] Event-study / staggered DiD with pre-trend checks
- [ ] Synthetic control, Abadie-style (convex donor weights; distinct from the regression "synthetic control" inside CausalImpact)
- [ ] Market matching (time-series distance to pick control markets) — see Experimentation_guide notes
- [ ] Regression discontinuity (local linear, bandwidth selection)
- [x] Bayesian structural time series (CausalImpact, Brodersen et al. 2015): local level + regression, exact grid posterior
- [ ] CausalImpact extras: spike-and-slab control selection, seasonal component, dynamic regression
- [ ] Matching estimators (nearest neighbor on propensity / covariates)
- [ ] Doubly robust (AIPW) estimator
- [ ] Example notebooks per method
