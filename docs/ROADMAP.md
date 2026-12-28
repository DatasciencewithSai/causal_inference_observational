# Roadmap

- [x] Difference-in-differences (2x2) with cluster-robust standard errors
- [x] Propensity scores, IPW ATE with bootstrap CI, SMD balance diagnostics
- [ ] Event-study / staggered DiD with pre-trend checks
- [x] Synthetic control, synthetic DiD, and a factor model
- [x] Dress rehearsal: test every method on the data, reject the ones that fail, pick or refuse
- [x] Dress rehearsal: check on real data (Uber pickups, LaLonde job training)
- [x] Dress rehearsal: blend trusted methods, which cuts false claims in fast-growing markets
- [ ] Dress rehearsal: find real effects more often in fast-growing markets, without more false claims
- [ ] Dress rehearsal: effect on adopters, not on everyone
- [ ] Dress rehearsal: staggered launches
- [ ] Uplift: who to target, scored separately from the average effect
- [ ] Market matching (time-series distance to pick control markets) — see Experimentation_guide notes
- [ ] Regression discontinuity (local linear, bandwidth selection)
- [x] Structural time series (CausalImpact-style, by maximum likelihood)
- [ ] Bayesian version with many predictors, or an adapter to CausalImpact itself
- [ ] Matching estimators (nearest neighbor on propensity / covariates)
- [x] Doubly robust (AIPW) estimator, and double ML through EconML
- [ ] Example notebooks per method
