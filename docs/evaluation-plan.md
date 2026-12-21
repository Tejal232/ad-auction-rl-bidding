# Evaluation Plan — Offline RL Budget Pacing

## Headline metrics (per advertiser-day)

| Metric | Definition | Target (simulator, held-out days) |
|---|---|---|
| Value per dollar | attributed value / spend | +8% vs linear pacing (DR CI lower bound > 0) |
| Budget utilization | spend / budget | >= 97% |
| Overrun rate | days with spend > budget | exactly 0 (enforced, not learned) |
| Pace error | RMSE of cumulative vs uniform spend curve | <= 0.05 |
| Value under hard budget | total attributed value | >= +8% vs uniform pacing |

## Policy evaluation without touching the market

All numbers on logged data come from `pacing.ope`, never from the learned Q values themselves (that is the self-grading trap this whole repo exists to avoid).

- **SNIS** (self-normalized trajectory IS): consistent, but weights multiply over 24 steps x 7 actions; with a deterministic target on uniform behavior the worst-case product is 7^24. Expect ESS collapse — SNIS is reported, never relied on.
- **Clipped SNIS / PDIS** (per-step ratio clipping at c=2; per-decision weighting): bounded variance, explicit bias term. These carry the recommendation.
- **DR** (per-decision doubly robust, model anchor + clipped IS residual): the primary estimator. Consistent if either the tabular reward model or the behavior estimate is right.
- **DM**: lower-authority baseline; ignores state-distribution shift (documented in ope.py).

Confidence intervals are episode-level multiplier bootstrap (percentile), 800 resamples by default. These are asymptotic, not distribution-free, so calibration must be verified before use:

1. Ground truth: for each policy pair (target, behavior), run 5,000 simulator days and compute the true mean value directly.
2. Fit every estimator on the same logged days the policy would have to evaluate offline.
3. Check |estimate − truth| <= CI half-width for >= 90% of 20 independent seeds (nominal 95% minus slack).
4. Report ESS alongside every estimate; discard any estimator run whose clipped ESS < 20% of episodes.

If DR fails calibration on the simulator, it will fail on real logs — in that case the Week-4 deliverable becomes a documented negative result plus fallback to clipped SNIS.

## Error analysis protocol

- **Slices**: budget tightness (utilization tertiles), hour of day, win-price regime (market_log_sigma tertiles), value-estimate noise (high vs low value_pred error).
- **Curves**: cumulative spend vs target curve per policy (pace diagnosis); Q(a|state) heatmaps per policy (conservatism diagnosis); DR-vs-episode-count learning curves (is the log budget sufficient?).
- **Estimator disagreement**: when DR and PDIS CIs do not overlap, treat as a reward-model or behavior-estimate bug, slice by ESS and residual mean (already in `diagnostics`), and fix before trusting either.
- **CQL ablation grid**: cql_beta in {0, 0.005, 0.02, 0.05, 0.1} x lr {0.05, 0.08} — sweep conservatism and report the OPE value curve; the expected shape is an inverted-U peaking at moderate beta.
- **Lagrangian comparison**: dual ascent lambda trace + value-per-dollar; documents the constrained-optimization alternative on the same logs.

## Where simulator results will mislead

Stated in code (`simulator.py` docstring) and repeated here for the README contract: static competitors (no strategic response to our pacing), independent private values, no auction failure modes, and calibrated-in-2013 price shapes. Simulator value lifts should be read as *upper bounds on the mechanism's headroom*, and OPE variance numbers as *lower bounds* on real-log variance (real price correlation makes IS worse). The deliverable is the validated estimator machinery plus a calibration path (iPinYou win-price histograms into `AuctionConfig`), not a market claim.

## Success gate for the repo

Week 4 ends green when: (a) DR CI brackets simulator ground truth on >= 90% of seeds for both CQL and linear-pacing targets; (b) CQL greedy policy beats linear and uniform pacing on held-out days within hard budget; (c) the same numbers reproduce from `python -m pacing.cli pipeline` and `make test` in CI.
