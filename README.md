# Ad Auction RL — Offline Budget Pacing for Second-Price Auctions

One-line pitch: learn how an advertiser should shade bids hour by hour to maximize attributed value under a hard daily budget, purely from logged auctions, and prove the policy is better with doubly-robust off-policy evaluation that ships confidence intervals — not point estimates.

## Problem statement, target user, business impact

Programmatic buyers (DSP campaign managers, marketing-science teams) set a daily budget and let a pacing controller decide which auctions to enter. Two failure modes cost real money every day: front-loaded pacing exhausts the budget by noon and forfeits the evening conversion peak; over-conservative throttling leaves 5–15% of budget unspent. Industry default controllers are proportional/linear pacing — feasible but value-blind. The opportunity is to learn the pacing policy itself from the bidder's own auction logs: every impression already records bid, win/loss, second price and (delayed) conversion. No online exploration is acceptable here — exploration on production money is exactly what offline RL must never need. Business impact framing used throughout: value-per-dollar at constant budget, and utilization at constant value.

## Why this is L4-level

Three things separate this from a tutorial RL repo. First, the *problem is constrained*: a hard budget makes this an MDP with an absorbing feasibility condition and invites a principled primal (conservative value estimation) vs dual (Lagrangian shadow price) comparison rather than a single algorithm. Second, and harder, the *evaluation is the research*: offline policy evaluation over a 24-step horizon with a 7-action grid has exploding importance weights; this project treats OPE with calibrated confidence intervals as the deliverable, with simulator ground truth used to validate the estimators before any logged-data conclusion is drawn. Third, *honesty of evidence*: a self-built auction simulator is labeled as a simulator, with an explicit list of where it misleads, and real datasets are used for what they can actually support (calibration, feature schema) rather than pretending to contain auction feedback they lack.

## Datasets

- **iPinYou Global RTB dataset** (Liao et al., SIGIR 2014; arXiv:1407.7073) — bid requests, bids, win notices, clicks and conversions with CPM prices: https://contest.ipinyou.com/ (mirror: https://opendatalab.com/OpenDataLab/iPinYou/download). Use: calibrate the simulator's market win-price quantiles and daily traffic curve; sanity-check value-noise structure. Caveats: 2013-era, second-price, small per-campaign logs, RMB CPM units.
- **Criteo Display Advertising Challenge / 1TB click logs** — https://www.kaggle.com/c/criteo-display-ad-challenge and https://ailab.criteo.com/download-criteo-1tb-click-logs-dataset/. Use: realistic high-cardinality feature schema and CTR label noise for the value model. Caveat: contains *no auction prices*, so it cannot train or evaluate a bidding policy alone — stated plainly rather than hand-waved.
- **Criteo Attribution Modeling for Bidding** — listed at https://ailab.criteo.com/ressources/: pre-click features with post-click attribution labels; feeds the labeling plan below.
- **Simulator-generated auction logs (primary training substrate)** — `pacing.simulator` produces full-feedback days (bid, win, price, value) so CQL and OPE are testable end-to-end with known ground truth. Clearly separated from real-data calibration in all outputs.
- KDD Cup 2012 Track 2 (Tencent auction logs) is a candidate addition; its hosting availability was not confirmed at authoring time, so it is excluded from the plan.

## Labeling plan

Raw logs give clicks/conversions at user level; rewards must live at impression level. `pacing.labels.attribute_conversion_values` implements: conversion credited to the last won impression within a `window` of steps before the conversion; "first"-click and unattributed counts returned (`n_unattributed_conversions`) so label noise is a measured quantity, not a silent loss. Step reward = attributed value − second price for won impressions, 0 for losses. The value estimate `value_pred` the bidder sees is deliberately noisy relative to true attributed value (`value_pred_noise`), reproducing winner's-curse pressure. Leakage control: features and bids are time-of-auction only; attribution labels arrive later and never enter the bid path.

## System architecture

```mermaid
flowchart TB
    subgraph Offline training (nightly batch)
        RAW[auction logs\nbid, win, price] --> LAB[pacing.labels\nconversion attribution]
        IPX[iPinYou win prices] --> CAL[market calibration\nprice quantiles]
        CAL --> SIM[pacing.simulator\n2nd-price market - SIMULATOR]
        LAB --> BUF[pacing.data\nLoggedData + behavior probs]
        SIM --> BUF
        BUF --> CQL[pacing.rl.cql\ntabular CQL]
        BUF --> LAG[pacing.policies\nLagrangian dual ascent]
        BUF --> OPE[pacing.ope\nDM / SNIS / PDIS / DR\nbootstrap CIs]
        CQL --> OPE
        LAG --> OPE
        OPE -->|promotion gate| ART[(models/q_table.npz)]
        OPE -->|reject| KEEP[keep linear pacing]
    end
    subgraph Serving (bid time, <5ms)
        REQ[impression + campaign state] --> GUARD{budget exhausted?}
        GUARD -->|yes| PAUSE[bid 0 / pause delivery]
        GUARD -->|no| POLICY[Q-table argmax\nfallback: dual]
        POLICY --> BID[bid = multiplier x value_pred]
        BID --> LOGG[decision log -> RAW]
    end
    ART --> POLICY
```

Budget enforcement lives in the guard, not the model; the policy only shades. Full detail: `docs/architecture.md`.

## Tech stack

Python 3.11, NumPy (CI-testable core: simulator, MDP, tabular CQL, all OPE), pandas (log ETL, attribution), scikit-learn (value-model helpers), PyTorch (optional `[train]` extra: deep contextual CQL; tests self-skip without it), FastAPI + uvicorn (bid service), Docker Compose (`api` + one-shot `batch` pipeline), pytest + ruff + Makefile (no coverage in pytest addopts; `make coverage`), GitHub Actions (NumPy core verified on every push). AWS: off by default; if enabled in Week 5, S3 for logs/models plus at most one small instance under a named $20/month billing alarm, per the credit-model free tier.

## Models, baselines, and rationale for each

- **Uniform pacing** (constant multiplier): the no-controller straw man; shows front-loading and budget exhaustion on the simulator by design.
- **Linear pacing** (proportional controller, cumulative spend tracks uniform target): the industry baseline every method must beat; strong on feasibility, blind to value.
- **Random behavior policy**: log generator; gives known pi_b so IS weights are exactly checkable.
- **Tabular CQL** (`rl/cql.py`): discrete-action conservative Q-learning (Kumar et al., NeurIPS 2020, arXiv:2006.04779) — TD update on data actions plus the logsumexp-minus-data-action penalty, whose gradient moves Q mass onto supported actions. Chosen because conservatism is *testable* (CI suite asserts the penalty direction, the Bellman fixed point, and a measured optimism gap vs vanilla bootstrap).
- **Deep CQL** (`rl/deep_cql.py`): same loss on an MLP for contextual states; torch is an extra, the training loop is deliberately left as builder work on top of validated numerics.
- **Lagrangian dual pacing** (`policies.LagrangianPacing` + `fit_lagrangian_dual`): constrained-MDP alternative — bid value/(1+lambda), lambda by projected subgradient on spend-vs-plan error. Interpretable (shadow price of budget) and the honest comparison point for "why CQL".

## Evaluation metrics, error analysis, success targets

Primary metrics: value-per-dollar, budget utilization, pace error, overrun (must be exactly 0). Policy quality on *logged* days comes from `pacing.ope.evaluate_policy`: DM, SNIS, clipped SNIS, per-decision IS, and doubly-robust, each with an episode-level bootstrap 95% CI, plus effective-sample-size diagnostics. The validation loop that makes the CIs mean something: run each estimator against 5,000-day simulator ground truth and require coverage on ≥90% of seeds before trusting it (full protocol and slices in `docs/evaluation-plan.md`). Targets: DR CI lower bound shows ≥ +8% value-per-dollar vs linear pacing on tight-budget days; utilization ≥ 97%; zero overruns across all held-out days; estimator disagreement cases routed into documented error-analysis buckets.

## Deployment design (latency, cost, scaling, monitoring)

Serving is one FastAPI container: bid path = table lookup + guard, target p50 < 2 ms / p95 < 5 ms, single process holds 10k req/s on 2 vCPU; campaign state (budget counters, duals) is per-campaign dict — trivially shardable by campaign id at real scale. Training/evaluation is a batch container (`docker compose --profile batch run batch`), seconds per run. Cost: $0 local; optional cloud limited per the stack section. Monitoring: request rate, pause rate, budget utilization, pace error, and — the offline-RL-specific ones — promotion-gate status (DR point ± CI vs incumbent), residual mean from OPE diagnostics as a reward-model drift signal, and a weekly re-fit job whose DR estimates must stay inside the previous week's interval or the policy pins to linear pacing automatically.

## Risks, failure modes, mitigations

- **OPE variance explodes over horizon** (7^24 raw IS weights): mitigated by per-step clipping, per-decision weighting, ESS reporting on every estimate, and refusing to publish uncalibrated CIs.
- **Simulator ≠ market** (static competitors, independent values, no auction failures): mitigated by iPinYou-calibrated price histograms, ground truth used only to validate estimators, and value lifts explicitly read as headroom bounds, never market claims.
- **Winner's curse on noisy value estimates** (CQL policy exploits estimation error): mitigated by the conservative penalty, value-noise in the environment, and error analysis sliced by value-estimate error.
- **Zero-coverage state-actions** (log support gaps): behavior estimator keeps a small prior; off-support ratios raise rather than silently clip to garbage.
- **Money safety**: budget guard at API level, `paused`/overrun canary metrics, promotion gate + automatic rollback path.
- **Torch absent in CI**: core is NumPy-complete; deep-CQL tests skip by design, so "green CI" never lies about untested code.

## Week-by-week plan (1-5)

- **Week 1** — Simulator, MDP, baselines: finish AuctionConfig calibration knobs, prove uniform/linear pacing gap, log ETL shape (`data.py`), CI stays green.
- **Week 2** — Real-data grounding: iPinYou win-price histograms into `price_quantiles` calibration, Criteo feature schema, attribution pipeline (`labels.py`) on a sample, unattributed-label noise report.
- **Week 3** — Offline RL: tabular CQL sweeps on beta grid, Lagrangian dual fit, deep CQL training loop on torch extra; conservatism ablation curves.
- **Week 4** — OPE (the hard week): ground-truth coverage protocol, DR/PDIS disagreement analysis, per-slice error report, promotion gate wired into `cli.py`.
- **Week 5** — Ship and tell it: FastAPI metrics endpoint polish, compose one-command demo, README numbers from real runs, optional S3 checkpoint, blog-shaped results summary.

## Repository layout

```
ad-auction-rl-bidding/
├── README.md                  # this file
├── docs/
│   ├── architecture.md        # component map, data flows, containment design
│   └── evaluation-plan.md     # OPE protocol, targets, error analysis
├── src/pacing/
│   ├── config.py              # env-driven Settings
│   ├── mdp.py                 # pacing MDP: states, actions, reward, horizon
│   ├── simulator.py           # second-price market (SIMULATOR, documented limits)
│   ├── data.py                # logged-data buffer, behavior estimation, CSV/npz
│   ├── labels.py              # conversion -> impression value attribution
│   ├── policies.py            # uniform/linear/random/Lagrangian/Q-table policies
│   ├── metrics.py             # utilization, pace error, overrun canary
│   ├── ope.py                 # DM/SNIS/PDIS/DR + bootstrap CIs + diagnostics
│   ├── api.py                 # FastAPI bid service with budget guard
│   ├── cli.py                 # simulate -> train -> ope pipeline
│   └── rl/
│       ├── cql.py             # tabular CQL (NumPy, CI-tested)
│       └── deep_cql.py        # torch CQL skeleton (optional extra)
├── tests/                     # 58 behavior-named tests; torch suite self-skips
├── data/                      # generated logs (gitignored)
├── Dockerfile / docker-compose.yml / Makefile
├── pyproject.toml / requirements.txt / .env.example
└── .github/workflows/ci.yml   # lint + pytest on Python 3.11
```

## Resume bullets (targets)

- Built an offline-RL budget pacer for second-price ad auctions from logged data only — tabular CQL with a conservative-value objective plus a Lagrangian dual baseline — targeting +8% attributed value-per-dollar over linear pacing at ≥97% budget utilization and zero overruns, validated by doubly-robust off-policy evaluation with 95% bootstrap confidence intervals calibrated against simulator ground truth.
- Shipped a fully local Docker stack (FastAPI bid service at p95 < 5 ms with model-free budget guard, nightly train-and-evaluate batch, GitHub Actions CI) whose 58-test suite pins auction clearing, MDP semantics, conservatism direction, and OPE estimator math — including CI coverage ≥ 90% across estimator seeds — so policy promotion is gated on statistical evidence, not Q-table self-grading.

## Stretch goals

- Contextual deep CQL: per-impression features (Criteo-style schema) instead of (time, budget) bins.
- Bid-shading extension for first-price exchanges via win-rate curves.
- Multi-advertiser simulator mode with competing paced agents — check whether learned policies inflate prices (game feedback the single-agent market cannot show).
- Streaming OPE monitor: rolling DR estimates with live CI bands as a drift canary in serving.
- Constrained CQL hybrid: conservative bootstrapping *and* learned lambda, ablating each half.
- Compare against a published auto-bidding benchmark (e.g., AuctionNet-style settings) if its release can be verified and run within the same $0 budget.
