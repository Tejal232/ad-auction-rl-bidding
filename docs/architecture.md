# Architecture — Offline RL Budget Pacing

## Design goals

1. **Offline-only**: every decision path is computable from logged auction data; nothing in the training or evaluation loop requires live market interaction.
2. **Budget feasibility is a property of the system, not of the model**: the API layer hard-pauses delivery at `spent >= budget` before any policy is consulted. A misbehaving Q-table cannot spend money it does not have.
3. **Testable numerics**: the simulator, MDP, tabular CQL and all OPE estimators are NumPy and run in CI without PyTorch. The torch deep-CQL module is the upgrade path, not the correctness anchor.

## Component map

| Component | Module (src/pacing) | Kind | Notes |
|---|---|---|---|
| Auction market | `simulator.py` | Local, batch | Second-price (Vickrey) simulator; seeded; NOT the real market |
| MDP definition | `mdp.py` | Library | (time, budget) state bins, multiplier grid, reward, horizon |
| Log ETL / buffer | `data.py` | Local, batch | transitions (s,a,r,s',done), behavior-policy estimation, CSV/npz |
| Value labels | `labels.py` | Local, batch | delayed-conversion attribution within a window |
| Baselines | `policies.py` | Library + batch | uniform pacing, linear pacing, Lagrangian dual |
| Tabular CQL | `rl/cql.py` | Local, batch | conservative gradient + fitted-Q iteration |
| Deep CQL | `rl/deep_cql.py` | Local GPU/CPU (torch extra) | contextual-state variant; optimizer loop is builder work |
| OPE | `ope.py` | Local, batch | DM / SNIS / clipped SNIS / PDIS / DR + bootstrap CIs |
| Bid service | `api.py` | Docker service, serving | FastAPI, per-campaign dual state or loaded Q-table |
| Pipeline | `cli.py` | Docker batch | simulate -> train -> offline-evaluate |

## Bid-time data flow

```mermaid
sequenceDiagram
    participant SSP as Exchange/SSP request
    participant API as Pacing API (FastAPI)
    participant Guard as Budget guard
    participant Pol as Policy (Q-table or dual)
    SSP->>API: impression (campaign, value_pred, spent, budget, hour)
    API->>Guard: spent >= budget ?
    alt exhausted
        Guard-->>API: pause -> bid 0
    else feasible
        Guard->>Pol: multiplier(time_fraction, budget_fraction_left)
        Pol-->>API: m
        API->>API: bid = m * value_pred
    end
    API-->>SSP: bid
    API->>API: log (state, action, bid) to ring buffer
```

## Training data flow (nightly batch)

```mermaid
flowchart LR
    L[raw auction logs\nclicks + win prices] --> A[labels.py\nconversion attribution]
    A --> D[data.py\ntransition buffer + behavior probs]
    D --> C[rl.cql\ntabular CQL]
    D --> E[rl.deep_cql\ncontextual CQL, torch]
    L2[iPinYou logs] --> K[calibration\nwin-price quantiles]
    K --> S[simulator.py]
    D --> O[ope.py\nDR + bootstrap CI]
    C --> O
    E --> O
    O -->|passes gates| R[(models/q_table.npz)]
    R --> API[api.py service]
    O -->|fails gate| X[keep linear pacing]
```

Key interfaces:

- **Buffer**: `LoggedData(states, actions, rewards, next_states, dones)`; episode == one advertiser-day, done only at the horizon, so trajectory-level IS weights are well defined.
- **Policy contract**: `multiplier(time_fraction, budget_fraction_left) -> float`; the simulator owns budget clamping, so policies are stateless-per-hour.
- **Model artifact**: `models/q_table.npz` with array `q` of shape `[192, 7]`; the API hot-loads it if present, else serves the fitted Lagrangian dual.

## Scaling and placement

Single container per serving region. The bid path is O(grid) numpy indexing: ~10k req/s on 2 vCPU is comfortably within reach for a portfolio demo; a real DSP sharded campaign state (budget counters, dual variables) per campaign, which this design mirrors with per-campaign dicts. Training is a batch job over 30–120 simulated days (seconds on CPU). If any cloud piece is enabled in Week 5, it is S3 for log/model artifacts plus at most one small instance; nothing here needs GPU, and the $20/mo alarm and service allowlist from `.env.example` apply.

## Failure containment

- API returns `paused` in every response; monitoring alerts if `paused` appears while `spent < budget` (policy bug) or if utilization < 80% for 3 consecutive days (over-conservative CQL).
- OPE gate: a new Q-table is promoted only if `V_DR(new) > V_DR(linear)` and the lower CI bound of the difference is above the documented margin (docs/evaluation-plan.md).
- Rollback = delete `q_table.npz`; the service falls back to the dual controller, then to linear pacing.
