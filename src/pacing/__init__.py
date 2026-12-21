"""Offline RL for ad-auction budget pacing.

Modules:
    simulator  - controlled second-price auction market (NOT the real market)
    mdp        - finite-horizon pacing MDP under a hard budget
    data       - logged-auction dataset construction and serialization
    labels     - value attribution (conversion -> winning impression)
    policies   - baselines (uniform, linear) and learned policy wrappers
    metrics    - pacing/budget quality metrics
    ope        - offline policy evaluation with confidence intervals
    rl         - tabular CQL (NumPy) and deep CQL (torch, optional)
    api        - FastAPI bid-decision service
"""

__version__ = "0.1.0"
