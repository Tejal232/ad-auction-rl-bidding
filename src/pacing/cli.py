"""Batch pipeline entrypoint: simulate -> train tabular CQL -> offline-evaluate.

    python -m pacing.cli pipeline --days 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import Settings
from .data import LoggedData, collect_logged_data
from .mdp import N_ACTIONS, n_states
from .ope import build_pacing_trajectories, evaluate_policy, fit_tabular_reward_model
from .policies import LinearPacing, QTablePolicy, RandomPolicy, UniformPacing
from .rl.cql import TabularCQLConfig, train_tabular_cql
from .simulator import AuctionConfig, SecondPriceSimulator


def _paths(settings: Settings) -> tuple[Path, Path]:
    data = Path(settings.data_dir)
    models = Path(settings.model_dir)
    data.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    return data / "logged.npz", models / "q_table.npz"


def cmd_simulate(settings: Settings, days: int, budget: float) -> LoggedData:
    sim = SecondPriceSimulator(AuctionConfig(steps_per_day=settings.hours_per_day), seed=settings.seed)
    logs = collect_logged_data(sim, RandomPolicy(seed=settings.seed), budget=budget, n_days=days)
    log_path, _ = _paths(settings)
    logs.save_npz(log_path)
    print(f"logged {len(logs)} transitions from {days} days -> {log_path}")
    return logs


def cmd_train(settings: Settings, logs: LoggedData, epochs: int, beta: float) -> np.ndarray:
    q = train_tabular_cql(
        logs.states,
        logs.actions,
        logs.rewards,
        logs.next_states,
        logs.dones,
        n_states(),
        N_ACTIONS,
        TabularCQLConfig(epochs=epochs, cql_beta=beta),
    )
    _, model_path = _paths(settings)
    np.savez_compressed(model_path, q=q)
    print(f"trained tabular CQL Q [{q.shape}] -> {model_path}")
    return q


def cmd_ope(settings: Settings, logs: LoggedData, q: np.ndarray, budget: float, days: int) -> None:
    rhat = fit_tabular_reward_model(logs.states, logs.actions, logs.rewards)
    sim = SecondPriceSimulator(AuctionConfig(steps_per_day=settings.hours_per_day), seed=settings.seed + 1000)
    held = collect_logged_data(sim, UniformPacing(1.0), budget=budget, n_days=days)
    # The IS denominator has to be the policy that generated the reweighted buffer.
    # `logs` is a RandomPolicy dump, so ratios divided by its probabilities were
    # target/unrelated, and the ESS gate - computed from the same wrong behaviour -
    # certified the result as healthy. `logs` still trains rhat, which is correct.
    behavior = held.behavior_probs()

    targets = {
        "cql_greedy": QTablePolicy(q).probs(),
        "linear_pacing": _policy_probs(LinearPacing()),
        "uniform_pacing": _policy_probs(UniformPacing(1.0)),
    }
    for name, probs in targets.items():
        trajs = build_pacing_trajectories(held, settings.hours_per_day, probs, behavior, rhat)
        rep = evaluate_policy(trajs, clip=2.0)
        diag = rep["diagnostics"]
        truth_sim = SecondPriceSimulator(
            AuctionConfig(steps_per_day=settings.hours_per_day), seed=settings.seed + 2000
        )
        truth = np.mean([sum(e.rewards) for e in truth_sim.run_days(GridPolicy(probs, seed=1), budget, n_days=days)])
        reject = diag["ess_clipped"] < 0.2 * diag["n_episodes"]
        print(
            f"\n== {name}: simulator ground-truth net reward (value - price) {truth:.2f} "
            f"(OPE on uniform-pacing logs, ESS={diag['ess_clipped']:.0f}/{diag['n_episodes']:.0f}"
            f"{' - IS family below ESS floor, trust DM/DR only' if reject else ''}) =="
        )
        for est in ("dm", "pdis_clipped", "dr", "snis_clipped"):
            r = rep[est]
            print(f"  {est:12s} {r['point']:8.3f}  [{r['lo']:8.3f}, {r['hi']:8.3f}]")


def _policy_probs(policy) -> np.ndarray:
    """Materialize a stateless hourly policy onto the tabular [S, A] grid."""
    from .mdp import nearest_action

    probs = np.zeros((n_states(), N_ACTIONS))
    for s in range(n_states()):
        t_bin, b_bin = divmod(s, 8)
        tf = t_bin / 24.0
        bfl = (b_bin + 0.5) / 8.0
        probs[s, nearest_action(policy.multiplier(tf, bfl))] = 1.0
    return probs


class GridPolicy:
    """Wraps an [S, A] action-probability table as a simulator policy (ground truth runs)."""

    def __init__(self, probs: np.ndarray, seed: int = 0) -> None:
        self.probs = probs
        self.rng = np.random.default_rng(seed)

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        from .mdp import ACTION_MULTIPLIERS, state_index

        s = state_index(time_fraction, budget_fraction_left)
        a = int(self.rng.choice(N_ACTIONS, p=self.probs[s]))
        return ACTION_MULTIPLIERS[a]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pacing")
    parser.add_argument("cmd", choices=["simulate", "train", "ope", "pipeline"])
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--beta", type=float, default=0.02)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    budget = args.budget if args.budget is not None else settings.default_budget
    log_path, model_path = _paths(settings)

    if args.cmd in ("simulate", "pipeline"):
        logs = cmd_simulate(settings, args.days, budget)
    else:
        logs = LoggedData.load_npz(log_path)

    if args.cmd in ("train", "pipeline"):
        q = cmd_train(settings, logs, args.epochs, args.beta)
    elif args.cmd == "ope":
        with np.load(model_path) as arr:
            q = arr["q"]
    else:
        return

    if args.cmd in ("ope", "pipeline"):
        cmd_ope(settings, logs, q, budget, args.days)


if __name__ == "__main__":
    main()
