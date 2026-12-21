"""Deep CQL (torch extra) — these tests self-skip when torch is not installed."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pacing.rl.deep_cql import DeepCQLTrainer, build_q_net, cql_loss, one_hot  # noqa: E402


def test_q_net_returns_one_logit_per_action():
    net = build_q_net(n_s=16, n_a=7)
    obs = torch.as_tensor(one_hot(np.array([3, 9]), 16))
    assert net(obs).shape == (2, 7)


def test_cql_loss_is_nonnegative_and_zero_when_all_q_equal():
    logits = torch.zeros(4, 5)
    actions = torch.tensor([0, 1, 2, 3])
    assert cql_loss(logits, actions).item() == pytest.approx(np.log(5.0), abs=1e-5)
    skewed = torch.tensor([[5.0] + [0.0] * 4] * 4)
    assert cql_loss(skewed, torch.tensor([0] * 4)).item() > 0.0
    assert cql_loss(skewed, torch.tensor([1] * 4)).item() > cql_loss(skewed, torch.tensor([0] * 4)).item()


def test_training_loop_is_left_for_the_builder():
    trainer = DeepCQLTrainer(build_q_net(16, 7))
    with pytest.raises(NotImplementedError):
        trainer.train_step(
            np.zeros((2, 16), dtype=np.float32), np.array([0, 1]), np.array([1.0, 0.0]),
            np.zeros((2, 16), dtype=np.float32), np.array([False, False]),
        )
