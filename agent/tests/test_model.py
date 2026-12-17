import numpy as np
import pytest
import torch
from crl_env import CircuitEnv

from agent.a2c.features import Observation, observe
from agent.a2c.model import ActorCritic


def majority_after_two_gates() -> CircuitEnv:
    env = CircuitEnv(3, [0xE8], 6)
    env.step_index(0)
    env.step_index(0)
    return env


@pytest.mark.parametrize("n_in", [2, 3, 4, 5, 6])
def test_shapes(n_in: int):
    env = CircuitEnv(n_in, [0b0110], 10)
    model = ActorCritic(rows=1 << n_in)
    action_scores, value = model(observe(env))
    assert action_scores.shape == (env.num_legal(),)
    assert value.shape == ()


@pytest.mark.parametrize("hidden_size", [16, 128])
def test_other_hidden_sizes(hidden_size: int):
    env = majority_after_two_gates()
    action_scores, value = ActorCritic(rows=8, hidden_size=hidden_size)(observe(env))
    assert action_scores.shape == (env.num_legal(),)
    assert value.shape == ()


def test_wrong_size_is_rejected():
    with pytest.raises(ValueError):
        ActorCritic(rows=16)(observe(CircuitEnv(3, [0xE8], 6)))


def test_every_parameter_gets_a_gradient():
    model = ActorCritic(rows=8)
    action_scores, value = model(observe(majority_after_two_gates()))
    (action_scores.sum() + value).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_order_of_signals_and_targets_does_not_matter():
    torch.manual_seed(0)
    model = ActorCritic(rows=8)
    observation = observe(majority_after_two_gates())
    shuffled = Observation(
        signals=observation.signals[::-1].copy(),
        missing_targets=observation.missing_targets[::-1].copy(),
        candidates=observation.candidates,
        budget_used=observation.budget_used,
    )
    scores, value = model(observation)
    shuffled_scores, shuffled_value = model(shuffled)
    assert torch.allclose(scores, shuffled_scores, atol=1e-6)
    assert torch.allclose(value, shuffled_value, atol=1e-6)


def test_candidate_scores_follow_candidate_order():
    torch.manual_seed(0)
    model = ActorCritic(rows=8)
    observation = observe(majority_after_two_gates())
    permutation = np.random.default_rng(0).permutation(observation.candidates.shape[0])
    permuted = Observation(observation.signals, observation.missing_targets,
                           observation.candidates[permutation].copy(), observation.budget_used)
    scores, _ = model(observation)
    permuted_scores, _ = model(permuted)
    assert torch.allclose(scores[permutation], permuted_scores, atol=1e-6)
