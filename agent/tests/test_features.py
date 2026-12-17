import numpy as np
from crl_env import CircuitEnv

from agent.a2c.features import N_EXTRAS, Observation, observe, truth_table_rows


def extras_of(env: CircuitEnv, observation: Observation, new_signal: int) -> list[float]:
    """The extras of the legal action that adds new_signal."""
    index = env.legal_signals().index(new_signal)
    return observation.candidates[index, -N_EXTRAS:].tolist()


def test_row_order():
    # row r = bit r: 0b0110 is XOR of 2 inputs
    assert truth_table_rows([0b0110], 4).tolist() == [[-1, 1, 1, -1]]
    assert truth_table_rows([], 4).shape == (0, 4)


def test_six_inputs_uses_top_bit():
    rows = truth_table_rows([(1 << 64) - 1, 1 << 63], 64)
    assert (rows[0] == 1).all()
    assert rows[1, 63] == 1 and (rows[1, :63] == -1).all()


def test_xor_at_reset():
    env = CircuitEnv(2, [0x6], 3)
    observation = observe(env)
    assert observation.signals.tolist() == [[-1, 1, -1, 1], [-1, -1, 1, 1]]  # x0 = 0xA, x1 = 0xC
    assert observation.missing_targets.tolist() == [[-1, 1, 1, -1]]
    assert observation.candidates.shape == (env.num_legal(), 4 + N_EXTRAS)
    assert observation.budget_used == 0.0
    assert extras_of(env, observation, 0x6) == [0.0, 1.0]  # XOR is the target
    assert extras_of(env, observation, 0x9) == [1.0, 0.0]  # XNOR is its complement
    assert extras_of(env, observation, 0x8) == [0.75, 0.25]  # AND: 1000 vs 0110 and 1001


def test_majority_after_and():
    env = CircuitEnv(3, [0xE8], 6)
    env.step_index(env.legal_signals().index(0x88))  # AND(x0, x1)
    observation = observe(env)
    assert observation.signals.shape == (4, 8)
    assert observation.budget_used == 1 / 6
    # OR(x0, x1) = 0xEE differs from 0xE8 in 2 of 8 rows, from 0x17 in 6
    assert extras_of(env, observation, 0xEE) == [0.25, 0.75]


def test_only_missing_targets():
    env = CircuitEnv(2, [0x6, 0x8], 3)
    env.step_index(env.legal_signals().index(0x8))
    observation = observe(env)
    assert np.array_equal(observation.missing_targets, truth_table_rows([0x6], 4))
    assert extras_of(env, observation, 0x6)[0] == 0.0
