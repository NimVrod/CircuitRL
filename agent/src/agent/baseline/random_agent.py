"""Random baseline: picks a uniformly random legal action at every step."""

import random

from crl_env import CircuitEnv


def play(env: CircuitEnv, rng: random.Random) -> None:
    """Plays one episode from a reset env."""
    while not env.done and (n := env.num_legal()) > 0:
        env.step_index(rng.randrange(n))

