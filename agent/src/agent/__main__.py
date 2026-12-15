"""Runs agents on a CircuitRL task and prints their results.

    uv run python -m agent random karnaugh --n-in 3 --targets 0x96 0xE8 --max-gates 20
"""

import argparse
import random
from collections.abc import Callable

from crl_env import CircuitEnv, Gate

from agent.baseline import karnaugh, random_agent

Agent = Callable[[CircuitEnv, random.Random], None]
"""Plays one episode on a freshly reset env; deterministic agents ignore the rng."""

AGENTS: dict[str, Agent] = {
    "random": random_agent.play,
    "karnaugh": lambda env, rng: karnaugh.play(env),
}


def evaluate(env: CircuitEnv, agent: Agent, episodes: int, seed: int) -> str:
    rng = random.Random(seed)
    solved_gates: list[int] = []
    total_return = 0.0
    best: list[tuple[Gate, int, int]] | None = None
    for _ in range(episodes):
        env.reset()
        agent(env, rng)
        gates = len(env.netlist())
        total_return += env.solve_bonus * env.solved() - env.gate_cost * gates
        if env.solved():
            solved_gates.append(gates)
            if best is None or gates < len(best):
                best = env.netlist()

    lines = [
        f"solve rate:  {len(solved_gates) / episodes:.3%}",
        f"mean return: {total_return / episodes:.4f}",
    ]
    if solved_gates:
        lines.append(f"gates when solved: mean {sum(solved_gates) / len(solved_gates):.2f}, min {min(solved_gates)}")
        lines.append(f"best netlist: {best}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("agents", nargs="+", choices=AGENTS)
    p.add_argument("--n-in", type=int, default=2)
    p.add_argument("--targets", type=lambda s: int(s, 0), nargs="+", default=[0b0110],
                   help="target truth tables, e.g. 0b0110 (XOR on 2 inputs)")
    p.add_argument("--max-gates", type=int, default=6)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = CircuitEnv(n_in=args.n_in, targets=args.targets, max_gates=args.max_gates)
    print(f"task: n_in={env.n_in} targets={[hex(t) for t in env.targets]} max_gates={env.max_gates}, "
          f"{args.episodes} episodes\n")
    for name in args.agents:
        print(f"== {name}")
        print(evaluate(env, AGENTS[name], args.episodes, args.seed))
        print()


if __name__ == "__main__":
    main()
