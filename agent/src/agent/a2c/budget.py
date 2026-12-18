"""How often random play solves the test targets for each gate budget; helps pick --max-gates per input size."""

import argparse
import random

from crl_env import CircuitEnv

from agent.a2c.curriculum import load_test_targets
from agent.a2c.evaluate import append_csv
from agent.a2c.targets import split_targets
from agent.baseline import random_agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-in", type=int, required=True)
    parser.add_argument("--test-targets", help="target file; default: the validation split of all functions")
    parser.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 15, 20, 25, 30, 40, 50, 60])
    parser.add_argument("--episodes-per-target", type=int, default=20)
    parser.add_argument("--csv", default="results/random_budget.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.test_targets:
        _, entries = load_test_targets(args.test_targets)
        targets = [entry["target"] for entry in entries]
    else:
        targets = split_targets(args.n_in)[1]  # validation
    rng = random.Random(args.seed)
    rows = []
    for max_gates in args.budgets:
        solved_episodes, solved_targets = 0, 0
        for target in targets:
            env = CircuitEnv(args.n_in, [target], max_gates)
            solved_here = 0
            for _ in range(args.episodes_per_target):
                env.reset()
                random_agent.play(env, rng)
                solved_here += env.solved()
            solved_episodes += solved_here
            solved_targets += solved_here > 0
        rows.append({"n_in": args.n_in, "max_gates": max_gates, "n_targets": len(targets),
                     "episodes_per_target": args.episodes_per_target,
                     "episode_solve_rate": round(solved_episodes / (len(targets) * args.episodes_per_target), 5),
                     "targets_solved_pct": round(100 * solved_targets / len(targets), 2)})
        print(rows[-1], flush=True)
    append_csv(args.csv, rows)


if __name__ == "__main__":
    main()
