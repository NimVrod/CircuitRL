"""Compares a trained A2C model with random search and Karnaugh on the held-out test targets."""

import argparse
import random
import time
from dataclasses import dataclass

import torch
from crl_env import CircuitEnv

from agent.a2c.model import ActorCritic
from agent.a2c.targets import split_targets
from agent.a2c.train import play_episode
from agent.baseline import karnaugh, random_agent


@dataclass
class Result:
    solved: bool
    gates: int  # of the best solution found; 0 if not solved
    seconds: float


def run_karnaugh(env: CircuitEnv) -> Result:
    start_time = time.perf_counter()
    env.reset()
    karnaugh.play(env)
    return Result(env.solved(), len(env.netlist()) if env.solved() else 0, time.perf_counter() - start_time)


def run_a2c(env: CircuitEnv, model: ActorCritic, greedy: bool, episodes: int) -> Result:
    """Best of several episodes (sampled), or one greedy episode."""
    start_time = time.perf_counter()
    solved_gates = []
    with torch.no_grad():
        for _ in range(1 if greedy else episodes):
            episode = play_episode(env, model, greedy=greedy)
            if episode.solved:
                solved_gates.append(episode.gates)
    return Result(bool(solved_gates), min(solved_gates, default=0), time.perf_counter() - start_time)


def run_random_search(env: CircuitEnv, seconds: float, rng: random.Random) -> Result:
    """Random episodes for the given time; keeps the shortest solution."""
    start_time = time.perf_counter()
    best_gates = 0
    while time.perf_counter() - start_time < seconds:
        env.reset()
        random_agent.play(env, rng)
        if env.solved() and (best_gates == 0 or len(env.netlist()) < best_gates):
            best_gates = len(env.netlist())
    return Result(best_gates > 0, best_gates, time.perf_counter() - start_time)


def summary_row(name: str, results: list[Result], karnaugh_results: list[Result]) -> str:
    solve_rate = sum(result.solved for result in results) / len(results)
    differences = [result.gates - karnaugh_result.gates for result, karnaugh_result in zip(results, karnaugh_results)
                   if result.solved and karnaugh_result.solved]
    mean_difference = sum(differences) / len(differences) if differences else float("nan")
    milliseconds = 1000 * sum(result.seconds for result in results) / len(results)
    return f"| {name} | {solve_rate:.0%} | {mean_difference:+.2f} | {milliseconds:.1f} |"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="results/a2c_n3.pt")
    parser.add_argument("--sampled-episodes", type=int, default=16, help="episodes per target for sampled A2C")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.model)
    n_in, max_gates = checkpoint["n_in"], checkpoint["max_gates"]
    model = ActorCritic(rows=1 << n_in, hidden_size=checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    test_targets = split_targets(n_in)[1]
    rng = random.Random(args.seed)

    results: dict[str, list[Result]] = {"Karnaugh": [], "A2C greedy": [], "A2C sampled": [], "random search": []}
    print("| target | Karnaugh | A2C greedy | A2C sampled | random search |")
    print("|---|---|---|---|---|")
    for target in test_targets:
        env = CircuitEnv(n_in, [target], max_gates)
        results["Karnaugh"].append(run_karnaugh(env))
        results["A2C greedy"].append(run_a2c(env, model, greedy=True, episodes=1))
        results["A2C sampled"].append(run_a2c(env, model, greedy=False, episodes=args.sampled_episodes))
        # random search gets as much time as sampled A2C used on this target
        results["random search"].append(run_random_search(env, results["A2C sampled"][-1].seconds, rng))
        cells = [str(method_results[-1].gates) if method_results[-1].solved else "–"
                 for method_results in results.values()]
        print(f"| {target:#04x} | " + " | ".join(cells) + " |")

    print(f"\n{len(test_targets)} test targets, {n_in} inputs, at most {max_gates} gates; "
          f"gates difference = method - Karnaugh, on targets both solved\n")
    print("| method | solved | gates vs Karnaugh | ms per target |")
    print("|---|---|---|---|")
    for name, method_results in results.items():
        print(summary_row(name, method_results, results["Karnaugh"]))


if __name__ == "__main__":
    main()
