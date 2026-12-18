"""Compares a trained A2C model with random search and Karnaugh on the held-out test targets."""

import argparse
import csv
import os
import random
import time
from dataclasses import dataclass

import torch
from crl_env import CircuitEnv

from agent.a2c.curriculum import load_test_targets
from agent.a2c.model import ActorCritic
from agent.a2c.targets import split_targets
from agent.a2c.train import model_from_checkpoint, play_episode
from agent.baseline import karnaugh, random_agent


@dataclass
class Result:
    solved: bool
    gates: int  # of the best solution found; 0 if not solved
    seconds: float


def live_steps(env: CircuitEnv) -> set[int]:
    """Positions in the netlist of the gates some built target depends on; the others can be removed."""
    signals, netlist = env.signals(), env.netlist()
    needed = {signals.index(target) for target in env.targets if target in signals}
    live = set()
    for step in range(len(netlist) - 1, -1, -1):
        if env.n_in + step in needed:
            live.add(step)
            needed |= {netlist[step][1], netlist[step][2]}
    return live


def circuit_gates(env: CircuitEnv, prune: bool = False) -> int:
    """Gates of the built circuit; with prune, without the gates no target depends on."""
    return len(live_steps(env)) if prune else len(env.netlist())


def run_karnaugh(env: CircuitEnv) -> Result:
    start_time = time.perf_counter()
    env.reset()
    karnaugh.play(env)
    return Result(env.solved(), len(env.netlist()) if env.solved() else 0, time.perf_counter() - start_time)


def run_a2c(env: CircuitEnv, model: ActorCritic, greedy: bool, episodes: int, prune: bool = False) -> Result:
    """Best of several episodes (sampled), or one greedy episode."""
    start_time = time.perf_counter()
    solved_gates = []
    with torch.no_grad():
        for _ in range(1 if greedy else episodes):
            episode = play_episode(env, model, greedy=greedy)
            if episode.solved:
                solved_gates.append(circuit_gates(env, prune))
    return Result(bool(solved_gates), min(solved_gates, default=0), time.perf_counter() - start_time)


def run_random_search(env: CircuitEnv, seconds: float, rng: random.Random, prune: bool = False) -> Result:
    """Random episodes for the given time; keeps the shortest solution."""
    start_time = time.perf_counter()
    best_gates = 0
    while time.perf_counter() - start_time < seconds:
        env.reset()
        random_agent.play(env, rng)
        if env.solved() and (best_gates == 0 or circuit_gates(env, prune) < best_gates):
            best_gates = circuit_gates(env, prune)
    return Result(best_gates > 0, best_gates, time.perf_counter() - start_time)


@dataclass
class Summary:
    method: str
    solved_pct: float
    gates_vs_karnaugh: float  # mean (method gates - Karnaugh gates) on targets both solved; nan if none
    ms_per_target: float


def summarize(name: str, results: list[Result], karnaugh_results: list[Result]) -> Summary:
    solve_rate = sum(result.solved for result in results) / len(results)
    differences = [result.gates - karnaugh_result.gates for result, karnaugh_result in zip(results, karnaugh_results)
                   if result.solved and karnaugh_result.solved]
    mean_difference = sum(differences) / len(differences) if differences else float("nan")
    milliseconds = 1000 * sum(result.seconds for result in results) / len(results)
    return Summary(name, 100 * solve_rate, mean_difference, milliseconds)


def evaluate(model: ActorCritic, n_in: int, max_gates: int, targets: list[int], sampled_episodes: int,
             karnaugh_max_gates: int, rng: random.Random, print_targets: bool = False,
             prune: bool = False) -> dict[str, list[Result]]:
    """Runs every method on every target. Karnaugh gets its own large budget so it always finishes (the metric is
    the gate count); random search gets as much time per target as sampled A2C used. With prune, A2C and random
    search circuits are counted without the gates the target does not depend on."""
    results: dict[str, list[Result]] = {"Karnaugh": [], "A2C greedy": [], "A2C sampled": [], "random search": []}
    if print_targets:
        print("| target | Karnaugh | A2C greedy | A2C sampled | random search |")
        print("|---|---|---|---|---|")
    for target in targets:
        env = CircuitEnv(n_in, [target], max_gates)
        results["Karnaugh"].append(run_karnaugh(CircuitEnv(n_in, [target], karnaugh_max_gates)))
        results["A2C greedy"].append(run_a2c(env, model, greedy=True, episodes=1, prune=prune))
        results["A2C sampled"].append(run_a2c(env, model, greedy=False, episodes=sampled_episodes, prune=prune))
        results["random search"].append(run_random_search(env, results["A2C sampled"][-1].seconds, rng, prune))
        if print_targets:
            cells = [str(method_results[-1].gates) if method_results[-1].solved else "–"
                     for method_results in results.values()]
            print(f"| {target:#x} | " + " | ".join(cells) + " |", flush=True)
    return results


def append_csv(path: str, rows: list[dict]) -> None:
    """Appends rows, writing the header if the file is new."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="results/a2c_n3.pt")
    parser.add_argument("--test-targets", help="test set file; default: the held-out split of all functions")
    parser.add_argument("--max-test-targets", type=int, help="use only the first N test targets")
    parser.add_argument("--sampled-episodes", type=int, default=16, help="episodes per target for sampled A2C")
    parser.add_argument("--karnaugh-max-gates", type=int, default=200, help="gate budget of the Karnaugh baseline")
    parser.add_argument("--per-target-csv", help="write every method's result per target to this CSV")
    parser.add_argument("--summary-csv", help="append the summary rows to this CSV")
    parser.add_argument("--run-name", default="", help="run name written to the summary CSV")
    parser.add_argument("--quiet", action="store_true", help="don't print the per-target table")
    parser.add_argument("--prune", action="store_true",
                        help="count circuits without the gates the target does not depend on (A2C, random search)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.model, weights_only=False)
    n_in, max_gates = checkpoint["n_in"], checkpoint["max_gates"]
    model = model_from_checkpoint(checkpoint)
    if args.test_targets:
        test_n_in, entries = load_test_targets(args.test_targets)
        assert test_n_in == n_in, f"test targets are for {test_n_in} inputs, the model for {n_in}"
        targets, kinds = [entry["target"] for entry in entries], [entry["kind"] for entry in entries]
    else:
        targets = split_targets(n_in)[1]
        kinds = ["heldout"] * len(targets)
    targets, kinds = targets[:args.max_test_targets], kinds[:args.max_test_targets]
    rng = random.Random(args.seed)

    results = evaluate(model, n_in, max_gates, targets, args.sampled_episodes, args.karnaugh_max_gates, rng,
                       print_targets=not args.quiet, prune=args.prune)
    summaries = [summarize(name, method_results, results["Karnaugh"]) for name, method_results in results.items()]
    update_number = checkpoint.get("update", "")

    print(f"\n{len(targets)} test targets, {n_in} inputs, at most {max_gates} gates (Karnaugh: "
          f"{args.karnaugh_max_gates}), update {update_number}; gates difference = method - Karnaugh, on targets "
          f"both solved\n")
    print("| method | solved | gates vs Karnaugh | ms per target |")
    print("|---|---|---|---|")
    for summary in summaries:
        print(f"| {summary.method} | {summary.solved_pct:.0f}% | {summary.gates_vs_karnaugh:+.2f} | "
              f"{summary.ms_per_target:.1f} |")

    if args.summary_csv:
        append_csv(args.summary_csv, [
            {"run": args.run_name, "n_in": n_in, "update": update_number, "method": summary.method,
             "n_targets": len(targets), "solved_pct": round(summary.solved_pct, 2),
             "gates_vs_karnaugh": round(summary.gates_vs_karnaugh, 3), "ms_per_target": round(summary.ms_per_target, 2)}
            for summary in summaries])
    if args.per_target_csv:
        rows = [{"target": hex(target), "kind": kind, "method": name, "solved": int(method_results[index].solved),
                 "gates": method_results[index].gates, "ms": round(1000 * method_results[index].seconds, 2)}
                for name, method_results in results.items()
                for index, (target, kind) in enumerate(zip(targets, kinds))]
        if os.path.exists(args.per_target_csv):
            os.remove(args.per_target_csv)
        append_csv(args.per_target_csv, rows)


if __name__ == "__main__":
    main()
