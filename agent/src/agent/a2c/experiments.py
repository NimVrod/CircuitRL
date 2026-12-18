"""Queue of short 3-input experiments: each changes one option of the baseline run. Several workers can run in
parallel: a run is claimed by creating its directory's claim file, and a finished run has a row in experiments.csv.
Every run is resumable (it is trained with --resume)."""

import argparse
import csv
import os
import random
import subprocess
import sys
import time

import torch

from agent.a2c.curriculum import load_test_targets
from agent.a2c.evaluate import append_csv, evaluate, summarize
from agent.a2c.targets import split_targets
from agent.a2c.train import model_from_checkpoint

BASELINE_UPDATES = 3000
FULL_SOLVE_RATE = 0.99  # "solves everything": sampled solve rate over one log window (25 updates = 400 episodes)
LOG_EVERY = 25

# (experiment, variant, extra train options, seeds), in priority order
QUEUE: list[tuple[str, str, list[str], list[int]]] = [
    ("baseline", "default", [], [0, 1]),
    ("E1", "gate_cost=0.02", ["--gate-cost", "0.02"], [0, 1]),
    ("E1", "gate_cost=0.1", ["--gate-cost", "0.1"], [0, 1]),
    ("E2", "hidden=32", ["--hidden-size", "32"], [0, 1]),
    ("E2", "hidden=128", ["--hidden-size", "128"], [0, 1]),
    ("E2", "hidden=256", ["--hidden-size", "256"], [0, 1]),
    ("E3", "encoder=3", ["--encoder-layers", "3"], [0, 1]),
    ("E3", "encoder=4", ["--encoder-layers", "4"], [0, 1]),
    ("E3", "head=2", ["--head-layers", "2"], [0, 1]),
    ("E3", "encoder=3+head=2", ["--encoder-layers", "3", "--head-layers", "2"], [0, 1]),
    ("E4", "gae0.95", ["--advantage", "gae", "--gae-lambda", "0.95"], [0, 1]),
    ("E4", "gae0.95+shaping", ["--advantage", "gae", "--gae-lambda", "0.95", "--shaping"], [0, 1]),
    ("E5", "partial=0.1", ["--partial-credit", "0.1"], [0, 1]),
    ("E5", "partial=0.3", ["--partial-credit", "0.3"], [0, 1]),
    ("E6", "no_extras", ["--no-distance-extras"], [0, 1]),
    ("E7", "entropy=0.003", ["--entropy-coef", "0.003"], [0, 1, 2]),
    ("E7", "entropy=0.03", ["--entropy-coef", "0.03"], [0, 1, 2]),
    ("baseline", "default", [], [2]),
    ("E8", "episodes=8", ["--episodes-per-update", "8"], [0, 1]),
    ("E8", "episodes=32", ["--episodes-per-update", "32"], [0, 1]),
    ("E8", "lr=3e-4", ["--learning-rate", "3e-4"], [0, 1]),
    ("E8", "lr=3e-3", ["--learning-rate", "3e-3"], [0, 1]),
    ("E9", "max_gates=10", ["--max-gates", "10"], [0, 1]),
    ("E9", "max_gates=25", ["--max-gates", "25"], [0, 1]),
]

# 4 inputs with the curriculum: the most promising 3-input variants again, with their own baseline (two seeds each,
# FOUR_INPUT_UPDATES updates, evaluated on the first FOUR_INPUT_TEST_TARGETS targets of the 4-input test set)
FOUR_INPUT_OPTIONS = ["--max-gates", "25", "--curriculum", "--curriculum-max-k", "12",
                      "--held-out", "results/validation_targets_n4.json", "results/test_targets_n4.json"]
FOUR_INPUT_UPDATES = 8000
FOUR_INPUT_TEST_TARGETS = 100
QUEUE_FOUR_INPUTS: list[tuple[str, str, list[str], list[int]]] = [
    ("E10", "n4_default", [], [0, 1]),
    ("E10", "n4_gae0.95+shaping", ["--advantage", "gae", "--gae-lambda", "0.95", "--shaping"], [0, 1]),
    ("E10", "n4_hidden=128", ["--hidden-size", "128"], [0, 1]),
    ("E10", "n4_entropy=0.03", ["--entropy-coef", "0.03"], [0, 1]),
]

# 3 inputs, longer: the best settings together against the baseline, COMBINED_UPDATES updates, 3 seeds each
COMBINED_UPDATES = 10000
QUEUE_COMBINED: list[tuple[str, str, list[str], list[int]]] = [
    ("E11", "long_default", [], [0, 1, 2]),
    ("E11", "long_entropy=0.03+gae0.95+shaping",
     ["--entropy-coef", "0.03", "--advantage", "gae", "--gae-lambda", "0.95", "--shaping"], [0, 1, 2]),
]


def run_name(experiment: str, variant: str, seed: int) -> str:
    return f"{experiment}__{variant}__s{seed}"


def finished_runs(experiments_csv: str) -> set[str]:
    if not os.path.exists(experiments_csv):
        return set()
    with open(experiments_csv) as file:
        return {row["run"] for row in csv.DictReader(file)}


def claiming_worker_alive(claim_path: str) -> bool:
    """Whether the process named in the claim file is a live experiments worker other than this one
    (a PID reused after a restart by some other process does not count)."""
    try:
        with open(claim_path) as file:
            claiming_pid = int(file.read())
        with open(f"/proc/{claiming_pid}/cmdline", "rb") as file:
            command_line = file.read()
    except (FileNotFoundError, ValueError):
        return False
    return b"agent.a2c.experiments" in command_line and claiming_pid != os.getpid()


def claim(run_directory: str) -> bool:
    """Claims a run for this process; a claim of a process that no longer runs is taken over."""
    os.makedirs(run_directory, exist_ok=True)
    claim_path = os.path.join(run_directory, "claim")
    if os.path.exists(claim_path):
        if claiming_worker_alive(claim_path):
            return False
        os.remove(claim_path)
    try:  # exclusive create: if two workers race for a run, only one wins
        descriptor = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    return True


def first_full_solve(log_csv: str) -> int | str:
    """First logged update whose sampled solve rate reaches FULL_SOLVE_RATE; empty if never."""
    with open(log_csv) as file:
        for row in csv.DictReader(file):
            if float(row["sampled_solve_rate"]) >= FULL_SOLVE_RATE:
                return int(row["update"])
    return ""


def final_entropy(log_csv: str, last_rows: int = 4) -> float:
    """Mean entropy over the last log rows (the last 100 updates)."""
    with open(log_csv) as file:
        entropies = [float(row["entropy"]) for row in csv.DictReader(file)]
    return sum(entropies[-last_rows:]) / len(entropies[-last_rows:])


def run_experiment(experiment: str, variant: str, options: list[str], seed: int, updates: int, n_in: int,
                   results_directory: str) -> None:
    name = run_name(experiment, variant, seed)
    run_directory = os.path.join(results_directory, "runs", "exp", name)
    checkpoint_path = os.path.join(run_directory, "checkpoint.pt")
    log_csv = os.path.join(run_directory, "train.csv")
    command = [sys.executable, "-m", "agent.a2c.train", "--n-in", str(n_in), "--updates", str(updates),
               "--seed", str(seed), "--log-every", str(LOG_EVERY), "--log-csv", log_csv, "--save", checkpoint_path,
               "--resume", *options]
    print(f"{time.strftime('%H:%M:%S')} start {name}", flush=True)
    with open(os.path.join(run_directory, "train.log"), "a") as log_file:
        subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT, check=True)

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model = model_from_checkpoint(checkpoint)
    torch.manual_seed(0)
    if n_in == 3:
        test_targets = split_targets(n_in)[1]  # validation
    else:
        test_targets = [entry["target"] for entry in load_test_targets(f"results/validation_targets_n{n_in}.json")[1]]
        test_targets = test_targets[:FOUR_INPUT_TEST_TARGETS]
    results = evaluate(model, n_in, checkpoint["max_gates"], test_targets, sampled_episodes=16,
                       karnaugh_max_gates=200, rng=random.Random(0))
    greedy = summarize("A2C greedy", results["A2C greedy"], results["Karnaugh"])
    sampled = summarize("A2C sampled", results["A2C sampled"], results["Karnaugh"])
    append_csv(os.path.join(results_directory, "experiments.csv"), [{
        "experiment": experiment, "variant": variant, "seed": seed, "run": name, "updates": updates,
        "greedy_solved_pct": round(greedy.solved_pct, 2), "greedy_gates_vs_karnaugh": round(greedy.gates_vs_karnaugh, 3),
        "sampled_solved_pct": round(sampled.solved_pct, 2),
        "sampled_gates_vs_karnaugh": round(sampled.gates_vs_karnaugh, 3),
        "first_update_full_solve": first_full_solve(log_csv), "final_entropy": round(final_entropy(log_csv), 4),
        "wall_seconds": round(checkpoint["wall_seconds"], 1)}])
    print(f"{time.strftime('%H:%M:%S')} done {name}: greedy {greedy.solved_pct:.0f}% {greedy.gates_vs_karnaugh:+.2f}, "
          f"sampled {sampled.solved_pct:.0f}% {sampled.gates_vs_karnaugh:+.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--only", nargs="*", help="run only these experiments (e.g. E1 E2)")
    parser.add_argument("--four-inputs", action="store_true", help="run the 4-input queue instead")
    parser.add_argument("--combined", action="store_true", help="run the long 3-input queue instead")
    args = parser.parse_args()
    torch.set_num_threads(1)
    experiments_csv = os.path.join(args.results, "experiments.csv")
    queue = QUEUE_FOUR_INPUTS if args.four_inputs else QUEUE_COMBINED if args.combined else QUEUE
    n_in, updates = (4, FOUR_INPUT_UPDATES) if args.four_inputs else \
        (3, COMBINED_UPDATES) if args.combined else (3, BASELINE_UPDATES)
    for experiment, variant, options, seeds in queue:
        if args.only and experiment not in args.only:
            continue
        for seed in seeds:
            name = run_name(experiment, variant, seed)
            if name in finished_runs(experiments_csv):
                continue
            if not claim(os.path.join(args.results, "runs", "exp", name)):
                continue
            run_options = FOUR_INPUT_OPTIONS + options if n_in == 4 else options
            run_experiment(experiment, variant, run_options, seed, updates, n_in, args.results)
    print("queue empty", flush=True)


if __name__ == "__main__":
    main()
