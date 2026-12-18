"""Shannon decomposition: builds an n-input target with a model trained for fewer inputs.

f = x_v ? f1 : f0, where f0 and f1 (the cofactors) do not depend on input x_v. Both cofactors are built one after
the other in the n-input env, then joined with at most 3 gates: f = f0 XOR (x_v AND (f0 XOR f1)) (fewer when a
cofactor is constant). With one split level the cofactors are built by the (n-1)-input policy; with two levels each
cofactor is split again on another input and its cofactors are built by the (n-2)-input policy.

The policy only sees the signals that do not depend on the split inputs (projected to its own number of inputs) and
only scores the legal gates whose output does not depend on them, so it plays the same game it was trained on; the
gates it builds for one cofactor can be reused for the next. Every choice of split inputs can be tried; the best
circuit over all attempts counts.
"""

import argparse
import itertools
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from crl_env import CircuitEnv, Gate

from agent.a2c.curriculum import load_test_targets
from agent.a2c.evaluate import Result, append_csv, run_karnaugh, run_random_search, summarize
from agent.a2c.features import N_EXTRAS, Observation
from agent.a2c.model import ActorCritic
from agent.a2c.train import model_from_checkpoint


@dataclass
class Policy:
    model: ActorCritic
    training_budget: int  # gate budget the model was trained with; caps one cofactor and scales budget_used
    n_in: int


def row_bits(tables: list[int], rows: int) -> np.ndarray:
    """Truth tables -> [len(tables), rows] array of 0/1."""
    table_array = np.array(tables, dtype=np.uint64).reshape(-1, 1)
    return ((table_array >> np.arange(rows, dtype=np.uint64)) & np.uint64(1)).astype(np.int8)


class Projection:
    """The n-input rows seen by a policy for the inputs other than `removed`, in the order of its own rows."""

    def __init__(self, n_in: int, removed: tuple[int, ...]):
        kept = [index for index in range(n_in) if index not in removed]
        self.low_rows = np.array([sum((row >> bit & 1) << kept[bit] for bit in range(len(kept)))
                                  for row in range(1 << len(kept))])  # the removed inputs all 0
        offsets = [sum((assignment >> bit & 1) << removed[bit] for bit in range(len(removed)))
                   for assignment in range(1 << len(removed))]
        self.other_rows = [self.low_rows | offset for offset in offsets[1:]]

    def independent(self, bits: np.ndarray) -> np.ndarray:
        """Which of the tables ([count, rows] bits) do not depend on the removed inputs."""
        keep = np.ones(len(bits), dtype=bool)
        for rows in self.other_rows:
            keep &= (bits[:, rows] == bits[:, self.low_rows]).all(axis=1)
        return keep


def cofactor(table: int, n_in: int, variable: int, value: int) -> int:
    """The table with input x_variable fixed to value (so it no longer depends on x_variable)."""
    bits = row_bits([table], 1 << n_in)[0]
    rows = np.arange(1 << n_in)
    fixed = bits[(rows & ~(1 << variable)) | (value << variable)]
    return int(sum(1 << int(row) for row in np.flatnonzero(fixed)))


def build_with_policy(env: CircuitEnv, policy: Policy, removed: tuple[int, ...], target: int, greedy: bool) -> bool:
    """Adds gates chosen by the policy until target (independent of the removed inputs) is built; at most
    policy.training_budget gates."""
    rows = 1 << env.n_in
    projection = Projection(env.n_in, removed)
    target_rows = row_bits([target], rows)[0][projection.low_rows].astype(np.float32) * 2 - 1
    gates_at_start = len(env.netlist())
    while not env.done and target not in env.signals():
        if len(env.netlist()) - gates_at_start >= policy.training_budget:
            return False
        signal_bits = row_bits(env.signals(), rows)
        signal_bits = signal_bits[projection.independent(signal_bits)][:, projection.low_rows]
        candidate_bits = row_bits(env.legal_signals(), rows)
        candidate_indices = np.flatnonzero(projection.independent(candidate_bits))
        if len(candidate_indices) == 0:
            return False
        candidate_rows = candidate_bits[candidate_indices][:, projection.low_rows].astype(np.float32) * 2 - 1
        distance_to_target = (candidate_rows != target_rows).mean(axis=1, keepdims=True).astype(np.float32)
        extras = np.concatenate([distance_to_target, 1 - distance_to_target], axis=1)
        assert extras.shape[1] == N_EXTRAS
        observation = Observation(
            signals=signal_bits.astype(np.float32) * 2 - 1,
            missing_targets=target_rows[None, :],
            candidates=np.concatenate([candidate_rows, extras], axis=1),
            budget_used=(len(signal_bits) - policy.n_in) / policy.training_budget,
        )
        with torch.no_grad():
            action_scores, _ = policy.model(observation)
        choice = int(action_scores.argmax()) if greedy else \
            int(torch.distributions.Categorical(logits=action_scores).sample())
        env.step_index(int(candidate_indices[choice]))
    return target in env.signals()


def add_gate(env: CircuitEnv, gate: Gate, first: int, second: int) -> int:
    """Index of gate(first, second), adding the gate unless its signal already exists."""
    signals = env.signals()
    all_ones = (1 << (1 << env.n_in)) - 1
    a, b = signals[first], signals[second]
    table = {Gate.Xor: a ^ b, Gate.And: a & b, Gate.Or: a | b, Gate.Not: ~a & all_ones}[gate]
    if table not in signals:
        env.step((gate, first, second))
    return env.signals().index(table)


def join(env: CircuitEnv, variable: int, f0: int, f1: int) -> None:
    """Adds the gates that make x_v ? f1 : f0 from the built (or constant) cofactors."""
    all_ones = (1 << (1 << env.n_in)) - 1
    index = env.signals().index
    steps: list[tuple[Gate, int | str, int | str]]
    if f0 == all_ones and f1 == 0:  # NOT x_v
        steps = [(Gate.Not, variable, variable)]
    elif f0 == 0:  # x_v AND f1
        steps = [(Gate.And, variable, index(f1))]
    elif f1 == 0:  # f0 AND NOT x_v = f0 XOR (x_v AND f0)
        steps = [(Gate.And, variable, index(f0)), (Gate.Xor, index(f0), "previous")]
    elif f0 == all_ones:  # NOT x_v OR f1
        steps = [(Gate.Not, variable, variable), (Gate.Or, "previous", index(f1))]
    elif f1 == all_ones:  # x_v OR f0
        steps = [(Gate.Or, variable, index(f0))]
    elif f0 ^ f1 == all_ones:  # f1 = NOT f0: f0 XOR x_v
        steps = [(Gate.Xor, index(f0), variable)]
    else:  # f0 XOR (x_v AND (f0 XOR f1))
        steps = [(Gate.Xor, index(f0), index(f1)), (Gate.And, variable, "previous"), (Gate.Xor, index(f0), "previous")]
    previous = -1
    for gate, first, second in steps:
        if env.done:
            return
        previous = add_gate(env, gate, previous if first == "previous" else int(first),
                            previous if second == "previous" else int(second))


def join_davio(env: CircuitEnv, variable: int, f0: int, difference: int) -> None:
    """Adds the gates that make f0 XOR (x_v AND difference) from the built (or constant) f0 and difference."""
    all_ones = (1 << (1 << env.n_in)) - 1
    if difference == all_ones:  # f0 XOR x_v
        add_gate(env, Gate.Xor, env.signals().index(f0), variable)
        return
    product = add_gate(env, Gate.And, variable, env.signals().index(difference))
    if f0 != 0 and not env.done:
        add_gate(env, Gate.Xor, env.signals().index(f0), product)


def build(env: CircuitEnv, policies: list[Policy], target: int, removed: tuple[int, ...],
          plan: tuple[tuple[int, bool], ...], greedy: bool, second_first: bool) -> bool:
    """Builds target (independent of the removed inputs): splits on the inputs in plan, one per level, and builds
    the last cofactors with policies[len(removed)] (the policy for n - len(removed) inputs). A plan step is
    (input, davio): Shannon splits build f0 and f1, Davio splits build f0 and f0 XOR f1 = the change when x_v = 1."""
    all_ones = (1 << (1 << env.n_in)) - 1
    if env.done or target in env.signals() or target in (0, all_ones):
        return target in env.signals() or target in (0, all_ones)
    if not plan and policies[len(removed)] is None:  # no policy: what is left is NOT x_k (x_k exists already)
        assert len(removed) == env.n_in - 1, "without a model, split all inputs but one"
        remaining_input = next(index for index in range(env.n_in) if index not in removed)
        add_gate(env, Gate.Not, remaining_input, remaining_input)
        return target in env.signals()
    if not plan:
        return build_with_policy(env, policies[len(removed)], removed, target, greedy)
    variable, davio = plan[0]
    f0, f1 = cofactor(target, env.n_in, variable, 0), cofactor(target, env.n_in, variable, 1)
    if f0 == f1:  # does not depend on this input: go one level down without a join
        return build(env, policies, target, removed + (variable,), plan[1:], greedy, second_first)
    davio = davio and f0 != all_ones  # with f0 = 1 the Shannon join is shorter
    parts = (f0, f0 ^ f1) if davio else (f0, f1)
    for part in (parts[::-1] if second_first else parts):
        if not build(env, policies, part, removed + (variable,), plan[1:], greedy, second_first):
            return target in env.signals()
    if davio:
        join_davio(env, variable, f0, f0 ^ f1)
    else:
        join(env, variable, f0, f1)
    return target in env.signals()


def run_decomposition(env: CircuitEnv, policies: list[Policy], levels: int, sampled_episodes: int,
                      rng: random.Random, davio: bool = False) -> Result:
    """One greedy attempt per plan (ordered choice of split inputs and, with davio, of the split kind per level),
    then sampled attempts with random plans and random cofactor order; keeps the shortest circuit.
    sampled_episodes = 0 means the greedy attempts only."""
    start_time = time.perf_counter()
    kinds = list(itertools.product((False, True) if davio else (False,), repeat=levels))
    plans = [tuple(zip(variables, kind)) for variables in itertools.permutations(range(env.n_in), levels)
             for kind in kinds]
    attempts = [(plan, True, False) for plan in plans]
    attempts += [(rng.choice(plans), False, rng.random() < 0.5) for _ in range(sampled_episodes)]
    best_gates = 0
    for plan, greedy, second_first in attempts:
        env.reset()
        build(env, policies, env.targets[0], (), plan, greedy, second_first)
        if env.solved() and (best_gates == 0 or len(env.netlist()) < best_gates):
            best_gates = len(env.netlist())
    return Result(best_gates > 0, best_gates, time.perf_counter() - start_time)


def load_policy(path: str) -> Policy:
    checkpoint = torch.load(path, weights_only=False)
    return Policy(model_from_checkpoint(checkpoint), checkpoint["max_gates"], checkpoint["n_in"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="results/runs/main_n4/checkpoint.pt",
                        help="the model that builds the last cofactors (for n - levels inputs); none: split down to "
                             "one input (needs --levels n - 1)")
    parser.add_argument("--levels", type=int, default=1, help="number of split levels")
    parser.add_argument("--test-targets", default="results/test_targets_n5.json")
    parser.add_argument("--max-test-targets", type=int)
    parser.add_argument("--max-gates", type=int, default=40)
    parser.add_argument("--sampled-episodes", type=int, default=16,
                        help="sampled attempts after the greedy ones (one greedy attempt per plan)")
    parser.add_argument("--summary-csv", help="append the summary rows to this CSV")
    parser.add_argument("--per-target-csv")
    parser.add_argument("--run-name", default="decomposition")
    parser.add_argument("--davio", action="store_true", help="also try Davio splits: f = f0 XOR (x_v AND (f0 XOR f1))")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    n_in, entries = load_test_targets(args.test_targets)
    entries = entries[:args.max_test_targets]
    policy = None if args.model == "none" else load_policy(args.model)  # none: a plain Shannon tree
    assert policy is None or policy.n_in == n_in - args.levels, f"the model must be for {n_in - args.levels} inputs"
    policies = [policy] * (n_in + 1)  # indexed by the number of removed inputs; only index `levels` is used
    rng = random.Random(args.seed)

    results: dict[str, list[Result]] = {"Karnaugh": [], "decomposition greedy": [], "decomposition sampled": [],
                                        "random search": []}
    for entry in entries:
        target = entry["target"]
        env = CircuitEnv(n_in, [target], args.max_gates)
        results["Karnaugh"].append(run_karnaugh(CircuitEnv(n_in, [target], 200)))
        results["decomposition greedy"].append(run_decomposition(env, policies, args.levels, 0, rng, args.davio))
        results["decomposition sampled"].append(
            run_decomposition(env, policies, args.levels, args.sampled_episodes, rng, args.davio))
        results["random search"].append(run_random_search(env, results["decomposition sampled"][-1].seconds, rng))
    summaries = [summarize(name, method_results, results["Karnaugh"]) for name, method_results in results.items()]
    print(f"{len(entries)} test targets, {n_in} inputs, at most {args.max_gates} gates, {args.levels} split level(s), "
          f"model {args.model}")
    print("| method | solved | gates vs Karnaugh | ms per target |\n|---|---|---|---|")
    for summary in summaries:
        print(f"| {summary.method} | {summary.solved_pct:.1f}% | {summary.gates_vs_karnaugh:+.2f} | "
              f"{summary.ms_per_target:.1f} |")
    if args.summary_csv:
        append_csv(args.summary_csv, [
            {"run": args.run_name, "n_in": n_in, "update": "", "method": summary.method,
             "n_targets": len(entries), "solved_pct": round(summary.solved_pct, 2),
             "gates_vs_karnaugh": round(summary.gates_vs_karnaugh, 3), "ms_per_target": round(summary.ms_per_target, 2)}
            for summary in summaries])
    if args.per_target_csv:
        append_csv(args.per_target_csv, [
            {"target": hex(entry["target"]), "kind": entry["kind"], "method": name,
             "solved": int(method_results[index].solved), "gates": method_results[index].gates,
             "ms": round(1000 * method_results[index].seconds, 2)}
            for name, method_results in results.items() for index, entry in enumerate(entries)])


if __name__ == "__main__":
    main()
