"""Shannon/Davio decomposition: builds an n-input target with models trained for fewer inputs.

Shannon split: f = x_v ? f1 : f0, where f0 and f1 (the cofactors) do not depend on input x_v. Both are built one after
the other in the n-input env, then joined with at most 3 gates: f = f0 XOR (x_v AND (f0 XOR f1)) (fewer when a
cofactor is constant). Davio split (--davio): builds f0 and the difference f0 XOR f1 instead, joined with 2 gates.
Each part is split again (--levels) or built by the policy for the inputs left (n - number of splits); without a
model (--model none) splitting goes on until one input is left.

The policy only sees the signals that do not depend on the split inputs (projected to its own number of inputs) and
only scores the legal gates whose output does not depend on them, so it plays the same game it was trained on; the
gates it builds for one part can be reused for the next. Either the same split is used at every node of a level and
every choice of inputs (and kinds) is tried, or the planner (--planner) chooses for each node from estimated gate
counts. The best circuit over all attempts counts; --prune counts it without gates the target does not depend on.
"""

import argparse
import itertools
import math
import random
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from crl_env import CircuitEnv, Gate

from agent.a2c.curriculum import load_test_targets
from agent.a2c.evaluate import Result, append_csv, circuit_gates, live_steps, run_karnaugh, run_random_search, summarize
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


Choose = Callable[[int, tuple[int, ...]], tuple[int, bool] | None]


def fixed_plan(plan: tuple[tuple[int, bool], ...]) -> Choose:
    """The same split at every node of a level: plan[level] = (input, davio)."""
    return lambda target, removed: plan[len(removed)] if len(removed) < len(plan) else None


BuildLeaf = Callable[[CircuitEnv, int, tuple[int, ...]], bool]


def policy_leaf(policies: list[Policy | None], greedy: bool) -> BuildLeaf:
    """Builds a part with policies[len(removed)] (the policy for n - len(removed) inputs); without one, the part
    must be NOT x_k for the one input left (x_k exists already)."""
    def build_leaf(env: CircuitEnv, target: int, removed: tuple[int, ...]) -> bool:
        policy = policies[len(removed)]
        if policy is None:
            assert len(removed) == env.n_in - 1, "without a model, split all inputs but one"
            remaining_input = next(index for index in range(env.n_in) if index not in removed)
            add_gate(env, Gate.Not, remaining_input, remaining_input)
            return target in env.signals()
        return build_with_policy(env, policy, removed, target, greedy)
    return build_leaf


def build(env: CircuitEnv, target: int, removed: tuple[int, ...], choose: Choose, build_leaf: BuildLeaf,
          second_first: bool) -> bool:
    """Builds target (independent of the removed inputs): splits it as choose(target, removed) says, until choose
    says None, then builds it with build_leaf. A split is (input, davio): Shannon splits build f0 and f1, Davio
    splits build f0 and f0 XOR f1 = the change when x_v = 1."""
    all_ones = (1 << (1 << env.n_in)) - 1
    if env.done or target in env.signals() or target in (0, all_ones):
        return target in env.signals() or target in (0, all_ones)
    split = choose(target, removed)
    if split is None:
        return build_leaf(env, target, removed)
    variable, davio = split
    f0, f1 = cofactor(target, env.n_in, variable, 0), cofactor(target, env.n_in, variable, 1)
    if f0 == f1:  # does not depend on this input: go one level down without a join
        return build(env, target, removed + (variable,), choose, build_leaf, second_first)
    davio = davio and f0 != all_ones  # with f0 = 1 the Shannon join is shorter
    parts = (f0, f0 ^ f1) if davio else (f0, f1)
    for part in (parts[::-1] if second_first else parts):
        if not build(env, part, removed + (variable,), choose, build_leaf, second_first):
            return target in env.signals()
    if davio:
        join_davio(env, variable, f0, f0 ^ f1)
    else:
        join(env, variable, f0, f1)
    return target in env.signals()


def run_decomposition(env: CircuitEnv, policies: list[Policy], levels: int, sampled_episodes: int,
                      rng: random.Random, davio: bool = False, prune: bool = False) -> Result:
    """One greedy attempt per plan (ordered choice of split inputs and, with davio, of the split kind per level),
    then sampled attempts with random plans and random cofactor order; keeps the shortest circuit.
    sampled_episodes = 0 means the greedy attempts only."""
    start_time = time.perf_counter()
    kinds = list(itertools.product((False, True) if davio else (False,), repeat=levels))
    plans = [tuple(zip(variables, kind)) for variables in itertools.permutations(range(env.n_in), levels)
             for kind in kinds]
    greedy_leaf, sampled_leaf = policy_leaf(policies, True), policy_leaf(policies, False)
    attempts = [(fixed_plan(plan), greedy_leaf, False) for plan in plans]
    attempts += [(fixed_plan(rng.choice(plans)), sampled_leaf, rng.random() < 0.5) for _ in range(sampled_episodes)]
    return run_attempts(env, attempts, start_time, prune)


def run_attempts(env: CircuitEnv, attempts: list[tuple[Choose, BuildLeaf, bool]], start_time: float,
                 prune: bool = False) -> Result:
    """Runs every (choose, build_leaf, second_first) attempt; the result is the shortest circuit (with prune, counted
    without the gates the target does not depend on)."""
    best_gates = len(best_circuit(env, attempts, prune) or [])
    return Result(best_gates > 0, best_gates, time.perf_counter() - start_time)


def best_circuit(env: CircuitEnv, attempts: list[tuple[Choose, BuildLeaf, bool]],
                 prune: bool = False) -> list[tuple[Gate, int, int, int]] | None:
    """The gates (gate, first input, second input, output; as truth tables) of the shortest circuit the attempts
    build, without the gates the target does not depend on if prune; None if no attempt builds the target."""
    best = None
    for choose, build_leaf, second_first in attempts:
        env.reset()
        build(env, env.targets[0], (), choose, build_leaf, second_first)
        if env.solved() and (best is None or circuit_gates(env, prune) < len(best)):
            signals, kept = env.signals(), live_steps(env) if prune else range(len(env.netlist()))
            best = [(gate, signals[first], signals[second], signals[env.n_in + step])
                    for step, (gate, first, second) in enumerate(env.netlist()) if step in kept]
    return best


def shannon_join_gates(f0: int, f1: int, all_ones: int) -> int:
    """How many gates join adds (when none of them exists yet)."""
    if f0 == all_ones and f1 == 0 or f0 == 0 or f1 == all_ones or f0 ^ f1 == all_ones:
        return 1
    return 2 if f1 == 0 or f0 == all_ones else 3


class Planner:
    """Chooses for every node separately: build it with a policy (any of policies[len(removed)], if there is one) or
    split it (input, kind), whichever has the fewest estimated gates; at most `levels` splits deep. A part built by
    a policy costs the gates the policy uses for it alone (greedy, in an env with the inputs only); a join costs the
    gates it adds. The estimate ignores gates that the parts could share. Estimates are kept across targets."""

    def __init__(self, n_in: int, policies: list[Policy | None], levels: int, davio: bool, max_gates: int,
                 leaf_samples: int):
        self.n_in, self.policies, self.levels, self.max_gates = n_in, policies, levels, max_gates
        self.leaf_samples = leaf_samples  # sampled policy attempts per part, besides the greedy one
        self.recipes: dict[tuple[int, frozenset[int]], list[tuple[Gate, int, int, int]]] = {}
        self.kinds = (False, True) if davio else (False,)
        self.all_ones = (1 << (1 << n_in)) - 1
        self.inputs = {sum(1 << row for row in range(1 << n_in) if row >> index & 1) for index in range(n_in)}
        self.best: dict[tuple[int, frozenset[int]], tuple[float, tuple[int, bool] | None]] = {}

    def choose(self, target: int, removed: tuple[int, ...]) -> tuple[int, bool] | None:
        self.cost(target, removed)
        return self.best[(target, frozenset(removed))][1]

    def cost(self, target: int, removed: tuple[int, ...]) -> float:
        key = (target, frozenset(removed))
        if key in self.best:
            return self.best[key][0]
        if target in self.inputs or target in (0, self.all_ones):
            self.best[key] = (0, None)
        else:
            options = [(self.leaf_cost(target, removed), None)]
            if len(removed) == self.levels:
                self.best[key] = options[0]
                return options[0][0]
            for variable in (index for index in range(self.n_in) if index not in removed):
                f0, f1 = cofactor(target, self.n_in, variable, 0), cofactor(target, self.n_in, variable, 1)
                lower = removed + (variable,)
                for davio in self.kinds:
                    if f0 == f1:
                        options.append((self.cost(target, lower), (variable, davio)))
                    elif davio and f0 != self.all_ones:
                        difference = f0 ^ f1
                        join_gates = 1 if difference == self.all_ones or f0 == 0 else 2
                        options.append((self.cost(f0, lower) + self.cost(difference, lower) + join_gates,
                                        (variable, davio)))
                    else:
                        options.append((self.cost(f0, lower) + self.cost(f1, lower)
                                        + shannon_join_gates(f0, f1, self.all_ones), (variable, davio)))
            self.best[key] = min(options, key=lambda option: option[0])
        return self.best[key][0]

    def leaf_cost(self, target: int, removed: tuple[int, ...]) -> float:
        """Gates of the shortest of the policy's attempts (the greedy one and leaf_samples sampled ones), whose gates
        the part depends on are kept as a recipe for build_leaf."""
        policy = self.policies[len(removed)]
        if policy is None:  # NOT x_k when one input is left, else no way to build it without splitting
            return 1 if len(removed) == self.n_in - 1 else math.inf
        env = CircuitEnv(self.n_in, [target], self.max_gates)
        best: list[tuple[Gate, int, int, int]] | None = None
        for attempt in range(1 + self.leaf_samples):
            env.reset()
            if build_with_policy(env, policy, removed, target, greedy=attempt == 0) and \
                    (best is None or len(live_steps(env)) < len(best)):
                signals, live = env.signals(), live_steps(env)
                best = [(gate, signals[first], signals[second], signals[self.n_in + step])
                        for step, (gate, first, second) in enumerate(env.netlist()) if step in live]
        if best is None:
            return math.inf
        self.recipes[(target, frozenset(removed))] = best
        return len(best)

    def build_leaf(self, env: CircuitEnv, target: int, removed: tuple[int, ...]) -> bool:
        """Adds the gates of the part's recipe (skipping those whose signals exist), or NOT x_k without a policy."""
        recipe = self.recipes.get((target, frozenset(removed)))
        if recipe is None:
            return policy_leaf(self.policies, True)(env, target, removed)
        for gate, first, second, output in recipe:
            if env.done:
                break
            if output not in env.signals():
                env.step((gate, env.signals().index(first), env.signals().index(second)))
        return target in env.signals()


def run_planned(env: CircuitEnv, planner: Planner, prune: bool = False) -> Result:
    """The planner's choices, building f0 or f1 first."""
    start_time = time.perf_counter()
    return run_attempts(env, [(planner.choose, planner.build_leaf, False), (planner.choose, planner.build_leaf, True)],
                        start_time, prune)


def load_policy(path: str) -> Policy:
    checkpoint = torch.load(path, weights_only=False)
    return Policy(model_from_checkpoint(checkpoint), checkpoint["max_gates"], checkpoint["n_in"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", default=["results/runs/main_n4/checkpoint.pt"],
                        help="the models that build the last cofactors; without --planner only the one for n - levels "
                             "inputs is used; none: no model, split down to one input (needs --levels n - 1)")
    parser.add_argument("--levels", type=int, default=1, help="number of split levels")
    parser.add_argument("--test-targets", default="results/test_targets_n5.json")
    parser.add_argument("--max-test-targets", type=int)
    parser.add_argument("--max-gates", type=int, default=40)
    parser.add_argument("--sampled-episodes", type=int, default=16,
                        help="sampled attempts after the greedy ones (one greedy attempt per plan); with --planner: "
                             "sampled policy attempts per part")
    parser.add_argument("--summary-csv", help="append the summary rows to this CSV")
    parser.add_argument("--per-target-csv")
    parser.add_argument("--run-name", default="decomposition")
    parser.add_argument("--davio", action="store_true", help="also try Davio splits: f = f0 XOR (x_v AND (f0 XOR f1))")
    parser.add_argument("--planner", action="store_true",
                        help="use the planner (per node: a model or a split, from estimated gate counts) instead of "
                             "the same splits at every node of a level; --levels is then the most splits")
    parser.add_argument("--prune", action="store_true", help="count circuits without the gates the target does not "
                                                                "depend on")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    n_in, entries = load_test_targets(args.test_targets)
    entries = entries[:args.max_test_targets]
    policies: list[Policy | None] = [None] * (n_in + 1)  # indexed by the number of removed inputs
    for path in args.model:
        if path != "none":  # none: a plain Shannon tree
            policy = load_policy(path)
            policies[n_in - policy.n_in] = policy
    assert args.planner or policies[args.levels] or args.levels == n_in - 1, \
        f"needs a model for {n_in - args.levels} inputs"
    rng = random.Random(args.seed)
    planner = Planner(n_in, policies, args.levels, args.davio, args.max_gates, args.sampled_episodes) \
        if args.planner else None

    methods = ["decomposition planned"] if planner else ["decomposition greedy", "decomposition sampled"]
    results: dict[str, list[Result]] = {name: [] for name in ["Karnaugh", *methods, "random search"]}
    for entry in entries:
        target = entry["target"]
        env = CircuitEnv(n_in, [target], args.max_gates)
        results["Karnaugh"].append(run_karnaugh(CircuitEnv(n_in, [target], 200)))
        if planner:
            results["decomposition planned"].append(run_planned(env, planner, args.prune))
        else:
            results["decomposition greedy"].append(run_decomposition(env, policies, args.levels, 0, rng, args.davio,
                                                                       args.prune))
            results["decomposition sampled"].append(
                run_decomposition(env, policies, args.levels, args.sampled_episodes, rng, args.davio, args.prune))
        results["random search"].append(run_random_search(env, results[methods[-1]][-1].seconds, rng, args.prune))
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
