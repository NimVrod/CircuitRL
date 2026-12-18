"""Targets for 4 and 5 inputs: random circuits of growing size, a fixed test set and its held-out groups.

Enumerating all functions (as targets.py does for 3 inputs) is impossible for 5 inputs, so training targets are
sampled: the output of a random circuit of k gates, with k raised when the agent solves most of them.
"""

import argparse
import itertools
import json
import random
from dataclasses import dataclass, field

import numpy as np
from crl_env import CircuitEnv


class Canonicalizer:
    """Canonical form of a function's group: the smallest table over input permutations and output complement."""

    def __init__(self, n_in: int):
        self.n_in = n_in
        self.rows = 1 << n_in
        self.all_ones = (1 << self.rows) - 1
        permutations = list(itertools.permutations(range(n_in)))
        # new_rows[p, r]: the row that row r moves to when input i is renamed to permutation p[i]
        self.new_rows = np.array([[sum(1 << permutation[i] for i in range(n_in) if row >> i & 1)
                                   for row in range(self.rows)] for permutation in permutations], dtype=np.uint64)

    def group(self, table: int) -> set[int]:
        """All tables of the group of table."""
        row_bits = (np.uint64(table) >> np.arange(self.rows, dtype=np.uint64)) & np.uint64(1)
        permuted = np.bitwise_or.reduce(row_bits[None, :] << self.new_rows, axis=1)
        tables = {int(value) for value in permuted}
        return tables | {~value & self.all_ones for value in tables}

    def canonical(self, table: int) -> int:
        return min(self.group(table))


def random_circuit(n_in: int, gates: int, rng: random.Random) -> int | None:
    """Output of a random circuit of the given number of gates in which every gate feeds the output.

    A gate output not used yet by a later gate is "dangling"; the last gate must be the only dangling one at the end,
    so each step keeps at most as many dangling outputs as the remaining steps can still join. Returns None when the
    random choices hit a dead end (rare); the caller then just samples again.
    """
    env = CircuitEnv(n_in, [1], gates + 1)  # the target is irrelevant here: the env only lists legal gates
    dangling: set[int] = set()
    for step in range(gates):
        if env.done:  # the circuit built the helper env's target (0x1) early: the env takes no more gates
            return None
        steps_left = gates - step
        candidates = [action for action in env.legal()
                      if len(dangling - {action[1], action[2]}) + 1 <= steps_left]
        if not candidates:
            return None
        gate, first, second = rng.choice(candidates)
        dangling -= {first, second}
        env.step((gate, first, second))
        dangling.add(len(env.signals()) - 1)
    return env.signals()[-1]


def uniform_function(n_in: int, rng: random.Random) -> int:
    """A uniformly random non-constant function that is not an input or its complement."""
    rows = 1 << n_in
    all_ones = (1 << rows) - 1
    inputs = set(CircuitEnv(n_in, [1], 1).signals())
    excluded = inputs | {~table & all_ones for table in inputs} | {0, all_ones}
    while True:
        table = rng.getrandbits(rows)
        if table not in excluded:
            return table


def small_circuit_groups(n_in: int, canonicalizer: Canonicalizer) -> set[int]:
    """Canonical forms of every function one or two gates can build; kept out of the test set so the first
    curriculum levels are not held out."""
    canonical_forms = set()
    env = CircuitEnv(n_in, [1], 2)
    for first_action in env.legal():
        env.reset()
        env.step(first_action)
        canonical_forms.add(canonicalizer.canonical(env.signals()[-1]))
        for table in env.legal_signals():
            canonical_forms.add(canonicalizer.canonical(table))
    return canonical_forms


def make_test_set(n_in: int, count: int, max_circuit_gates: int, seed: int,
                  excluded_groups: set[int] | None = None) -> list[dict]:
    """Half random circuits of mixed size (3..max_circuit_gates), half uniformly random functions; one target per
    group, and no group a one- or two-gate circuit can build or that is in excluded_groups (canonical forms)."""
    rng = random.Random(seed)
    canonicalizer = Canonicalizer(n_in)
    excluded = small_circuit_groups(n_in, canonicalizer) | (excluded_groups or set())
    test_targets: list[dict] = []
    while len(test_targets) < count:
        if len(test_targets) < count // 2:
            gates = rng.randint(3, max_circuit_gates)
            table = random_circuit(n_in, gates, rng)
            kind = "circuit"
        else:
            gates, table, kind = None, uniform_function(n_in, rng), "uniform"
        if table is None:
            continue
        canonical_form = canonicalizer.canonical(table)
        if canonical_form in excluded:
            continue
        excluded.add(canonical_form)
        test_targets.append({"target": hex(table), "kind": kind, "circuit_gates": gates,
                             "canonical": hex(canonical_form)})
    rng.shuffle(test_targets)  # so the first N of the file mix both kinds
    return test_targets


def load_test_targets(path: str) -> tuple[int, list[dict]]:
    """The input count and the test targets (with "target" as int) from a test set file."""
    with open(path) as file:
        data = json.load(file)
    targets = [dict(entry, target=int(entry["target"], 16)) for entry in data["targets"]]
    return data["n_in"], targets


def held_out_groups(paths: list[str], n_in: int) -> set[int]:
    """Canonical forms of the targets in these target files (validation and test sets), never trained on."""
    groups = set()
    for path in paths:
        file_n_in, targets = load_test_targets(path)
        assert file_n_in == n_in, f"{path} has targets for {file_n_in} inputs, not {n_in}"
        groups |= {int(entry["canonical"], 16) for entry in targets}
    return groups


def drop_input(table: int, index: int, n_in: int) -> int:
    """The same function without input index (which it must not depend on), as a function of n_in - 1 inputs."""
    low_mask = (1 << index) - 1
    smaller = 0
    for row in range(1 << (n_in - 1)):
        full_row = (row & low_mask) | ((row & ~low_mask) << 1)  # input index set to 0
        smaller |= (table >> full_row & 1) << row
    return smaller


def held_out_smaller_groups(paths: list[str], n_in: int) -> set[int]:
    """Canonical forms (for n_in inputs) of the functions in these target files for n_in + 1 inputs that do not
    depend on some input. A model for n_in inputs that a larger one is warm-started from is not trained on them."""
    canonicalizer = Canonicalizer(n_in)
    groups = set()
    for path in paths:
        file_n_in, targets = load_test_targets(path)
        assert file_n_in == n_in + 1, f"{path} has targets for {file_n_in} inputs, not {n_in + 1}"
        for entry in targets:
            table = entry["target"]
            for index in range(file_n_in):
                flipped_rows = [row ^ (1 << index) for row in range(1 << file_n_in)]
                if all((table >> row & 1) == (table >> flipped & 1) for row, flipped in enumerate(flipped_rows)):
                    groups.add(canonicalizer.canonical(drop_input(table, index, file_n_in)))
    return groups


@dataclass
class Curriculum:
    """Random-circuit targets whose size k grows once the agent solves most targets of the current size."""

    n_in: int
    min_gates: int
    max_gates: int
    held_out: set[int]  # canonical forms of the validation and test targets
    raise_at: float = 0.8  # solve rate on size-k targets needed to raise k
    window: int = 200  # episodes of size k the solve rate is measured over
    uniform_share: float = 0.2  # share of uniformly random functions once k reaches max_gates
    k: int = 0
    recent_results: list[bool] = field(default_factory=list)  # solved?, per recent size-k episode

    def __post_init__(self):
        self.k = self.k or self.min_gates
        self.canonicalizer = Canonicalizer(self.n_in)

    def sample(self, rng: random.Random) -> tuple[int, int | None]:
        """A training target and its circuit size (None for a uniformly random function).
        Half the targets have size k, the rest a size from 1 to k, so easy targets are not forgotten."""
        while True:
            if self.k >= self.max_gates and rng.random() < self.uniform_share:
                gates, table = None, uniform_function(self.n_in, rng)
            else:
                gates = self.k if rng.random() < 0.5 else rng.randint(1, self.k)
                table = random_circuit(self.n_in, gates, rng)
            if table is not None and self.canonicalizer.canonical(table) not in self.held_out:
                return table, gates

    def record(self, gates: int | None, solved: bool) -> bool:
        """Records one episode; returns True when k was raised."""
        if gates != self.k:
            return False
        self.recent_results = (self.recent_results + [solved])[-self.window:]
        if self.k < self.max_gates and len(self.recent_results) == self.window \
                and sum(self.recent_results) >= self.raise_at * self.window:
            self.k += 1
            self.recent_results = []
            return True
        return False

    def state(self) -> dict:
        return {"k": self.k, "recent_results": list(self.recent_results)}

    def load_state(self, state: dict) -> None:
        self.k = state["k"]
        self.recent_results = list(state["recent_results"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a fixed validation or test set of targets for 4 or 5 inputs.")
    parser.add_argument("--n-in", type=int, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--max-circuit-gates", type=int, help="default: 8 for 4 inputs, 12 for 5")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--exclude", nargs="*", default=[], help="target files whose groups the new set must avoid")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    max_circuit_gates = args.max_circuit_gates or {4: 8, 5: 12}.get(args.n_in, 8)
    targets = make_test_set(args.n_in, args.count, max_circuit_gates, args.seed,
                            held_out_groups(args.exclude, args.n_in))
    with open(args.out, "w") as file:
        json.dump({"n_in": args.n_in, "seed": args.seed, "max_circuit_gates": max_circuit_gates,
                   "targets": targets}, file, indent=1)
    print(f"wrote {len(targets)} targets for {args.n_in} inputs to {args.out}")


if __name__ == "__main__":
    main()
