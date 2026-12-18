"""Targets for training, validation and testing: whole groups of equivalent functions are held out for the
validation and the test set."""

import itertools
import random

from crl_env import CircuitEnv


def input_table(index: int, n_in: int) -> int:
    """Truth table of input x_index (the same tables the env starts with)."""
    return sum(1 << row for row in range(1 << n_in) if row >> index & 1)


def permute_inputs(table: int, permutation: tuple[int, ...], n_in: int) -> int:
    """The same function with input i renamed to input permutation[i]."""
    permuted = 0
    for row in range(1 << n_in):
        if table >> row & 1:
            new_row = sum(1 << permutation[i] for i in range(n_in) if row >> i & 1)
            permuted |= 1 << new_row
    return permuted


def equivalence_group(table: int, n_in: int) -> frozenset[int]:
    """All functions reachable from table by renaming inputs and complementing the output."""
    all_ones = (1 << (1 << n_in)) - 1
    group = set()
    for permutation in itertools.permutations(range(n_in)):
        permuted = permute_inputs(table, permutation, n_in)
        group |= {permuted, ~permuted & all_ones}
    return frozenset(group)


def split_targets(n_in: int, held_out_share: float = 0.2, seed: int = 0) -> tuple[list[int], list[int], list[int]]:
    """Every non-constant function that is not an input, split into train, validation and test by equivalence group.
    The validation set is the first held_out_share of the shuffled groups (the test set of the first runs), the
    test set the next held_out_share."""
    all_ones = (1 << (1 << n_in)) - 1
    inputs = {input_table(index, n_in) for index in range(n_in)}
    groups = {equivalence_group(table, n_in) for table in range(1, all_ones) if table not in inputs}
    ordered_groups = sorted(groups, key=min)
    random.Random(seed).shuffle(ordered_groups)
    held_out_count = round(held_out_share * len(ordered_groups))

    def tables(groups: list[frozenset[int]]) -> list[int]:
        return sorted(table for group in groups for table in group if table not in inputs)

    validation = tables(ordered_groups[:held_out_count])
    test = tables(ordered_groups[held_out_count:2 * held_out_count])
    train = tables(ordered_groups[2 * held_out_count:])
    return train, validation, test


if __name__ == "__main__":
    for n_in in (2, 3):
        train, validation, test = split_targets(n_in)
        print(f"{n_in} inputs: {len(train)} train, {len(validation)} validation, {len(test)} test")
    assert input_table(0, 3) == CircuitEnv(3, [0x96], 5).signals()[0]
