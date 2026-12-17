"""Network inputs for one env state: each truth table becomes a +-1 vector, one entry per row."""

from dataclasses import dataclass

import numpy as np
from crl_env import CircuitEnv

N_EXTRAS = 2


@dataclass
class Observation:
    signals: np.ndarray  # [num_signals, rows] signals built so far, inputs first
    missing_targets: np.ndarray  # [num_missing, rows] targets not built yet
    candidates: np.ndarray  # [num_legal, rows + N_EXTRAS] per legal action: its new truth table, then extras
    budget_used: float  # gates used / max_gates


def truth_table_rows(tables: list[int], rows: int) -> np.ndarray:
    """Truth tables -> [len(tables), rows] floats; row r is +1 if bit r is set, else -1."""
    table_array = np.array(tables, dtype=np.uint64).reshape(-1, 1)
    row_bits = (table_array >> np.arange(rows, dtype=np.uint64)) & np.uint64(1)
    return row_bits.astype(np.float32) * 2 - 1


def candidate_extras(candidates: list[int], missing_targets: list[int], rows: int) -> np.ndarray:
    """Per candidate: share of rows differing from the nearest missing target, and from the nearest complement."""
    if not missing_targets:
        return np.tile(np.array([1.0, 1.0], np.float32), (len(candidates), 1))
    all_ones = np.uint64((1 << rows) - 1)
    candidate_array = np.array(candidates, dtype=np.uint64)[:, None]
    target_array = np.array(missing_targets, dtype=np.uint64)[None, :]
    distance_to_target = (np.bitwise_count(candidate_array ^ target_array) / rows).min(axis=1)
    distance_to_complement = (np.bitwise_count(candidate_array ^ (~target_array & all_ones)) / rows).min(axis=1)
    return np.stack([distance_to_target, distance_to_complement], axis=1).astype(np.float32)


def observe(env: CircuitEnv) -> Observation:
    rows = 1 << env.n_in
    candidates = env.legal_signals()
    missing_targets = env.missing()
    candidate_rows = truth_table_rows(candidates, rows)
    extras = candidate_extras(candidates, missing_targets, rows)
    return Observation(
        signals=truth_table_rows(env.signals(), rows),
        missing_targets=truth_table_rows(missing_targets, rows),
        candidates=np.concatenate([candidate_rows, extras], axis=1),
        budget_used=len(env.netlist()) / env.max_gates,
    )
