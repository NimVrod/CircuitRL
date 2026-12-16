"""Turns env states into padded tensors for the policy network.

Every truth table becomes a +-1 vector with one entry per row. A state is three sets of such vectors
(existing signals, missing targets, candidates = the signal each legal action would add) and the
fraction of the gate budget used. Candidates may carry extra features relating them to the targets,
and the critic gets two scalars: the distance from the missing targets to their closest signals and
the share of targets still missing.
"""

from dataclasses import dataclass

import numpy as np
import torch
from crl_env import CircuitEnv, VecEnv

N_EXTRAS = 3
N_CRITIC = 2


@dataclass
class Obs:
    """Raw observation of a batch of envs: padded uint64 truth tables and bool masks."""
    sig: np.ndarray
    sig_mask: np.ndarray
    tgt: np.ndarray        # missing targets
    tgt_mask: np.ndarray
    cand: np.ndarray
    cand_mask: np.ndarray
    used: np.ndarray       # fraction of the gate budget used, [B]
    n_targets: np.ndarray  # [B]
    rows: int


@dataclass
class Batch:
    sig: torch.Tensor        # [B, S, rows]
    sig_mask: torch.Tensor   # [B, S] bool
    tgt: torch.Tensor        # [B, T, rows]
    tgt_mask: torch.Tensor   # [B, T]
    cand: torch.Tensor       # [B, K, rows + N_EXTRAS]
    cand_mask: torch.Tensor  # [B, K]
    t: torch.Tensor          # [B, 1]
    critic: torch.Tensor     # [B, N_CRITIC]


def pad(lists: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    width = max(1, max(len(x) for x in lists))
    out = np.zeros((len(lists), width), dtype=np.uint64)
    mask = np.zeros((len(lists), width), dtype=bool)
    for i, x in enumerate(lists):
        out[i, : len(x)] = x
        mask[i, : len(x)] = True
    return out, mask


def unpack(raw: bytes, lens: list[int]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.array(lens)
    tables = np.frombuffer(raw, dtype="<u8").astype(np.uint64).reshape(len(lens), -1)
    return tables, np.arange(tables.shape[1]) < lengths[:, None]


def observe_envs(envs: list[CircuitEnv]) -> Obs:
    sig, sig_mask = pad([e.signals() for e in envs])
    tgt, tgt_mask = pad([e.missing() for e in envs])
    cand, cand_mask = pad([e.legal_signals() for e in envs])
    used = np.array([len(e.netlist()) / e.max_gates for e in envs], dtype=np.float32)
    n_targets = np.array([len(e.targets) for e in envs])
    return Obs(sig, sig_mask, tgt, tgt_mask, cand, cand_mask, used, n_targets, 1 << envs[0].n_in)


def observe_vec(vec: VecEnv) -> Obs:
    sig, sig_len, tgt, tgt_len, cand, cand_len, gates, n_targets = vec.observe()
    return Obs(*unpack(sig, sig_len), *unpack(tgt, tgt_len), *unpack(cand, cand_len),
               np.array(gates, dtype=np.float32) / vec.max_gates, np.array(n_targets), 1 << vec.n_in)


def bits(tables: np.ndarray, rows: int) -> np.ndarray:
    """[...] uint64 -> [..., rows] float32 of +-1."""
    shifted = tables[..., None] >> np.arange(rows, dtype=np.uint64)
    return (shifted & np.uint64(1)).astype(np.float32) * 2 - 1


def distances(a: np.ndarray, b: np.ndarray, rows: int) -> np.ndarray:
    """Hamming distance over rows between every a[:, i] and b[:, j]: [B, I, J]."""
    return np.bitwise_count(a[:, :, None] ^ b[:, None, :]).astype(np.float32) / rows


def extras(o: Obs) -> np.ndarray:
    """Per candidate: distance to the nearest missing target and to its complement, and whether it
    is a missing target. [B, K, 3]"""
    full = np.uint64((1 << o.rows) - 1)
    d = np.where(o.tgt_mask[:, None, :], distances(o.cand, o.tgt, o.rows), 1.0).min(-1)
    d_comp = np.where(o.tgt_mask[:, None, :], distances(o.cand, ~o.tgt & full, o.rows), 1.0).min(-1)
    return np.stack([d, d_comp, (d == 0).astype(np.float32)], -1)


def target_gap(o: Obs) -> np.ndarray:
    """Mean over all targets of the distance to the closest signal (0 for a built target). [B]"""
    d = np.where(o.sig_mask[:, None, :], distances(o.tgt, o.sig, o.rows), np.inf).min(-1)  # [B, T]
    return np.where(o.tgt_mask, d, 0.0).sum(-1) / o.n_targets


def potential(o: Obs) -> np.ndarray:
    """Shaping potential phi = -target_gap. [B]"""
    return -target_gap(o)


def to_batch(o: Obs, use_extras: bool = True) -> Batch:
    ext = extras(o) if use_extras else np.zeros((*o.cand.shape, N_EXTRAS), np.float32)
    critic = np.stack([target_gap(o), o.tgt_mask.sum(-1) / o.n_targets], -1).astype(np.float32)
    return Batch(
        sig=torch.from_numpy(bits(o.sig, o.rows)),
        sig_mask=torch.from_numpy(o.sig_mask),
        tgt=torch.from_numpy(bits(o.tgt, o.rows)),
        tgt_mask=torch.from_numpy(o.tgt_mask),
        cand=torch.from_numpy(np.concatenate([bits(o.cand, o.rows), ext], -1)),
        cand_mask=torch.from_numpy(o.cand_mask),
        t=torch.from_numpy(o.used[:, None]),
        critic=torch.from_numpy(critic),
    )


def featurize(envs: list[CircuitEnv], use_extras: bool = True) -> Batch:
    return to_batch(observe_envs(envs), use_extras)
