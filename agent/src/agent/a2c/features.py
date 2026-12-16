"""Turns env states into padded tensors for the policy network.

Every truth table becomes a +-1 vector with one entry per row. A state is three sets of such vectors
(existing signals, missing targets, candidates = the signal each legal action would add) and the
fraction of the gate budget used. Candidates may carry extra features relating them to the targets.
"""

from dataclasses import dataclass

import numpy as np
import torch
from crl_env import CircuitEnv

N_EXTRAS = 3


@dataclass
class Batch:
    sig: torch.Tensor        # [B, S, rows]
    sig_mask: torch.Tensor   # [B, S] bool
    tgt: torch.Tensor        # [B, T, rows]
    tgt_mask: torch.Tensor   # [B, T]
    cand: torch.Tensor       # [B, K, rows + N_EXTRAS]
    cand_mask: torch.Tensor  # [B, K]
    t: torch.Tensor          # [B, 1]


def pad(lists: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    width = max(1, max(len(x) for x in lists))
    out = np.zeros((len(lists), width), dtype=np.uint64)
    mask = np.zeros((len(lists), width), dtype=bool)
    for i, x in enumerate(lists):
        out[i, : len(x)] = x
        mask[i, : len(x)] = True
    return out, mask


def bits(tables: np.ndarray, rows: int) -> np.ndarray:
    """[...] uint64 -> [..., rows] float32 of +-1."""
    shifted = tables[..., None] >> np.arange(rows, dtype=np.uint64)
    return (shifted & np.uint64(1)).astype(np.float32) * 2 - 1


def extras(cand: np.ndarray, tgt: np.ndarray, tgt_mask: np.ndarray, rows: int) -> np.ndarray:
    """Per candidate: Hamming distance to the nearest missing target and to its complement, both
    over rows, and whether it is a missing target. [B, K, 3]"""
    full = np.uint64((1 << rows) - 1)
    d = np.bitwise_count(cand[:, :, None] ^ tgt[:, None, :]).astype(np.float32) / rows  # [B, K, T]
    d_comp = np.bitwise_count(cand[:, :, None] ^ (~tgt[:, None, :] & full)).astype(np.float32) / rows
    d = np.where(tgt_mask[:, None, :], d, 1.0)
    d_comp = np.where(tgt_mask[:, None, :], d_comp, 1.0)
    nearest = d.min(-1)
    return np.stack([nearest, d_comp.min(-1), (nearest == 0).astype(np.float32)], -1)


def featurize(envs: list[CircuitEnv], use_extras: bool = True) -> Batch:
    rows = 1 << envs[0].n_in
    sig, sig_mask = pad([e.signals() for e in envs])
    tgt, tgt_mask = pad([e.missing() for e in envs])
    cand, cand_mask = pad([e.legal_signals() for e in envs])
    ext = extras(cand, tgt, tgt_mask, rows) if use_extras else np.zeros((*cand.shape, N_EXTRAS), np.float32)
    t = np.array([[len(e.netlist()) / e.max_gates] for e in envs], dtype=np.float32)
    return Batch(
        sig=torch.from_numpy(bits(sig, rows)),
        sig_mask=torch.from_numpy(sig_mask),
        tgt=torch.from_numpy(bits(tgt, rows)),
        tgt_mask=torch.from_numpy(tgt_mask),
        cand=torch.from_numpy(np.concatenate([bits(cand, rows), ext], -1)),
        cand_mask=torch.from_numpy(cand_mask),
        t=torch.from_numpy(t),
    )
