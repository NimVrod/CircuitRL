"""Env states as padded tensors: truth tables become +-1 vectors, one entry per row."""

from dataclasses import dataclass

import numpy as np
import torch
from crl_env import CircuitEnv, VecEnv

N_EXTRAS = 3
N_CRITIC = 2


@dataclass
class Obs:
    """Padded uint64 truth tables with masks."""
    sig: np.ndarray
    sig_mask: np.ndarray
    tgt: np.ndarray  # missing targets
    tgt_mask: np.ndarray
    cand: np.ndarray
    cand_mask: np.ndarray
    used: np.ndarray  # share of the gate budget used
    n_targets: np.ndarray
    rows: int


@dataclass
class Batch:
    sig: torch.Tensor  # [B, S, rows]
    sig_mask: torch.Tensor
    tgt: torch.Tensor  # [B, T, rows]
    tgt_mask: torch.Tensor
    cand: torch.Tensor  # [B, K, rows + N_EXTRAS]
    cand_mask: torch.Tensor
    t: torch.Tensor  # [B, 1]
    critic: torch.Tensor  # [B, N_CRITIC]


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


def bits(tables: np.ndarray, rows: int, width: int | None = None) -> np.ndarray:
    """uint64 tables -> +-1 floats, one per row; zero-padded to width rows."""
    shifted = tables[..., None] >> np.arange(rows, dtype=np.uint64)
    out = (shifted & np.uint64(1)).astype(np.float32) * 2 - 1
    if width is not None and width > rows:
        out = np.concatenate([out, np.zeros((*out.shape[:-1], width - rows), np.float32)], -1)
    return out


def distances(a: np.ndarray, b: np.ndarray, rows: int) -> np.ndarray:
    """Share of rows where a[:, i] and b[:, j] differ: [B, I, J]."""
    return np.bitwise_count(a[:, :, None] ^ b[:, None, :]).astype(np.float32) / rows


def extras(o: Obs) -> np.ndarray:
    """Per candidate: distance to the nearest missing target, to its complement, and is-target."""
    full = np.uint64((1 << o.rows) - 1)
    d = np.where(o.tgt_mask[:, None, :], distances(o.cand, o.tgt, o.rows), 1.0).min(-1)
    d_comp = np.where(o.tgt_mask[:, None, :], distances(o.cand, ~o.tgt & full, o.rows), 1.0).min(-1)
    return np.stack([d, d_comp, (d == 0).astype(np.float32)], -1)


def target_gap(o: Obs) -> np.ndarray:
    """Mean distance from each target to its closest signal."""
    d = np.where(o.sig_mask[:, None, :], distances(o.tgt, o.sig, o.rows), np.inf).min(-1)  # [B, T]
    return np.where(o.tgt_mask, d, 0.0).sum(-1) / o.n_targets


def potential(o: Obs) -> np.ndarray:
    """Shaping potential."""
    return -target_gap(o)


def to_batch(o: Obs, use_extras: bool = True, width: int | None = None) -> Batch:
    """width: pad truth tables to this many rows so one net can serve several input counts."""
    ext = extras(o) if use_extras else np.zeros((*o.cand.shape, N_EXTRAS), np.float32)
    critic = np.stack([target_gap(o), o.tgt_mask.sum(-1) / o.n_targets], -1).astype(np.float32)
    return Batch(
        sig=torch.from_numpy(bits(o.sig, o.rows, width)),
        sig_mask=torch.from_numpy(o.sig_mask),
        tgt=torch.from_numpy(bits(o.tgt, o.rows, width)),
        tgt_mask=torch.from_numpy(o.tgt_mask),
        cand=torch.from_numpy(np.concatenate([bits(o.cand, o.rows, width), ext], -1)),
        cand_mask=torch.from_numpy(o.cand_mask),
        t=torch.from_numpy(o.used[:, None]),
        critic=torch.from_numpy(critic),
    )


def featurize(envs: list[CircuitEnv], use_extras: bool = True, width: int | None = None) -> Batch:
    return to_batch(observe_envs(envs), use_extras, width)
