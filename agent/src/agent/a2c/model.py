"""Actor-critic: one logit per candidate, one value per state."""

import torch
from torch import nn

from agent.a2c.features import N_CRITIC, N_EXTRAS, Batch


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max over masked rows; 0 for an empty set."""
    x = x.masked_fill(~mask[..., None], float("-inf")).amax(1)
    return torch.nan_to_num(x, neginf=0.0)


class ActorCritic(nn.Module):
    def __init__(self, rows: int, hidden: int = 64, critic_features: bool = False):
        super().__init__()
        self.critic_features = critic_features
        self.rows = rows
        self.sig = mlp(rows, hidden, hidden)
        self.tgt = mlp(rows, hidden, hidden)
        self.state = nn.Sequential(mlp(2 * hidden + 1, hidden), nn.ReLU())
        # W1 cand + W2 state: the state term is computed once per env.
        self.cand_in = nn.Linear(rows + N_EXTRAS, hidden)
        self.state_in = nn.Linear(hidden, hidden, bias=False)
        self.cand_out = nn.Sequential(nn.ReLU(), mlp(hidden, hidden, 1))
        self.value = mlp(hidden + (N_CRITIC if critic_features else 0), hidden, 1)

    def forward(self, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        s = masked_max(self.sig(b.sig), b.sig_mask)
        g = masked_max(self.tgt(b.tgt), b.tgt_mask)
        state = self.state(torch.cat([s, g, b.t], -1))  # [B, h]
        x = self.cand_in(b.cand) + self.state_in(state)[:, None, :]  # [B, K, h]
        logits = self.cand_out(x).squeeze(-1).masked_fill(~b.cand_mask, float("-inf"))
        v_in = torch.cat([state, b.critic], -1) if self.critic_features else state
        return logits, self.value(v_in).squeeze(-1)


def widen_state_dict(sd: dict, old_rows: int, new_rows: int) -> dict:
    """Pads the truth-table inputs of a net trained on old_rows rows to new_rows. The new inputs start at
    weight 0, so on the old input size the widened net computes exactly what the old one did."""
    if old_rows == new_rows:
        return sd
    out = dict(sd)
    pad = lambda w, at: torch.cat([w[:, :at], torch.zeros(w.shape[0], new_rows - old_rows), w[:, at:]], 1)  # noqa: E731
    out["sig.0.weight"] = pad(sd["sig.0.weight"], old_rows)
    out["tgt.0.weight"] = pad(sd["tgt.0.weight"], old_rows)
    out["cand_in.weight"] = pad(sd["cand_in.weight"], old_rows)  # columns: rows bits, then extras
    return out
