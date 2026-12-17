"""Actor-critic network for one input size: scores every legal action and estimates the state value."""

import torch
from torch import nn

from agent.a2c.features import N_EXTRAS, Observation


def mean_and_max(encoded: torch.Tensor) -> torch.Tensor:
    """Pool a set of encoded truth tables [count, size] into one [2 * size] vector; zeros for an empty set."""
    if encoded.shape[0] == 0:
        return torch.zeros(2 * encoded.shape[1])
    return torch.cat([encoded.mean(dim=0), encoded.max(dim=0).values])


class ActorCritic(nn.Module):
    def __init__(self, rows: int, hidden_size: int = 64, encoder_layers: int = 2, head_layers: int = 1,
                 distance_extras: bool = True):
        super().__init__()
        self.rows = rows
        self.distance_extras = distance_extras  # False: the candidate extras are set to 0
        # signal and target encoders: encoder_layers layers of hidden_size each
        # (each network is built in full before the next, so the default sizes get the same initial weights as before)
        signal_layers: list[nn.Module] = [nn.Linear(rows, hidden_size), nn.ReLU()]
        for _ in range(encoder_layers - 1):
            signal_layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
        self.signal_encoder = nn.Sequential(*signal_layers)
        target_layers: list[nn.Module] = [nn.Linear(rows, hidden_size), nn.ReLU()]
        for _ in range(encoder_layers - 1):
            target_layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
        self.target_encoder = nn.Sequential(*target_layers)
        # pooled signals (mean + max) + pooled targets (mean + max) + budget_used -> one state vector
        self.state_layer = nn.Sequential(nn.Linear(4 * hidden_size + 1, hidden_size), nn.ReLU())
        self.candidate_layer = nn.Linear(rows + N_EXTRAS, hidden_size)
        self.state_to_candidate = nn.Linear(hidden_size, hidden_size, bias=False)
        # actor and critic heads: head_layers hidden layers each, then one output
        score_layers: list[nn.Module] = [nn.ReLU()]
        for _ in range(head_layers):
            score_layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
        self.score_head = nn.Sequential(*score_layers, nn.Linear(hidden_size, 1))
        value_layers: list[nn.Module] = []
        for _ in range(head_layers):
            value_layers += [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
        self.value_head = nn.Sequential(*value_layers, nn.Linear(hidden_size, 1))

    def forward(self, observation: Observation) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns one score per legal action and the state value []."""
        signals = torch.from_numpy(observation.signals)
        missing_targets = torch.from_numpy(observation.missing_targets)
        candidates = torch.from_numpy(observation.candidates)
        if not self.distance_extras:
            candidates = torch.cat([candidates[:, :self.rows], torch.zeros(candidates.shape[0], N_EXTRAS)], dim=1)
        if signals.shape[1] != self.rows:
            raise ValueError(f"model is built for {self.rows} rows, observation has {signals.shape[1]}")

        pooled_signals = mean_and_max(self.signal_encoder(signals))
        pooled_targets = mean_and_max(self.target_encoder(missing_targets))
        budget_used = torch.tensor([observation.budget_used], dtype=torch.float32)
        state = self.state_layer(torch.cat([pooled_signals, pooled_targets, budget_used]))

        # each candidate is judged together with the state: [num_legal, hidden_size]
        candidate_hidden = self.candidate_layer(candidates) + self.state_to_candidate(state)
        action_scores = self.score_head(candidate_hidden).squeeze(-1)
        value = self.value_head(state).squeeze(-1)
        return action_scores, value
