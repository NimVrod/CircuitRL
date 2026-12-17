"""Minimal A2C on one target: whole episodes, no discounting, several episodes per update."""

import argparse
import math
import time
from dataclasses import dataclass, field

import torch
from crl_env import CircuitEnv

from agent.a2c.features import observe
from agent.a2c.model import ActorCritic


@dataclass
class Episode:
    log_probs: list[torch.Tensor] = field(default_factory=list)  # of the chosen action, per step
    values: list[torch.Tensor] = field(default_factory=list)  # critic estimate, per step
    entropies: list[torch.Tensor] = field(default_factory=list)  # policy entropy / ln(num_legal), per step
    rewards: list[float] = field(default_factory=list)
    solved: bool = False
    gates: int = 0


def play_episode(env: CircuitEnv, model: ActorCritic, greedy: bool = False) -> Episode:
    """Plays one episode from reset; greedy takes the highest-scored action instead of sampling."""
    env.reset()
    episode = Episode()
    while not env.done:
        action_scores, value = model(observe(env))
        policy = torch.distributions.Categorical(logits=action_scores)
        action = action_scores.argmax() if greedy else policy.sample()
        num_legal = action_scores.shape[0]
        # divided by ln(num_legal) so the entropy is between 0 and 1 however many actions there are
        entropy = policy.entropy() / math.log(num_legal) if num_legal > 1 else torch.zeros(())
        reward, _, _ = env.step_index(int(action.item()))
        episode.log_probs.append(policy.log_prob(action))
        episode.values.append(value)
        episode.entropies.append(entropy)
        episode.rewards.append(reward)
    episode.solved = env.solved()
    episode.gates = len(env.netlist())
    return episode


def returns_to_go(rewards: list[float]) -> list[float]:
    """Sum of the rewards from each step to the end of the episode (no discounting)."""
    returns = []
    total = 0.0
    for reward in reversed(rewards):
        total += reward
        returns.append(total)
    return returns[::-1]


@dataclass
class Losses:
    policy: float
    value: float
    entropy: float


def update(model: ActorCritic, optimizer: torch.optim.Optimizer, episodes: list[Episode],
           value_coef: float, entropy_coef: float) -> Losses:
    """One A2C update from all steps of the given episodes."""
    log_probs = torch.stack([log_prob for episode in episodes for log_prob in episode.log_probs])
    values = torch.stack([value for episode in episodes for value in episode.values])
    entropies = torch.stack([entropy for episode in episodes for entropy in episode.entropies])
    returns = torch.tensor([ret for episode in episodes for ret in returns_to_go(episode.rewards)])

    # advantage: how much better the episode went from this step than the critic expected
    advantages = returns - values.detach()
    policy_loss = -(advantages * log_probs).mean()
    value_loss = ((returns - values) ** 2).mean()
    entropy_bonus = entropies.mean()
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return Losses(policy_loss.item(), value_loss.item(), entropy_bonus.item())


def train(env: CircuitEnv, model: ActorCritic, updates: int, episodes_per_update: int, learning_rate: float,
          value_coef: float, entropy_coef: float, log_every: int) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    start_time = time.perf_counter()
    for update_number in range(1, updates + 1):
        episodes = [play_episode(env, model) for _ in range(episodes_per_update)]
        losses = update(model, optimizer, episodes, value_coef, entropy_coef)

        if update_number % log_every == 0 or update_number == updates:
            solved_episodes = [episode for episode in episodes if episode.solved]
            solve_rate = len(solved_episodes) / len(episodes)
            mean_gates = sum(episode.gates for episode in solved_episodes) / max(1, len(solved_episodes))
            with torch.no_grad():
                greedy_episode = play_episode(env, model, greedy=True)
            greedy_result = f"solved in {greedy_episode.gates} gates" if greedy_episode.solved else "not solved"
            print(f"update {update_number:4d} | sampled: solved {solve_rate:4.0%}, mean gates {mean_gates:4.1f} | "
                  f"greedy: {greedy_result:20s} | entropy {losses.entropy:.2f}, value loss {losses.value:.3f} | "
                  f"{time.perf_counter() - start_time:5.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-in", type=int, default=3)
    parser.add_argument("--target", type=lambda text: int(text, 0), default=0xCA)
    parser.add_argument("--max-gates", type=int, default=15)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # the network is small: one thread is faster than several
    env = CircuitEnv(args.n_in, [args.target], args.max_gates)
    model = ActorCritic(rows=1 << args.n_in, hidden_size=args.hidden_size)
    train(env, model, args.updates, args.episodes_per_update, args.learning_rate,
          args.value_coef, args.entropy_coef, args.log_every)


if __name__ == "__main__":
    main()
