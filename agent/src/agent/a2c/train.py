"""A2C on many targets: a new target every episode, whole episodes, no discounting."""

import argparse
import math
import os
import random
import time
from dataclasses import dataclass, field

import torch
from crl_env import CircuitEnv

from agent.a2c.features import observe
from agent.a2c.model import ActorCritic
from agent.a2c.targets import split_targets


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


def greedy_results(targets: list[int], model: ActorCritic, n_in: int, max_gates: int) -> tuple[float, float]:
    """Share of targets greedy play solves, and its mean gate count on the solved ones."""
    solved_gates = []
    with torch.no_grad():
        for target in targets:
            episode = play_episode(CircuitEnv(n_in, [target], max_gates), model, greedy=True)
            if episode.solved:
                solved_gates.append(episode.gates)
    return len(solved_gates) / len(targets), sum(solved_gates) / max(1, len(solved_gates))


def train(targets: list[int], model: ActorCritic, n_in: int, max_gates: int, updates: int, episodes_per_update: int,
          learning_rate: float, value_coef: float, entropy_coef: float, log_every: int, seed: int) -> None:
    rng = random.Random(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    progress_targets = rng.sample(targets, min(20, len(targets)))  # fixed sample for greedy progress logs
    start_time = time.perf_counter()
    for update_number in range(1, updates + 1):
        episodes = [play_episode(CircuitEnv(n_in, [rng.choice(targets)], max_gates), model)
                    for _ in range(episodes_per_update)]
        losses = update(model, optimizer, episodes, value_coef, entropy_coef)

        if update_number % log_every == 0 or update_number == updates:
            solved_episodes = [episode for episode in episodes if episode.solved]
            solve_rate = len(solved_episodes) / len(episodes)
            mean_gates = sum(episode.gates for episode in solved_episodes) / max(1, len(solved_episodes))
            greedy_solve_rate, greedy_gates = greedy_results(progress_targets, model, n_in, max_gates)
            print(f"update {update_number:5d} | sampled: solved {solve_rate:4.0%}, mean gates {mean_gates:4.1f} | "
                  f"greedy on {len(progress_targets)} train targets: solved {greedy_solve_rate:4.0%}, "
                  f"mean gates {greedy_gates:4.1f} | entropy {losses.entropy:.2f}, value loss {losses.value:.3f} | "
                  f"{time.perf_counter() - start_time:5.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-in", type=int, default=3)
    parser.add_argument("--targets", type=lambda text: int(text, 0), nargs="*",
                        help="train on these targets; default: the train split of all functions")
    parser.add_argument("--max-gates", type=int, default=15)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default="results/a2c_n3.pt", help="where to save the trained model")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # the network is small; one thread is faster than several
    targets = args.targets or split_targets(args.n_in)[0]
    model = ActorCritic(rows=1 << args.n_in, hidden_size=args.hidden_size)
    train(targets, model, args.n_in, args.max_gates, args.updates, args.episodes_per_update, args.learning_rate,
          args.value_coef, args.entropy_coef, args.log_every, args.seed)

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_in": args.n_in, "hidden_size": args.hidden_size,
                "max_gates": args.max_gates}, args.save)
    print(f"saved model to {args.save}")


if __name__ == "__main__":
    main()
