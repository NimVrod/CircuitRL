"""A2C on many targets: a new target every episode, whole episodes, no discounting."""

import argparse
import csv
import math
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from crl_env import CircuitEnv

from agent.a2c.curriculum import Curriculum, load_test_targets, random_circuit
from agent.a2c.features import N_EXTRAS, observe
from agent.a2c.model import ActorCritic
from agent.a2c.targets import split_targets

LOG_COLUMNS = ["update", "episodes", "wall_seconds", "sampled_solve_rate", "sampled_mean_gates", "greedy_solve_rate",
               "greedy_mean_gates", "entropy", "value_loss", "policy_loss", "curriculum_k"]


@dataclass
class Episode:
    log_probs: list[torch.Tensor] = field(default_factory=list)  # of the chosen action, per step
    values: list[torch.Tensor] = field(default_factory=list)  # critic estimate, per step
    entropies: list[torch.Tensor] = field(default_factory=list)  # policy entropy / ln(num_legal), per step
    rewards: list[float] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)  # target_distance per state from reset (if tracked)
    best_match: float = 0.0  # best_match_share at the end (if tracked)
    solved: bool = False
    gates: int = 0
    circuit_gates: int | None = None  # size of the random circuit the target came from (curriculum only)


def row_differences(env: CircuitEnv) -> np.ndarray:
    """Share of rows differing between each signal and each target: [num_signals, num_targets]."""
    signals = np.array(env.signals(), dtype=np.uint64)[:, None]
    targets = np.array(env.targets, dtype=np.uint64)[None, :]
    return np.bitwise_count(signals ^ targets) / (1 << env.n_in)


def target_distance(env: CircuitEnv) -> float:
    """Mean over targets of the smallest share of differing rows between the target and any signal or its
    complement (0 when every target is built)."""
    differences = row_differences(env)
    return float(np.minimum(differences, 1 - differences).min(axis=0).mean())


def best_match_share(env: CircuitEnv) -> float:
    """Mean over targets of the largest share of rows any signal gets right."""
    return float((1 - row_differences(env)).max(axis=0).mean())


def play_episode(env: CircuitEnv, model: ActorCritic, greedy: bool = False, track_distances: bool = False) -> Episode:
    """Plays one episode from reset; greedy takes the highest-scored action instead of sampling."""
    env.reset()
    episode = Episode()
    if track_distances:
        episode.distances.append(target_distance(env))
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
        if track_distances:
            episode.distances.append(target_distance(env))
    episode.solved = env.solved()
    episode.gates = len(env.netlist())
    if track_distances:
        episode.best_match = best_match_share(env)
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
class RewardOptions:
    shaping: bool = False  # add phi(s') - phi(s), phi = -target_distance, phi = 0 in every terminal state
    partial_credit: float = 0.0  # unsolved episodes get partial_credit * best_match_share as a last reward

    @property
    def needs_distances(self) -> bool:
        return self.shaping or self.partial_credit > 0


def training_rewards(episode: Episode, options: RewardOptions) -> list[float]:
    """The env rewards plus the optional partial credit and shaping."""
    rewards = list(episode.rewards)
    if options.partial_credit > 0 and not episode.solved:
        rewards[-1] += options.partial_credit * episode.best_match
    if options.shaping:
        potentials = [-distance for distance in episode.distances]
        potentials[-1] = 0.0  # the last state is terminal (solved or out of gates)
        rewards = [reward + potentials[step + 1] - potentials[step] for step, reward in enumerate(rewards)]
    return rewards


def gae_advantages(rewards: list[float], values: list[float], gae_lambda: float) -> tuple[list[float], list[float]]:
    """Generalized advantage estimation for one episode (gamma = 1): A_t = sum over l of lambda^l * delta_(t+l),
    delta_t = r_t + V(s_(t+1)) - V(s_t), with V = 0 after the last step. Returns the advantages and the critic
    targets A_t + V(s_t) (the lambda-returns)."""
    advantages = [0.0] * len(rewards)
    next_value, next_advantage = 0.0, 0.0
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + next_value - values[step]
        next_advantage = delta + gae_lambda * next_advantage
        advantages[step] = next_advantage
        next_value = values[step]
    return advantages, [advantage + value for advantage, value in zip(advantages, values)]


@dataclass
class Losses:
    policy: float
    value: float
    entropy: float


@dataclass
class UpdateOptions:
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    advantage: str = "monte-carlo"  # or "gae"
    gae_lambda: float = 0.95
    rewards: RewardOptions = field(default_factory=RewardOptions)


def update(model: ActorCritic, optimizer: torch.optim.Optimizer, episodes: list[Episode],
           options: UpdateOptions) -> Losses:
    """One A2C update from all steps of the given episodes."""
    log_probs = torch.stack([log_prob for episode in episodes for log_prob in episode.log_probs])
    values = torch.stack([value for episode in episodes for value in episode.values])
    entropies = torch.stack([entropy for episode in episodes for entropy in episode.entropies])
    rewards = [training_rewards(episode, options.rewards) for episode in episodes]
    if options.advantage == "monte-carlo":
        value_targets = torch.tensor([ret for episode_rewards in rewards for ret in returns_to_go(episode_rewards)])
        # advantage: how much better the episode went from this step than the critic expected
        advantages = value_targets - values.detach()
    else:
        advantage_list, value_target_list = [], []
        for episode, episode_rewards in zip(episodes, rewards):
            episode_advantages, episode_value_targets = gae_advantages(
                episode_rewards, [value.item() for value in episode.values], options.gae_lambda)
            advantage_list += episode_advantages
            value_target_list += episode_value_targets
        advantages = torch.tensor(advantage_list)
        value_targets = torch.tensor(value_target_list)
    policy_loss = -(advantages * log_probs).mean()
    value_loss = ((value_targets - values) ** 2).mean()
    entropy_bonus = entropies.mean()
    loss = policy_loss + options.value_coef * value_loss - options.entropy_coef * entropy_bonus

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
    mean_gates = sum(solved_gates) / len(solved_gates) if solved_gates else float("nan")
    return len(solved_gates) / len(targets), mean_gates


MODEL_OPTIONS = ["hidden_size", "encoder_layers", "head_layers", "distance_extras"]


def model_from_checkpoint(checkpoint: dict) -> ActorCritic:
    """Rebuilds the saved model; checkpoints without options are the default network."""
    options = checkpoint.get("options", {})
    model = ActorCritic(rows=1 << checkpoint["n_in"], hidden_size=checkpoint["hidden_size"],
                        encoder_layers=options.get("encoder_layers", 2), head_layers=options.get("head_layers", 1),
                        distance_extras=options.get("distance_extras", True))
    model.load_state_dict(checkpoint["state_dict"])
    return model


def widen_state_dict(old_state: dict[str, torch.Tensor], old_rows: int, new_model: ActorCritic,
                     generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Weights of a model for 2x more truth-table rows (one more input) from a trained smaller model.

    Row r of the bigger table is row r of the smaller one with the new input 0, and row r + old_rows with it 1.
    The truth-table columns W of the first layers become [W/2 + noise, W/2 - noise]: a function that ignores the
    new input then gets the same first-layer output as before, and the noise (std 5% of W's) lets the network
    tell the new input from its complement. The 2 candidate extras keep their weights; the value head is new.
    """
    new_state = new_model.state_dict()
    widened = {}
    for name, weight in old_state.items():
        if name.startswith("value_head."):
            continue
        if name in ("signal_encoder.0.weight", "target_encoder.0.weight", "candidate_layer.weight"):
            table_columns = weight[:, :old_rows]
            noise = torch.randn(table_columns.shape, generator=generator) * 0.05 * table_columns.std()
            weight = torch.cat([table_columns / 2 + noise, table_columns / 2 - noise, weight[:, old_rows:]], dim=1)
        widened[name] = weight
    for name, weight in new_state.items():
        if name.startswith("value_head."):
            widened[name] = weight
    return widened


def write_checkpoint(path: str, checkpoint: dict) -> None:
    """Saves atomically, so a crash while saving keeps the previous checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)


class LogWindow:
    """Training numbers summed since the last log row."""

    def __init__(self):
        self.episodes: list[Episode] = []
        self.losses: list[Losses] = []

    def add(self, episodes: list[Episode], losses: Losses) -> None:
        self.episodes += episodes
        self.losses.append(losses)

    def row(self) -> dict[str, float]:
        solved = [episode for episode in self.episodes if episode.solved]
        return {
            "sampled_solve_rate": len(solved) / max(1, len(self.episodes)),
            "sampled_mean_gates": sum(episode.gates for episode in solved) / len(solved) if solved else float("nan"),
            "entropy": sum(losses.entropy for losses in self.losses) / max(1, len(self.losses)),
            "value_loss": sum(losses.value for losses in self.losses) / max(1, len(self.losses)),
            "policy_loss": sum(losses.policy for losses in self.losses) / max(1, len(self.losses)),
        }


def open_log_csv(path: str | None, resumed_update: int):
    """Opens the CSV log for appending; on resume drops rows written after the checkpoint."""
    if path is None:
        return None, None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    kept_rows = []
    if resumed_update > 0 and os.path.exists(path):
        with open(path) as file:
            kept_rows = [row for row in csv.DictReader(file) if int(row["update"]) <= resumed_update]
    file = open(path, "w", newline="", buffering=1)  # line buffered: every row reaches the disk
    writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS)
    writer.writeheader()
    writer.writerows(kept_rows)
    file.flush()
    return file, writer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-in", type=int, default=3)
    parser.add_argument("--targets", type=lambda text: int(text, 0), nargs="*",
                        help="train on these targets; default: the train split of all functions")
    parser.add_argument("--max-gates", type=int, default=15)
    parser.add_argument("--gate-cost", type=float, default=0.05, help="reward -gate_cost per gate")
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--encoder-layers", type=int, default=2, help="layers of the signal and target encoders")
    parser.add_argument("--head-layers", type=int, default=1, help="hidden layers of the actor and critic heads")
    parser.add_argument("--no-distance-extras", action="store_true", help="set the 2 candidate extras to 0")
    parser.add_argument("--advantage", choices=["monte-carlo", "gae"], default="monte-carlo")
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--shaping", action="store_true", help="potential-based shaping with phi = -distance")
    parser.add_argument("--partial-credit", type=float, default=0.0,
                        help="unsolved episodes get this times the best share of matching rows")
    parser.add_argument("--curriculum", action="store_true",
                        help="train on random circuits of growing size k instead of a fixed target list")
    parser.add_argument("--curriculum-min-k", type=int, default=2)
    parser.add_argument("--curriculum-max-k", type=int, help="default: 8 for 4 inputs, 12 for 5")
    parser.add_argument("--curriculum-uniform-from-k", type=int, default=0,
                        help="mix in uniformly random functions from this k on; default: the max k")
    parser.add_argument("--test-targets", help="test set file; its groups are never trained on (curriculum)")
    parser.add_argument("--init-from", help="warm start from a model for the same inputs, or one input less (widened)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--log-csv", help="also write the log rows to this CSV")
    parser.add_argument("--checkpoint-minutes", type=float, default=10.0, help="save a resumable checkpoint this often")
    parser.add_argument("--resume", action="store_true", help="continue from --save if it exists")
    parser.add_argument("--time-limit-hours", type=float, help="save and stop once training has run this long")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default="results/a2c_n3.pt", help="where to save the trained model")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # the network is small; one thread is faster than several
    rng = random.Random(args.seed)
    n_in, max_gates = args.n_in, args.max_gates
    model = ActorCritic(rows=1 << n_in, hidden_size=args.hidden_size, encoder_layers=args.encoder_layers,
                        head_layers=args.head_layers, distance_extras=not args.no_distance_extras)
    update_options = UpdateOptions(args.value_coef, args.entropy_coef, args.advantage, args.gae_lambda,
                                   RewardOptions(args.shaping, args.partial_credit))

    curriculum = None
    if args.curriculum:
        held_out = set()
        if args.test_targets:
            test_n_in, test_targets = load_test_targets(args.test_targets)
            assert test_n_in == n_in, f"test targets are for {test_n_in} inputs"
            held_out = {int(entry["canonical"], 16) for entry in test_targets}
        curriculum = Curriculum(n_in, args.curriculum_min_k, args.curriculum_max_k or {4: 8, 5: 12}.get(n_in, 8),
                                held_out, uniform_from_k=args.curriculum_uniform_from_k)
        # fixed train targets for greedy progress logs: 20 random circuits of sizes spread over the whole range
        progress_rng = random.Random(args.seed + 1)
        progress_targets = []
        while len(progress_targets) < 20:
            table = random_circuit(n_in, 1 + len(progress_targets) % curriculum.max_gates, progress_rng)
            if table is not None and curriculum.canonicalizer.canonical(table) not in held_out:
                progress_targets.append(table)
        targets = []
    else:
        targets = args.targets or split_targets(n_in)[0]
        progress_targets = rng.sample(targets, min(20, len(targets)))  # fixed sample for greedy progress logs

    if args.init_from:
        smaller = torch.load(args.init_from, weights_only=False)
        if smaller["n_in"] == n_in:  # continue training a model for the same inputs (new optimizer)
            model.load_state_dict(smaller["state_dict"])
        else:
            assert smaller["n_in"] == n_in - 1, "warm start needs a model for the same inputs or one input less"
            model.load_state_dict(widen_state_dict(smaller["state_dict"], 1 << smaller["n_in"], model,
                                                   torch.Generator().manual_seed(args.seed)))
        print(f"warm start from {args.init_from} (update {smaller.get('update', '?')})")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_update, episodes_done, wall_before = 0, 0, 0.0
    if args.resume and os.path.exists(args.save):
        checkpoint = torch.load(args.save, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_update, episodes_done, wall_before = checkpoint["update"], checkpoint["episodes"], checkpoint["wall_seconds"]
        rng.setstate(checkpoint["rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if curriculum is not None:
            curriculum.load_state(checkpoint["curriculum"])
        print(f"resumed from {args.save} at update {start_update}")

    def save(update_number: int, wall_seconds: float) -> None:
        options = {key: value for key, value in vars(args).items()}
        options["distance_extras"] = not args.no_distance_extras
        write_checkpoint(args.save, {
            "state_dict": model.state_dict(), "n_in": n_in, "hidden_size": args.hidden_size, "max_gates": max_gates,
            "options": options, "optimizer": optimizer.state_dict(), "update": update_number,
            "episodes": episodes_done, "wall_seconds": wall_seconds, "rng_state": rng.getstate(),
            "torch_rng_state": torch.get_rng_state(), "curriculum": curriculum.state() if curriculum else None,
        })

    log_file, log_writer = open_log_csv(args.log_csv, start_update)
    start_time = time.perf_counter()
    last_checkpoint = start_time
    window = LogWindow()
    update_number = start_update
    for update_number in range(start_update + 1, args.updates + 1):
        episodes = []
        for _ in range(args.episodes_per_update):
            if curriculum is not None:
                target, circuit_gates = curriculum.sample(rng)
            else:
                target, circuit_gates = rng.choice(targets), None
            env = CircuitEnv(n_in, [target], max_gates, gate_cost=args.gate_cost)
            episode = play_episode(env, model, track_distances=update_options.rewards.needs_distances)
            episode.circuit_gates = circuit_gates
            episodes.append(episode)
        losses = update(model, optimizer, episodes, update_options)
        episodes_done += len(episodes)
        window.add(episodes, losses)
        if curriculum is not None:
            for episode in episodes:
                if curriculum.record(episode.circuit_gates, episode.solved):
                    print(f"update {update_number}: curriculum k raised to {curriculum.k}", flush=True)

        wall_seconds = wall_before + time.perf_counter() - start_time
        time_is_up = args.time_limit_hours is not None and wall_seconds > 3600 * args.time_limit_hours
        if update_number % args.log_every == 0 or update_number == args.updates or time_is_up:
            row = window.row()
            window = LogWindow()
            greedy_solve_rate, greedy_gates = greedy_results(progress_targets, model, n_in, max_gates)
            row.update(update=update_number, episodes=episodes_done, wall_seconds=round(wall_seconds, 1),
                       greedy_solve_rate=greedy_solve_rate, greedy_mean_gates=greedy_gates,
                       curriculum_k=curriculum.k if curriculum else "")
            if log_writer is not None:
                log_writer.writerow({key: round(value, 4) if isinstance(value, float) else value
                                     for key, value in row.items()})
            print(f"update {update_number:5d} | sampled: solved {row['sampled_solve_rate']:4.0%}, mean gates "
                  f"{row['sampled_mean_gates']:4.1f} | greedy on {len(progress_targets)} train targets: solved "
                  f"{greedy_solve_rate:4.0%}, mean gates {greedy_gates:4.1f} | entropy {row['entropy']:.2f}, "
                  f"value loss {row['value_loss']:.3f}" + (f" | k {curriculum.k}" if curriculum else "") +
                  f" | {wall_seconds:5.0f} s", flush=True)
        if time_is_up:
            print(f"time limit reached at update {update_number}", flush=True)
            break
        if time.perf_counter() - last_checkpoint > 60 * args.checkpoint_minutes:
            save(update_number, wall_seconds)
            last_checkpoint = time.perf_counter()

    save(update_number, wall_before + time.perf_counter() - start_time)
    if log_file is not None:
        log_file.close()
    print(f"saved model to {args.save}")


if __name__ == "__main__":
    main()
