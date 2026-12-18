"""Imitation: trains a policy to choose the gates of the circuits Shannon/Davio decomposition builds.

The teacher is the decomposition planner (decompose.py) with a policy for fewer inputs; its circuits for random
training targets (never in the test set's groups) are replayed in the env, and the student policy learns, by
cross-entropy, to choose the teacher's next gate in every state. The value head is not trained. The result is saved
as a checkpoint that evaluate.py and train.py (--init-from) can use.
"""

import argparse
import random
import time

import torch
from crl_env import CircuitEnv

from agent.a2c.curriculum import Canonicalizer, Curriculum, load_test_targets
from agent.a2c.decompose import Planner, best_circuit, load_policy
from agent.a2c.features import observe
from agent.a2c.train import model_from_checkpoint

Demonstration = tuple[int, list[int]]  # target, the outputs of the teacher's gates in order


def make_demonstrations(n_in: int, planner: Planner, curriculum: Curriculum, count: int, max_gates: int,
                        rng: random.Random) -> list[Demonstration]:
    demonstrations = []
    while len(demonstrations) < count:
        target, _ = curriculum.sample(rng)
        env = CircuitEnv(n_in, [target], max_gates)
        attempts = [(planner.choose, planner.build_leaf, False), (planner.choose, planner.build_leaf, True)]
        circuit = best_circuit(env, attempts, prune=True)
        if circuit is not None:
            demonstrations.append((target, [output for _, _, _, output in circuit]))
    return demonstrations


def imitation_loss(model: torch.nn.Module, n_in: int, max_gates: int, demonstration: Demonstration) -> torch.Tensor:
    """Sum over the teacher's steps of -log p(teacher's gate)."""
    target, outputs = demonstration
    env = CircuitEnv(n_in, [target], max_gates)
    losses = []
    for output in outputs:
        action = env.legal_signals().index(output)
        action_scores, _ = model(observe(env))
        losses.append(-torch.log_softmax(action_scores, dim=0)[action])
        env.step_index(action)
    assert env.solved()
    return torch.stack(losses).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="results/runs/main_n5_scratch/checkpoint.pt",
                        help="the student to start from")
    parser.add_argument("--teacher-model", default="results/runs/exp/baseline__default__s0/checkpoint.pt",
                        help="the policy that builds the teacher's last cofactors")
    parser.add_argument("--teacher-levels", type=int, default=4, help="the teacher planner's most splits")
    parser.add_argument("--test-targets", default="results/test_targets_n5.json")
    parser.add_argument("--demonstrations", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16, help="demonstrations per optimizer step")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--save", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    checkpoint = torch.load(args.model, weights_only=False)
    n_in, max_gates = checkpoint["n_in"], checkpoint["max_gates"]
    model = model_from_checkpoint(checkpoint)

    _, entries = load_test_targets(args.test_targets)
    canonicalizer = Canonicalizer(n_in)
    held_out = {canonicalizer.canonical(entry["target"]) for entry in entries}
    # half uniformly random functions, half random circuits of up to 16 gates (as in the test set)
    curriculum = Curriculum(n_in, min_gates=16, max_gates=16, held_out=held_out, uniform_share=0.5, uniform_from_k=1)
    teacher = load_policy(args.teacher_model)
    policies = [None] * (n_in + 1)
    policies[n_in - teacher.n_in] = teacher
    planner = Planner(n_in, policies, args.teacher_levels, davio=True, max_gates=max_gates, leaf_samples=0)

    start_time = time.perf_counter()
    demonstrations = make_demonstrations(n_in, planner, curriculum, args.demonstrations, max_gates, rng)
    mean_gates = sum(len(outputs) for _, outputs in demonstrations) / len(demonstrations)
    print(f"{len(demonstrations)} demonstrations, {mean_gates:.1f} gates on average, "
          f"{time.perf_counter() - start_time:.0f} s", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        rng.shuffle(demonstrations)
        total_loss, total_steps = 0.0, 0
        for batch_start in range(0, len(demonstrations), args.batch_size):
            batch = demonstrations[batch_start:batch_start + args.batch_size]
            losses = [imitation_loss(model, n_in, max_gates, demonstration) for demonstration in batch]
            steps = sum(len(outputs) for _, outputs in batch)
            loss = torch.stack(losses).sum() / steps
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss, total_steps = total_loss + loss.item() * steps, total_steps + steps
        print(f"epoch {epoch + 1}: mean loss per step {total_loss / total_steps:.3f}, "
              f"{time.perf_counter() - start_time:.0f} s", flush=True)
        torch.save({**{key: value for key, value in checkpoint.items() if key not in ("rng_state", "torch_rng_state")},
                    "state_dict": model.state_dict(), "imitation_epochs": epoch + 1}, args.save)


if __name__ == "__main__":
    main()
