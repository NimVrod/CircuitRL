"""Policy-guided sampling vs uniform random search on 4-input tasks."""

import argparse
import json
import random
import time
from multiprocessing import Pool
from statistics import mean

import torch
from crl_env import CircuitEnv
from torch.distributions import Categorical

from agent.a2c.bench import truth_table
from agent.a2c.features import featurize
from agent.a2c.model import ActorCritic
from agent.a2c.train import Config, train
from agent.baseline import karnaugh

N_IN = 4
MAX_GATES = 16
BUDGET_S = 120.0

# Random functions with optimum 6 (exact search).
HARD_FUNCTIONS = {0x128C: 6, 0xD240: 6, 0x81E8: 6, 0x269F: 6, 0x1739: 6, 0x6F04: 6, 0x0EDA: 6, 0xF28D: 6,
                  0x6B0E: 6, 0x6514: 6, 0x8D12: 6, 0x1FB2: 6, 0x90C2: 6, 0x9532: 6}


def multi_output_tasks() -> list[dict]:
    a = lambda x0, x1: x0 | (x1 << 1)  # noqa: E731
    return [
        {"name": "2-bit adder", "targets": [
            truth_table(lambda a0, a1, b0, b1: a0 ^ b0, 4),
            truth_table(lambda a0, a1, b0, b1: a1 ^ b1 ^ (a0 & b0), 4),
            truth_table(lambda a0, a1, b0, b1: (a1 & b1) | ((a1 ^ b1) & a0 & b0), 4)], "opt": 7},
        {"name": "2-bit comparator", "targets": [
            truth_table(lambda x0, x1, x2, x3: int(a(x0, x1) > a(x2, x3)), 4),
            truth_table(lambda x0, x1, x2, x3: int(a(x0, x1) == a(x2, x3)), 4)], "opt": 7},
    ]


def test_tasks() -> list[dict]:
    tasks = [{"name": f"{f:#06x}", "targets": [f], "opt": o} for f, o in HARD_FUNCTIONS.items()]
    return tasks + multi_output_tasks()


def test_targets() -> set[int]:
    return {t for task in test_tasks() for t in task["targets"]}


def random_circuit(rng: random.Random, gates: int) -> list[int]:
    """Signals of the gates of a uniformly random circuit."""
    env = CircuitEnv(N_IN, [0], 99)  # target 0 is unbuildable
    for _ in range(gates):
        env.step_index(rng.randrange(env.num_legal()))
    return env.signals()[N_IN:]


def sample_targets(rng: random.Random, exclude: set[int], progress: float = 1.0, curriculum: bool = False) -> list[int]:
    """A random function, or 2-3 outputs of a random circuit. The curriculum starts with short circuits."""
    inputs = set(CircuitEnv(N_IN, [0], 1).signals())
    full = (1 << (1 << N_IN)) - 1
    while True:
        r = rng.random()
        if r < 0.25:
            picked = rng.sample(random_circuit(rng, rng.randint(5, 9)), rng.randint(2, 3))
        elif curriculum and r < 0.25 + 0.75 * (1 - min(1.0, 0.2 + progress)):
            picked = random_circuit(rng, rng.randint(2, 3 + int(6 * progress)))[-1:]
        else:
            picked = [rng.randrange(1, full)]
        if not (exclude | inputs) & set(picked):
            return picked


def run_train(out: str, seed: int, minutes: float, improved: bool, init: str | None = None, progress0: float = 1.0) -> None:
    """improved: critic features and curriculum. init: checkpoint to continue from (its critic_features are used)."""
    torch.set_num_threads(1)
    exclude = test_targets()
    ckpt = torch.load(init) if init else None
    if ckpt is not None:
        improved = ckpt.get("critic_features", False)
    cfg = Config(n_envs=128, use_extras=True, shaping=1.0, critic_features=improved, seed=seed)
    if ckpt is not None:
        cfg.hidden = ckpt["hidden"]
    r = train(N_IN, lambda rng, p: sample_targets(rng, exclude, p, curriculum=improved), MAX_GATES, cfg, minutes * 60,
              init=ckpt["state_dict"] if ckpt else None, progress0=progress0 if ckpt else 0.0)
    torch.save({"state_dict": r.net.state_dict(), "hidden": cfg.hidden, "critic_features": cfg.critic_features,
                "episodes": r.episodes, "updates": r.updates, "train_s": r.total_s, "solve_rate": r.solve_rate}, out)
    print(f"saved {out}: {r.episodes} episodes, {r.updates} updates, last solve rate {mean(r.solve_rate[-50:]):.2f}")


def run_train_multi(args: argparse.Namespace) -> None:
    """One net for 4- and 5-input functions until both training solve rates reach their goals."""
    from agent.a2c.model import widen_state_dict
    from agent.a2c.multi import ROWS, Size, train_multi

    torch.set_num_threads(1)
    ckpt = torch.load(args.init)
    old_rows = ckpt.get("rows", 1 << N_IN)
    cfg = Config(n_envs=128, use_extras=True, shaping=1.0, critic_features=ckpt.get("critic_features", False),
                 seed=args.seed, hidden=ckpt["hidden"])
    sizes = [Size(4, args.max_gates4, args.goal4), Size(5, args.max_gates5, args.goal5)]
    for z in sizes:
        z.recent = type(z.recent)(maxlen=args.window)
    done_before = {k: ckpt.get(k, 0) for k in ("episodes", "updates", "train_s")}

    def save(net, sizes, secs, updates):
        torch.save({"state_dict": net.state_dict(), "hidden": cfg.hidden, "critic_features": cfg.critic_features,
                    "rows": ROWS, "episodes": done_before["episodes"] + sum(z.episodes for z in sizes),
                    "updates": done_before["updates"] + updates, "train_s": done_before["train_s"] + secs,
                    "solve_rate": sizes[0].history, "solve_rate_by_n": {z.n_in: z.history for z in sizes},
                    "goals_reached": {z.n_in: z.reached() for z in sizes}}, args.out)

    net, secs, updates = train_multi(sizes, cfg, widen_state_dict(ckpt["state_dict"], old_rows, ROWS),
                                     args.max_minutes * 60, test_targets(), save)
    print(f"saved {args.out}: {secs / 60:.1f} min, {updates} updates, " + ", ".join(
        f"n={z.n_in} rate {z.rate():.3f} reached={z.reached()}" for z in sizes))


def load(path: str) -> tuple[ActorCritic, dict]:
    ckpt = torch.load(path)
    net = ActorCritic(ckpt.get("rows", 1 << N_IN), ckpt["hidden"], ckpt.get("critic_features", False))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt


def search(task: dict, policy: ActorCritic | None, seed: int, batch: int = 256) -> dict:
    """Samples episodes (uniformly if policy is None) until the budget or the optimum."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = task["opt"]
    trace: list[tuple[int, float, int]] = []  # (episodes, seconds, gates)
    best: list | None = None
    episodes = 0
    start = time.perf_counter()

    def record(env: CircuitEnv) -> bool:
        nonlocal best, episodes
        episodes += 1
        if env.solved() and (best is None or len(env.netlist()) < len(best)):
            best = env.netlist()
            trace.append((episodes, time.perf_counter() - start, len(best)))
            return opt is not None and len(best) <= opt
        return False

    done = False
    if policy is None:
        env = CircuitEnv(N_IN, task["targets"], MAX_GATES)
        while not done and time.perf_counter() - start < BUDGET_S:
            env.reset()
            while not env.done and (k := env.num_legal()) > 0:
                env.step_index(rng.randrange(k))
            done = record(env)
    else:
        envs = [CircuitEnv(N_IN, task["targets"], MAX_GATES) for _ in range(batch)]
        with torch.no_grad():
            while not done and time.perf_counter() - start < BUDGET_S:
                logits, _ = policy(featurize(envs, width=policy.rows))
                actions = Categorical(logits=logits).sample().tolist()
                for i, env in enumerate(envs):
                    env.step_index(actions[i])
                    if env.done or env.num_legal() == 0:
                        done = record(env) or done
                        env.reset()
    return {"best": len(best) if best else None, "netlist": [(str(g), a, b) for g, a, b in best] if best else None,
            "episodes": episodes, "total_s": time.perf_counter() - start, "trace": trace}


@torch.no_grad()
def greedy(task: dict, policy: ActorCritic) -> dict:
    env = CircuitEnv(N_IN, task["targets"], MAX_GATES)
    start = time.perf_counter()
    while not env.done and env.num_legal() > 0:
        logits, _ = policy(featurize([env], width=policy.rows))
        env.step_index(int(logits.argmax(-1)))
    return {"best": len(env.netlist()) if env.solved() else None, "episodes": 1,
            "total_s": time.perf_counter() - start, "trace": []}


def run_job(job: dict) -> dict:
    torch.set_num_threads(1)
    task = job["task"]
    if job["method"] == "uniform":
        out = search(task, None, job["seed"])
    else:
        net, _ = load(job["net"])
        out = search(task, net, job["seed"]) if job["method"] == "guided" else greedy(task, net)
    print(f"{task['name']:>17} {job['method']:>8} {job.get('net', '')[-6:]:>6} seed {job['seed']}: "
          f"best {out['best']} opt {task['opt']} in {out['total_s']:.1f}s, {out['episodes']} episodes", flush=True)
    return {"task": task["name"], "opt": task["opt"], "method": job["method"], "net": job.get("net"), "seed": job["seed"], **out}


def run_eval(nets: list[str], out: str, seeds: int, workers: int) -> None:
    jobs = []
    for task in test_tasks():
        jobs += [{"task": task, "method": "uniform", "seed": s} for s in range(seeds)]
        for net in nets:
            jobs += [{"task": task, "method": "guided", "net": net, "seed": s} for s in range(seeds)]
            jobs.append({"task": task, "method": "greedy", "net": net, "seed": 0})
    with Pool(workers) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    meta = {}
    for net in nets:
        _, ckpt = load(net)
        meta[net] = {k: ckpt[k] for k in ("episodes", "updates", "train_s")}
    with open(out, "w") as f:
        json.dump({"budget_s": BUDGET_S, "max_gates": MAX_GATES, "nets": meta, "runs": results}, f, indent=1)


def greedy_job(job: dict) -> dict:
    torch.set_num_threads(1)
    net, ckpt = load(job["net"])
    rows = [{"kind": "test", "name": t["name"], "opt": t["opt"], **greedy(t, net)} for t in test_tasks()]
    rows += [{"kind": "random", "name": f"{f:#06x}", "opt": None, **greedy({"targets": [f]}, net)} for f in job["random"]]
    print(f"greedy {job['net']}: done", flush=True)
    return {"net": job["net"], "label": job["label"], "train_s": ckpt["train_s"], "episodes": ckpt["episodes"], "rows": rows}


def run_greedy_eval(nets: list[str], labels: list[str], out: str, n_random: int) -> None:
    """One greedy episode per net on the test tasks and on random functions."""
    rng = random.Random(123)
    inputs = set(CircuitEnv(N_IN, [0], 1).signals())
    randoms: list[int] = []
    while len(randoms) < n_random:
        if (f := rng.randrange(1, 0xFFFF)) not in inputs:
            randoms.append(f)
    karnaugh_gates = []
    for f in randoms:
        env = CircuitEnv(N_IN, [f], MAX_GATES)
        karnaugh.play(env)
        karnaugh_gates.append(len(env.netlist()) if env.solved() else None)
    with Pool(min(len(nets), 10)) as pool:
        results = pool.map(greedy_job, [{"net": n, "label": l, "random": randoms} for n, l in zip(nets, labels)])
    with open(out, "w") as f:
        json.dump({"random": randoms, "karnaugh": karnaugh_gates, "nets": results}, f, indent=1)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--minutes", type=float, default=30)
    t.add_argument("--improved", action="store_true")
    t.add_argument("--init", help="checkpoint to continue from")
    t.add_argument("--progress0", type=float, default=1.0, help="curriculum start progress with --init")
    m = sub.add_parser("train-multi")
    m.add_argument("--init", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--max-minutes", type=float, default=360)
    m.add_argument("--goal4", type=float, default=0.95)
    m.add_argument("--goal5", type=float, default=0.5)
    m.add_argument("--max-gates4", type=int, default=16)
    m.add_argument("--max-gates5", type=int, default=32)
    m.add_argument("--window", type=int, default=3000, help="single-function episodes in the rolling solve rate")
    e = sub.add_parser("eval")
    e.add_argument("--nets", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--seeds", type=int, default=2)
    e.add_argument("--workers", type=int, default=10)
    ge = sub.add_parser("greedy-eval")
    ge.add_argument("--nets", nargs="+", required=True)
    ge.add_argument("--labels", nargs="+", required=True)
    ge.add_argument("--out", required=True)
    ge.add_argument("--random", type=int, default=500)
    args = p.parse_args()
    if args.cmd == "train":
        run_train(args.out, args.seed, args.minutes, args.improved, args.init, args.progress0)
    elif args.cmd == "train-multi":
        run_train_multi(args)
    elif args.cmd == "eval":
        run_eval(args.nets, args.out, args.seeds, args.workers)
    else:
        run_greedy_eval(args.nets, args.labels, args.out, args.random)


if __name__ == "__main__":
    main()
