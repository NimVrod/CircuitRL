"""Benchmarks A2C against the baselines and the exact optimum.

    uv run python -m agent.a2c.bench --out results/a2c_bench.json

Per-task runs: each agent searches one task for a time budget and keeps the smallest solving netlist;
it stops early once that netlist is optimal. Generalist runs: one net trains on random 3-input functions
and is then played greedily on held-out and training functions without further training.
"""

import argparse
import json
import random
import time
from multiprocessing import Pool

import torch
from crl_env import CircuitEnv, min_netlist

from agent.a2c.train import Config, play, train
from agent.baseline import karnaugh, random_agent


def truth_table(f, n: int) -> int:
    return sum(1 << r for r in range(1 << n) if f(*[(r >> i) & 1 for i in range(n)]))


ADDER2 = [
    truth_table(lambda a0, a1, b0, b1: a0 ^ b0, 4),
    truth_table(lambda a0, a1, b0, b1: a1 ^ b1 ^ (a0 & b0), 4),
    truth_table(lambda a0, a1, b0, b1: (a1 & b1) | ((a1 ^ b1) & a0 & b0), 4),
]
SETTINGS = {2: (6, 10.0), 3: (10, 30.0), 4: (16, 60.0)}  # n_in -> (max_gates, seconds per task)


def inputs(n: int) -> set[int]:
    return {CircuitEnv(n, [], 1).signals()[i] for i in range(n)}


def buildable(n: int) -> list[int]:
    """Non-constant functions that are not an input."""
    return [f for f in range(1, (1 << (1 << n)) - 1) if f not in inputs(n)]


def tasks() -> list[dict]:
    out = [{"name": f"2in {f:#06b}", "n_in": 2, "targets": [f]} for f in buildable(2)]
    out += [
        {"name": "3in majority", "n_in": 3, "targets": [0xE8]},
        {"name": "3in parity", "n_in": 3, "targets": [0x96]},
        {"name": "3in mux", "n_in": 3, "targets": [0xCA]},
        {"name": "3in full adder", "n_in": 3, "targets": [0x96, 0xE8]},
    ]
    rng = random.Random(1)
    by_opt: dict[int, list[int]] = {}
    for f in buildable(3):
        by_opt.setdefault(len(min_netlist(3, [f], 10) or []), []).append(f)
    for f in rng.sample(by_opt[3], 4) + rng.sample(by_opt[4], 4):
        out.append({"name": f"3in {f:#04x}", "n_in": 3, "targets": [f]})
    out += [{"name": f"4in {f:#06x}", "n_in": 4, "targets": [f]} for f in (0x6996, 0xC20A, 0x62A0, 0x6BAB, 0xD82D, 0xFE80)]
    out.append({"name": "4in 2-bit adder", "n_in": 4, "targets": ADDER2})
    for t in out:
        t["max_gates"], t["budget_s"] = SETTINGS[t["n_in"]]
        t["opt"] = len(min_netlist(t["n_in"], t["targets"], 12) or [])
    return out


A2C_VARIANTS = {
    "a2c bits": Config(use_extras=False),
    "a2c bits+shaping": Config(use_extras=False, shaping=1.0),
    "a2c bits+extras": Config(use_extras=True),
    "a2c bits+extras+shaping": Config(use_extras=True, shaping=1.0),
}


def random_search(task: dict, seed: int) -> dict:
    rng = random.Random(seed)
    env = CircuitEnv(task["n_in"], task["targets"], task["max_gates"])
    best = first = best_s = None
    episodes = 0
    start = time.perf_counter()
    while time.perf_counter() - start < task["budget_s"]:
        env.reset()
        random_agent.play(env, rng)
        episodes += 1
        if env.solved():
            t = time.perf_counter() - start
            first = first if first is not None else t
            if best is None or len(env.netlist()) < best:
                best, best_s = len(env.netlist()), t
                if best <= task["opt"]:
                    break
    return {"best": best, "first_solve_s": first, "best_s": best_s, "total_s": time.perf_counter() - start, "episodes": episodes}


def run_job(job: dict) -> dict:
    torch.set_num_threads(1)
    task, agent, seed = job["task"], job["agent"], job["seed"]
    if agent == "random":
        out = random_search(task, seed)
    elif agent == "karnaugh":
        env = CircuitEnv(task["n_in"], task["targets"], task["max_gates"])
        start = time.perf_counter()
        karnaugh.play(env)
        t = time.perf_counter() - start
        out = {"best": len(env.netlist()) if env.solved() else None, "first_solve_s": t, "best_s": t, "total_s": t, "episodes": 1}
    else:
        cfg = Config(**{**A2C_VARIANTS[agent].__dict__, "seed": seed})
        r = train(task["n_in"], lambda *_: task["targets"], task["max_gates"], cfg, task["budget_s"], stop_at=task["opt"])
        out = {"best": len(r.best) if r.best else None, "first_solve_s": r.first_solve_s, "best_s": r.best_s,
               "total_s": r.total_s, "episodes": r.episodes, "updates": r.updates}
    print(f"{task['name']:>18} {agent:>24} seed {seed}: best {out['best']} opt {task['opt']} in {out['total_s']:.1f}s", flush=True)
    return {"task": task["name"], "n_in": task["n_in"], "opt": task["opt"], "agent": agent, "seed": seed, **out}


def run_generalist(job: dict) -> dict:
    """Trains one net on random 3-input functions, then plays every function greedily."""
    torch.set_num_threads(1)
    n, max_gates = 3, SETTINGS[3][0]
    funcs = buildable(n)
    rng = random.Random(job["seed"])
    test = set(rng.sample(funcs, len(funcs) // 4))
    train_funcs = [f for f in funcs if f not in test]
    cfg = Config(**{**A2C_VARIANTS[job["agent"]].__dict__, "seed": job["seed"]})
    r = train(n, lambda g, _: [g.choice(train_funcs)], max_gates, cfg, job["budget_s"])
    rows = []
    for f in funcs:
        opt = len(min_netlist(n, [f], 10) or [])
        env = CircuitEnv(n, [f], max_gates)
        start = time.perf_counter()
        play(env, r.net, cfg.use_extras)
        t = time.perf_counter() - start
        rows.append({"f": f, "split": "test" if f in test else "train", "opt": opt,
                     "best": len(env.netlist()) if env.solved() else None, "time_s": t})
    print(f"generalist {job['agent']} seed {job['seed']} done: {r.episodes} episodes", flush=True)
    return {"agent": job["agent"], "seed": job["seed"], "train_s": r.total_s, "episodes": r.episodes, "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/a2c_bench.json")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--generalist-s", type=float, default=600.0)
    args = p.parse_args()

    ts = tasks()
    agents = ["karnaugh", "random", *A2C_VARIANTS]
    jobs = [{"task": t, "agent": a, "seed": s} for t in ts for a in agents for s in range(args.seeds if a != "karnaugh" else 1)]
    gen_jobs = [{"agent": a, "seed": 0, "budget_s": args.generalist_s} for a in ("a2c bits+shaping", "a2c bits+extras+shaping")]
    with Pool(args.workers) as pool:
        gen = pool.map_async(run_generalist, gen_jobs)  # long jobs first
        per_task = pool.map(run_job, sorted(jobs, key=lambda j: -j["task"]["budget_s"]), chunksize=1)
        generalist = gen.get()
    with open(args.out, "w") as f:
        json.dump({"tasks": ts, "per_task": per_task, "generalist": generalist}, f, indent=1)


if __name__ == "__main__":
    main()
