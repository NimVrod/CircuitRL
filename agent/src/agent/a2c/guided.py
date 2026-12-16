"""Policy-guided sampling vs uniform random search on 4-input tasks.

    uv run python -m agent.a2c.guided train  --out results/guided_net_s0.pt --seed 0 --minutes 30
    uv run python -m agent.a2c.guided eval   --nets results/guided_net_s0.pt results/guided_net_s1.pt --out results/guided.json
    uv run python -m agent.a2c.guided report results/guided.json results/guided.html

One net is trained on random 4-input targets (never the test tasks). On each test task both searches
play episodes until the budget runs out or the optimum is found, keeping the smallest solving netlist.
Guided sampling draws every action from the trained policy, uniform search from all legal actions.
Each improvement is logged with its episode count and time, so both can be compared at equal time
and at equal episodes.
"""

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
from agent.a2c.report import CSS, fmt_time
from agent.a2c.train import Config, train
from agent.baseline import karnaugh

N_IN = 4
MAX_GATES = 16
BUDGET_S = 120.0

# Single-output tasks: uniformly random functions whose optimum (6, exact search) took the solver minutes.
HARD_FUNCTIONS = {0x128C: 6, 0xD240: 6, 0x81E8: 6, 0x269F: 6, 0x1739: 6, 0x6F04: 6, 0x0EDA: 6, 0xF28D: 6,
                  0x6B0E: 6, 0x6514: 6, 0x8D12: 6, 0x1FB2: 6, 0x90C2: 6, 0x9532: 6}


def multi_output_tasks() -> list[dict]:
    a = lambda x0, x1: x0 | (x1 << 1)  # noqa: E731 - 2-bit numbers a = (x1 x0), b = (x3 x2)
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
    env = CircuitEnv(N_IN, [0], 99)  # constant 0 is never built, so the episode never ends
    for _ in range(gates):
        env.step_index(rng.randrange(env.num_legal()))
    return env.signals()[N_IN:]


def sample_targets(rng: random.Random, exclude: set[int], progress: float = 1.0, curriculum: bool = False) -> list[int]:
    """1/4: 2-3 signals of a random circuit (multi-output). Otherwise one uniformly random function;
    with the curriculum, early on often the last signal of a short random circuit instead (easy),
    moving to uniform functions and longer circuits as progress goes 0 -> 1."""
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


def run_train(out: str, seed: int, minutes: float, improved: bool) -> None:
    """improved: critic features and curriculum (otherwise the first setup). Both train on the Rust VecEnv."""
    torch.set_num_threads(1)
    exclude = test_targets()
    cfg = Config(n_envs=128, use_extras=True, shaping=1.0, critic_features=improved, seed=seed)
    r = train(N_IN, lambda rng, p: sample_targets(rng, exclude, p, curriculum=improved), MAX_GATES, cfg, minutes * 60)
    torch.save({"state_dict": r.net.state_dict(), "hidden": cfg.hidden, "critic_features": cfg.critic_features,
                "episodes": r.episodes, "updates": r.updates, "train_s": r.total_s, "solve_rate": r.solve_rate}, out)
    print(f"saved {out}: {r.episodes} episodes, {r.updates} updates, last solve rate {mean(r.solve_rate[-50:]):.2f}")


def load(path: str) -> tuple[ActorCritic, dict]:
    ckpt = torch.load(path)
    net = ActorCritic(1 << N_IN, ckpt["hidden"], ckpt.get("critic_features", False))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt


def search(task: dict, policy: ActorCritic | None, seed: int, batch: int = 256) -> dict:
    """Plays episodes (uniform when policy is None) until the budget or the optimum; logs improvements."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = task["opt"]
    trace: list[tuple[int, float, int]] = []  # (episodes so far, seconds, gates) at each improvement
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
                logits, _ = policy(featurize(envs))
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
        logits, _ = policy(featurize([env]))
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


def best_at(trace: list, episodes: int) -> int | None:
    vals = [g for e, _, g in trace if e <= episodes]
    return min(vals) if vals else None


def render(data: dict) -> str:
    runs = data["runs"]
    tasks = list(dict.fromkeys(r["task"] for r in runs))
    opts = {r["task"]: r["opt"] for r in runs}
    # Fill an unknown optimum with the best netlist any run found (marked as an upper bound).
    for t in tasks:
        if opts[t] is None:
            opts[t] = min((r["best"] for r in runs if r["task"] == t and r["best"] is not None), default=None)
    exact = {t for t in tasks if any(r["opt"] is not None for r in runs if r["task"] == t)}

    def summary(rs: list[dict], gates_of) -> tuple[str, str, str]:
        gs = [(gates_of(r), opts[r["task"]]) for r in rs]
        solved = [(g, o) for g, o in gs if g is not None]
        over = f"+{mean(g - o for g, o in solved):.2f}" if solved else "–"
        return f"{len(solved) / len(gs):.0%}", f"{sum(g == o for g, o in solved) / len(gs):.0%}", over

    rows = []
    for method in ("uniform", "guided", "greedy"):
        rs = [r for r in runs if r["method"] == method]
        solved, optimal, over = summary(rs, lambda r: r["best"])
        t = fmt_time(mean(r["total_s"] for r in rs))
        eps = mean(r["episodes"] for r in rs)
        rows.append(f"<tr><td>{method}</td><td>{solved}</td><td>{optimal}</td><td>{over}</td><td>{t}</td><td>{eps:,.0f}</td></tr>")
    # Equal episodes: uniform's best after as many episodes as the paired guided run played.
    pairs = [(u, g) for g in runs if g["method"] == "guided" for u in runs
             if u["method"] == "uniform" and u["task"] == g["task"] and u["seed"] == g["seed"]]
    eq = [(best_at(u["trace"], g["episodes"]), opts[u["task"]]) for u, g in pairs]
    solved_eq = [(b, o) for b, o in eq if b is not None]
    eq_row = (f"<tr><td>uniform, at guided's episode count</td><td>{len(solved_eq) / len(eq):.0%}</td>"
              f"<td>{sum(b == o for b, o in solved_eq) / len(eq):.0%}</td>"
              f"<td>{'+%.2f' % mean(b - o for b, o in solved_eq) if solved_eq else '–'}</td>"
              f"<td class='dim'>–</td><td>{mean(g['episodes'] for _, g in pairs):,.0f}</td></tr>")

    per_task = []
    for t in tasks:
        cells = []
        for method in ("uniform", "guided", "greedy"):
            bests = [r["best"] for r in runs if r["task"] == t and r["method"] == method]
            cells.append(" / ".join("–" if b is None else str(b) for b in bests))
        mark = "" if t in exact else "*"
        per_task.append(f"<tr><td>{t}</td><td>{opts[t]}{mark}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")

    nets = data["nets"]
    train_txt = "; ".join(f"{m['train_s'] / 60:.0f} min, {m['episodes'] / 1000:.0f}k episodes" for m in nets.values())
    head = "<th>method</th><th>solved</th><th>optimal</th><th>gates over opt</th><th>time / task</th><th>episodes / task</th>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<h3>4-input tasks: uniform random search vs policy-guided sampling ({len(tasks)} tasks)</h3>
<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}{eq_row}</tbody></table></div>
<div class="note">Each search runs up to {data['budget_s']:.0f} s per task (max {data['max_gates']} gates) and stops at the optimum.
Guided samples every action from the trained policy (batches of 256 episodes); greedy plays one argmax episode.
{len(nets)} nets ({train_txt}), trained on random 4-input targets that exclude every test target.
Shares are over task × seed × net runs. The last row truncates each uniform run at the number of episodes its
paired guided run played.</div>
<h3>Smallest netlist per task (one entry per run)</h3>
<div class="scroll"><table><thead><tr><th>task</th><th>opt</th><th>uniform</th><th>guided</th><th>greedy</th></tr></thead>
<tbody>{"".join(per_task)}</tbody></table></div>
<div class="note">* optimum unknown (exact search too slow); best netlist found by any run, so an upper bound.</div>
</body></html>"""


def greedy_job(job: dict) -> dict:
    torch.set_num_threads(1)
    net, ckpt = load(job["net"])
    rows = [{"kind": "test", "name": t["name"], "opt": t["opt"], **greedy(t, net)} for t in test_tasks()]
    rows += [{"kind": "random", "name": f"{f:#06x}", "opt": None, **greedy({"targets": [f]}, net)} for f in job["random"]]
    print(f"greedy {job['net']}: done", flush=True)
    return {"net": job["net"], "label": job["label"], "train_s": ckpt["train_s"], "episodes": ckpt["episodes"], "rows": rows}


def run_greedy_eval(nets: list[str], labels: list[str], out: str, n_random: int) -> None:
    """Greedy play of every net on the test tasks and on random functions (likely seen in training)."""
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


def render_greedy(data: dict) -> str:
    groups: dict[str, list[dict]] = {}
    for n in data["nets"]:
        groups.setdefault(n["label"], []).append(n)
    body = []
    for label, nets in groups.items():
        test = [r for n in nets for r in n["rows"] if r["kind"] == "test"]
        rnd = [r for n in nets for r in n["rows"] if r["kind"] == "random"]
        ts = [r for r in test if r["best"] is not None]
        rs = [r for r in rnd if r["best"] is not None]
        over = f"+{mean(r['best'] - r['opt'] for r in ts):.2f}" if ts else "–"
        train = f"{mean(n['train_s'] for n in nets) / 60:.0f} min · {mean(n['episodes'] for n in nets) / 1000:.0f}k eps"
        body.append(f"<tr><td>{label}</td><td>{train}</td><td>{len(ts) / len(test):.0%}</td>"
                    f"<td>{sum(r['best'] == r['opt'] for r in ts) / len(test):.0%}</td><td>{over}</td>"
                    f"<td>{len(rs) / len(rnd):.0%}</td><td>{mean(r['best'] for r in rs) if rs else float('nan'):.2f}</td>"
                    f"<td>{fmt_time(mean(r['total_s'] for r in test + rnd))}</td></tr>")
    kg = [g for g in data["karnaugh"] if g is not None]
    body.append(f"<tr><td>karnaugh (reference)</td><td class='dim'>–</td><td class='dim'>–</td><td class='dim'>–</td><td class='dim'>–</td>"
                f"<td>{len(kg) / len(data['karnaugh']):.0%}</td><td>{mean(kg):.2f}</td><td class='dim'>–</td></tr>")
    head = ("<tr><th></th><th></th><th colspan='3' class='grp'>16 test tasks (opt known)</th>"
            f"<th colspan='2' class='grp'>{len(data['random'])} random functions</th><th></th></tr>"
            "<tr><th>model</th><th>training</th><th>solved</th><th>optimal</th><th>gates over opt</th>"
            "<th>solved</th><th>mean gates</th><th>time / task</th></tr>")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}
th.grp {{ text-align: center; color: var(--foreground, #111); }}</style></head><body>
<h3>Greedy A2C on 4-input tasks: one argmax episode per task, no search</h3>
<div class="scroll"><table><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>
<div class="note">Rows pool the nets of each setup (2 training seeds). Test tasks are excluded from training;
random functions are uniform 4-input functions, which training draws from too, so they are mostly in-distribution.
Max {MAX_GATES} gates. Karnaugh needs more than {MAX_GATES} gates on the unsolved ones.</div>
</body></html>"""


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--minutes", type=float, default=30)
    t.add_argument("--improved", action="store_true")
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
    gr = sub.add_parser("greedy-report")
    gr.add_argument("src")
    gr.add_argument("dst")
    r = sub.add_parser("report")
    r.add_argument("src")
    r.add_argument("dst")
    args = p.parse_args()
    if args.cmd == "train":
        run_train(args.out, args.seed, args.minutes, args.improved)
    elif args.cmd == "eval":
        run_eval(args.nets, args.out, args.seeds, args.workers)
    elif args.cmd == "greedy-eval":
        run_greedy_eval(args.nets, args.labels, args.out, args.random)
    else:
        with open(args.src) as f:
            data = json.load(f)
        html = render_greedy(data) if args.cmd == "greedy-report" else render(data)
        with open(args.dst, "w", encoding="utf-8") as f:
            f.write(html)


if __name__ == "__main__":
    main()
