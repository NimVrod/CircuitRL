"""Synchronous advantage actor-critic (A2C) with GAE over a batch of envs.

The env reward is kept as is; reward shaping is added here. With `shaping > 0` the reward gets the
potential-based term shaping * (gamma * phi(s') - phi(s)), where phi(s) = -(mean over targets of the
Hamming distance, over rows, from the target to its closest existing signal).
"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from crl_env import CircuitEnv, Gate
from torch.distributions import Categorical

from agent.a2c.features import featurize
from agent.a2c.model import ActorCritic

Targets = Callable[[random.Random], list[int]]
"""Picks the targets of a new episode."""


@dataclass
class Config:
    n_envs: int = 32
    n_steps: int = 8
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 1e-3
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    use_extras: bool = True
    shaping: float = 0.0
    seed: int = 0


@dataclass
class Result:
    net: ActorCritic
    best: list[tuple[Gate, int, int]] | None = None   # smallest solving netlist seen while training
    first_solve_s: float | None = None
    best_s: float | None = None
    total_s: float = 0.0
    episodes: int = 0
    updates: int = 0
    solve_rate: list[float] = field(default_factory=list)  # fraction of episodes solved, per update


def potential(env: CircuitEnv) -> float:
    rows = 1 << env.n_in
    signals = env.signals()
    targets = env.targets
    return -sum(min((s ^ t).bit_count() for s in signals) for t in targets) / (rows * len(targets))


def train(
    n_in: int,
    targets: Targets,
    max_gates: int,
    cfg: Config,
    budget_s: float,
    stop_at: int | None = None,
) -> Result:
    """Trains until `budget_s` seconds pass, or until a solution with at most `stop_at` gates is found."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    net = ActorCritic(1 << n_in, cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    res = Result(net)

    def new_env() -> CircuitEnv:
        return CircuitEnv(n_in, targets(rng), max_gates)

    envs = [new_env() for _ in range(cfg.n_envs)]
    phis = [potential(e) for e in envs]
    start = time.perf_counter()
    while (now := time.perf_counter() - start) < budget_s:
        logps, ents, values, rewards, dones = [], [], [], [], []
        solved_count = finished = 0
        for _ in range(cfg.n_steps):
            logits, v = net(featurize(envs, cfg.use_extras))
            dist = Categorical(logits=logits)
            a = dist.sample()
            logps.append(dist.log_prob(a))
            ents.append(dist.entropy())
            values.append(v)
            r = np.zeros(cfg.n_envs, dtype=np.float32)
            d = np.zeros(cfg.n_envs, dtype=np.float32)
            for i, env in enumerate(envs):
                reward, done, solved = env.step_index(int(a[i]))
                done = done or env.num_legal() == 0  # nothing left to build: a dead end
                phi = potential(env)
                r[i] = reward + cfg.shaping * (cfg.gamma * phi - phis[i])
                d[i] = done
                phis[i] = phi
                if done:
                    finished += 1
                    res.episodes += 1
                    if solved:
                        solved_count += 1
                        t = time.perf_counter() - start
                        if res.first_solve_s is None:
                            res.first_solve_s = t
                        if res.best is None or len(env.netlist()) < len(res.best):
                            res.best, res.best_s = env.netlist(), t
                    envs[i] = new_env()
                    phis[i] = potential(envs[i])
            rewards.append(torch.from_numpy(r))
            dones.append(torch.from_numpy(d))

        with torch.no_grad():
            _, next_v = net(featurize(envs, cfg.use_extras))
        adv = torch.zeros(cfg.n_steps, cfg.n_envs)
        gae = torch.zeros(cfg.n_envs)
        for k in reversed(range(cfg.n_steps)):
            alive = 1 - dones[k]
            nv = next_v if k == cfg.n_steps - 1 else values[k + 1].detach()
            delta = rewards[k] + cfg.gamma * nv * alive - values[k].detach()
            gae = delta + cfg.gamma * cfg.lam * alive * gae
            adv[k] = gae
        v_all = torch.stack(values)
        returns = adv + v_all.detach()
        loss = (
            -(torch.stack(logps) * adv).mean()
            + cfg.vf_coef * (returns - v_all).pow(2).mean()
            - cfg.ent_coef * torch.stack(ents).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        opt.step()
        res.updates += 1
        if finished:
            res.solve_rate.append(solved_count / finished)
        if stop_at is not None and res.best is not None and len(res.best) <= stop_at:
            break
    res.total_s = time.perf_counter() - start
    return res


@torch.no_grad()
def play(env: CircuitEnv, net: ActorCritic, use_extras: bool = True, greedy: bool = True) -> None:
    """Plays one episode from a reset env with a trained net."""
    while not env.done and env.num_legal() > 0:
        logits, _ = net(featurize([env], use_extras))
        k = int(logits.argmax(-1)) if greedy else int(Categorical(logits=logits).sample())
        env.step_index(k)
