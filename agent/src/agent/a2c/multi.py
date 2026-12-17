"""One A2C net trained on several input counts at once, optionally continuing from a smaller net."""

import random
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
from crl_env import CircuitEnv, VecEnv
from torch.distributions import Categorical

from agent.a2c.features import observe_vec, potential, to_batch
from agent.a2c.model import ActorCritic
from agent.a2c.train import Config

ROWS = 32  # truth-table width of the net: up to 5 inputs


def sample(rng: random.Random, n_in: int, exclude: set[int]) -> tuple[list[int], bool]:
    """Targets and whether it is a single random function: 25% 2-3 outputs of a random circuit."""
    env = CircuitEnv(n_in, [0], 99)  # target 0 is unbuildable
    inputs = set(env.signals())
    full = (1 << (1 << n_in)) - 1
    while True:
        multi = rng.random() < 0.25
        if multi:
            for _ in range(rng.randint(5, 9) + (n_in - 4) * 4):
                env.step_index(rng.randrange(env.num_legal()))
            picked = rng.sample(env.signals()[n_in:], rng.randint(2, 3))
            env = CircuitEnv(n_in, [0], 99)
        else:
            picked = [rng.randrange(1, full)]
        if not (exclude | inputs) & set(picked):
            return picked, not multi


@dataclass
class Size:
    n_in: int
    max_gates: int
    goal: float
    vec: VecEnv | None = None
    obs: object = None
    single: list[bool] = field(default_factory=list)
    recent: deque = field(default_factory=lambda: deque(maxlen=3000))  # solved flags of single-function episodes
    history: list[float] = field(default_factory=list)  # rolling solve rate, per update
    episodes: int = 0

    def rate(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 0.0

    def reached(self) -> bool:
        return len(self.recent) == self.recent.maxlen and self.rate() >= self.goal


def train_multi(sizes: list[Size], cfg: Config, init: dict | None, max_s: float, exclude: set[int],
                save, save_every_s: float = 300.0) -> tuple[ActorCritic, float, int]:
    """Round-robins one update per input count until every goal is met or max_s passes.
    save(net, sizes, seconds, updates) is called every save_every_s and at the end."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    net = ActorCritic(ROWS, cfg.hidden, cfg.critic_features)
    if init is not None:
        net.load_state_dict(init)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    for z in sizes:
        picks = [sample(rng, z.n_in, exclude) for _ in range(cfg.n_envs)]
        z.vec = VecEnv(z.n_in, [p[0] for p in picks], z.max_gates)
        z.single = [p[1] for p in picks]
        z.obs = observe_vec(z.vec)
    start = time.perf_counter()
    last_save, last_log, updates = start, start, 0
    while (now := time.perf_counter()) - start < max_s and not all(z.reached() for z in sizes):
        for z in sizes:
            logps, ents, values, rewards, dones = [], [], [], [], []
            for _ in range(cfg.n_steps):
                logits, v = net(to_batch(z.obs, cfg.use_extras, ROWS))
                dist = Categorical(logits=logits)
                a = dist.sample()
                logps.append(dist.log_prob(a))
                ents.append(dist.entropy())
                values.append(v)
                phi = potential(z.obs)
                reward, done, solved, dead = z.vec.step(a.tolist())
                z.obs = observe_vec(z.vec)
                r = np.array(reward, dtype=np.float32) + cfg.shaping * (cfg.gamma * potential(z.obs) - phi)
                d = np.array(done) | np.array(dead)
                for i in np.flatnonzero(d):
                    z.episodes += 1
                    if z.single[i]:
                        z.recent.append(bool(solved[i]))
                    targets, z.single[i] = sample(rng, z.n_in, exclude)
                    z.vec.set(i, targets)
                if d.any():
                    z.obs = observe_vec(z.vec)
                rewards.append(torch.from_numpy(r.astype(np.float32)))
                dones.append(torch.from_numpy(d.astype(np.float32)))
            with torch.no_grad():
                _, next_v = net(to_batch(z.obs, cfg.use_extras, ROWS))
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
            loss = (-(torch.stack(logps) * adv).mean() + cfg.vf_coef * (returns - v_all).pow(2).mean()
                    - cfg.ent_coef * torch.stack(ents).mean())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()
            updates += 1
            z.history.append(z.rate())
        if now - last_log > 60:
            last_log = now
            print(f"{(now - start) / 60:6.1f} min  " + "  ".join(
                f"n={z.n_in}: {z.rate():.3f} (goal {z.goal}, {len(z.recent)} eps)" for z in sizes), flush=True)
        if now - last_save > save_every_s:
            last_save = now
            save(net, sizes, now - start, updates)
    total = time.perf_counter() - start
    save(net, sizes, total, updates)
    return net, total, updates
