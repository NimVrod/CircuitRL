# agent

Agents for the CircuitRL environment. Depends on `crl_env` through a path dependency
(`../crl_env`), so uv builds the Rust extension and rebuilds it when the Rust code changes.

```sh
cd agent
uv sync
uv run python -m agent random karnaugh                                        # XOR on 2 inputs
uv run python -m agent random karnaugh --n-in 3 --targets 0x96 0xE8 --max-gates 20
uv run python -m agent --help
```

Agents are library code: each kind is a subpackage of `src/agent/` (e.g. `baseline/`) whose
modules expose `play(env, ...)`, which plays one episode on a reset env. `src/agent/__main__.py`
registers them in `AGENTS`, runs them on a task and prints the results.

## A2C (`src/agent/a2c/`)

Advantage actor-critic in torch (CPU wheel). The policy scores candidates: every legal action is
represented by the truth table it would add (`env.legal_signals()`), so the action set can change size.

- `features.py`: truth tables as +-1 vectors (signals, missing targets, candidates), plus per-candidate
  distances to the missing targets
- `model.py`: Deep Sets encoder, one logit per candidate, one value per state
- `train.py`: A2C with GAE and optional potential-based reward shaping
- `bench.py`: compares A2C variants with the baselines and the exact optimum (`crl_env.min_netlist`)
- `report.py`: renders the bench results as an HTML table
- `guided.py`: 4-input experiment, policy-guided sampling vs uniform random search (JSON results)

```sh
uv run python -m agent.a2c.bench --out results/a2c_bench.json    # ~20 min, 10 workers
uv run python -m agent.a2c.report results/a2c_bench.json results/a2c_bench.html
```

Type-check with `uv run basedpyright`.
