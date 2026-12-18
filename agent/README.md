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
registers them in `AGENTS`, runs them on a task and prints the results. The learning agent is in
`src/agent/a2c/` and is run as its own modules (results, logs and charts go to `results/`):

## A2C

```sh
uv run python -m agent.a2c.train        # 3 inputs, about 6 minutes, saves results/a2c_n3.pt
uv run python -m agent.a2c.evaluate     # compares it with random search and Karnaugh on the test targets
uv run python -m agent.a2c.train --n-in 4 --max-gates 25 --curriculum --curriculum-max-k 12 --held-out results/validation_targets_n4.json results/test_targets_n4.json --updates 1000000 --time-limit-hours 3.5 --save results/a2c_n4.pt
uv run python -m agent.a2c.evaluate --model results/a2c_n4.pt --test-targets results/test_targets_n4.json
uv run python -m agent.a2c.experiments  # experiments E1-E11 (--four-inputs, --combined: other queues)
uv run python -m agent.a2c.plots        # report charts from the CSV files in results/
```

5 inputs: `--n-in 5 --max-gates 40 --curriculum-max-k 16 --held-out results/validation_targets_n5.json results/test_targets_n5.json`
(evaluate with `--test-targets results/test_targets_n5.json`),
optionally `--init-from results/a2c_n4.pt` to start from the 4-input model.

Test with `uv run pytest`, type-check with `uv run basedpyright`.
