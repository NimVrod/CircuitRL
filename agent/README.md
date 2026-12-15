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

Type-check with `uv run basedpyright`.
