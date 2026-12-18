# CircuitRL

Made for UszW

- `crl_env/` – the environment, in Rust with Python bindings
- `agent/` – the agents (random, Karnaugh, A2C)
- `Raport/` – the report

## Requirements

[uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs/)).

## Build

```sh
cd agent
uv sync        # builds crl_env and installs everything
```

## Run

```sh
uv run python -m agent random karnaugh
uv run python -m agent random karnaugh --n-in 3 --targets 0x96 0xE8 --max-gates 20
```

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
