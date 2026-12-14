# crl_env

The CircuitRL environment in Rust, used from Python through pyo3.

## Setup

You need [uv](https://docs.astral.sh/uv/) and a Rust toolchain (`rustup`).

```sh
cd crl_env
uv sync                                  # create .venv and build the extension
```

## Build

```sh
uv run maturin develop -r                # rebuild (release) after changing Rust code
uv run maturin generate-stubs -o src     # regenerate src/crl_env/_core.pyi
```

`_core.pyi` is generated: do not edit it by hand, regenerate it after changing `src/lib.rs`.

## Run

```sh
uv run python your_script.py
```

```python
from crl_env import CircuitEnv, Gate

env = CircuitEnv(n_in=2, targets=[0b0110], max_gates=6)
reward, done, solved = env.step((Gate.Xor, 0, 1))
```
