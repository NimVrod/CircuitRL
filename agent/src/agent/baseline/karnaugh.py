"""Karnaugh / Quine-McCluskey solver
"""

from crl_env import CircuitEnv, Gate

Implicant = tuple[int, int]  # (values, care): row r is covered when r & care == values


def prime_implicants(rows: set[int], n_in: int) -> set[Implicant]:
    current = {(r, (1 << n_in) - 1) for r in rows}
    primes: set[Implicant] = set()
    while current:
        merged: set[Implicant] = set()
        used: set[Implicant] = set()
        for a in current:
            for b in current:
                diff = a[0] ^ b[0]
                if a[1] == b[1] and a < b and diff & (diff - 1) == 0:  # differ in one bit
                    merged.add((a[0] & ~diff, a[1] & ~diff))
                    used |= {a, b}
        primes |= current - used
        current = merged
    return primes


def cover(rows: set[int], n_in: int) -> list[Implicant]:
    """Greedy: repeatedly take the prime covering the most uncovered rows."""
    primes = prime_implicants(rows, n_in)
    left = set(rows)
    chosen: list[Implicant] = []
    while left:
        best = max(primes, key=lambda p: sum(r & p[1] == p[0] for r in left))
        chosen.append(best)
        left = {r for r in left if r & best[1] != best[0]}
    return chosen


def play(env: CircuitEnv) -> None:
    n = env.n_in
    mask = (1 << (1 << n)) - 1

    def signal(gate: Gate, a: int, b: int, table: int) -> int:
        """Index of the signal `table`, adding gate(a, b) unless it already exists."""
        if table not in env.signals():
            env.step((gate, a, b))
        return env.signals().index(table)

    def chain(gate: Gate, xs: list[int]) -> int:
        """gate(gate(x0, x1), x2) ..., reusing existing signals."""
        acc = xs[0]
        for x in xs[1:]:
            if env.done:
                break
            a, b = env.signals()[acc], env.signals()[x]
            acc = signal(gate, acc, x, a & b if gate == Gate.And else a | b)
        return acc

    for target in env.targets:
        if target in (0, mask):  # constants can't be built (the env rejects them): skip
            continue
        products: list[int] = []
        for values, care in cover({r for r in range(1 << n) if target >> r & 1}, n):
            literals: list[int] = []
            for i in range(n):
                if env.done:
                    return
                if care >> i & 1:
                    positive = values >> i & 1
                    literals.append(i if positive else signal(Gate.Not, i, i, ~env.signals()[i] & mask))
            products.append(chain(Gate.And, literals))
        chain(Gate.Or, products)
        if env.done:
            return

