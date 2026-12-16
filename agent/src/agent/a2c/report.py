"""Renders bench results as an HTML table.

    uv run python -m agent.a2c.report results/a2c_bench.json results/a2c_bench.html
"""

import json
import sys
from statistics import mean

CSS = """
body { margin: 0; font-family: var(--font-sans, system-ui); color: var(--foreground, #111); }
h3 { font-size: 13px; font-weight: 600; margin: 0 0 6px; }
.note { font-size: 11.5px; color: var(--muted-foreground, #666); margin: 6px 0 18px; line-height: 1.5; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 12px; width: 100%; }
th, td { padding: 5px 7px; text-align: right; white-space: nowrap; }
th { font-weight: 500; color: var(--muted-foreground, #666); font-size: 11px; }
th.grp { text-align: center; color: var(--foreground, #111); border-bottom: 1px solid var(--border, #ddd); }
td:first-child, th:first-child { text-align: left; }
td { font-variant-numeric: tabular-nums; font-family: var(--font-mono, monospace); font-size: 11.5px; }
td:first-child { font-family: var(--font-sans, system-ui); font-size: 12px; }
tbody tr { border-top: 1px solid var(--border, #ddd); }
tr.grp td { font-family: var(--font-sans, system-ui); font-weight: 600; font-size: 12px; padding-top: 12px; }
.best { color: var(--success, #080); font-weight: 600; }
.dim { color: var(--muted-foreground, #888); }
"""


def fmt_time(s: float) -> str:
    return f"{s * 1e6:.0f} µs" if s < 1e-3 else f"{s * 1e3:.0f} ms" if s < 1 else f"{s:.1f} s"


def cells(runs: list[dict]) -> tuple[float, float | None, float, float]:
    solved = [r for r in runs if r["best"] is not None]
    over = mean(r["best"] - r["opt"] for r in solved) if solved else None
    optimal = sum(r["best"] == r["opt"] for r in solved) / len(runs)
    return len(solved) / len(runs), over, optimal, mean(r["total_s"] for r in runs)


def per_task_table(data: dict) -> str:
    runs = data["per_task"]
    agents = list(dict.fromkeys(r["agent"] for r in runs))
    head = "<th>agent</th><th>solved</th><th>optimal</th><th>gates over opt</th><th>time / task</th>"
    body = []
    for n in sorted({r["n_in"] for r in runs}):
        stats = {a: cells([r for r in runs if r["agent"] == a and r["n_in"] == n]) for a in agents}
        n_tasks = len({r["task"] for r in runs if r["n_in"] == n})
        top_solved = max(v[0] for v in stats.values())
        top_opt = max(v[2] for v in stats.values())
        body.append(f'<tr class="grp"><td colspan="5">{n} inputs · {n_tasks} tasks</td></tr>')
        for a, (solved, over, optimal, t) in stats.items():
            mark = lambda v, top: f'<span class="best">{v:.0%}</span>' if v == top else f"{v:.0%}"
            over_s = '<span class="dim">–</span>' if over is None else f"+{over:.2f}"
            body.append(f"<tr><td>{a}</td><td>{mark(solved, top_solved)}</td><td>{mark(optimal, top_opt)}</td>"
                        f"<td>{over_s}</td><td>{fmt_time(t)}</td></tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def generalist_table(data: dict) -> str:
    body = []
    for g in data["generalist"]:
        for split in ("test", "train"):
            rows = [{**r, "total_s": r["time_s"]} for r in g["rows"] if r["split"] == split]
            solved, over, optimal, t = cells(rows)
            over_s = "–" if over is None else f"+{over:.2f}"
            body.append(f"<tr><td>{g['agent']}</td><td>{split} ({len(rows)} fns)</td><td>{solved:.0%}</td>"
                        f"<td>{optimal:.0%}</td><td>{over_s}</td><td>{fmt_time(t)}</td><td>{g['train_s'] / 60:.0f} min · {g['episodes'] / 1000:.0f}k eps</td></tr>")
    head = "<th>agent</th><th>functions</th><th>solved</th><th>optimal</th><th>gates over opt</th><th>time / task</th><th>training</th>"
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def render(data: dict) -> str:
    budgets = sorted({(t["n_in"], t["max_gates"], t["budget_s"]) for t in data["tasks"]})
    budget_txt = ", ".join(f"{n} inputs: max {g} gates, {s:.0f} s" for n, g, s in budgets)
    seeds = len({r["seed"] for r in data["per_task"]})
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<h3>Per-task search: each agent works on one task and keeps its smallest solving netlist</h3>
{per_task_table(data)}
<div class="note">Budget per task ({budget_txt}); a run stops early once its netlist is optimal, so time / task is the
time to the optimum or the full budget. Optimum from exact search (<code>crl_env.min_netlist</code>). Solved and
optimal are shares of task × seed runs ({seeds} seeds; Karnaugh is deterministic, 1 run). Gates over opt is averaged over solved runs only.
10 runs in parallel, 1 CPU thread each.</div>
<h3>Generalist: one network trained on random 3-input functions, played greedily (one episode, no search)</h3>
{generalist_table(data)}
<div class="note">Test functions (a quarter of the 251 non-trivial ones) never appear as training targets.
Time / task is one greedy episode.</div>
</body></html>"""


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        html = render(json.load(f))
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(html)
