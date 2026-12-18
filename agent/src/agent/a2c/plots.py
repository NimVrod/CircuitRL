"""Draws all charts for the report from the CSV files in agent/results/.

Reads only CSV files (training logs, test-set evaluations, experiments, random-play budget)
and writes every chart as PDF and PNG into results/charts/. A chart whose data does not
exist yet is skipped with a one-line message, so the script can run at any point of training.

Run: uv run python -m agent.a2c.plots [--results DIR]
"""

import argparse
import csv
import math
import re
import warnings
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, ScalarFormatter  # noqa: E402

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

SINGLE_PANEL_SIZE = (4.8, 3.2)
STACKED_PANELS_SIZE = (4.8, 4.4)
SMOOTHING_WINDOW = 5
BAND_ALPHA = 0.25

METHODS = ["Karnaugh", "A2C greedy", "A2C sampled", "random search"]
METHOD_LABELS = {
    "Karnaugh": "Karnaugh",
    "A2C greedy": "A2C zachłanny",
    "A2C sampled": "A2C próbkowany",
    "random search": "Przeszukiwanie losowe",
}
METHOD_COLORS = {
    "Karnaugh": "#4d4d4d",
    "A2C greedy": "#1f77b4",
    "A2C sampled": "#ff7f0e",
    "random search": "#2ca02c",
}
SIZE_LABELS = {3: "3 wejścia", 4: "4 wejścia", 5: "5 wejść"}
SIZE_COLORS = {3: "#8c564b", 4: "#17becf", 5: "#d62728"}
MAIN_RUN_LABELS = {"main_n5_scratch": "od zera", "main_n5_warm": "z inicjalizacją z modelu 4-wejściowego"}
MAIN_RUN_COLORS = {"main_n5_scratch": "#d62728", "main_n5_warm": "#9467bd"}
BASELINE_COLOR = "#7f7f7f"
# Experiments that are compared with one of their own variants instead of the 3-input baseline run.
OWN_BASELINE_VARIANTS = {"E10": "n4_default", "E11": "long_default"}
VARIANT_PREFIXES = ("n4_", "long_")
VARIANT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#e377c2", "#8c564b", "#17becf", "#bcbd22"]

LABEL_UPDATES = "Liczba kroków uczenia"
LABEL_SOLVED = "Odsetek rozwiązanych zadań [%]"
LABEL_SOLVED_SHORT_PANEL = "Odsetek rozwiązanych\nzadań [%]"
LABEL_GATES_VS_KARNAUGH = "Bramki względem Karnaugha"
LABEL_GATES_VS_KARNAUGH_SHORT_PANEL = "Bramki względem\nKarnaugha"
EXPERIMENT_BAR_PANELS = [
    ("greedy_solved_pct", "A2C zachłanny:\nrozwiązane [%]"),
    ("greedy_gates_vs_karnaugh", "A2C zachłanny:\nbramki wzgl. Karnaugha"),
    ("sampled_gates_vs_karnaugh", "A2C próbkowany:\nbramki wzgl. Karnaugha"),
]
LABEL_MEAN_GATES = "Średnia liczba bramek\n(rozwiązane)"
LABEL_ENTROPY = "Entropia polityki (znormalizowana)"
LABEL_CURRICULUM = "Poziom programu nauczania k"
LABEL_BUDGET = "Budżet bramek"

Row = dict[str, str]


# ---------- reading data ----------

def read_rows(path: Path) -> list[Row]:
    """All rows of a CSV file, or an empty list when the file is missing or empty."""
    if not path.is_file():
        return []
    with path.open(newline="") as file:
        return [row for row in csv.DictReader(file) if any((value or "").strip() for value in row.values())]


def to_float(text: str | None) -> float:
    try:
        return float(text) if text is not None and text.strip() else math.nan
    except ValueError:
        return math.nan


def column(rows: list[Row], name: str, scale: float = 1.0) -> np.ndarray:
    return np.array([to_float(row.get(name)) * scale for row in rows], dtype=float)


def read_training_log(path: Path) -> list[Row]:
    rows = [row for row in read_rows(path) if not math.isnan(to_float(row.get("update")))]
    return sorted(rows, key=lambda row: to_float(row["update"]))


def experiment_number(experiment: str) -> int:
    match = re.fullmatch(r"E(\d+)", experiment)
    return int(match.group(1)) if match else -1


# ---------- labels and number formatting ----------

def decimal_comma(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "\u2212")


def tick_text(value: float, _position: float | None = None) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}".replace(",", "\u2009").replace("-", "\u2212")
    return f"{value:g}".replace(".", ",").replace("-", "\u2212")


def ms_text(milliseconds: float) -> str:
    if math.isnan(milliseconds):
        return "? ms"
    return f"{decimal_comma(milliseconds, 1)} ms" if milliseconds < 10 else f"{milliseconds:.0f} ms"


VARIANT_PATTERNS: list[tuple[str, Callable[[str], str]]] = [
    (r"default", lambda _value: "bazowy"),
    (r"gate_cost=(.+)", lambda value: f"koszt {value.replace('.', ',')}"),
    (r"hidden=(.+)", lambda value: f"szer. {value}"),
    (r"encoder=(.+)", lambda value: f"koder {value}"),
    (r"head=(.+)", lambda value: f"głowice {value}"),
    (r"gae=?(.+)", lambda value: f"GAE λ={value.replace('.', ',')}"),
    (r"shaping", lambda _value: "kształtowanie"),
    (r"partial=(.+)", lambda value: f"częściowa {value.replace('.', ',')}"),
    (r"no_extras", lambda _value: "bez cech odległości"),
    (r"entropy=(.+)", lambda value: f"entropia {value.replace('.', ',')}"),
    (r"episodes=(.+)", lambda value: f"epizody {value}"),
    (r"lr=(.+)", lambda value: "wsp. ucz. " + value.replace("e-", "·10^-").replace("^-4", "⁻⁴").replace("^-3", "⁻³")),
    (r"max_gates=(.+)", lambda value: f"budżet {value}"),
]


def variant_part_label(part: str) -> str:
    for pattern, make_label in VARIANT_PATTERNS:
        match = re.fullmatch(pattern, part)
        if match:
            return make_label(match.group(1) if match.groups() else "")
    return part


def variant_label(variant: str) -> str:
    """Short Polish label of an experiment variant, e.g. 'gae0.95+shaping' -> 'GAE λ=0,95 + kształtowanie'."""
    for prefix in VARIANT_PREFIXES:
        variant = variant.removeprefix(prefix)
    return " + ".join(variant_part_label(part) for part in variant.split("+") if part)


# ---------- drawing helpers ----------

def smooth(values: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Trailing rolling mean that ignores missing values."""
    smoothed = np.full(len(values), math.nan)
    for index in range(len(values)):
        window_values = values[max(0, index - window + 1): index + 1]
        window_values = window_values[~np.isnan(window_values)]
        if len(window_values):
            smoothed[index] = window_values.mean()
    return smoothed


def seed_band(training_logs: list[list[Row]], column_name: str,
              scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean, min and max over seeds of a smoothed column, on the update grid of the shortest log."""
    shortest_log = min(training_logs, key=lambda rows: to_float(rows[-1]["update"]))
    updates = column(shortest_log, "update")
    curves = []
    for rows in training_logs:
        values = smooth(column(rows, column_name, scale))
        known = ~np.isnan(values)
        if known.sum() == 0:
            curves.append(np.full(len(updates), math.nan))
            continue
        curve = np.interp(updates, column(rows, "update")[known], values[known])
        curve[updates < column(rows, "update")[known][0]] = math.nan
        curves.append(curve)
    stacked = np.vstack(curves)
    if np.all(np.isnan(stacked)):
        nan_curve = np.full(len(updates), math.nan)
        return updates, nan_curve, nan_curve, nan_curve
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns where every seed is missing stay nan
        return updates, np.nanmean(stacked, axis=0), np.nanmin(stacked, axis=0), np.nanmax(stacked, axis=0)


def plot_band(axes: Axes, training_logs: list[list[Row]], column_name: str, color: str, label: str | None,
              scale: float = 1.0, linestyle: str = "-") -> None:
    updates, mean, lowest, highest = seed_band(training_logs, column_name, scale)
    axes.plot(updates, mean, color=color, label=label, linewidth=1.5, linestyle=linestyle)
    if len(training_logs) > 1:
        axes.fill_between(updates, lowest, highest, color=color, alpha=BAND_ALPHA, linewidth=0)


def style_axes(axes: Axes) -> None:
    axes.grid(True, color="#dddddd", linewidth=0.6)
    axes.set_axisbelow(True)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)


def use_decimal_comma(figure: Figure) -> None:
    """Polish number format on numeric axes (axes with fixed text labels keep them)."""
    for axes in figure.axes:
        for axis in (axes.xaxis, axes.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(tick_text))


def new_figure(size: tuple[float, float] = SINGLE_PANEL_SIZE, rows: int = 1, columns: int = 1,
               sharex: bool = False, sharey: bool = False) -> tuple[Figure, list[Axes]]:
    figure, axes = plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False,
                                sharex=sharex, sharey=sharey)
    panels = [panel for panel_row in axes for panel in panel_row]
    for panel in panels:
        style_axes(panel)
    return figure, panels


class ChartWriter:
    def __init__(self, charts_dir: Path):
        self.charts_dir = charts_dir
        self.written: list[str] = []

    def save(self, figure: Figure, name: str) -> None:
        use_decimal_comma(figure)
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(self.charts_dir / f"{name}.pdf")
        figure.savefig(self.charts_dir / f"{name}.png", dpi=200)
        plt.close(figure)
        self.written.append(name)
        print(f"wrote {name}")


def skip(name: str) -> None:
    print(f"skip {name}: no data")


# ---------- data selection ----------

def main_run_logs(results_dir: Path, n_in: int) -> tuple[str, list[list[Row]]]:
    """Name and training logs (one per seed) of the learning curve shown for an input size."""
    if n_in == 3:
        logs = [read_training_log(path / "train.csv")
                for path in sorted((results_dir / "runs" / "exp").glob("baseline__default__s*"))]
        logs = [rows for rows in logs if rows]
        if logs:
            return "baseline", logs
    run = {3: "main_n3", 4: "main_n4", 5: "main_n5_scratch"}[n_in]
    rows = read_training_log(results_dir / "runs" / run / "train.csv")
    return run, [rows] if rows else []


def latest_rows_by_method(rows: list[Row]) -> dict[str, Row]:
    """For each method, the row with the largest update (the last one when updates tie)."""
    latest: dict[str, Row] = {}
    for row in rows:
        method = row.get("method", "")
        if method not in latest or to_float(row.get("update")) >= to_float(latest[method].get("update")):
            latest[method] = row
    return latest


def final_run_for_size(final_rows: list[Row], n_in: int) -> str | None:
    preferred = {4: ["main_n4"], 5: ["main_n5_scratch", "main_n5_warm"]}.get(n_in, [])
    runs_of_size = [row["run"] for row in final_rows if to_float(row.get("n_in")) == n_in]
    for run in preferred:
        if run in runs_of_size:
            return run
    return runs_of_size[-1] if runs_of_size else None


def experiment_runs(experiment_rows: list[Row], experiment: str) -> dict[str, list[Row]]:
    """Rows of one experiment grouped by variant, in the order they first appear."""
    variants: dict[str, list[Row]] = {}
    for row in experiment_rows:
        if row.get("experiment") == experiment:
            variants.setdefault(row.get("variant", ""), []).append(row)
    return variants


def mean_and_range(rows: list[Row], column_name: str) -> tuple[float, float, float]:
    values = [value for value in (to_float(row.get(column_name)) for row in rows) if not math.isnan(value)]
    if not values:
        return math.nan, math.nan, math.nan
    return sum(values) / len(values), min(values), max(values)


# ---------- charts ----------

def chart_learning(writer: ChartWriter, results_dir: Path, n_in: int) -> None:
    name = f"learning_n{n_in}"
    run, logs = main_run_logs(results_dir, n_in)
    if not logs:
        return skip(name)
    figure, (solve_axes, gates_axes) = new_figure(STACKED_PANELS_SIZE, rows=2, sharex=True)
    color = SIZE_COLORS[n_in]
    plot_band(solve_axes, logs, "sampled_solve_rate", color, None, scale=100)
    plot_band(gates_axes, logs, "sampled_mean_gates", color, None)
    solve_axes.set_ylabel(LABEL_SOLVED_SHORT_PANEL)
    solve_axes.set_ylim(-2, 102)
    gates_axes.set_ylabel(LABEL_MEAN_GATES)
    gates_axes.set_xlabel(LABEL_UPDATES)
    curriculum = column(logs[0], "curriculum_k")
    if run != "baseline" and not np.all(np.isnan(curriculum)):
        curriculum_axes = solve_axes.twinx()
        curriculum_axes.step(column(logs[0], "update"), curriculum, where="post", color="#7f7f7f",
                             linestyle="--", linewidth=1.2, label="k")
        curriculum_axes.set_ylabel(LABEL_CURRICULUM)
        curriculum_axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        curriculum_axes.spines["top"].set_visible(False)
        solve_axes.plot([], [], color=color, label="rozwiązane (próbkowanie)")
        solve_axes.plot([], [], color="#7f7f7f", linestyle="--", label="k")
        solve_axes.legend(loc="lower right", fontsize=8, framealpha=0.9)
    writer.save(figure, name)


def chart_entropy(writer: ChartWriter, results_dir: Path, n_in: int) -> None:
    name = f"entropy_n{n_in}"
    _run, logs = main_run_logs(results_dir, n_in)
    if not logs or all(np.all(np.isnan(column(rows, "entropy"))) for rows in logs):
        return skip(name)
    figure, (axes,) = new_figure()
    plot_band(axes, logs, "entropy", SIZE_COLORS[n_in], None)
    axes.set_xlabel(LABEL_UPDATES)
    axes.set_ylabel(LABEL_ENTROPY)
    axes.set_ylim(bottom=0)
    writer.save(figure, name)


def chart_test_curve(writer: ChartWriter, results_dir: Path, run: str, name: str) -> None:
    rows = [row for row in read_rows(results_dir / "test_curve.csv") if row.get("run") == run]
    if not any(row.get("method") in ("A2C greedy", "A2C sampled") for row in rows):
        return skip(name)
    figure, (solve_axes, gates_axes) = new_figure(STACKED_PANELS_SIZE, rows=2, sharex=True)
    latest = latest_rows_by_method(rows)
    reference_values = {"Karnaugh": (100.0, 0.0)}
    for method in ("Karnaugh", "random search"):
        if method in latest:
            reference_values[method] = (to_float(latest[method].get("solved_pct")),
                                        to_float(latest[method].get("gates_vs_karnaugh")))
    for method in ("Karnaugh", "random search"):
        if method not in reference_values:
            continue
        solved_pct, gates_vs_karnaugh = reference_values[method]
        if method == "Karnaugh":
            gates_vs_karnaugh = 0.0
        style = {"color": METHOD_COLORS[method], "linestyle": ":" if method == "Karnaugh" else "--", "linewidth": 1.2}
        if not math.isnan(solved_pct):
            solve_axes.axhline(solved_pct, label=METHOD_LABELS[method], **style)  # pyright: ignore[reportArgumentType]
        if not math.isnan(gates_vs_karnaugh):
            gates_axes.axhline(gates_vs_karnaugh, **style)  # pyright: ignore[reportArgumentType]
    for method in ("A2C greedy", "A2C sampled"):
        method_rows = sorted((row for row in rows if row.get("method") == method), key=lambda row: to_float(row["update"]))
        if not method_rows:
            continue
        updates = column(method_rows, "update")
        style = {"color": METHOD_COLORS[method], "marker": "o", "markersize": 3.5, "linewidth": 1.4}
        solve_axes.plot(updates, column(method_rows, "solved_pct"), label=METHOD_LABELS[method], **style)  # pyright: ignore[reportArgumentType]
        gates_axes.plot(updates, column(method_rows, "gates_vs_karnaugh"), **style)  # pyright: ignore[reportArgumentType]
    solve_axes.set_ylabel(LABEL_SOLVED_SHORT_PANEL)
    solve_axes.set_ylim(-2, 105)
    gates_axes.set_ylabel(LABEL_GATES_VS_KARNAUGH_SHORT_PANEL)
    gates_axes.set_xlabel(LABEL_UPDATES)
    handles, labels = solve_axes.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda index: [METHOD_LABELS[method] for method in METHODS].index(labels[index]))
    figure.legend([handles[index] for index in order], [labels[index] for index in order],
                  loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    writer.save(figure, name)


def chart_final(writer: ChartWriter, results_dir: Path, n_in: int) -> None:
    name = f"final_n{n_in}"
    final_rows = read_rows(results_dir / "final_results.csv")
    run = final_run_for_size(final_rows, n_in)
    if run is None:
        return skip(name)
    latest = latest_rows_by_method([row for row in final_rows if row.get("run") == run])
    methods = [method for method in METHODS if method in latest]
    if not methods:
        return skip(name)
    figure, (solve_axes, gates_axes) = new_figure((4.8, 3.4), columns=2)
    positions = np.arange(len(methods))
    for panel, column_name in ((solve_axes, "solved_pct"), (gates_axes, "gates_vs_karnaugh")):
        for position, method in zip(positions, methods):
            value = to_float(latest[method].get(column_name))
            if method == "Karnaugh" and column_name == "gates_vs_karnaugh" and math.isnan(value):
                value = 0.0
            label = f"{METHOD_LABELS[method]} ({ms_text(to_float(latest[method].get('ms_per_target')))})"
            panel.bar(position, 0 if math.isnan(value) else value, width=0.7, color=METHOD_COLORS[method],
                      label=label if panel is solve_axes else None)
            text = "–" if math.isnan(value) else (f"{value:.0f}" if column_name == "solved_pct" else decimal_comma(value))
            panel.annotate(text, (position, 0 if math.isnan(value) else value), textcoords="offset points",
                           xytext=(0, 2 if math.isnan(value) or value >= 0 else -9), ha="center", fontsize=8)
        panel.set_xticks([])
        panel.axhline(0, color="#333333", linewidth=0.8)
    solve_axes.set_ylabel(LABEL_SOLVED)
    solve_axes.set_ylim(0, 112)
    gates_axes.set_ylabel(LABEL_GATES_VS_KARNAUGH)
    gates_axes.margins(y=0.15)
    figure.legend(loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    writer.save(figure, name)


def eval_file_for_run(results_dir: Path, run: str) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for run_name in {run, run.split("/")[-1], run.replace("/", "__")}:
        for path in (results_dir / "eval").glob("*.csv"):
            match = re.fullmatch(re.escape(run_name) + r"_u(\d+)\.csv", path.name)
            if match:
                candidates.append((int(match.group(1)), path))
    return max(candidates)[1] if candidates else None


def chart_scatter(writer: ChartWriter, results_dir: Path, n_in: int = 3) -> None:
    name = f"scatter_n{n_in}"
    run = final_run_for_size(read_rows(results_dir / "final_results.csv"), n_in)
    eval_path = eval_file_for_run(results_dir, run) if run else None
    rows = read_rows(eval_path) if eval_path else []
    karnaugh_gates = {row["target"]: to_float(row.get("gates")) for row in rows
                      if row.get("method") == "Karnaugh" and to_float(row.get("solved")) == 1}
    if not karnaugh_gates:
        return skip(name)
    figure, (axes,) = new_figure((4.0, 3.8))
    random_generator = np.random.default_rng(0)
    largest_gates = max(karnaugh_gates.values())
    points_drawn = False
    for method, offset in (("A2C greedy", -0.08), ("A2C sampled", 0.08)):
        pairs = [(karnaugh_gates[row["target"]], to_float(row.get("gates"))) for row in rows
                 if row.get("method") == method and to_float(row.get("solved")) == 1 and row["target"] in karnaugh_gates]
        if not pairs:
            continue
        points_drawn = True
        karnaugh_values, a2c_values = (np.array(values) for values in zip(*pairs))
        largest_gates = max(largest_gates, float(a2c_values.max()))
        jitter = random_generator.uniform(-0.12, 0.12, size=(2, len(pairs)))
        axes.scatter(karnaugh_values + offset + jitter[0], a2c_values + offset + jitter[1], s=10, alpha=0.45,
                     color=METHOD_COLORS[method], label=METHOD_LABELS[method], linewidths=0)
    if not points_drawn:
        plt.close(figure)
        return skip(name)
    limit = largest_gates + 1
    axes.plot([0, limit], [0, limit], color="#333333", linewidth=0.9, linestyle="--", label="y = x")
    axes.set_xlim(0, limit)
    axes.set_ylim(0, limit)
    axes.set_aspect("equal")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_xlabel("Bramki – Karnaugh")
    axes.set_ylabel("Bramki – A2C")
    axes.legend(loc="upper left", fontsize=8, markerscale=1.8, framealpha=0.9)
    writer.save(figure, name)


def chart_scratch_vs_warm(writer: ChartWriter, results_dir: Path) -> None:
    name = "scratch_vs_warm_n5"
    logs = {run: read_training_log(results_dir / "runs" / run / "train.csv") for run in MAIN_RUN_LABELS}
    if not all(logs.values()):
        return skip(name)
    test_rows = [row for row in read_rows(results_dir / "test_curve.csv") if row.get("method") == "A2C sampled"]
    test_runs = {run: sorted((row for row in test_rows if row.get("run") == run), key=lambda row: to_float(row["update"]))
                 for run in MAIN_RUN_LABELS}
    with_test_panel = all(test_runs.values())
    if with_test_panel:
        figure, (train_axes, test_axes) = new_figure(STACKED_PANELS_SIZE, rows=2, sharex=True)
    else:
        figure, (train_axes,) = new_figure()
        test_axes = None
    for run, rows in logs.items():
        # the training solve rate is measured on targets of the run's own curriculum level, so the level k itself
        # shows the progress of the two runs better
        train_axes.step(column(rows, "update"), column(rows, "curriculum_k"), where="post",
                        color=MAIN_RUN_COLORS[run], label=MAIN_RUN_LABELS[run], linewidth=1.5)
        if test_axes is not None:
            test_axes.plot(column(test_runs[run], "update"), column(test_runs[run], "solved_pct"),
                           color=MAIN_RUN_COLORS[run], marker="o", markersize=3.5, linewidth=1.4)
    train_axes.set_ylabel("Poziom programu\nnauczania k")
    if test_axes is not None:
        test_axes.set_ylabel("Rozwiązane – zbiór testowy,\nA2C próbkowany [%]")
        test_axes.set_ylim(-2, 102)
        test_axes.set_xlabel(LABEL_UPDATES)
    else:
        train_axes.set_xlabel(LABEL_UPDATES)
    figure.legend(*train_axes.get_legend_handles_labels(), loc="outside lower center", ncol=1, fontsize=8, frameon=False)
    writer.save(figure, name)


def baseline_experiment_rows(experiment_rows: list[Row]) -> list[Row]:
    return [row for row in experiment_rows if row.get("experiment") == "baseline"]


def experiment_groups(experiment_rows: list[Row], experiment: str) -> list[tuple[str, list[Row], bool]]:
    """(variant, rows, is_baseline) of one experiment, its baseline first.

    E1-E9 are compared with the 3-input baseline run; experiments in OWN_BASELINE_VARIANTS
    with their own baseline variant (e.g. E10 with n4_default)."""
    variants = experiment_runs(experiment_rows, experiment)
    own_baseline = OWN_BASELINE_VARIANTS.get(experiment)
    if own_baseline is not None:
        baseline_rows = variants.pop(own_baseline, [])
    else:
        baseline_rows = baseline_experiment_rows(experiment_rows)
    groups = [(variant, rows, False) for variant, rows in variants.items()]
    return ([("default", baseline_rows, True)] if baseline_rows else []) + groups


def chart_experiment_bars(writer: ChartWriter, experiment_rows: list[Row], experiment: str) -> None:
    name = f"experiment_{experiment}"
    groups = experiment_groups(experiment_rows, experiment)
    if not any(not is_baseline for _variant, _rows, is_baseline in groups):
        return skip(name)
    height = max(2.4, 1.3 + 0.4 * len(groups))
    figure, panels = new_figure((7.2, height), columns=len(EXPERIMENT_BAR_PANELS), sharey=True)
    positions = np.arange(len(groups))[::-1]
    for panel, (column_name, panel_label) in zip(panels, EXPERIMENT_BAR_PANELS):
        for position, (_variant, rows, is_baseline) in zip(positions, groups):
            mean, lowest, highest = mean_and_range(rows, column_name)
            if math.isnan(mean):
                continue
            panel.barh(position, mean, height=0.6, color=BASELINE_COLOR if is_baseline else METHOD_COLORS["A2C greedy"],
                       hatch="///" if is_baseline else None, edgecolor="white", linewidth=0.5,
                       xerr=[[mean - lowest], [highest - mean]] if len(rows) > 1 else None,
                       error_kw={"elinewidth": 0.9, "capsize": 2.5, "ecolor": "#333333"})
        panel.axvline(0, color="#333333", linewidth=0.8)
        panel.grid(axis="y", visible=False)
        panel.set_xlabel(panel_label)
        if column_name.endswith("solved_pct"):
            panel.set_xlim(0, 105)
        else:
            panel.margins(x=0.1)
    panels[0].set_yticks(positions, [variant_label(variant) for variant, _rows, _is_baseline in groups], fontsize=8)
    for panel in panels[1:]:
        panel.tick_params(axis="y", left=False)
    writer.save(figure, name)


def experiment_training_logs(results_dir: Path, rows: list[Row]) -> list[list[Row]]:
    logs = [read_training_log(results_dir / "runs" / "exp" / row.get("run", "") / "train.csv") for row in rows]
    return [log for log in logs if log]


def chart_experiment_curves(writer: ChartWriter, results_dir: Path, experiment_rows: list[Row], experiment: str) -> None:
    name = f"experiment_{experiment}_curves"
    groups = experiment_groups(experiment_rows, experiment)
    variant_logs = {variant: experiment_training_logs(results_dir, rows)
                    for variant, rows, is_baseline in groups if not is_baseline}
    variant_logs = {variant: logs for variant, logs in variant_logs.items() if logs}
    baseline_logs: list[list[Row]] = []
    for _variant, rows, is_baseline in groups:
        if is_baseline:
            baseline_logs = experiment_training_logs(results_dir, rows)
    if not baseline_logs and experiment not in OWN_BASELINE_VARIANTS:
        run, logs = main_run_logs(results_dir, 3)
        baseline_logs = logs if run == "baseline" else []
    # an experiment with its own baseline (e.g. the long E11 run) is drawn even before its other variants exist
    if not variant_logs and not (experiment in OWN_BASELINE_VARIANTS and baseline_logs):
        return skip(name)
    figure, (axes,) = new_figure()
    if baseline_logs:
        plot_band(axes, baseline_logs, "sampled_solve_rate", BASELINE_COLOR, "bazowy", scale=100, linestyle="--")
    for index, (variant, logs) in enumerate(variant_logs.items()):
        plot_band(axes, logs, "sampled_solve_rate", VARIANT_COLORS[index % len(VARIANT_COLORS)],
                  variant_label(variant), scale=100)
    axes.set_xlabel(LABEL_UPDATES)
    axes.set_ylabel(LABEL_SOLVED)
    axes.set_ylim(-2, 102)
    axes.legend(loc="lower right", fontsize=8, framealpha=0.9)
    writer.save(figure, name)


def chart_experiments_overview(writer: ChartWriter, experiment_rows: list[Row]) -> None:
    name = "experiments_overview"
    experiments = sorted({row["experiment"] for row in experiment_rows if experiment_number(row.get("experiment", "")) > 0
                          and row["experiment"] not in OWN_BASELINE_VARIANTS}, key=experiment_number)
    bars: list[tuple[str, float, float, float]] = []
    for experiment in experiments:
        for variant, rows in experiment_runs(experiment_rows, experiment).items():
            mean, lowest, highest = mean_and_range(rows, "greedy_gates_vs_karnaugh")
            if not math.isnan(mean):
                bars.append((f"{experiment}: {variant_label(variant)}", mean, lowest, highest))
    if not bars:
        return skip(name)
    figure, (axes,) = new_figure((4.8, max(2.4, 0.8 + 0.24 * len(bars))))
    positions = np.arange(len(bars))[::-1]
    means = np.array([bar[1] for bar in bars])
    errors = np.array([[bar[1] - bar[2] for bar in bars], [bar[3] - bar[1] for bar in bars]])
    axes.barh(positions, means, height=0.65, color=METHOD_COLORS["A2C greedy"], xerr=errors,
              error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#333333"})
    axes.set_yticks(positions, [bar[0] for bar in bars], fontsize=7.5)
    axes.grid(axis="y", visible=False)
    axes.axvline(0, color="#333333", linewidth=0.8)
    baseline_mean, _lowest, _highest = mean_and_range(baseline_experiment_rows(experiment_rows), "greedy_gates_vs_karnaugh")
    if not math.isnan(baseline_mean):
        axes.axvline(baseline_mean, color=BASELINE_COLOR, linestyle="--", linewidth=1.3,
                     label=f"bazowy ({decimal_comma(baseline_mean)})")
        figure.legend(loc="outside lower center", fontsize=8, frameon=False)
    axes.set_xlabel(LABEL_GATES_VS_KARNAUGH)
    writer.save(figure, name)


def chart_random_budget(writer: ChartWriter, results_dir: Path) -> None:
    name = "random_budget"
    rows = read_rows(results_dir / "random_budget.csv")
    by_size: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        n_in = to_float(row.get("n_in"))
        if not math.isnan(n_in):
            by_size[int(n_in)].append(row)
    if not by_size:
        return skip(name)
    figure, (axes,) = new_figure()
    all_rates = np.concatenate([column(size_rows, "episode_solve_rate", 100) for size_rows in by_size.values()])
    positive_rates = all_rates[all_rates > 0]
    log_scale = len(positive_rates) > 0 and positive_rates.max() / positive_rates.min() >= 100
    for n_in in sorted(by_size):
        size_rows = sorted(by_size[n_in], key=lambda row: to_float(row.get("max_gates")))
        rates = column(size_rows, "episode_solve_rate", 100)
        if log_scale:
            rates[rates <= 0] = math.nan
        axes.plot(column(size_rows, "max_gates"), rates, marker="o", markersize=3.5, linewidth=1.4,
                  color=SIZE_COLORS.get(n_in, "#333333"), label=SIZE_LABELS.get(n_in, f"{n_in} wejść"))
    if log_scale:
        axes.set_yscale("log")
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _position: tick_text(value)))
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_xlabel(LABEL_BUDGET)
    axes.set_ylabel("Udane losowe epizody [%]")
    figure.legend(loc="outside lower center", ncol=len(by_size), fontsize=8, frameon=False)
    writer.save(figure, name)


# ---------- main ----------

def draw_all(results_dir: Path) -> list[str]:
    writer = ChartWriter(results_dir / "charts")
    experiment_rows = read_rows(results_dir / "experiments.csv")
    experiments = sorted({row["experiment"] for row in experiment_rows if experiment_number(row.get("experiment", "")) > 0},
                         key=experiment_number)
    charts: list[tuple[str, Callable[[], None]]] = []
    for n_in in (3, 4, 5):
        charts.append((f"learning_n{n_in}", lambda n_in=n_in: chart_learning(writer, results_dir, n_in)))
        charts.append((f"entropy_n{n_in}", lambda n_in=n_in: chart_entropy(writer, results_dir, n_in)))
    for run, name in (("main_n4", "test_curve_n4"), ("main_n5_scratch", "test_curve_n5"),
                      ("main_n5_warm", "test_curve_n5_warm")):
        charts.append((name, lambda run=run, name=name: chart_test_curve(writer, results_dir, run, name)))
    for n_in in (3, 4, 5):
        charts.append((f"final_n{n_in}", lambda n_in=n_in: chart_final(writer, results_dir, n_in)))
    charts.append(("scatter_n3", lambda: chart_scatter(writer, results_dir)))
    charts.append(("scratch_vs_warm_n5", lambda: chart_scratch_vs_warm(writer, results_dir)))
    for experiment in experiments:
        charts.append((f"experiment_{experiment}",
                       lambda experiment=experiment: chart_experiment_bars(writer, experiment_rows, experiment)))
        charts.append((f"experiment_{experiment}_curves",
                       lambda experiment=experiment: chart_experiment_curves(writer, results_dir, experiment_rows, experiment)))
    if not experiments:
        skip("experiment_<E>")
    charts.append(("experiments_overview", lambda: chart_experiments_overview(writer, experiment_rows)))
    charts.append(("random_budget", lambda: chart_random_budget(writer, results_dir)))
    for name, draw in charts:
        try:
            draw()
        except Exception as error:  # one broken chart must not stop the others
            plt.close("all")
            print(f"skip {name}: {type(error).__name__}: {error}")
    return writer.written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR, help="results directory with the CSV files")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "legend.fontsize": 8, "pdf.fonttype": 42})
    written = draw_all(args.results)
    print(f"{len(written)} charts in {args.results / 'charts'}")


if __name__ == "__main__":
    main()
