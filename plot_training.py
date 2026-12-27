"""Render average return and policy entropy curves from the training CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean


SERIES = {
    "actor_critic": ("Actor-Critic", "#204e9c", None),
    "ppo": ("PPO", "#af4b19", [6, 3]),
    "trpo": ("TRPO", "#007763", [5, 3, 1.5, 3]),
}


def trailing_average(values: list[float], window: int) -> list[float]:
    return [mean(values[max(0, index - window + 1):index + 1]) for index in range(len(values))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parent / "artifacts" / "part3")
    parser.add_argument("--extra-runs", type=Path, nargs="+", default=[], help="other training seeds to overlay")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("The averaging window must be positive")

    from reportlab.graphics import renderSVG
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import Color, HexColor, white

    run_dirs = [args.runs, *args.extra_runs]
    histories = {}
    for key in SERIES:
        histories[key] = []
        for directory in run_dirs:
            path = directory / key / "training.csv"
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            if not rows:
                parser.error(f"Training log is empty: {path}")
            histories[key].append(rows)
    steps = [int(row["environment_steps"]) for row in histories[next(iter(SERIES))][0]]
    if any([int(row["environment_steps"]) for row in rows] != steps
           for runs in histories.values() for rows in runs):
        parser.error("Training logs must have matching environment step counts")

    width, height = 860, 323
    figure = Drawing(width, height)
    figure.add(Rect(0, 0, width, height, fillColor=white, strokeColor=None))
    ink, subdued, grid = map(HexColor, ("#162941", "#495568", "#e1e6ef"))
    for left, field, title, units, tick in (
        (58, "mean_episode_return", "Mean episode return", "Clicks per session", 2.0),
        (478, "mean_policy_entropy", "Mean policy entropy", "Nats per action", 0.5),
    ):
        raw, smooth = [], []
        for runs in histories.values():
            seed_values = [[float(row[field]) for row in rows] for rows in runs]
            seed_averages = [trailing_average(values, args.window) for values in seed_values]
            faint_values = seed_averages if args.extra_runs else seed_values
            raw.extend(list(zip(steps, values)) for values in faint_values)
            smooth.append(list(zip(steps, map(mean, zip(*seed_averages)))))

        plot = LinePlot()
        plot.x, plot.y, plot.width, plot.height = left, 93, 346, 176
        plot.data = raw + smooth
        xmax = max(step for line in raw for step, _ in line)
        xmin, xmax = 0, max(xmax, 1)
        scale = 10 ** math.floor(math.log10(max(1, xmax / 5)))
        plot.xValueAxis.valueMin, plot.xValueAxis.valueMax = xmin, xmax
        plot.xValueAxis.valueStep = int(math.ceil(xmax / (5 * scale)) * scale)
        plot.xValueAxis.labelTextFormat = lambda value: f"{value:,.0f}"
        yvalues = [value for line in raw for _, value in line]
        plot.yValueAxis.valueMin = math.floor(min(yvalues) / tick) * tick
        plot.yValueAxis.valueMax = max(plot.yValueAxis.valueMin + tick, math.ceil(max(yvalues) / tick) * tick)
        plot.yValueAxis.valueStep = tick
        plot.yValueAxis.labelTextFormat = lambda value: f"{value:g}"
        plot.yValueAxis.visibleGrid = True
        plot.yValueAxis.gridStrokeColor = grid
        for axis in (plot.xValueAxis, plot.yValueAxis):
            axis.strokeColor = subdued
            axis.labels.fontName = "Helvetica"
            axis.labels.fontSize = 9
        for index, (_, hex_color, dash) in enumerate(SERIES.values()):
            color = HexColor(hex_color)
            for faint_index in range(index * len(run_dirs), (index + 1) * len(run_dirs)):
                plot.lines[faint_index].strokeColor = Color(*(0.82 + 0.18 * v for v in color.rgb()))
                plot.lines[faint_index].strokeWidth = 0.7
            plot.lines[index + len(raw)].strokeColor = color
            plot.lines[index + len(raw)].strokeWidth = 2.0
            plot.lines[index + len(raw)].strokeDashArray = dash
        figure.add(plot)
        figure.add(String(left, 302, title, fontName="Helvetica-Bold", fontSize=14, fillColor=ink))
        figure.add(String(left, 284, units, fontSize=10, fillColor=subdued))
        figure.add(String(left + 173, 60, "Environment interactions", fontSize=10,
                          textAnchor="middle", fillColor=subdued))

    for left, (label, color, dash) in zip((278, 401, 486), SERIES.values()):
        figure.add(Line(left, 35, left + 21, 35, strokeColor=HexColor(color),
                        strokeWidth=2, strokeDashArray=dash))
        figure.add(String(left + 28, 32, label, fontSize=10, fillColor=ink))
    if args.extra_runs:
        caption = f"{args.window}-update moving average: faint lines by seed, bold lines averaged across {len(run_dirs)} seeds."
    else:
        caption = f"Faint lines show individual updates. Bold lines show a trailing {args.window}-update mean."
    figure.add(String(width / 2, 13, caption,
                      textAnchor="middle", fontSize=9, fillColor=subdued))

    output = args.output or args.runs / ("training_curves_multi_seed.svg" if args.extra_runs else "training_curves.svg")
    output.parent.mkdir(parents=True, exist_ok=True)
    renderSVG.drawToFile(figure, str(output))


if __name__ == "__main__":
    main()
