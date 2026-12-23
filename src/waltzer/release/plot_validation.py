"""Render the waltzer-v1.1-54M-base pretraining run's validation history as SVG."""

import argparse
from contextlib import closing
from html import escape
from math import ceil, floor
from pathlib import Path
import re
import sqlite3

_VALIDATION = re.compile(r" INFO Step (\d+) validation loss ([\d.]+)")
_EARLY_END = 20_000


def _history(run: Path, through: int) -> list[tuple[int, float]]:
    """Recover early points from rotated logs; prefer persisted precise values."""
    points = {}
    logs = sorted(run.glob("training.log.*"), key=lambda path: int(path.suffix[1:]), reverse=True)
    # A fetched R2 run has SQLite history but no worker logs.
    current = run / "training.log"
    if current.is_file():
        logs.append(current)
    for path in logs:
        with path.open(encoding="utf-8") as log:
            for line in log:
                match = _VALIDATION.search(line)
                if match and int(match[1]) <= through:
                    points[int(match[1])] = float(match[2])
    database = (run / "pretrain-metrics.sqlite3").resolve().as_uri()
    with closing(sqlite3.connect(database + "?mode=ro", uri=True)) as connection:
        points.update(connection.execute(
            "SELECT step, value FROM metrics WHERE name = 'validation loss' AND step <= ?", (through,)
        ))
    if len(points) < 2 or max(points) != through:
        raise ValueError("Need at least two validation points ending at the selected update.")
    return sorted(points.items())


def _chart(points: list[tuple[int, float]]) -> str:
    """Show the initial loss drop and resolve later changes on a tighter scale."""
    end = points[-1][0]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 498" role="img" aria-labelledby="title description">',
           '<title id="title">waltzer-v1.1-54M-base overall validation loss</title>',
           '<desc id="description">Weighted validation loss over completed optimizer updates.</desc>',
           '<rect width="960" height="498" fill="#fff"/>',
           '<g font-family="system-ui, sans-serif" fill="#172334">']

    def text(x, y, label, *, size=12, anchor="start", bold=False):
        """Place one escaped axis or annotation label."""
        weight = ' font-weight="600"' if bold else ""
        svg.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" text-anchor="{anchor}"{weight}>{escape(label)}</text>')

    text(68, 30, "waltzer-v1.1-54M-base · Overall validation loss", size=23, bold=True)

    def panel(series, top, bottom):
        """Fit the axes to this part of the run."""
        x_min, x_max = series[0][0], series[-1][0]
        lo = floor(min(loss for _, loss in series) * 100)
        hi = max(lo + 1, ceil(max(loss for _, loss in series) * 100))
        y_min, y_max = lo / 100, hi / 100
        y_ticks = [n / 100 for n in range(lo, hi + 1, ceil((hi - lo) / 5))]
        x_ticks = [(s, f"{s:,}") for s in range(x_min, x_max + 1, ceil((x_max - x_min) / 6))]

        def x(step):
            """Map an update count to horizontal pixels."""
            return 68 + (step - x_min) / (x_max - x_min) * 860

        def y(loss):
            """Map loss to vertical pixels."""
            return bottom - (loss - y_min) / (y_max - y_min) * (bottom - top)

        for value in y_ticks:
            svg.append(f'<path d="M68 {y(value):.2f}H928" stroke="#dbe2ea"/>')
            text(59, round(y(value) + 4), f"{value:g}", anchor="end")
        svg.append(f'<path d="M68 {top}V{bottom}H928" stroke="#526177" fill="none"/>')
        for step, label in x_ticks:
            px = x(step)
            svg.append(f'<path d="M{px:.2f} {bottom}v4" stroke="#526177"/>')
            text(px, bottom + 20, label, anchor="middle")

        coordinates = " ".join(f"{x(step):.2f},{y(loss):.2f}" for step, loss in series)
        svg.append(f'<polyline points="{coordinates}" stroke="#066b9b" stroke-width="1.5" fill="none"/>')

    early = [point for point in points if point[0] <= _EARLY_END]
    if 1 < len(early) < len(points):
        panel(early, 64, 180)
        panel(points[len(early) - 1:], 240, 441)
    else:
        panel(points, 64, 441)
    text(498, 481, f"Completed optimizer updates · history through {end:,}", anchor="middle", bold=True)
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main() -> None:
    """Render the main run through a known validation update."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through-step", type=int, required=True)
    args = parser.parse_args()
    print(_chart(_history(args.run, args.through_step)), end="")


if __name__ == "__main__":
    main()
