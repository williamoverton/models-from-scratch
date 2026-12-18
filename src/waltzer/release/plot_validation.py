"""Render the waltzer-v1-40M-base pretraining run's validation history as SVG."""

import argparse
from contextlib import closing
from html import escape
from math import ceil, floor
from pathlib import Path
import re
import sqlite3

# Completed update at each cutover. The new mix starts on the next update.
_DATASETS = (
    (315_261, "FineWeb", -12, 229, "end"),
    (322_269, "arXiv Papers", -10, 211, "end"),
    (323_000, "YouTube Commons", 12, 211, "start"),
    (786_600, "PrimeIntellect Math", 0, 229, "middle"),
    (990_600, "SwallowMath", 0, 211, "middle"),
    (1_274_651, "FineWeb-Edu", 0, 229, "middle"),
)
_VALIDATION = re.compile(r" INFO Step (\d+) validation loss ([\d.]+)")
_WARMUP_END = 20_000  # End of the early-loss panel, not the LR warmup.


def _history(run: Path, through: int) -> list[tuple[int, float]]:
    """Recover early points from rotated logs; prefer persisted precise values."""
    points = {}
    logs = sorted(run.glob("training.log.*"), key=lambda path: int(path.suffix[1:]), reverse=True)
    for path in (*logs, run / "training.log"):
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
    if min(points, default=0) != 1 or max(points, default=0) != through:
        raise ValueError("Need the main run history from update 1 through the selected validation update.")
    return sorted(points.items())


def _chart(points: list[tuple[int, float]]) -> str:
    """Show the initial loss drop and resolve later changes on a tighter scale."""
    end = points[-1][0]
    boundaries = [step for step, *_ in _DATASETS if step < end]
    early = [point for point in points if point[0] <= _WARMUP_END]
    detail = [point for point in points if point[0] >= _WARMUP_END]
    lo = floor(min(loss for _, loss in detail) * 10)
    hi = ceil(max(loss for _, loss in detail) * 10)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 498" role="img" aria-labelledby="title description">',
           '<title id="title">waltzer-v1-40M-base overall validation loss</title>',
           '<desc id="description">Weighted validation loss over completed updates. A separate panel shows the first 20,000 updates. Vertical markers identify dataset additions; losses across mix changes are not directly comparable.</desc>',
           '<rect width="960" height="498" fill="#fff"/>',
           '<g font-family="system-ui, sans-serif" fill="#172334">']

    def text(x, y, label, *, size=12, anchor="start", bold=False):
        """Place one escaped axis or annotation label."""
        weight = ' font-weight="600"' if bold else ""
        svg.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" text-anchor="{anchor}"{weight}>{escape(label)}</text>')

    text(68, 30, "waltzer-v1-40M-base · Overall validation loss", size=23, bold=True)
    text(68, 53, "First 20,000 updates · Wikipedia + Stack Exchange Q&A from the start", size=13, bold=True)

    def panel(series, x_min, x_max, y_min, y_max, top, bottom, x_ticks, y_ticks, *, annotate=False):
        """Draw one panel, keeping the line disconnected at each mix change."""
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

        if annotate:
            for step, name, offset, baseline, anchor in _DATASETS:
                if step >= x_max:
                    break
                px = x(step)
                svg.append(f'<path d="M{px + offset:.2f} {baseline + 4}L{px:.2f} {top}V{bottom}" stroke="#6d7787" stroke-width="1" stroke-dasharray="3 3" fill="none"/>')
                text(px + offset, baseline, f"{name} · {step:,}", anchor=anchor, bold=True)

        # Samples after a boundary belong to a different validation objective.
        commands = []
        boundary = iter(boundaries)
        next_boundary = next(boundary, x_max)
        for step, loss in series:
            move = not commands
            while step > next_boundary:
                move = True
                next_boundary = next(boundary, x_max)
            commands.append(f'{"M" if move else "L"}{x(step):.2f},{y(loss):.2f}')
        svg.append(f'<path d="{"".join(commands)}" stroke="#066b9b" stroke-width="1.5" fill="none"/>')

    panel(early, 0, _WARMUP_END, 2, 10, 64, 161,
          [(s, f"{s // 1000}k" if s else "0") for s in range(0, _WARMUP_END + 1, 5_000)], range(2, 11, 2))
    panel(detail, _WARMUP_END, end, lo / 10, hi / 10, 250, 441,
          [(s, f"{s / 1e6:g}M") for s in range(250_000, end + 1, 250_000)],
          [n / 10 for n in range(lo, hi + 1)], annotate=True)
    text(498, 481, f"Completed optimizer updates · history through {end:,}", anchor="middle", bold=True)
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main() -> None:
    """Render the main run through a known validation update."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through-step", type=int, required=True)
    args = parser.parse_args()
    if args.through_step <= _DATASETS[-1][0]:
        parser.error("choose an update after the last dataset addition")
    print(_chart(_history(args.run, args.through_step)), end="")


if __name__ == "__main__":
    main()
