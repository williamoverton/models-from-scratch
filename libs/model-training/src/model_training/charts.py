"""Render scalar histories within a terminal chart's resolution."""

from itertools import accumulate
from math import ceil

from textual_plotext import PlotextPlot


def _loss_trend(x, y, columns):
    """Sample a centered mean spanning about 5% of the visible reports, at least five."""
    radius = max(2, len(y) // 40)
    # Compute overlapping means in one pass, even on a long run.
    sums = list(accumulate(y, initial=0.0))
    intervals = min(len(y), columns) - 1
    steps, means = [], []
    for column in range(intervals + 1):
        # Include both endpoints and shorten the window at the visible edges.
        i = column * (len(y) - 1) // intervals
        start = max(0, i - radius)
        end = min(len(y), i + radius + 1)
        steps.append(x[i])
        means.append((sums[end] - sums[start]) / (end - start))
    return steps, means


def draw_series(
    chart: PlotextPlot, x: list[int] | list[float], y: list[float], *,
    learning_rate: bool = False, average: bool = False,
) -> None:
    """Bound Plotext's work while retaining local extrema on unsmoothed charts."""
    plot = chart.plt
    plot.clear_data()
    # Hidden tabs may not have a measured width yet.
    columns = max(120, chart.size.width)
    if average and len(y) >= 5:
        x, y = _loss_trend(x, y, columns)
    elif len(y) > 2 * columns:
        stride = ceil(len(y) / columns)
        indices = [0]
        for start in range(1, len(y) - 1, stride):
            bucket = range(start, min(start + stride, len(y) - 1))
            low = min(bucket, key=y.__getitem__)
            high = max(bucket, key=y.__getitem__)
            indices.append(min(low, high))
            if low != high:
                indices.append(max(low, high))
        indices.append(len(y) - 1)
        x = [x[i] for i in indices]
        y = [y[i] for i in indices]

    if learning_rate:
        # Plotext's fixed decimal labels can round neighboring tiny rates together.
        ticks = []
        if y:
            low, high = min(y), max(y)
            ticks = sorted({low, (low + high) / 2, high})
        for precision in range(4, 18):
            labels = [f"{value:.{precision}g}" for value in ticks]
            if len(set(labels)) == len(ticks):
                break
        plot.yticks(ticks, labels)
    if x:
        draw = plot.scatter if len(x) == 1 else plot.plot
        draw(x, y)
    chart.refresh()
