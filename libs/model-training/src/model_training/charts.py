"""Render scalar histories within a terminal chart's resolution."""

from math import ceil

from textual_plotext import PlotextPlot


def draw_series(
    chart: PlotextPlot, x: list[int] | list[float], y: list[float], *, learning_rate: bool = False
) -> None:
    """Keep endpoints and local extrema while bounding Plotext's line work."""
    plot = chart.plt
    plot.clear_data()
    # Hidden tabs may not have a measured width yet.
    columns = max(120, chart.size.width)
    if len(y) > 2 * columns:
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
