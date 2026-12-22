"""Display cumulative training work against time spent running."""

from datetime import timedelta

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static
from textual_plotext import PlotextPlot

from model_training.charts import draw_series
from model_training.history import TokenPoint


def _milestones(point: TokenPoint, pace: float | None) -> str:
    """Estimate remaining active time, not a wall-clock finish date."""
    estimates = []
    for label, target in (("100M", 100_000_000), ("500M", 500_000_000), ("1B", 1_000_000_000), ("5B", 5_000_000_000)):
        remaining = target - point.tokens
        if remaining <= 0:
            eta = "reached"
        elif pace and pace > 0:
            eta = str(timedelta(seconds=round(remaining / pace)))
        else:
            eta = "—"
        estimates.append(f"{label}: {eta}")
    return "Estimated time left   " + "   ·   ".join(estimates)


class TokenTimeline(Vertical):
    """Plot token reports and estimate progress from recent end-to-end throughput."""

    def compose(self) -> ComposeResult:
        """Keep totals and estimates visible above the two time series."""
        yield Static(id="token-summary")
        yield Static(id="token-milestones")
        with Horizontal(id="token-charts"):
            yield PlotextPlot(id="token-total")
            yield PlotextPlot(id="token-rate")

    def restore(self, points: list[TokenPoint]) -> None:
        """Replace the timeline after opening or rolling back to a checkpoint."""
        self.points = {point.step: point for point in points}
        self.refresh_points()

    def record(self, point: TokenPoint) -> None:
        """Replace duplicate steps just as the metric store does."""
        self.points[point.step] = point
        self.refresh_points()

    def refresh_points(self) -> None:
        """Render both series in the same time units, including short runs."""
        if not self.points:
            self.query_one("#token-summary", Static).update("")
            self.query_one("#token-milestones", Static).update("")
            for chart in self.query(PlotextPlot):
                draw_series(chart, [], [])
            return
        latest = next(reversed(self.points.values()))
        estimated = any(p.recorded_at is None for p in self.points.values())
        elapsed = timedelta(seconds=round(latest.active_seconds))
        self.query_one("#token-summary", Static).update(
            f"{latest.tokens:,} tokens   ·   Active time: {elapsed}"
            + (" (includes estimated history)" if estimated else "")
        )

        # Include validation, saving and generation in the forecast, unlike training-only tokens/s.
        start = latest
        for point in reversed(self.points.values()):
            start = point
            if latest.active_seconds - start.active_seconds >= 600:
                break
        seconds = latest.active_seconds - start.active_seconds
        pace = (latest.tokens - start.tokens) / seconds if seconds > 0 else latest.rate
        self.query_one("#token-milestones", Static).update(_milestones(latest, pace))

        unit, divisor = ("hours", 3600) if latest.active_seconds >= 3600 else ("minutes", 60)
        for chart_id, title in (("token-total", "Tokens trained (millions)"), ("token-rate", "Training tokens/s")):
            chart = self.query_one(f"#{chart_id}", PlotextPlot)
            plot = chart.plt
            plot.title(title)
            plot.xlabel(f"Active {unit}")
            times, values = [], []
            for point in self.points.values():
                value = point.tokens / 1_000_000 if chart_id == "token-total" else point.rate
                if value is not None:
                    times.append(point.active_seconds / divisor)
                    values.append(value)
            draw_series(chart, times, values)
