"""Store reported training metrics alongside a run's checkpoint."""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from model_training.progress import TrainingProgress


@dataclass(frozen=True)
class TokenPoint:
    """One cumulative token report; only measured points have a Unix timestamp."""

    step: int
    tokens: int
    rate: float | None
    active_seconds: float
    recorded_at: float | None


class MetricsHistory:
    """Keep one value per metric and step in a run-local SQLite database."""

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self._started_at: float | None = None
        self._prior_seconds = 0.0
        if read_only:
            self._connection = sqlite3.connect(
                f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.1
            )
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        try:
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    name TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    value REAL NOT NULL,
                    PRIMARY KEY (name, step)
                ) WITHOUT ROWID
            """)
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS token_timing (
                    step INTEGER PRIMARY KEY,
                    active_seconds REAL NOT NULL,
                    recorded_at REAL NOT NULL
                )
            """)
        except sqlite3.Error:
            self._connection.close()
            raise

    @contextmanager
    def snapshot(self) -> Iterator[int]:
        """Read one committed view, versioned against other writers on this connection."""
        with self._connection:
            self._connection.execute("BEGIN")
            yield self._connection.execute("PRAGMA data_version").fetchone()[0]

    def latest(self) -> dict[str, tuple[int, float]]:
        """Return each scalar at its most recent update, including sparse reports."""
        # SQLite takes bare columns from the row supplying the unique maximum.
        return {
            name: (step, value)
            for name, step, value in self._connection.execute(
                "SELECT name, MAX(step), value FROM metrics GROUP BY name"
            )
        }

    def resume(self, step: int) -> None:
        """Discard reports newer than the checkpoint that actually loaded."""
        started_at = time.monotonic()
        with self._connection:
            self._connection.execute("DELETE FROM metrics WHERE step > ?", (step,))
            self._connection.execute("DELETE FROM token_timing WHERE step > ?", (step,))
        self._start_clock(started_at)

    def _start_clock(self, started_at: float) -> None:
        """Continue from the last retained report without counting stopped time."""
        latest = self._connection.execute("""
            SELECT active_seconds FROM token_timing ORDER BY step DESC LIMIT 1
        """).fetchone()
        if latest is None:
            # Before timing was introduced, only throughput reports were saved.
            self._prior_seconds = 0.0
            for point in self._token_points():
                self._prior_seconds = point.active_seconds
        else:
            self._prior_seconds = latest[0]
        self._started_at = started_at

    def record(self, progress: TrainingProgress) -> TokenPoint | None:
        """Commit finite scalars from one report without overwriting absent metrics."""
        if not progress.metrics:
            return None
        tokens = progress.metrics.get("completed tokens")
        timing = None
        if tokens is not None and isfinite(tokens):
            now = time.monotonic()
            started_at = self._started_at
            if started_at is None:
                # Direct callers without a start event have no earlier time anchor.
                started_at = now
                self._start_clock(now)
            timing = (progress.step, self._prior_seconds + (now - started_at), time.time())
        with self._connection:
            self._connection.executemany("""
                INSERT INTO metrics (name, step, value) VALUES (?, ?, ?)
                ON CONFLICT (name, step) DO UPDATE SET value = excluded.value
            """, (
                (name, progress.step, value)
                for name, value in progress.metrics.items()
                if isfinite(value)
            ))

            if tokens is None or timing is None:
                return None
            # A second report can correct metrics without moving the step in time.
            self._connection.execute("""
                INSERT INTO token_timing (step, active_seconds, recorded_at)
                VALUES (?, ?, ?) ON CONFLICT (step) DO NOTHING
            """, timing)
            active_seconds, recorded_at, rate = self._connection.execute("""
                SELECT t.active_seconds, t.recorded_at, r.value
                FROM token_timing t
                LEFT JOIN metrics r ON r.name = 'tokens/s' AND r.step = t.step
                WHERE t.step = ?
            """, (progress.step,)).fetchone()
            return TokenPoint(progress.step, int(tokens), rate, active_seconds, recorded_at)

    def token_points(self) -> list[TokenPoint]:
        """Read token reports in step order, leaving unknown wall times unset."""
        return list(self._token_points())

    def _token_points(self) -> Iterator[TokenPoint]:
        """Estimate untimed intervals from the corresponding training rates."""
        rows = self._connection.execute("""
            SELECT c.step, c.value, r.value, t.active_seconds, t.recorded_at
            FROM metrics c
            LEFT JOIN metrics r ON r.name = 'tokens/s' AND r.step = c.step
            LEFT JOIN token_timing t ON t.step = c.step
            WHERE c.name = 'completed tokens' ORDER BY c.step
        """)
        previous = 0
        seconds = 0.0
        for step, count, rate, measured, recorded_at in rows:
            tokens = int(count)
            if measured is not None:
                seconds = measured
            elif rate is not None and rate > 0:
                seconds += max(0, tokens - previous) / rate
            yield TokenPoint(step, tokens, rate, seconds, recorded_at)
            previous = tokens

    def series(self, name: str) -> dict[int, float]:
        """Read every reported point for a chart in step order."""
        return dict(self._connection.execute(
            "SELECT step, value FROM metrics WHERE name = ? ORDER BY step", (name,)
        ))

    def series_matching(self, pattern: str) -> dict[str, dict[int, float]]:
        """Read series matching a SQLite GLOB, ordered by name and step."""
        series: dict[str, dict[int, float]] = {}
        cursor = self._connection.execute("""
            SELECT name, step, value FROM metrics WHERE name GLOB ?
            ORDER BY name, step
        """, (pattern,))
        for name, step, value in cursor:
            points = series.get(name)
            if points is None:
                points = series[name] = {}
            points[step] = value
        return series

    def close(self) -> None:
        """Release the database connection."""
        self._connection.close()
