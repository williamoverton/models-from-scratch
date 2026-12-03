"""Live, cooperative pacing between units of training work."""

from collections.abc import Callable
from threading import Event
from time import perf_counter, sleep

VALIDATION_DELAY_SCALE = 1 / 3


def pace(stop_event: Event, step_delay: Callable[[], float], *, scale: float = 1.0) -> float:
    """Idle after GPU work and return the end time for throughput accounting."""
    completed_at = finished_at = perf_counter()
    remaining = step_delay() * scale
    # Re-read live edits without taking the headless signal handler's event lock.
    while remaining > 0 and not stop_event.is_set():
        sleep(min(remaining, 0.1))
        finished_at = perf_counter()
        remaining = step_delay() * scale - (finished_at - completed_at)
    return finished_at
