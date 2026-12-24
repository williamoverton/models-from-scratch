import logging
import os
import sqlite3
import sys
import termios
from collections.abc import Callable
from fnmatch import fnmatchcase
from math import isfinite
from pathlib import Path
from threading import Event
from typing import Literal

from textual import constants, work
from textual.app import App, ComposeResult
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.worker import WorkerCancelled, get_current_worker
from textual.widgets import (
    Button, Footer, Header, Input, RichLog, Static, TabbedContent, TabPane, TextArea,
)
from textual_plotext import PlotextPlot

from model_training.charts import draw_series
from model_training.history import MetricsHistory
from model_training.logs import SegmentLogHandler
from model_training.preview import ImageGenerationPanel, TextGenerationPanel
from model_training.progress import (
    ImageGenerationPreview,
    ProgressCallback,
    TextGenerationPreview,
    TrainingProgress,
    TrainingStarted,
)
from model_training.timeline import TokenTimeline


_LOSS_CHARTS = (
    ("loss", "training-loss", "Training loss"),
    ("validation loss", "validation-loss", "Validation loss"),
)
_RATE_CHARTS = (
    ("learning rate", "learning-rate", "Learning rate"),
    ("tokens/s", "throughput", "Throughput (tokens/s)"),
)
_UPDATE_CHARTS = _LOSS_CHARTS + _RATE_CHARTS
_DATASET_LOSS_PATTERN = "validation ?* loss"
_UPDATE_RANGES = (None, 100_000, 25_000, 5_000)


class _PromptEditor(ModalScreen[str | None]):
    """Submit a nonblank preview prompt or cancel with Escape."""

    BINDINGS = [("escape", "dismiss", "Cancel")]
    AUTO_FOCUS = "TextArea"
    DEFAULT_CSS = """
    _PromptEditor { align: center middle; }
    _PromptEditor Vertical { width: 80%; height: 65%; }
    _PromptEditor TextArea { height: 1fr; }
    """

    def __init__(self, prompt: str):
        super().__init__()
        self.prompt = prompt

    def compose(self) -> ComposeResult:
        """Show the current prompt in a focused editor."""
        with Vertical(classes="panel"):
            yield Static(
                "Generation prompt · Enter for a new line · Tab to Generate · Esc to cancel"
            )
            yield TextArea(self.prompt, placeholder="Enter a prompt")
            yield Button("Generate", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Submit the editor text unchanged unless it is all whitespace."""
        prompt = self.query_one(TextArea).text
        if prompt.strip():
            self.dismiss(prompt)


class _StepDelayEditor(ModalScreen[float | None]):
    """Submit a finite nonnegative delay in seconds or cancel with Escape."""

    BINDINGS = [("escape", "dismiss", "Cancel")]
    AUTO_FOCUS = "Input"
    DEFAULT_CSS = """
    _StepDelayEditor { align: center middle; }
    _StepDelayEditor Vertical { width: 80%; height: auto; }
    _StepDelayEditor #step-delay-error { color: $error; }
    """

    def __init__(self, delay: float):
        super().__init__()
        self.delay = delay

    def compose(self) -> ComposeResult:
        """Show the current delay and an inline validation message."""
        with Vertical(classes="panel"):
            yield Static(
                "Step delay (seconds; 0 disables) · Enter to apply · Esc to cancel"
            )
            yield Input(str(self.delay))
            yield Static(id="step-delay-error")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Commit valid seconds without closing the editor on invalid input."""
        try:
            delay = float(event.value)
        except ValueError:
            delay = None
        if delay is not None and isfinite(delay) and delay >= 0:
            self.dismiss(delay)
        else:
            self.query_one("#step-delay-error", Static).update(
                "Enter a finite number of seconds greater than or equal to 0."
            )


class TrainingApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "Models From Scratch"
    BINDINGS = [
        ("s", "start_training", "Start"),
        ("x", "stop_training", "Stop"),
        ("g", "generate", "Generate"),
        ("e", "edit_prompt", "Edit prompt"),
        ("d", "edit_step_delay", "Step delay"),
        ("r", "update_range", "Update range"),
        ("m", "toggle_loss_average", "Average loss"),
        ("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        train: Callable[[ProgressCallback, Event], None] | None,
        *,
        title: str,
        preview_mode: Literal["none", "image", "text"],
        log_path: Path = Path("logs/training.log"),
        history_path: Path | None = None,
        generate: Callable[[], ImageGenerationPreview] | None = None,
        generation_request: Event | None = None,
        generate_text: Callable[[str], TextGenerationPreview] | None = None,
        generation_prompt: str = "",
        step_delay_seconds: float | None = None,
    ) -> None:
        super().__init__()
        if train is None and (
            history_path is None or preview_mode != "none" or generate is not None
            or generation_request is not None or generate_text is not None
            or step_delay_seconds is not None
        ):
            raise ValueError("Monitoring requires history_path, preview_mode='none' and no training controls.")
        self.train = train
        self.title = title
        self.preview_mode = preview_mode
        self.stop_event = Event()
        self.quit_requested = False
        self.generate = generate
        self.generation_request = generation_request
        self.generate_text = generate_text
        self.generation_prompt = generation_prompt
        self.generation_running = False
        self.step_delay_seconds = step_delay_seconds
        self.history_path = history_path
        self.metrics_history: MetricsHistory | None = None
        self._dataset_loss_charts: dict[str, PlotextPlot] = {}
        self._range_index = 0
        self._average_loss = True
        self._history_version: int | None = None
        self._log_path = log_path
        self._log_stamp: tuple[int, int, int] | None = None

        # Leave the previous segment untouched until training starts.
        self.file_logger = logging.Logger("model_training", level=logging.INFO)
        self.file_logger.addHandler(logging.NullHandler())
        self.log_handler = SegmentLogHandler(log_path) if train is not None else None

    def run(self, **kwargs) -> None:
        """Run with compatible keyboard handling and restore the terminal modes."""
        terminal = sys.__stdin__
        terminal_fd = (
            terminal.fileno()
            if terminal is not None and terminal.isatty()
            else None
        )
        original_mode = (
            termios.tcgetattr(terminal_fd) if terminal_fd is not None else None
        )
        disable_kitty_key = constants.DISABLE_KITTY_KEY
        use_legacy_keys = (
            terminal_fd is not None
            and os.environ.get("TERM_PROGRAM") == "Orca"
            and "TEXTUAL_DISABLE_KITTY_KEY" not in os.environ
        )

        try:
            if use_legacy_keys:
                # Orca can leave shell keys in extended mode after Q.
                # Textual reads its environment switch at import time.
                setattr(constants, "DISABLE_KITTY_KEY", True)
            super().run(**kwargs)
        finally:
            if use_legacy_keys:
                setattr(constants, "DISABLE_KITTY_KEY", disable_kitty_key)
            # Restore echo, line buffering, and Enter handling after UI cleanup.
            if terminal_fd is not None:
                termios.tcsetattr(terminal_fd, termios.TCSANOW, original_mode)

    def on_unmount(self) -> None:
        """Close the metric database and file log when the dashboard exits."""
        if self.metrics_history is not None:
            self.metrics_history.close()
        if self.log_handler is not None:
            self.file_logger.info("Dashboard closed.")
            self.log_handler.close()

    def compose(self) -> ComposeResult:
        """Build the dashboard without model-specific metric fields."""
        yield Header()
        if self.preview_mode == "image":
            yield ImageGenerationPanel(id="image-generation", classes="panel")
        with VerticalScroll(id="dashboard"):
            status = "Monitor (read-only) · Q detaches" if self.train is None else "Idle — press S to train."
            yield Static(status, id="status", markup=False)
            yield Static(self._range_label(), id="update-range")
            with TabbedContent(initial="global-loss"):
                with TabPane("Loss", id="global-loss"):
                    with Horizontal(id="loss-charts"):
                        for _, chart_id, _ in _LOSS_CHARTS:
                            yield PlotextPlot(id=chart_id)
                with TabPane("Loss By Dataset"):
                    yield Static("Waiting for per-dataset validation losses.", id="dataset-loss-empty")
                    yield Grid(id="dataset-loss-charts")
                with TabPane("Rates", id="rates"):
                    with Horizontal(id="rate-charts"):
                        for _, chart_id, _ in _RATE_CHARTS:
                            yield PlotextPlot(id=chart_id)
                if self.history_path is not None:
                    with TabPane("Training Progress", id="training-progress"):
                        yield TokenTimeline()
            if self.preview_mode == "text":
                yield TextGenerationPanel(
                    id="text-generation", classes="panel", markup=False
                )
            yield RichLog(id="training-log", wrap=True, markup=False, max_lines=1000)
        yield Footer()

    def on_mount(self) -> None:
        """Initialize display history and training controls."""
        self.training_running = False
        if self.history_path is not None:
            self.metrics_history = MetricsHistory(self.history_path, read_only=self.train is None)
        for _, chart_id, title in _UPDATE_CHARTS:
            plot = self.query_one(f"#{chart_id}", PlotextPlot).plt
            plot.title(title)
            plot.xlabel("Update")
        self.query_one("#training-log").border_title = "Training log"
        if self.train is None:
            self._replace_curves({}, {})
            self.query_one(TabbedContent).hide_tab("training-progress")
            self._poll_monitor()
            self.set_interval(1, self._poll_monitor)
        else:
            self._reload_history()
            self.write_log("Ready: S starts training; X stops; Q stops and quits.")

    def _poll_monitor(self) -> None:
        """Follow external commits without holding a read lock during rendering."""
        try:
            self._reload_history()
        except sqlite3.OperationalError as error:
            # A writer may briefly hold an exclusive lock during a restore.
            if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
        self._refresh_log_tail()

    def _refresh_log_tail(self) -> None:
        """Show bounded, literal text from the current log, including after rotation."""
        try:
            stat = self._log_path.stat()
            stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if stamp == self._log_stamp or not self._log_path.is_file():
                return
            with self._log_path.open("rb") as stream:
                stream.seek(max(0, stat.st_size - 16_384))
                tail = stream.read(16_384).decode(errors="replace")
        except OSError:
            # The log is optional and can disappear between segments.
            return
        self._log_stamp = stamp
        log = self.query_one("#training-log", RichLog)
        log.clear()
        for line in tail.splitlines()[-100:]:
            log.write("".join(c if c.isprintable() else " " for c in line))

    def action_start_training(self) -> None:
        """Start training unless a previous run is still active or stopping."""
        if self.log_handler is None or self.training_running or self.generation_running:
            return
        try:
            self.log_handler.start_segment()
        except OSError as error:
            self.set_status("Could not rotate the training log — press S to retry.")
            self.query_one("#training-log", RichLog).write(f"Log rotation failed: {error}")
            return
        self.file_logger.addHandler(self.log_handler)
        self.training_running = True
        self.stop_event = Event()
        self.quit_requested = False
        if self.generation_request is not None:
            self.generation_request.clear()
        if self.metrics_history is None:
            self._reload_history()
        if self.preview_mode == "image":
            self.query_one(ImageGenerationPanel).reset_preview()
        elif self.preview_mode == "text":
            self.query_one(TextGenerationPanel).reset_preview()
        self.set_status("Training…")
        self.write_log("Starting training.")
        self.run_training()

    def action_stop_training(self) -> None:
        """Request cooperative shutdown without interrupting an update or save."""
        if not self.training_running or self.stop_event.is_set():
            return
        self.stop_event.set()
        self.set_status("Stopping…")
        self.write_log("Stop requested; waiting for training to finish.")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Expose optional controls only when a launcher enables them."""
        if self.train is None and action in {"start_training", "stop_training"}:
            return False
        if action == "edit_step_delay":
            return self.step_delay_seconds is not None
        if action == "edit_prompt":
            return self.generate_text is not None and not self.generation_running
        if action == "generate":
            return self.generation_request is not None and (
                (self.preview_mode == "image" and self.generate is not None)
                or (self.preview_mode == "text" and self.generate_text is not None)
            )
        return True

    def action_edit_prompt(self) -> None:
        """Edit this session's text prompt, then request generation on submit."""
        if self.generate_text is not None and not self.generation_running:
            self.push_screen(_PromptEditor(self.generation_prompt), self._apply_prompt)

    def _apply_prompt(self, prompt: str | None) -> None:
        """Store a submitted prompt and route it through the G action."""
        if prompt is not None:
            self.generation_prompt = prompt
            self.action_generate()

    def action_edit_step_delay(self) -> None:
        """Open the session delay editor with its current value."""
        if self.step_delay_seconds is not None:
            self.push_screen(
                _StepDelayEditor(self.step_delay_seconds), self._apply_step_delay
            )

    def _apply_step_delay(self, delay: float | None) -> None:
        """Keep the submitted delay for the current dashboard session."""
        if delay is not None:
            self.step_delay_seconds = delay
            self.write_log(f"Step delay set to {delay} seconds.")

    def action_generate(self) -> None:
        """Queue a training preview or generate from a checkpoint while idle."""
        if self.generation_request is None or (self.generate is None and self.generate_text is None):
            return
        if self.generation_running:
            return
        if self.training_running:
            if not self.stop_event.is_set():
                self.generation_request.set()
                self.write_log("Display-only generation requested.")
            return
        self.generation_running = True
        self.refresh_bindings()
        self.set_status("Generating from checkpoint…")
        self.run_generation()

    @work(thread=True, group="generation", exclusive=True)
    def run_generation(self) -> None:
        """Generate off the UI thread without changing the saved model."""
        try:
            if self.generate_text is not None:
                preview = self.generate_text(self.generation_prompt)
            else:
                preview = self.generate()
        except Exception as error:
            self.file_logger.exception("Generation failed")
            self.call_from_thread(self.finish_generation, None, str(error))
        else:
            self.call_from_thread(self.finish_generation, preview, None)

    def finish_generation(
        self, preview: ImageGenerationPreview | TextGenerationPreview | None, error: str | None
    ) -> None:
        """Publish the generated preview and release idle generation controls."""
        self.generation_running = False
        self.refresh_bindings()
        if error is not None:
            self.quit_requested = False
            self.set_status("Generation failed — see log. Press G to retry.")
            self.write_log(f"Generation failed: {error}")
            return
        if isinstance(preview, TextGenerationPreview):
            self.query_one(TextGenerationPanel).show_preview(preview)
            self.write_log(f"Generated a text preview at step {preview.step}.")
        elif isinstance(preview, ImageGenerationPreview):
            self.query_one(ImageGenerationPanel).show_preview(preview)
            self.write_log(f"Generated display-only samples at step {preview.step}.")
        self.set_status("Stopped — press S to train or G to generate.")
        if self.quit_requested:
            self.exit()

    def action_quit(self) -> None:
        """Wait for active training to finish its shutdown before exiting."""
        if self.generation_running:
            self.quit_requested = True
            self.set_status("Waiting for generation before quitting…")
            return
        if not self.training_running:
            self.exit()
            return
        self.quit_requested = True
        self.action_stop_training()

    @work(thread=True, exclusive=True)
    def run_training(self) -> None:
        """Run the experiment off the UI thread and hand results back safely."""
        worker = get_current_worker()

        def report(progress: TrainingStarted | TrainingProgress) -> None:
            if worker.is_cancelled:
                raise WorkerCancelled()
            self.call_from_thread(self.show_progress, progress)

        try:
            self.train(report, self.stop_event)
        except WorkerCancelled:
            return
        except Exception as error:
            self.file_logger.exception("Training failed")
            if not worker.is_cancelled:
                self.call_from_thread(self.finish_training, str(error))
        else:
            if not worker.is_cancelled:
                self.call_from_thread(self.finish_training)

    def finish_training(self, error: str | None = None) -> None:
        """Display completion or failure and allow another run."""
        self.training_running = False
        quit_requested = self.quit_requested
        self.quit_requested = False
        if error is not None:
            self.set_status("Training failed — see log. Press S to retry.")
            self.write_log(f"Training failed: {error}")
        elif self.stop_event.is_set():
            self.set_status("Stopped — press S to train.")
            self.write_log("Training stopped.")
        else:
            self.set_status("Completed — press S to train.")
            self.write_log("Training completed.")

        # A training failure stays visible rather than disappearing on quit.
        if quit_requested and error is None:
            self.exit()

    def set_status(self, status: str) -> None:
        """Replace the current training status."""
        self.query_one("#status", Static).update(status)

    def show_progress(self, progress: TrainingStarted | TrainingProgress) -> None:
        """Reconcile resumed history or display a training report."""
        if isinstance(progress, TrainingStarted):
            if self.metrics_history is not None:
                self.metrics_history.resume(progress.step)
                self._reload_history()
            return
        if self.metrics_history is not None:
            point = self.metrics_history.record(progress)
            if point is not None:
                timeline = self.query_one(TokenTimeline)
                if not timeline.points:
                    self.query_one(TabbedContent).show_tab("training-progress")
                timeline.record(point)
        preview = progress.preview
        if self.preview_mode == "image" and isinstance(preview, ImageGenerationPreview):
            self.query_one(ImageGenerationPanel).show_preview(preview)
        elif self.preview_mode == "text" and isinstance(preview, TextGenerationPreview):
            self.query_one(TextGenerationPanel).show_preview(preview)
        if preview is not None and not progress.metrics:
            return

        changed = set()
        for metric, value in progress.metrics.items():
            if isfinite(value) and (metric in self.curves or fnmatchcase(metric, _DATASET_LOSS_PATTERN)):
                if metric in ("learning rate", "tokens/s") and not self.curves[metric]:
                    self.query_one(TabbedContent).show_tab("rates")
                self.curves.setdefault(metric, {})[progress.step] = value
                changed.add(metric)
        if changed:
            # A moving window can evict sparse validation points even on a training report.
            self._draw_curves(changed if self._range_index == 0 else None)
        self.write_log(
            f"Step {progress.step}: "
            + ", ".join(f"{name}={value:.6g}" for name, value in progress.metrics.items())
        )

    def _reload_history(self) -> None:
        """Replace all series together so corrections and rollbacks remove stale data."""
        history = self.metrics_history
        if history is None:
            self._replace_curves({}, {})
            return
        with history.snapshot() as version:
            if self.train is None and version == self._history_version:
                return
            curves = {name: history.series(name) for name, _, _ in _UPDATE_CHARTS}
            datasets = history.series_matching(_DATASET_LOSS_PATTERN)
            points = history.token_points()
            if self.train is None:
                latest = history.latest()

        self._history_version = version
        self._replace_curves(curves, datasets)
        self.query_one(TokenTimeline).restore(points)
        tabs = self.query_one(TabbedContent)
        if points:
            tabs.show_tab("training-progress")
        else:
            tabs.hide_tab("training-progress")
        if self.train is None:
            fields = ["Monitor (read-only) · Q detaches"]
            if latest:
                fields.append(f"Update {max(step for step, _ in latest.values()):,}")
                for name in ("completed tokens", "loss", "validation loss", "learning rate", "tokens/s"):
                    if name in latest:
                        step, value = latest[name]
                        label = f"{value:,.0f}" if name == "completed tokens" else f"{value:.6g}"
                        fields.append(f"{name}: {label} @{step:,}")
            else:
                fields.append("Waiting for reports")
            self.set_status(" · ".join(fields))

    def _replace_curves(
        self, curves: dict[str, dict[int, float]], datasets: dict[str, dict[int, float]]
    ) -> None:
        """Drop dataset charts with no surviving points and hide unused rate charts."""
        self.curves = curves or {metric: {} for metric, _, _ in _UPDATE_CHARTS}
        tabs = self.query_one(TabbedContent)
        if any(self.curves[name] for name, _, _ in _RATE_CHARTS):
            tabs.show_tab("rates")
        else:
            tabs.hide_tab("rates")
        for metric in self._dataset_loss_charts.keys() - datasets.keys():
            self._dataset_loss_charts.pop(metric).remove()
        self.query_one("#dataset-loss-empty", Static).display = not datasets
        self.curves.update(datasets)
        self._draw_curves()

    def _range_label(self) -> str:
        """Show clickable ranges with a visible selection even without color."""
        options = []
        for index, updates in enumerate(_UPDATE_RANGES):
            label = "All history" if updates is None else f"Last {updates // 1000}K"
            if index == self._range_index:
                label = f"[bold reverse] {label} [/]"
            else:
                label = f" {label} "
            options.append(f"[@click=app.update_range({index})]{label}[/]")
        mode = "moving average" if self._average_loss else "raw"
        return "Update range: " + "".join(options) + f"  [@click=app.toggle_loss_average]Loss: {mode}[/]"

    def action_toggle_loss_average(self) -> None:
        """Switch both loss tabs between the trend and the original reports."""
        self._average_loss = not self._average_loss
        self.action_update_range(self._range_index)

    def action_update_range(self, index: int | None = None) -> None:
        """Cycle with R or select a range directly without reloading the database."""
        self._range_index = (self._range_index + 1) % len(_UPDATE_RANGES) if index is None else index
        self.query_one("#update-range", Static).update(self._range_label())
        self._draw_curves()

    def _draw_curves(self, changed: set[str] | None = None) -> None:
        """Anchor loss and rate charts to the latest charted update."""
        window = _UPDATE_RANGES[self._range_index]
        first = None
        if window is not None:
            latest = max((next(reversed(points)) for points in self.curves.values() if points), default=0)
            first = max(0, latest - window + 1)
        for metric, chart_id, _ in _UPDATE_CHARTS:
            if changed is None or metric in changed:
                self._draw_chart(self.query_one(f"#{chart_id}", PlotextPlot), metric, first)
        for metric in self.curves:
            if (changed is None or metric in changed) and fnmatchcase(metric, _DATASET_LOSS_PATTERN):
                self._draw_chart(self._dataset_loss_chart(metric), metric, first)

    def _dataset_loss_chart(self, metric: str) -> PlotextPlot:
        """Mount one chart on the first report for a dataset."""
        chart = self._dataset_loss_charts.get(metric)
        if chart is None:
            name = metric.removeprefix("validation ").removesuffix(" loss")
            chart = PlotextPlot()
            chart.plt.title(name.replace("_", " "))
            chart.plt.xlabel("Update")
            self.query_one("#dataset-loss-empty", Static).display = False
            self.query_one("#dataset-loss-charts", Grid).mount(chart)
            self._dataset_loss_charts[metric] = chart
        return chart

    def _draw_chart(self, chart: PlotextPlot, metric: str, first: int | None) -> None:
        """Filter before smoothing so older reports cannot affect a zoomed view."""
        history = self.curves[metric]
        if first is None:
            steps = list(history)
        else:
            # Reports arrive in update order. Stop scanning at the window boundary.
            steps = []
            for step in reversed(history):
                if step < first:
                    break
                steps.append(step)
            steps.reverse()
        draw_series(
            chart, steps, [history[step] for step in steps],
            learning_rate=metric == "learning rate",
            average=self._average_loss and (metric == "loss" or metric.endswith(" loss")),
        )

    def write_log(self, message: str) -> None:
        """Append a message to both the file and the scrollable dashboard log."""
        self.query_one("#training-log", RichLog).write(message)
        self.file_logger.info(message)
