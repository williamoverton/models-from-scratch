# Model Training

Shared Textual dashboard for the model projects in this workspace. It runs a
model's training function in a worker thread and displays progress on the UI
thread. The model project owns data loading, training, sampling, and checkpointing.
You can also follow a live or completed run without starting a worker.

[Launch](#launching-the-dashboard) · [Monitor](#monitoring-a-saved-run) ·
[Logs](#training-logs) · [Publish progress](#publishing-progress) ·
[Token timeline](#training-progress) · [Previews](#generation-previews)

## Launching the dashboard

Pass `TrainingApp` (from `model_training.app`) a training function accepting
`(report: ProgressCallback, stop_event: threading.Event)`, a title, and a
`preview_mode`:

| Mode | Dashboard |
| --- | --- |
| `"none"` | Metrics and log without generation previews; used by Hello World. |
| `"image"` | Image panel above the dashboard; used by Doggie Diffusion. Pass both `generate` and `generation_request` to enable **G** for manual generation. |
| `"text"` | **Generated examples** panel below the loss charts. Pass `generate_text`, `generation_request`, and the initial `generation_prompt` to enable **G** and the **E** prompt editor. |

Call `app.run()`. Use **S** to start, **X** to request a cooperative stop, and
**Q** to stop and quit. The training function should check `stop_event` and
perform any necessary cleanup before returning.

For interactive text previews, **E** opens the multiline editor. **Enter**
inserts a newline. Click **Generate** or press **Tab** then **Enter** to apply
the prompt and request a preview; **Esc** cancels. **G** requests another
preview with the current prompt. While training, the worker consumes
`generation_request` and reads `app.generation_prompt` at a safe update
boundary. While idle, the dashboard calls `generate_text(prompt)` on its
generation worker.

Launchers can pass `step_delay_seconds` to enable **D** (**Step delay**).
`None` (the default) hides the control; `0.0` enables it with no delay.
While training or idle, **D** opens the editor at the current value. **Enter**
applies a finite, nonnegative number of seconds (`0` disables the delay), and
**Esc** cancels. Invalid input leaves the editor open with an error. The
dashboard logs changes without restarting training.
The value lives in `app.step_delay_seconds` for the current dashboard session;
the model worker reads it at an update boundary and owns applying the delay.

## Monitoring a saved run

Pass `None` instead of a training function to inspect an existing
`MetricsHistory` database. For example, from the workspace root, replace the
two paths with the files for your run:

```bash
uv run --package model-training python -c '
import sys
from pathlib import Path
from model_training.app import TrainingApp

TrainingApp(
    None,
    title="Run monitor",
    preview_mode="none",
    history_path=Path(sys.argv[1]),
    log_path=Path(sys.argv[2]),
).run()
' /path/to/metrics.sqlite3 /path/to/training.log
```

The monitor opens SQLite read-only. It shows the latest reported update and
values, with `@` indicating the update for each value. It checks once a second
for commits to the same database, including corrections and checkpoint
rollbacks. If the log exists, its last 100 lines (up to 16 KiB) appear below
the charts. The monitor also works after the writer exits.

**R** changes the chart range. **Q** detaches without stopping training.
There are no training, generation or delay controls. The monitor doesn't
create, clear or rotate run files.

## Training logs

Each Start rotates the existing nonempty log before writing the new training
segment. Stop leaves the current log in place. This also applies when starting
headless training or reopening the dashboard and pressing Start.
`training.log.1` is the most recent archive, and `training.log.1000` is the oldest
retained archive. Opening and closing the dashboard without starting does not
touch the existing log.

For another launcher, attach `model_training.logs.SegmentLogHandler(path)` to
a standard Python logger. Call `handler.start_segment()` before writing the
first record of each segment, then detach and close the handler when done.
Use one writer per log path.

## Publishing progress

Report `TrainingProgress` snapshots from the worker. `step` counts completed
parameter updates; use `total_steps=None` when the run has no fixed length.
Each report owns a fresh metrics dictionary. The default **Loss** tab plots
`loss` and `validation loss` side by side against completed updates using
`textual-plotext`. The **Loss By Dataset** tab plots a separate curve against
completed updates for each finite `validation <dataset> loss` metric, where
`<dataset>` is nonempty. It shows an empty state if none have been reported.
The **Rates** tab appears when the worker reports `learning rate` or `tokens/s`.
It plots the learning-rate schedule and training throughput against completed
updates. Each curve gains points only when its metric is reported. Other metrics
remain in the training log. Do not mutate published dictionaries or Pillow images.

Both loss tabs show a centered moving average by default. Press **M** or
click **Loss: moving average** to inspect raw reports. Each curve averages
about 5% of its visible reports, with a minimum window of five. The window
shortens at the edges. Curves with fewer than five reports stay raw.
Long raw curves and rate charts preserve local highs and lows when condensed.
The status line, logs and saved metrics always use the original values.

Click **All history**, **Last 100K**, **Last 25K**, or **Last 5K** above
the tabs, or press **R** to cycle. Both loss tabs and **Rates** follow the
latest charted update. Each chart scales its Y-axis to the visible reports. The selection
does not trim saved metrics or change the **Training Progress** timeline.

For a resumable run, give `TrainingApp` a `history_path` alongside its
checkpoint. The dashboard loads the saved loss and rate curves on open.
The training worker must publish `TrainingStarted(step)` after loading its checkpoint
(or `TrainingStarted(0)` for a fresh model), before publishing any metrics.
That event discards points beyond the restored step, so a resumed run does
not graph work lost since its last checkpoint.

`MetricsHistory` stores finite scalar reports in SQLite as `(name, step,
value)`. A new value for the same metric and step replaces the old value;
metrics absent from a report are unchanged. Headless runners can use the
same store so their reports appear in the dashboard later. History starts
with reports made while persistence is enabled; existing text logs are not
imported. Launchers without `history_path` clear all curves on Start.

### Training Progress

With `history_path`, report cumulative `completed tokens` and the interval's
`tokens/s` together to show **Training Progress**. The two charts use active
time, not update number. Active time runs from `TrainingStarted` to the
latest token report in each session, including validation and saving but
excluding downtime between sessions. Headless runs use the same history.
The dashboard estimates older, untimed intervals from token counts and rates
and labels them as estimates.

Milestone estimates use roughly the last ten active minutes of progress
(or the available history for shorter runs). They use the reported rate
when only one point exists. The estimates don't set a training limit.

### Generation previews

An optional `preview` carries display-ready data matching the launcher's mode:
`ImageGenerationPreview` for images, or `TextGenerationPreview` for text. The
preview's own `step` is the step that produced the sample. A text snapshot contains
an immutable tuple of `TextGenerationExample(label, context, completion)` values.
For example, inside an existing training function after a completed step:

```python
from model_training.progress import (
    TextGenerationExample,
    TextGenerationPreview,
    TrainingProgress,
)

report(TrainingProgress(
    step=step,
    total_steps=total_steps,
    metrics={},
    preview=TextGenerationPreview(step=step, examples=(
        TextGenerationExample(
            label="Generated continuation",
            context=prompt,
            completion=generated_text,
        ),
    )),
))
```

Use `metrics={}` for a preview-only report. It replaces the preview without
altering the step, metrics, or loss chart. A report can also carry both metrics
and a preview. Text labels, context, and completions render literally and wrap
at the panel width; markup and control markers are not interpreted as actions.
The included prompt uses the theme's muted text color; the generated
continuation uses its accent color.
The text panel waits for its first snapshot, keeps the latest one through metric
updates and Stop, and returns to the waiting state when Start begins another run.
