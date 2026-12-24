# Model Training

Read [README.md](README.md) for the callback and dashboard mode contract.

- Require each launcher to select `preview_mode`: `"none"`, `"image"`, or `"text"`.
  Keep the existing image panel layout and its **G** callback contract.
  Only show text prompt editing and generation controls for interactive text
  launchers that supply the generation hooks. Metrics-only launchers must not gain them.
  Preserve whitespace in submitted prompts. Enter inserts a newline in the
  editor; Generate submits and Escape cancels.
- Show **D** only when a launcher opts in with a non-`None` `step_delay_seconds`.
  The dashboard owns editing and logging this session-local value. The model
  worker reads `app.step_delay_seconds` without accessing widgets and owns waiting.
- Keep model imports, Torch, tokenization, tool definitions and execution, and
  sampling policy out of this library. Model workers publish complete, display-ready
  snapshots through `TrainingProgress`; update widgets only on the UI thread.
- Keep text payloads immutable and render their labels, context, and completion
  literally, using separate theme colors for context and completion. Replace
  whole previews, retain them across metric-only updates and
  Stop, and clear them on Start. Preview-only reports (`metrics={}` with a preview)
  must not change the training step display, metrics, or loss history.
- Keep metric history run-local and independent of model checkpoint formats.
  Only a worker's `TrainingStarted` event establishes the restored step; do
  not infer it from logs or the first metric report.
- Keep **Loss** the default tab for `loss` and `validation loss`. Discover
  **Loss By Dataset** curves from finite metrics matching `validation ?* loss`,
  using the same glob for live reports and SQLite history. Show an empty
  state when none match. Load persisted curves on open and reload after
  reconciling `TrainingStarted`; clear transient curves on Start.
- Share one rolling update range across both loss tabs and **Rates**
  (`learning rate`, `tokens/s`). Filter and condense only for rendering;
  keep full histories and distinct labels for tiny rates. Average losses
  only after range selection. **M** restores raw loss curves with visible
  extrema. Never smooth rates or the token timeline.
- `TrainingApp(None, ...)` is a read-only monitor. Use an existing SQLite
  file, follow commits on the same connection, and release the read snapshot
  before rendering. Reflect rollbacks as well as new reports. Never attach
  a writer, launch a worker, or signal a stop on detach. See the
  [monitor example](README.md#monitoring-a-saved-run).
- Show **Training Progress** only for histories with `completed tokens`.
  Keep report timing in `MetricsHistory` for both headless and interactive
  runs. Reconcile timestamps with the same restored step as the scalars.
- Rotate file logs through `SegmentLogHandler` at training start, not at
  stop, dashboard mount, or a size threshold. Use one writer per path.
