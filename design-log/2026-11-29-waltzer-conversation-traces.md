# Waltzer: alternative conversation traces per task

Replace separate prompt, tool, and answer fields with `Task.traces`, a sequence of alternative conversations. Each presentation chooses a trace and selects text variants inside its user and assistant steps. This extends the [single-call task design](2026-11-29-waltzer-multiple-tasks-per-schema.md) without requiring multi-turn examples in the existing catalog.

A `Call` expands to an assistant tool call and an offline tool result. It can bind that result under a name for later steps. All tools called in a trace appear in its prompt catalog; aliases and order still vary. Keep generated conversations flat and supervise only assistant messages. Greedy tool-name accuracy still measures the first call, not the whole trace.
